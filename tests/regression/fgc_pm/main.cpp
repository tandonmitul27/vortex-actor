// fgc_pm: the column relabeling of permute matrix through the actor runtime
// or the non-actor reference; every nonzero's new column is checked.
#include "../fgc_common/fgc_host.h"
#include "../fgc_common/fgc_graph.h"
#include "common.h"
#include "../fgc_common/fgc_skew.h"
#include <algorithm>
#include <numeric>
#include <random>
#include <unistd.h>

namespace {
const char* kernel_file = "kernel.vxbin";
const char* config_names[CFG_COUNT] = { "non_actor", "actor" };
uint32_t    config      = CFG_ACTOR;
uint32_t    rows        = 4;
double      nz_per_row  = 8;
uint32_t    ring_slots  = 32;
uint32_t    recv_batch  = 8;
uint32_t    term_period = 16;
fgc::Rmat   rmat;  // skew study: -g a:b:c = R-MAT input with the same expected nonzeros (default Erdos-Renyi)
const fgc::RtConfig rtcfg;

bool pow2(uint32_t x) { return x != 0 && (x & (x - 1)) == 0; }

uint32_t log2u(uint32_t x) {
    uint32_t l = 0;
    while ((1u << l) < x) ++l;
    return l;
}

void parse_args(int argc, char** argv) {
    int c;
    while ((c = getopt(argc, argv, "c:l:z:q:r:t:k:g:h")) != -1) {
        switch (c) {
            case 'c': config      = std::atoi(optarg); break;
            case 'l': rows        = std::atoi(optarg); break;
            case 'z': nz_per_row  = std::atof(optarg); break;
            case 'q': ring_slots  = std::atoi(optarg); break;
            case 'r': recv_batch  = std::atoi(optarg); break;
            case 't': term_period = std::atoi(optarg); break;
            case 'k': kernel_file = optarg;            break;
            case 'g': rmat        = fgc::parse_rmat(optarg); break;
            default:
                std::cout << "Usage: [-c config] [-l rows per actor] [-z nonzeros per row]"
                             " [-q ring slots] [-r recv batch] [-t idle passes per termination check]"
                             " [-k kernel] [-h]" << std::endl;
                std::exit(c == 'h' ? 0 : -1);
        }
    }
    if (config >= CFG_COUNT || rows == 0 || !pow2(ring_slots) || recv_batch == 0 || term_period == 0) {
        std::cout << "invalid arguments" << std::endl;
        std::exit(-1);
    }
}
} // namespace

int main(int argc, char** argv) {
    parse_args(argc, argv);

    vx_device_h dev = nullptr;
    CHECK(vx_device_open(0, &dev));
    vx_queue_info_t qi = { sizeof(qi), nullptr, VX_QUEUE_PRIORITY_NORMAL, 0 };
    vx_queue_h q = nullptr;
    CHECK(vx_queue_create(dev, &qi, &q));

    const fgc::Machine mach = fgc::query_machine(dev);
    const uint32_t N = mach.actors();
    const fgc::Csr a = fgc::graph_input(N, rows, nz_per_row, 12345, rmat, true);
    const uint32_t n = a.num_rows();

    // Bale's two random permutations (rperminv[i] = j: row i goes to row j)
    std::mt19937_64 rng(54321);
    std::vector<uint32_t> rperm(n), cperm(n);
    std::iota(rperm.begin(), rperm.end(), 0u);
    std::iota(cperm.begin(), cperm.end(), 0u);
    std::shuffle(rperm.begin(), rperm.end(), rng);
    std::shuffle(cperm.begin(), cperm.end(), rng);

    // the row-permuted matrix (the row redistribution), by storage index
    fgc::Csr g{N, rows, std::vector<uint32_t>((size_t)n + 1, 0), {}};
    std::vector<uint32_t> src(n);   // storage index in g -> storage index in a
    for (uint32_t r = 0; r < n; ++r) {
        uint32_t s = g.storage(rperm[r]);
        src[s] = a.storage(r);
        g.offsets[s + 1] = a.offsets[a.storage(r) + 1] - a.offsets[a.storage(r)];
    }
    for (uint32_t s = 0; s < n; ++s) g.offsets[s + 1] += g.offsets[s];
    g.cols.resize(g.offsets[n]);
    for (uint32_t s = 0; s < n; ++s) {
        std::copy(a.cols.begin() + a.offsets[src[s]], a.cols.begin() + a.offsets[src[s] + 1],
                  g.cols.begin() + g.offsets[s]);
    }
    const uint64_t nnz = g.cols.size();
    std::vector<uint32_t> cperm_st(n);
    for (uint32_t c = 0; c < n; ++c) cperm_st[g.storage(c)] = cperm[c];

    int errors = 0;
    {
        fgc::Buffers bufs(dev, q);
        kernel_arg_t arg{};
        arg.config     = config;
        arg.num_actors = N;
        arg.rows       = rows;
        const uint64_t cols_size = std::max<uint64_t>(nnz, 1) * sizeof(uint32_t);
        const uint64_t time_size = (uint64_t)mach.cores * 2 * sizeof(uint64_t);
        bufs.filled("offsets", g.offsets.data(), g.offsets.size() * sizeof(uint32_t), &arg.offsets_addr);
        vx_buffer_h cols_buf = bufs.filled("cols", g.cols.data(), cols_size, &arg.cols_addr);
        bufs.filled("cperm", cperm_st.data(), cperm_st.size() * sizeof(uint32_t), &arg.cperm_addr);
        vx_buffer_h time_buf = bufs.zeroed("time", time_size, &arg.time_addr);
        if (config == CFG_ACTOR) {
            fgc::alloc_runtime<pm_pkt_t>(bufs, &arg.rt, mach, rtcfg, NUM_MB, log2u(ring_slots),
                               recv_batch, term_period);
        }
        bufs.write_tags();

        vx_module_h mod = nullptr;
        vx_kernel_h kern = nullptr;
        CHECK(vx_module_load_file(dev, kernel_file, &mod));
        CHECK(vx_module_get_kernel(mod, "main", &kern));

        std::cout << "fgc_pm: config=" << config_names[config] << " actors=" << N
                  << " rows/actor=" << rows << " nnz=" << nnz
                  << " ring=" << ring_slots << " R=" << recv_batch << " " << fgc::rt_describe(rtcfg) << " K=" << term_period
                  << " grid=" << mach.cores << " block=" << mach.block() << std::endl;

        vx_launch_info_t li{};
        li.struct_size  = sizeof(li);
        li.kernel       = kern;
        li.args_host    = &arg;
        li.args_size    = sizeof(arg);
        li.ndim         = 1;
        li.grid_dim[0]  = mach.cores;
        li.block_dim[0] = mach.block();
        li.lmem_size    = fgc::lmem_bytes(arg.rt);

        std::vector<uint32_t> h_cols(std::max<uint64_t>(nnz, 1));
        std::vector<uint64_t> h_time((uint64_t)mach.cores * 2);
        vx_event_h launch_ev = nullptr, rd1 = nullptr, rd2 = nullptr;
        CHECK(vx_enqueue_launch(q, &li, 0, nullptr, &launch_ev));
        CHECK(vx_enqueue_read(q, h_cols.data(), cols_buf, 0, cols_size, 1, &launch_ev, &rd1));
        CHECK(vx_enqueue_read(q, h_time.data(), time_buf, 0, time_size, 1, &launch_ev, &rd2));
        CHECK(vx_event_wait_value(rd2, 1, VX_TIMEOUT_INFINITE));
        CHECK(vx_event_wait_value(rd1, 1, VX_TIMEOUT_INFINITE));

        const uint64_t cycles = fgc::kernel_cycles(h_time);
        std::cout << "KERNEL: cycles=" << cycles << " per_nonzero="
                  << (double)cycles / (double)std::max<uint64_t>(nnz, 1) << std::endl;

        for (uint64_t k = 0; k < nnz; ++k) {
            uint32_t want = cperm[g.cols[k]];
            if (h_cols[k] != want) {
                if (errors < 16)
                    std::printf("*** cols[%lu] expected=%u actual=%u\n", (unsigned long)k, want, h_cols[k]);
                ++errors;
            }
        }

        vx_event_release(rd2);
        vx_event_release(rd1);
        vx_event_release(launch_ev);
        vx_kernel_release(kern);
        vx_module_release(mod);
    }
    vx_queue_release(q);
    vx_device_dump_perf(dev, stdout);
    vx_device_release(dev);

    if (errors) {
        std::cout << "Found " << errors << " errors!\nFAILED!" << std::endl;
        return 1;
    }
    std::cout << "PASSED!" << std::endl;
    return 0;
}
