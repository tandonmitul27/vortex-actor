// fgc_tm: transpose matrix through the actor runtime or the non-actor
// reference; every column of the transpose must hold exactly the rows with a
// nonzero in that column.
#include "../fgc_common/fgc_host.h"
#include "../fgc_common/fgc_graph.h"
#include "common.h"
#include "../fgc_common/fgc_skew.h"
#include <algorithm>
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
    const fgc::Csr g = fgc::graph_input(N, rows, nz_per_row, 12345, rmat, true);
    const uint32_t n = g.num_rows();
    const uint64_t nnz = g.cols.size();

    // the transpose on the host: each column's rows, by the column's storage index
    std::vector<std::vector<uint32_t>> ref(n);
    for (uint32_t s = 0; s < n; ++s) {
        uint32_t r = (s / rows) + (s % rows) * N;   // storage index -> global row
        for (uint32_t k = g.offsets[s]; k < g.offsets[s + 1]; ++k) {
            ref[g.storage(g.cols[k])].push_back(r);
        }
    }
    // each actor's slice of the transpose
    std::vector<uint32_t> tbase(N, 0);
    for (uint32_t a = 0, sum = 0; a < N; ++a) {
        tbase[a] = sum;
        for (uint32_t i = 0; i < rows; ++i) sum += (uint32_t)ref[a * rows + i].size();
    }

    int errors = 0;
    {
        fgc::Buffers bufs(dev, q);
        kernel_arg_t arg{};
        arg.config     = config;
        arg.num_actors = N;
        arg.rows       = rows;
        arg.num_cores  = mach.cores;
        const uint64_t trows_size = std::max<uint64_t>(nnz, 1) * sizeof(uint32_t);
        const uint64_t toff_size  = (uint64_t)N * (rows + 1) * sizeof(uint32_t);
        const uint64_t time_size  = (uint64_t)mach.cores * 2 * sizeof(uint64_t);
        bufs.filled("offsets", g.offsets.data(), g.offsets.size() * sizeof(uint32_t), &arg.offsets_addr);
        bufs.filled("cols", g.cols.data(), std::max<size_t>(g.cols.size(), 1) * sizeof(uint32_t), &arg.cols_addr);
        bufs.zeroed("cnt", (uint64_t)n * sizeof(uint32_t), &arg.cnt_addr);
        vx_buffer_h toff_buf  = bufs.zeroed("toff", toff_size, &arg.toff_addr);
        bufs.zeroed("wrk", (uint64_t)n * sizeof(uint32_t), &arg.wrk_addr);
        bufs.filled("tbase", tbase.data(), tbase.size() * sizeof(uint32_t), &arg.tbase_addr);
        vx_buffer_h trows_buf = bufs.zeroed("trows", trows_size, &arg.trows_addr);
        vx_buffer_h time_buf  = bufs.zeroed("time", time_size, &arg.time_addr);
        if (config == CFG_ACTOR) {
            fgc::alloc_runtime<tm_pkt_t>(bufs, &arg.rt, mach, rtcfg, NUM_MB, log2u(ring_slots),
                               recv_batch, term_period, 2);
        }
        bufs.write_tags();

        vx_module_h mod = nullptr;
        vx_kernel_h kern = nullptr;
        CHECK(vx_module_load_file(dev, kernel_file, &mod));
        CHECK(vx_module_get_kernel(mod, "main", &kern));

        std::cout << "fgc_tm: config=" << config_names[config] << " actors=" << N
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

        std::vector<uint32_t> h_trows(std::max<uint64_t>(nnz, 1)), h_toff((uint64_t)N * (rows + 1));
        std::vector<uint64_t> h_time((uint64_t)mach.cores * 2);
        vx_event_h launch_ev = nullptr, rd1 = nullptr, rd2 = nullptr, rd3 = nullptr;
        CHECK(vx_enqueue_launch(q, &li, 0, nullptr, &launch_ev));
        CHECK(vx_enqueue_read(q, h_trows.data(), trows_buf, 0, trows_size, 1, &launch_ev, &rd1));
        CHECK(vx_enqueue_read(q, h_toff.data(), toff_buf, 0, toff_size, 1, &launch_ev, &rd3));
        CHECK(vx_enqueue_read(q, h_time.data(), time_buf, 0, time_size, 1, &launch_ev, &rd2));
        CHECK(vx_event_wait_value(rd2, 1, VX_TIMEOUT_INFINITE));
        CHECK(vx_event_wait_value(rd3, 1, VX_TIMEOUT_INFINITE));
        CHECK(vx_event_wait_value(rd1, 1, VX_TIMEOUT_INFINITE));

        const uint64_t cycles = fgc::kernel_cycles(h_time);
        std::cout << "KERNEL: cycles=" << cycles << " per_nonzero="
                  << (double)cycles / (double)std::max<uint64_t>(nnz, 1) << std::endl;

        for (uint32_t s = 0; s < n; ++s) {
            uint32_t a = s / rows, i = s % rows;
            const uint32_t* t = h_toff.data() + (uint64_t)a * (rows + 1);
            std::vector<uint32_t> got;
            if (t[i + 1] >= t[i] && tbase[a] + t[i + 1] <= nnz) {
                got.assign(h_trows.begin() + tbase[a] + t[i], h_trows.begin() + tbase[a] + t[i + 1]);
            }
            std::sort(got.begin(), got.end());
            std::vector<uint32_t> want = ref[s];
            std::sort(want.begin(), want.end());
            if (got != want) {
                if (errors < 16)
                    std::printf("*** column %u (actor %u local %u): expected %zu rows, got %zu or a different set\n",
                                i * N + a, a, i, want.size(), got.size());
                ++errors;
            }
        }

        vx_event_release(rd3);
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
