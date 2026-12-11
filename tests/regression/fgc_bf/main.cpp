// fgc_bf: breadth-first search through the actor runtime or the non-actor
// reference; every vertex's parent must be a neighbor one level closer to the
// root, and exactly the vertices the root reaches must have one.
#include "../fgc_common/fgc_host.h"
#include "../fgc_common/fgc_graph.h"
#include "common.h"
#include "../fgc_common/fgc_skew.h"
#include <algorithm>
#include <deque>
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
    const fgc::Csr g = fgc::graph_input(N, rows, nz_per_row, 12345, rmat, false);
    const uint32_t n = g.num_rows();
    const uint64_t nnz = g.cols.size();
    const uint32_t root = rmat.on() ? fgc::bfs_root(g) : 0;
    const uint32_t max_levels = n + 1;   // a search has at most n levels, then an empty one

    // levels on the host
    std::vector<uint32_t> ref_level(n, UINT32_MAX);
    std::deque<uint32_t> fifo{root};
    ref_level[root] = 0;
    while (!fifo.empty()) {
        uint32_t u = fifo.front();
        fifo.pop_front();
        for (uint32_t k = g.offsets[g.storage(u)]; k < g.offsets[g.storage(u) + 1]; ++k) {
            uint32_t c = g.cols[k];
            if (ref_level[c] == UINT32_MAX) {
                ref_level[c] = ref_level[u] + 1;
                fifo.push_back(c);
            }
        }
    }

    int errors = 0;
    {
        fgc::Buffers bufs(dev, q);
        kernel_arg_t arg{};
        arg.config     = config;
        arg.num_actors = N;
        arg.rows       = rows;
        arg.num_cores  = mach.cores;
        arg.root       = root;
        arg.max_levels = max_levels;
        std::vector<uint32_t> pred0(n, BF_UNVISITED);
        const uint64_t pred_size = (uint64_t)n * sizeof(uint32_t);
        const uint64_t time_size = (uint64_t)mach.cores * 2 * sizeof(uint64_t);
        bufs.filled("offsets", g.offsets.data(), g.offsets.size() * sizeof(uint32_t), &arg.offsets_addr);
        bufs.filled("cols", g.cols.data(), std::max<size_t>(g.cols.size(), 1) * sizeof(uint32_t), &arg.cols_addr);
        vx_buffer_h pred_buf = bufs.filled("pred", pred0.data(), pred_size, &arg.pred_addr);
        bufs.zeroed("visited", (uint64_t)N * ((rows + 31) / 32) * sizeof(uint32_t), &arg.visited_addr);
        bufs.zeroed("queue", 2 * pred_size, &arg.queue_addr);
        bufs.zeroed("qcnt", 2 * (uint64_t)N * sizeof(uint32_t), &arg.qcnt_addr);
        bufs.zeroed("level", (uint64_t)max_levels * sizeof(uint32_t), &arg.level_addr);
        vx_buffer_h time_buf = bufs.zeroed("time", time_size, &arg.time_addr);
        if (config == CFG_ACTOR) {
            fgc::alloc_runtime<bf_pkt_t>(bufs, &arg.rt, mach, rtcfg, NUM_MB, log2u(ring_slots),
                               recv_batch, term_period, max_levels);
        }
        bufs.write_tags();

        vx_module_h mod = nullptr;
        vx_kernel_h kern = nullptr;
        CHECK(vx_module_load_file(dev, kernel_file, &mod));
        CHECK(vx_module_get_kernel(mod, "main", &kern));

        uint32_t depth = 0, reached = 0;
        for (uint32_t v = 0; v < n; ++v) {
            if (ref_level[v] != UINT32_MAX) {
                depth = std::max(depth, ref_level[v]);
                ++reached;
            }
        }
        std::cout << "fgc_bf: config=" << config_names[config] << " actors=" << N
                  << " rows/actor=" << rows << " nnz=" << nnz << " reached=" << reached << " depth=" << depth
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

        std::vector<uint32_t> h_pred(n);
        std::vector<uint64_t> h_time((uint64_t)mach.cores * 2);
        vx_event_h launch_ev = nullptr, rd1 = nullptr, rd2 = nullptr;
        CHECK(vx_enqueue_launch(q, &li, 0, nullptr, &launch_ev));
        CHECK(vx_enqueue_read(q, h_pred.data(), pred_buf, 0, pred_size, 1, &launch_ev, &rd1));
        CHECK(vx_enqueue_read(q, h_time.data(), time_buf, 0, time_size, 1, &launch_ev, &rd2));
        CHECK(vx_event_wait_value(rd2, 1, VX_TIMEOUT_INFINITE));
        CHECK(vx_event_wait_value(rd1, 1, VX_TIMEOUT_INFINITE));

        const uint64_t cycles = fgc::kernel_cycles(h_time);
        std::cout << "KERNEL: cycles=" << cycles << " per_nonzero="
                  << (double)cycles / (double)std::max<uint64_t>(nnz, 1) << std::endl;

        for (uint32_t v = 0; v < n; ++v) {
            uint32_t p = h_pred[g.storage(v)];
            bool ok;
            if (ref_level[v] == UINT32_MAX) {
                ok = p == BF_UNVISITED;
            } else if (v == root) {
                ok = p == root;
            } else {
                ok = p < n && ref_level[p] + 1 == ref_level[v] &&
                     std::find(g.cols.begin() + g.offsets[g.storage(v)], g.cols.begin() + g.offsets[g.storage(v) + 1], p)
                         != g.cols.begin() + g.offsets[g.storage(v) + 1];
            }
            if (!ok) {
                if (errors < 16)
                    std::printf("*** vertex %u (level %u): bad parent %u\n", v, ref_level[v], p);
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
