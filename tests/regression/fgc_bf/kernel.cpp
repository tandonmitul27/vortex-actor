#include <vx_spawn2.h>
#include <vx_barrier.h>
#include "../fgc_common/fgc_actor.h"
#include "common.h"

using Rt = fgc::Actor<bf_pkt_t, NUM_MB>;

struct Bfs {
  static constexpr uint32_t kSendsFrom[NUM_MB] = { 0 };

  uint32_t        N;
  const uint32_t* offsets;  // my vertices' offsets start here
  const uint32_t* cols;
  uint32_t*       pred;     // my vertices
  uint32_t*       visited;  // my bitmap
  const uint32_t* q1;       // this level's frontier
  uint32_t        qc;
  uint32_t*       q2;       // the next frontier
  uint32_t        q2c;
  uint32_t        i;        // next frontier entry
  uint32_t        k;        // next edge of q1[i]

  void main_step(Rt& rt) {
    // @step main
    while (i < qc) {
      uint32_t u = q1[i];
      if (k == UINT32_MAX) {
        k = offsets[u];
      }
      while (k < offsets[u + 1]) {
        uint32_t c = cols[k];
        if (!rt.send(MB_VISIT, bf_pkt_t{c / N, u}, c % N)) {
          return;
        }
        ++k;
      }
      ++i;
      k = UINT32_MAX;
    }
    rt.done(MB_VISIT);
    // @step end
  }

  void process(Rt&, uint32_t, bf_pkt_t pkt, uint32_t from) {
    // @step handler
    uint32_t v   = pkt.vloc;
    uint32_t bit = 1u << (v & 31);
    if ((visited[v >> 5] & bit) == 0) {
      visited[v >> 5] |= bit;
      q2[q2c++] = v;
      pred[v] = pkt.vfrom * N + from;
    }
    // @step end
  }
};

__kernel void kernel_main(kernel_arg_t* __UNIFORM__ arg) {
  auto offsets = reinterpret_cast<const uint32_t*>(arg->offsets_addr);
  auto cols    = reinterpret_cast<const uint32_t*>(arg->cols_addr);
  auto pred    = reinterpret_cast<uint32_t*>(arg->pred_addr);
  auto visited = reinterpret_cast<uint32_t*>(arg->visited_addr);
  auto queue   = reinterpret_cast<uint32_t*>(arg->queue_addr);
  auto qcnt    = reinterpret_cast<uint32_t*>(arg->qcnt_addr);
  auto level   = reinterpret_cast<uint32_t*>(arg->level_addr);
  uint32_t me  = blockIdx.x * blockDim.x + threadIdx.x;
  uint32_t N   = arg->num_actors;
  uint32_t R   = arg->rows;
  const uint64_t n = (uint64_t)N * R;
  auto time = reinterpret_cast<uint64_t*>(arg->time_addr) + 2 * blockIdx.x;

  // The core's span: from every warp present to every warp's memory done.
  __syncthreads();
  if (threadIdx.x == 0) {
    time[0] = csr_read(VX_CSR_MCYCLE);
  }

  const uint32_t* my_off = offsets + (uint64_t)me * R;
  uint32_t* my_pred = pred + (uint64_t)me * R;
  uint32_t* my_vis  = visited + (uint64_t)me * ((R + 31) / 32);
  uint32_t* q1 = queue + (uint64_t)me * R;
  uint32_t* q2 = queue + n + (uint64_t)me * R;
  uint32_t  qc = 0;
  // @step init
  if (arg->root % N == me) {
    uint32_t r = arg->root / N;
    my_pred[r] = arg->root;
    my_vis[r >> 5] |= 1u << (r & 31);
    q1[0] = r;
    qc = 1;
  }
  // @step end
  vortex::gbarrier bar(1, arg->num_cores);

  if (arg->config == CFG_NON_ACTOR) {
    for (uint32_t lvl = 0; lvl < arg->max_levels; ++lvl) {
      uint32_t* nq = queue + (lvl & 1 ? 0 : n);   // the next frontier's queues
      uint32_t* nc = qcnt + (lvl & 1 ? 0 : N);
      // @step visit
      uint32_t claimed = 0;
      for (uint32_t i = 0; i < qc; ++i) {
        uint32_t u = q1[i];
        for (uint32_t k = my_off[u]; k < my_off[u + 1]; ++k) {
          uint32_t c = cols[k];
          uint32_t o = c % N;
          uint32_t s = c / N;
          uint32_t want = BF_UNVISITED;
          if (fgc::l2_load32(&pred[(uint64_t)o * R + s]) == BF_UNVISITED &&
              __atomic_compare_exchange_n(&pred[(uint64_t)o * R + s], &want, u * N + me, false,
                                          __ATOMIC_RELAXED, __ATOMIC_RELAXED)) {
            nq[(uint64_t)o * R + __atomic_fetch_add(&nc[o], 1, __ATOMIC_RELAXED)] = s;
            ++claimed;
          }
        }
      }
      if (claimed != 0) {
        __atomic_fetch_add(&level[lvl], claimed, __ATOMIC_RELAXED);
      }
      // the level after next appends to this level's counts again
      (lvl & 1 ? qcnt + N : qcnt)[me] = 0;
      // @step sync
      vx_fence();
      bar.arrive_and_wait();
      vx_fence();
      // @step end
      if (fgc::l2_load32(&level[lvl]) == 0) {
        break;
      }
      q1 = nq + (uint64_t)me * R;
      qc = fgc::l2_load32(&nc[me]);
      for (uint32_t i = 0; i < qc; ++i) {
        // other cores wrote my next frontier: read it at the L2
        q1[i] = fgc::l2_load32(&q1[i]);
      }
    }
  } else {
    Rt rt(&arg->rt, me);
    for (uint32_t lvl = 0; lvl < arg->max_levels; ++lvl) {
      if (lvl != 0) {
        rt.next_epoch();
      }
      Bfs app{N, my_off, cols, my_pred, my_vis, q1, qc, q2, 0, 0, UINT32_MAX};
      rt.run(app);
      // @step level
      if (app.q2c != 0) {
        __atomic_fetch_add(&level[lvl], app.q2c, __ATOMIC_RELAXED);
      }
      vx_fence();
      bar.arrive_and_wait();
      uint32_t sum = fgc::l2_load32(&level[lvl]);
      // @step end
      if (sum == 0) {
        break;
      }
      uint32_t* t = q1;
      q1 = q2;
      q2 = t;
      qc = app.q2c;
    }
  }

  vx_fence();
  __syncthreads();
  if (threadIdx.x == 0) {
    time[1] = csr_read(VX_CSR_MCYCLE);
  }
}
