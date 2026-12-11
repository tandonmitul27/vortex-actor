#include <vx_spawn2.h>
#include <vx_barrier.h>
#include "../fgc_common/fgc_actor.h"
#include "common.h"

using Rt = fgc::Actor<pl_pkt_t, NUM_MB>;

struct PageRankPull {
  static constexpr uint32_t kSendsFrom[NUM_MB] = { 1u << MB_RESPONSE, 0 };

  uint32_t        N;
  uint32_t        R;
  const uint32_t* offsets;  // my rows' offsets start here
  const uint32_t* cols;
  const float*    rank;     // my rows
  float*          acc;      // my rows
  uint32_t        y;        // next local row to request for
  uint32_t        k;        // next nonzero of row y

  void main_step(Rt& rt) {
    // @step main
    while (y < R) {
      while (k < offsets[y + 1]) {
        uint32_t c = cols[k];
        if (!rt.send(MB_REQUEST, pl_pkt_t{c / N, y, 0.0f, 0}, c % N)) {
          return;
        }
        ++k;
      }
      ++y;
    }
    rt.done(MB_REQUEST);
    // @step end
  }

  void process(Rt& rt, uint32_t mb, pl_pkt_t pkt, uint32_t from) {
    // @step handler
#if FGC_LG_LANES
    if (mb == MB_REQUEST) {
      const uint32_t* off = fgc::part_of(offsets, rt, R);
      pkt.rank = fgc::part_of(rank, rt, R)[pkt.src];
      pkt.deg  = off[pkt.src + 1] - off[pkt.src];
      rt.handler_send(MB_RESPONSE, pkt, from);
    } else {
      // a float add by compare-and-swap: lanes of one actor may add to one row
      auto w = reinterpret_cast<uint32_t*>(fgc::part_of(acc, rt, R) + pkt.dst);
      const float add = pkt.rank / (float)pkt.deg;
      uint32_t old = __atomic_load_n(w, __ATOMIC_RELAXED);
      for (;;) {
        union { uint32_t u; float f; } cur, next;
        cur.u  = old;
        next.f = cur.f + add;
        if (__atomic_compare_exchange_n(w, &old, next.u, false, __ATOMIC_RELAXED, __ATOMIC_RELAXED)) {
          break;
        }
      }
    }
#else
    if (mb == MB_REQUEST) {
      pkt.rank = rank[pkt.src];
      pkt.deg  = offsets[pkt.src + 1] - offsets[pkt.src];
      rt.handler_send(MB_RESPONSE, pkt, from);
    } else {
      acc[pkt.dst] += pkt.rank / (float)pkt.deg;
    }
#endif
    // @step end
  }
};

__kernel void kernel_main(kernel_arg_t* __UNIFORM__ arg) {
  auto offsets = reinterpret_cast<const uint32_t*>(arg->offsets_addr);
  auto cols    = reinterpret_cast<const uint32_t*>(arg->cols_addr);
  auto rank    = reinterpret_cast<float*>(arg->rank_addr);
  uint32_t me  = blockIdx.x * blockDim.x + threadIdx.x;
#if FGC_ROLE
  // a role-split actor's two lanes: me becomes the actor, recv my role
  [[maybe_unused]] const bool recv = fgc::role_recv(&arg->rt, me);
  me = fgc::role_actor(&arg->rt, me);
#endif
  uint32_t N   = arg->num_actors;
  uint32_t R   = arg->rows;
  const float base = (1.0f - PL_DAMPING) / (float)(N * R);
  auto time = reinterpret_cast<uint64_t*>(arg->time_addr) + 2 * blockIdx.x;

  // The core's span: from every warp present to every warp's memory done.
  __syncthreads();
  if (threadIdx.x == 0) {
    time[0] = csr_read(VX_CSR_MCYCLE);
  }

  const uint32_t* my_off = offsets + (uint64_t)me * R;
  if (arg->config == CFG_NON_ACTOR) {
    vortex::gbarrier bar(1, arg->num_cores);
    const uint64_t n = (uint64_t)N * R;
    for (uint32_t it = 0; it < arg->iters; ++it) {
      const float* cur = rank + (it & 1) * n;
      float* next      = rank + ((it + 1) & 1) * n;
      // @step gather
      for (uint32_t y = 0; y < R; ++y) {
        float sum = 0.0f;
        for (uint32_t k = my_off[y]; k < my_off[y + 1]; ++k) {
          uint32_t c = cols[k];
          uint32_t s = (c % N) * R + c / N;
          // other cores wrote cur: read it at the L2
          sum += fgc::l2_load(&cur[s]) / (float)(offsets[s + 1] - offsets[s]);
        }
        next[(uint64_t)me * R + y] = base + PL_DAMPING * sum;
      }
      // @step sync
      vx_fence();
      bar.arrive_and_wait();
      vx_fence();
      // @step end
    }
  } else {
#if FGC_LG_APL
    constexpr uint32_t K = fgc::Lane<Rt>::K;
    float* all_acc = reinterpret_cast<float*>(arg->acc_addr);
    fgc::Lane<Rt> lane(&arg->rt, me);
    for (uint32_t it = 0; it < arg->iters; ++it) {
      PageRankPull app[K];
      for (uint32_t j = 0; j < K; ++j) {
        if (it != 0) {
          lane[j].next_epoch();
        }
        uint64_t a = ((uint64_t)me << FGC_LG_APL) + j;
        app[j] = PageRankPull{N, R, offsets + a * R, cols, rank + a * R, all_acc + a * R, 0, offsets[a * R]};
      }
      lane.run(app);
      // @step update
      for (uint64_t y = (uint64_t)me * K * R; y < ((uint64_t)me + 1) * K * R; ++y) {
        rank[y]    = base + PL_DAMPING * all_acc[y];
        all_acc[y] = 0.0f;
      }
      // @step end
    }
#else
    float* my_rank = rank + (uint64_t)me * R;
    float* my_acc  = reinterpret_cast<float*>(arg->acc_addr) + (uint64_t)me * R;
    Rt rt(&arg->rt, me);
    for (uint32_t it = 0; it < arg->iters; ++it) {
      if (it != 0) {
        rt.next_epoch();
      }
      PageRankPull app{N, R, my_off, cols, my_rank, my_acc, 0, my_off[0]};
      rt.run(app);
      // @step update
#if FGC_ROLE
      // rank and acc are the receiving lane's alone (its sending lane reads neither)
      if (recv)
#endif
      for (uint32_t y = 0; y < R; ++y) {
#if FGC_LG_LANES
        // the actor's other lanes added by compare-and-swap
        my_rank[y] = base + PL_DAMPING * fgc::l2_load(&my_acc[y]);
#else
        my_rank[y] = base + PL_DAMPING * my_acc[y];
#endif
        my_acc[y]  = 0.0f;
      }
      // @step end
#if FGC_LG_LANES
      // no lane of the actor serves the next epoch's requests before every
      // lane has updated its rows
      __syncthreads();
#endif
    }
#endif
  }

  vx_fence();
  __syncthreads();
  if (threadIdx.x == 0) {
    time[1] = csr_read(VX_CSR_MCYCLE);
  }
}
