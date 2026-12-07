#include <vx_spawn2.h>
#include <vx_barrier.h>
#include "../fgc_common/fgc_actor.h"
#include "common.h"

using Rt = fgc::Actor<tm_pkt_t, NUM_MB>;

// Phase 1: count each column's nonzeros at its owner.
struct TransposeCount {
  static constexpr uint32_t kSendsFrom[NUM_MB] = { 0 };

  uint32_t        N;
  uint32_t        R;
  const uint32_t* offsets;  // my rows' offsets start here
  const uint32_t* cols;
  uint32_t*       cnt;      // my columns
  uint32_t        y;        // next local row
  uint32_t        k;        // next nonzero of row y

  void main_step(Rt& rt) {
    // @step main
    while (y < R) {
      while (k < offsets[y + 1]) {
        uint32_t c = cols[k];
        if (!rt.send(MB_TRANS, tm_pkt_t{0, c / N}, c % N)) {
          return;
        }
        ++k;
      }
      ++y;
    }
    rt.done(MB_TRANS);
    // @step end
  }

  void process(Rt&, uint32_t, tm_pkt_t pkt, uint32_t) {
    // @step handler
    ++cnt[pkt.col];
    // @step end
  }
};

// Phase 2: append each nonzero's row to its column at the column's owner.
struct TransposePlace {
  static constexpr uint32_t kSendsFrom[NUM_MB] = { 0 };

  uint32_t        N;
  uint32_t        R;
  uint32_t        me;
  const uint32_t* offsets;
  const uint32_t* cols;
  const uint32_t* toff;     // my columns' offsets in my slice
  uint32_t*       wrk;      // my columns
  uint32_t*       trows;    // my slice
  uint32_t        y;
  uint32_t        k;

  void main_step(Rt& rt) {
    // @step main
    while (y < R) {
      while (k < offsets[y + 1]) {
        uint32_t c = cols[k];
        if (!rt.send(MB_TRANS, tm_pkt_t{y * N + me, c / N}, c % N)) {
          return;
        }
        ++k;
      }
      ++y;
    }
    rt.done(MB_TRANS);
    // @step end
  }

  void process(Rt&, uint32_t, tm_pkt_t pkt, uint32_t) {
    // @step handler
    trows[toff[pkt.col] + wrk[pkt.col]++] = pkt.row;
    // @step end
  }
};

__kernel void kernel_main(kernel_arg_t* __UNIFORM__ arg) {
  auto offsets = reinterpret_cast<const uint32_t*>(arg->offsets_addr);
  auto cols    = reinterpret_cast<const uint32_t*>(arg->cols_addr);
  auto cnt     = reinterpret_cast<uint32_t*>(arg->cnt_addr);
  auto toff    = reinterpret_cast<uint32_t*>(arg->toff_addr);
  auto wrk     = reinterpret_cast<uint32_t*>(arg->wrk_addr);
  auto tbase   = reinterpret_cast<const uint32_t*>(arg->tbase_addr);
  auto trows   = reinterpret_cast<uint32_t*>(arg->trows_addr);
  uint32_t me  = blockIdx.x * blockDim.x + threadIdx.x;
  uint32_t N   = arg->num_actors;
  uint32_t R   = arg->rows;
  auto time = reinterpret_cast<uint64_t*>(arg->time_addr) + 2 * blockIdx.x;

  // The core's span: from every warp present to every warp's memory done.
  __syncthreads();
  if (threadIdx.x == 0) {
    time[0] = csr_read(VX_CSR_MCYCLE);
  }

  const uint32_t* my_off = offsets + (uint64_t)me * R;
  uint32_t* my_cnt  = cnt + (uint64_t)me * R;
  uint32_t* my_toff = toff + (uint64_t)me * (R + 1);
  uint32_t* my_wrk  = wrk + (uint64_t)me * R;
  if (arg->config == CFG_NON_ACTOR) {
    vortex::gbarrier bar(1, arg->num_cores);
    // @step count
    for (uint32_t k = my_off[0]; k < my_off[R]; ++k) {
      uint32_t c = cols[k];
      __atomic_fetch_add(&cnt[(c % N) * R + c / N], 1, __ATOMIC_RELAXED);
    }
    // @step sync
    vx_fence();
    bar.arrive_and_wait();
    vx_fence();
    // @step offsets
    my_toff[0] = 0;
    for (uint32_t y = 0; y < R; ++y) {
      // other cores' atomics filled cnt: read it at the L2
      my_toff[y + 1] = my_toff[y] + fgc::l2_load32(&my_cnt[y]);
    }
    // @step sync
    vx_fence();
    bar.arrive_and_wait();
    vx_fence();
    // @step place
    for (uint32_t y = 0; y < R; ++y) {
      for (uint32_t k = my_off[y]; k < my_off[y + 1]; ++k) {
        uint32_t c = cols[k];
        uint32_t o = c % N;
        uint32_t s = c / N;
        uint32_t pos = __atomic_fetch_add(&wrk[o * R + s], 1, __ATOMIC_RELAXED);
        trows[tbase[o] + fgc::l2_load32(&toff[(uint64_t)o * (R + 1) + s]) + pos] = y * N + me;
      }
    }
    // @step end
  } else {
    Rt rt(&arg->rt, me);
    TransposeCount count{N, R, my_off, cols, my_cnt, 0, my_off[0]};
    rt.run(count);
    // @step offsets
    my_toff[0] = 0;
    for (uint32_t y = 0; y < R; ++y) {
      my_toff[y + 1] = my_toff[y] + my_cnt[y];
    }
    // @step end
    rt.next_epoch();
    TransposePlace place{N, R, me, my_off, cols, my_toff, my_wrk, trows + tbase[me], 0, my_off[0]};
    rt.run(place);
  }

  vx_fence();
  __syncthreads();
  if (threadIdx.x == 0) {
    time[1] = csr_read(VX_CSR_MCYCLE);
  }
}
