#include <vx_spawn2.h>
#include <vx_barrier.h>
#include "../fgc_common/fgc_actor.h"
#include "common.h"

using Rt = fgc::Actor<ts_pkt_t, NUM_MB>;

struct TopoSort {
  static constexpr uint32_t kSendsFrom[NUM_MB] = { 0 };

  uint32_t        N;
  uint32_t        R;
  uint32_t        me;
  const uint32_t* toff;     // my columns' offsets start here
  const uint32_t* trows;
  uint32_t*       rowcnt;   // my rows
  uint32_t*       rowsum;
  uint32_t*       level;
  uint32_t*       match;
  uint32_t*       rowq;     // my ready rows
  uint32_t*       colq;     // my matched columns and their levels
  uint32_t*       colql;
  uint32_t        rownext, rowlast;
  uint32_t        colnext, collast;
  uint32_t        colstart, colend;
  uint32_t        curr_col, col_level;
  uint32_t        handled;  // my rows matched plus my columns walked
#if FGC_LG_LANES
  uint32_t*       last_all; // every lane's row queue ends, then its column queue ends
#endif

  void main_step(Rt& rt) {
    // @step main
#if FGC_LG_LANES
    // any lane of the actor appends to my queues; an entry holds index + 1
    while (rownext < R) {
      uint32_t v = __atomic_load_n(&rowq[rownext], __ATOMIC_RELAXED);
      if (v == 0) {
        break;
      }
      uint32_t row = v - 1;
      uint32_t c   = __atomic_load_n(&rowsum[row], __ATOMIC_RELAXED);
      if (!rt.send(MB_TOPO, ts_pkt_t{TS_MATCHED, c, __atomic_load_n(&level[row], __ATOMIC_RELAXED)}, c % N)) {
        return;
      }
      match[row] = c;
      ++handled;
      ++rownext;
    }
    for (;;) {
      if (colstart == colend) {
        if (colnext == R) {
          break;
        }
        uint32_t v = __atomic_load_n(&colq[colnext], __ATOMIC_RELAXED);
        if (v == 0) {
          break;
        }
        curr_col  = v - 1;
        col_level = colql[colnext];
        ++colnext;
        colstart = toff[curr_col];
        colend   = toff[curr_col + 1];
      }
      uint32_t r = trows[colstart];
      if (!rt.send(MB_TOPO, ts_pkt_t{r / N, curr_col * N + me, col_level}, r % N)) {
        return;
      }
      if (++colstart == colend) {
        ++handled;
      }
    }
#elif FGC_ROLE
    // the receiving lane appends to my queues (an entry holds index + 1) and
    // writes rowsum, level and colql before an entry
    while (rownext < R) {
      uint32_t v = fgc::role_load32(&rowq[rownext]);
      if (v == 0) {
        break;
      }
      uint32_t row = v - 1;
      uint32_t c   = fgc::role_load32(&rowsum[row]);
      if (!rt.send(MB_TOPO, ts_pkt_t{TS_MATCHED, c, fgc::role_load32(&level[row])}, c % N)) {
        return;
      }
      match[row] = c;
      ++handled;
      ++rownext;
    }
    for (;;) {
      if (colstart == colend) {
        if (colnext == R) {
          break;
        }
        uint32_t v = fgc::role_load32(&colq[colnext]);
        if (v == 0) {
          break;
        }
        curr_col  = v - 1;
        col_level = fgc::role_load32(&colql[colnext]);
        ++colnext;
        colstart = toff[curr_col];
        colend   = toff[curr_col + 1];
      }
      uint32_t r = trows[colstart];
      if (!rt.send(MB_TOPO, ts_pkt_t{r / N, curr_col * N + me, col_level}, r % N)) {
        return;
      }
      if (++colstart == colend) {
        ++handled;
      }
    }
#else
    while (rownext < rowlast) {
      uint32_t row = rowq[rownext];
      uint32_t c   = rowsum[row];
      if (!rt.send(MB_TOPO, ts_pkt_t{TS_MATCHED, c, level[row]}, c % N)) {
        return;
      }
      match[row] = c;
      ++handled;
      ++rownext;
    }
    for (;;) {
      if (colstart == colend) {
        if (colnext == collast) {
          break;
        }
        curr_col  = colq[colnext];
        col_level = colql[colnext];
        ++colnext;
        colstart = toff[curr_col];
        colend   = toff[curr_col + 1];
      }
      uint32_t r = trows[colstart];
      if (!rt.send(MB_TOPO, ts_pkt_t{r / N, curr_col * N + me, col_level}, r % N)) {
        return;
      }
      if (++colstart == colend) {
        ++handled;
      }
    }
#endif
    if (handled == 2 * R) {
      rt.done(MB_TOPO);
    }
    // @step end
  }

  void process([[maybe_unused]] Rt& rt, uint32_t, ts_pkt_t pkt, uint32_t) {
    // @step handler
#if FGC_LG_LANES
    uint32_t t = rt.target();
    if (pkt.row & TS_MATCHED) {
      uint32_t i = __atomic_fetch_add(&last_all[N + t], 1, __ATOMIC_RELAXED);
      fgc::part_of(colql, rt, R)[i] = pkt.level;
      __atomic_store_n(fgc::part_of(colq, rt, R) + i, pkt.col / N + 1, __ATOMIC_RELEASE);
    } else {
      uint32_t row = pkt.row;
      __atomic_fetch_sub(fgc::part_of(rowsum, rt, R) + row, pkt.col, __ATOMIC_RELAXED);
      __atomic_fetch_max(fgc::part_of(level, rt, R) + row, pkt.level + 1, __ATOMIC_RELAXED);
      // whoever leaves the row one nonzero queues it, after every earlier update
      __atomic_thread_fence(__ATOMIC_RELEASE);
      if (__atomic_fetch_sub(fgc::part_of(rowcnt, rt, R) + row, 1, __ATOMIC_RELAXED) == 2) {
        uint32_t i = __atomic_fetch_add(&last_all[t], 1, __ATOMIC_RELAXED);
        __atomic_store_n(fgc::part_of(rowq, rt, R) + i, row + 1, __ATOMIC_RELEASE);
      }
    }
#elif FGC_ROLE
    // my sending lane polls the queues: the entry (index + 1) goes last
    if (pkt.row & TS_MATCHED) {
      colql[collast] = pkt.level;
      __atomic_store_n(&colq[collast], pkt.col / N + 1, __ATOMIC_RELEASE);
      ++collast;
    } else {
      uint32_t row = pkt.row;
      rowsum[row] -= pkt.col;
      rowcnt[row] -= 1;
      if (pkt.level >= level[row]) {
        level[row] = pkt.level + 1;
      }
      if (rowcnt[row] == 1) {
        __atomic_store_n(&rowq[rowlast++], row + 1, __ATOMIC_RELEASE);
      }
    }
#else
    if (pkt.row & TS_MATCHED) {
      colq[collast]  = pkt.col / N;
      colql[collast] = pkt.level;
      ++collast;
    } else {
      uint32_t row = pkt.row;
      rowsum[row] -= pkt.col;
      rowcnt[row] -= 1;
      if (pkt.level >= level[row]) {
        level[row] = pkt.level + 1;
      }
      if (rowcnt[row] == 1) {
        rowq[rowlast++] = row;
      }
    }
#endif
    // @step end
  }
};

__kernel void kernel_main(kernel_arg_t* __UNIFORM__ arg) {
  auto toff   = reinterpret_cast<const uint32_t*>(arg->toff_addr);
  auto trows  = reinterpret_cast<const uint32_t*>(arg->trows_addr);
  auto rowcnt = reinterpret_cast<uint32_t*>(arg->rowcnt_addr);
  auto rowsum = reinterpret_cast<uint32_t*>(arg->rowsum_addr);
  auto level  = reinterpret_cast<uint32_t*>(arg->level_addr);
  auto match  = reinterpret_cast<uint32_t*>(arg->match_addr);
  uint32_t me = blockIdx.x * blockDim.x + threadIdx.x;
#if FGC_ROLE
  // a role-split actor's two lanes: me becomes the actor, recv my role
  [[maybe_unused]] const bool recv = fgc::role_recv(&arg->rt, me);
  me = fgc::role_actor(&arg->rt, me);
#endif
  uint32_t N  = arg->num_actors;
  uint32_t R  = arg->rows;
  const uint64_t n = (uint64_t)N * R;
  const uint64_t mine = (uint64_t)me * R;
  uint32_t* rowq = reinterpret_cast<uint32_t*>(arg->work_addr) + mine;
  auto time = reinterpret_cast<uint64_t*>(arg->time_addr) + 2 * blockIdx.x;

  // The core's span: from every warp present to every warp's memory done.
  __syncthreads();
  if (threadIdx.x == 0) {
    time[0] = csr_read(VX_CSR_MCYCLE);
  }

  // @step init
  uint32_t rowlast = 0;
#if FGC_ROLE
  // the receiving lane owns the row queue (an entry holds index + 1)
  if (recv) {
    for (uint32_t y = 0; y < R; ++y) {
      if (rowcnt[mine + y] == 1) {
        rowq[rowlast++] = y + 1;
      }
    }
  }
#elif !FGC_LG_APL
  for (uint32_t y = 0; y < R; ++y) {
    if (rowcnt[mine + y] == 1) {
      rowq[rowlast++] = y;
    }
  }
#endif
  // @step end

  if (arg->config == CFG_NON_ACTOR) {
    vortex::gbarrier bar(1, arg->num_cores);
    auto flag = reinterpret_cast<uint32_t*>(arg->flag_addr);
    for (uint32_t round = 0;; ++round) {
      // @step update
      for (uint32_t i = 0; i < rowlast; ++i) {
        uint32_t y   = rowq[i];
        // other cores' atomics change these: read them at the L2
        uint32_t c   = fgc::l2_load32(&rowsum[mine + y]);
        uint32_t lvl = fgc::l2_load32(&level[mine + y]);
        match[mine + y] = c;
        uint64_t cs = (uint64_t)(c % N) * R + c / N;
        for (uint32_t k = toff[cs]; k < toff[cs + 1]; ++k) {
          uint32_t r  = trows[k];
          uint64_t rs = (uint64_t)(r % N) * R + r / N;
          __atomic_fetch_sub(&rowsum[rs], c, __ATOMIC_RELAXED);
          __atomic_fetch_sub(&rowcnt[rs], 1, __ATOMIC_RELAXED);
          __atomic_fetch_max(&level[rs], lvl + 1, __ATOMIC_RELAXED);
        }
      }
      if (rowlast != 0) {
        __atomic_fetch_or(&flag[round], 1, __ATOMIC_RELAXED);
      }
      // @step sync
      vx_fence();
      bar.arrive_and_wait();
      vx_fence();
      // @step end
      if (fgc::l2_load32(&flag[round]) == 0) {
        break;
      }
      // @step scan
      rowlast = 0;
      for (uint32_t y = 0; y < R; ++y) {
        if (fgc::l2_load32(&rowcnt[mine + y]) == 1) {
          rowq[rowlast++] = y;
        }
      }
      // @step end
    }
  } else {
#if FGC_LG_APL
    constexpr uint32_t K = fgc::Lane<Rt>::K;
    auto work = reinterpret_cast<uint32_t*>(arg->work_addr);
    fgc::Lane<Rt> lane(&arg->rt, me);
    TopoSort app[K];
    for (uint32_t j = 0; j < K; ++j) {
      uint64_t a = ((uint64_t)me << FGC_LG_APL) + j;
      uint32_t* q = work + a * R;
      uint32_t last = 0;
      for (uint32_t y = 0; y < R; ++y) {
        if (rowcnt[a * R + y] == 1) {
          q[last++] = y;
        }
      }
      app[j] = TopoSort{N, R, (uint32_t)a, toff + a * R, trows, rowcnt + a * R, rowsum + a * R, level + a * R,
                        match + a * R, q, q + n, q + 2 * n, 0, last, 0, 0, 0, 0, 0, 0, 0};
    }
    lane.run(app);
#elif FGC_LG_LANES
    auto last_all = reinterpret_cast<uint32_t*>(arg->flag_addr);
    for (uint32_t i = 0; i < rowlast; ++i) {
      rowq[i] += 1;
    }
    last_all[me] = rowlast;
    // every lane's queue is set before any lane of its actor appends to it
    vx_fence();
    __syncthreads();
    Rt rt(&arg->rt, me);
    TopoSort app{N, R, me, toff + mine, trows, rowcnt + mine, rowsum + mine, level + mine, match + mine,
                 rowq, rowq + n, rowq + 2 * n, 0, rowlast, 0, 0, 0, 0, 0, 0, 0, last_all};
    rt.run(app);
#else
    Rt rt(&arg->rt, me);
    TopoSort app{N, R, me, toff + mine, trows, rowcnt + mine, rowsum + mine, level + mine, match + mine,
                 rowq, rowq + n, rowq + 2 * n, 0, rowlast, 0, 0, 0, 0, 0, 0, 0};
    rt.run(app);
#endif
  }

  vx_fence();
  __syncthreads();
  if (threadIdx.x == 0) {
    time[1] = csr_read(VX_CSR_MCYCLE);
  }
}
