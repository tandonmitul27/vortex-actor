#include <vx_spawn2.h>
#include "../fgc_common/fgc_actor.h"
#include "common.h"

using Rt = fgc::Actor<rp_pkt_t, NUM_MB>;

struct RandPerm {
  static constexpr uint32_t kSendsFrom[NUM_MB] = { 1u << MB_REPLY, 1u << MB_THROW };

  uint32_t  N;
  uint32_t  R;
  uint32_t  me;
  uint32_t  range;   // target slots in all
  uint32_t* target;  // my slots
  uint32_t  next;    // next dart to throw
  uint32_t  draws;   // my random stream's position
  uint32_t  hits;
#if FGC_LG_LANES
  // any lane of the actor may answer a reply: draws per lane, hits per actor
  uint32_t* draws_all;
  uint32_t* hits_all;
  uint32_t  pending;  // the draw of the dart not yet sent, or ~0
#endif

  void main_step(Rt& rt) {
    // @step main
#if FGC_LG_LANES
    while (next < R) {
      if (pending == ~0u) {
        pending = __atomic_fetch_add(&draws_all[me], 1, __ATOMIC_RELAXED);
      }
      uint32_t r = rp_slot(me, pending, range);
      if (!rt.send(MB_THROW, rp_pkt_t{r / N, next * N + me}, r % N)) {
        return;
      }
      pending = ~0u;
      ++next;
    }
    if (__atomic_load_n(&hits_all[me >> FGC_LG_LANES], __ATOMIC_RELAXED) == R << FGC_LG_LANES) {
      rt.done(MB_THROW);
    }
#else
    while (next < R) {
      uint32_t r = rp_slot(me, draws, range);
      if (!rt.send(MB_THROW, rp_pkt_t{r / N, next * N + me}, r % N)) {
        return;
      }
      ++draws;
      ++next;
    }
#if FGC_ROLE
    // my darts are out; the receiving lane is done once all landed (process)
    rt.done(MB_THROW);
#endif
#endif
    // @step end
  }

  void process(Rt& rt, uint32_t mb, rp_pkt_t pkt, uint32_t from) {
    // @step handler
#if FGC_LG_LANES
    if (mb == MB_THROW) {
      uint32_t expected = RP_EMPTY;
      if (!__atomic_compare_exchange_n(fgc::part_of(target, rt, 2 * R) + pkt.idx, &expected, pkt.val,
                                       false, __ATOMIC_RELAXED, __ATOMIC_RELAXED)) {
        pkt.val |= RP_REJECTED;
      }
      rt.handler_send(MB_REPLY, pkt, from);
    } else if (pkt.val & RP_REJECTED) {
      uint32_t t = rt.target();
      uint32_t r = rp_slot(t, __atomic_fetch_add(&draws_all[t], 1, __ATOMIC_RELAXED), range);
      rt.handler_send(MB_THROW, rp_pkt_t{r / N, pkt.val & ~RP_REJECTED}, r % N);
    } else {
      // the actor's lanes call done once all its darts landed (main_step)
      __atomic_fetch_add(&hits_all[rt.target() >> FGC_LG_LANES], 1, __ATOMIC_RELAXED);
    }
#else
    if (mb == MB_THROW) {
      if (target[pkt.idx] == RP_EMPTY) {
        target[pkt.idx] = pkt.val;
      } else {
        pkt.val |= RP_REJECTED;
      }
      rt.handler_send(MB_REPLY, pkt, from);
    } else if (pkt.val & RP_REJECTED) {
      uint32_t r = rp_slot(me, draws++, range);
      rt.handler_send(MB_THROW, rp_pkt_t{r / N, pkt.val & ~RP_REJECTED}, r % N);
    } else if (++hits == R) {
      rt.done(MB_THROW);
    }
#endif
    // @step end
  }
};

__kernel void kernel_main(kernel_arg_t* __UNIFORM__ arg) {
  auto target = reinterpret_cast<uint32_t*>(arg->target_addr);
  uint32_t me    = blockIdx.x * blockDim.x + threadIdx.x;
#if FGC_ROLE
  // a role-split actor's two lanes: me becomes the actor, recv my role
  [[maybe_unused]] const bool recv = fgc::role_recv(&arg->rt, me);
  me = fgc::role_actor(&arg->rt, me);
#endif
  uint32_t N     = arg->num_actors;
  uint32_t R     = arg->darts;
#if FGC_KEYS
  uint32_t my_R  = reinterpret_cast<const uint32_t*>(arg->darts_addr)[me];
#else
  uint32_t my_R  = R;
#endif
  uint32_t range = 2 * N * R;
  auto time = reinterpret_cast<uint64_t*>(arg->time_addr) + 2 * blockIdx.x;

  // The core's span: from every warp present to every warp's memory done.
  __syncthreads();
  if (threadIdx.x == 0) {
    time[0] = csr_read(VX_CSR_MCYCLE);
  }

  if (arg->config == CFG_NON_ACTOR) {
    // @step throw
    uint32_t draws = 0;
    for (uint32_t i = 0; i < my_R; ++i) {
      for (;;) {
        uint32_t r = rp_slot(me, draws++, range);
        uint32_t expected = RP_EMPTY;
        if (__atomic_compare_exchange_n(&target[(uint64_t)(r % N) * 2 * R + r / N], &expected,
                                        i * N + me, false, __ATOMIC_RELAXED, __ATOMIC_RELAXED)) {
          break;
        }
      }
    }
    // @step end
  } else {
#if FGC_LG_APL
    fgc::Lane<Rt> lane(&arg->rt, me);
    RandPerm app[fgc::Lane<Rt>::K];
    for (uint32_t j = 0; j < fgc::Lane<Rt>::K; ++j) {
      uint32_t a = (me << FGC_LG_APL) + j;
      app[j] = RandPerm{N, R, a, range, target + (uint64_t)a * 2 * R, 0, 0, 0};
    }
    lane.run(app);
#elif FGC_LG_LANES
    auto count = reinterpret_cast<uint32_t*>(arg->count_addr);
    Rt rt(&arg->rt, me);
    RandPerm app{N, R, me, range, target + (uint64_t)me * 2 * R, 0, 0, 0, count, count + N, ~0u};
    rt.run(app);
#elif FGC_ROLE
    Rt rt(&arg->rt, me);
    // the receiving lane re-throws from its own stretch of the random stream
    RandPerm app{N, R, me, range, target + (uint64_t)me * 2 * R, 0, recv ? R : 0, 0};
    rt.run(app);
#else
    Rt rt(&arg->rt, me);
    RandPerm app{N, my_R, me, range, target + (uint64_t)me * 2 * R, 0, 0, 0};
    rt.run(app);
#endif
  }

  vx_fence();
  __syncthreads();
  if (threadIdx.x == 0) {
    time[1] = csr_read(VX_CSR_MCYCLE);
  }
}
