#include <vx_spawn2.h>
#include "../fgc_common/fgc_actor.h"
#include "common.h"

using Rt = fgc::Actor<uint32_t, 1>;

struct Histogram {
  static constexpr uint32_t kSendsFrom[1] = { 0 };

  uint32_t  lg;
  uint32_t  range;
  uint32_t  num_msgs;
  uint32_t  next;
  uint32_t* mine;
#if FGC_KEYS
  const uint32_t* keys;  // my draws
#endif

  void main_step(Rt& rt) {
    // @step main
    while (next < num_msgs) {
      uint32_t g = FGC_KEY(rt.id(), next, range);
      if (!rt.send(0, g & ((1u << lg) - 1), g >> lg)) {
        return;
      }
      ++next;
    }
    rt.done(0);
    // @step end
  }

  void process([[maybe_unused]] Rt& rt, uint32_t, uint32_t idx, uint32_t) {
    // @step handler
#if FGC_LG_LANES
    __atomic_fetch_add(fgc::part_of(mine, rt, 1u << lg) + idx, 1, __ATOMIC_RELAXED);
#else
    mine[idx] += 1;
#endif
    // @step end
  }
};

__kernel void kernel_main(kernel_arg_t* __UNIFORM__ arg) {
  auto counts = reinterpret_cast<uint32_t*>(arg->counts_addr);
  uint32_t me    = blockIdx.x * blockDim.x + threadIdx.x;
#if FGC_ROLE
  // a role-split actor's two lanes: me becomes the actor, recv my role
  [[maybe_unused]] const bool recv = fgc::role_recv(&arg->rt, me);
  me = fgc::role_actor(&arg->rt, me);
#endif
#if FGC_KEYS
  const uint32_t* keys = reinterpret_cast<const uint32_t*>(arg->keys_addr) + (uint64_t)me * arg->num_msgs;
#endif
  uint32_t lg    = arg->log_buckets;
  uint32_t range = arg->num_actors << lg;
  auto time = reinterpret_cast<uint64_t*>(arg->time_addr) + 2 * blockIdx.x;

  // The core's span: from every warp present to every warp's memory done.
  __syncthreads();
  if (threadIdx.x == 0) {
    time[0] = csr_read(VX_CSR_MCYCLE);
  }

  if (arg->config == CFG_NON_ACTOR) {
    // @step update
    for (uint32_t i = 0; i < arg->num_msgs; ++i) {
      __atomic_fetch_add(&counts[FGC_KEY(me, i, range)], 1, __ATOMIC_RELAXED);
    }
    // @step end
  } else {
#if FGC_LG_APL
    fgc::Lane<Rt> lane(&arg->rt, me);
    Histogram app[fgc::Lane<Rt>::K];
    for (uint32_t j = 0; j < fgc::Lane<Rt>::K; ++j) {
      uint32_t a = (me << FGC_LG_APL) + j;
      app[j] = Histogram{lg, range, arg->num_msgs, 0, counts + ((uint64_t)a << lg)};
    }
    lane.run(app);
#else
    Rt rt(&arg->rt, me);
    Histogram app{lg, range, arg->num_msgs, 0, counts + ((uint64_t)me << lg) FGC_KEYS_INIT};
    rt.run(app);
#endif
  }

  vx_fence();
  __syncthreads();
  if (threadIdx.x == 0) {
    time[1] = csr_read(VX_CSR_MCYCLE);
  }
}
