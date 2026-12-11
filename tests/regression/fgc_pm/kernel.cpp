#include <vx_spawn2.h>
#include "../fgc_common/fgc_actor.h"
#include "common.h"

using Rt = fgc::Actor<pm_pkt_t, NUM_MB>;

struct PermuteColumns {
  static constexpr uint32_t kSendsFrom[NUM_MB] = { 1u << MB_RESPONSE, 0 };

  uint32_t        N;
  uint32_t        end;    // one past my last nonzero
  uint32_t        next;   // my next nonzero
  uint32_t*       cols;
  const uint32_t* cperm;  // my columns' new ids
#if FGC_LG_LANES
  uint32_t        R;      // columns per lane
#endif

  void main_step(Rt& rt) {
    // @step main
    while (next < end) {
      uint32_t c = cols[next];
      if (!rt.send(MB_REQUEST, pm_pkt_t{next, c / N}, c % N)) {
        return;
      }
      ++next;
    }
    rt.done(MB_REQUEST);
    // @step end
  }

  void process(Rt& rt, uint32_t mb, pm_pkt_t pkt, uint32_t from) {
    // @step handler
    if (mb == MB_REQUEST) {
#if FGC_LG_LANES
      pkt.val = fgc::part_of(cperm, rt, R)[pkt.val];
#else
      pkt.val = cperm[pkt.val];
#endif
      rt.handler_send(MB_RESPONSE, pkt, from);
    } else {
      cols[pkt.idx] = pkt.val;
    }
    // @step end
  }
};

__kernel void kernel_main(kernel_arg_t* __UNIFORM__ arg) {
  auto offsets = reinterpret_cast<const uint32_t*>(arg->offsets_addr);
  auto cols    = reinterpret_cast<uint32_t*>(arg->cols_addr);
  auto cperm   = reinterpret_cast<const uint32_t*>(arg->cperm_addr);
  uint32_t me  = blockIdx.x * blockDim.x + threadIdx.x;
#if FGC_ROLE
  // a role-split actor's two lanes: me becomes the actor, recv my role
  [[maybe_unused]] const bool recv = fgc::role_recv(&arg->rt, me);
  me = fgc::role_actor(&arg->rt, me);
#endif
  uint32_t N   = arg->num_actors;
  uint32_t R   = arg->rows;
  auto time = reinterpret_cast<uint64_t*>(arg->time_addr) + 2 * blockIdx.x;

  // The core's span: from every warp present to every warp's memory done.
  __syncthreads();
  if (threadIdx.x == 0) {
    time[0] = csr_read(VX_CSR_MCYCLE);
  }

  const uint32_t* my_off = offsets + (uint64_t)me * R;
  if (arg->config == CFG_NON_ACTOR) {
    // @step relabel
    for (uint32_t k = my_off[0]; k < my_off[R]; ++k) {
      uint32_t c = cols[k];
      cols[k] = cperm[(c % N) * R + c / N];
    }
    // @step end
  } else {
#if FGC_LG_APL
    fgc::Lane<Rt> lane(&arg->rt, me);
    PermuteColumns app[fgc::Lane<Rt>::K];
    for (uint32_t j = 0; j < fgc::Lane<Rt>::K; ++j) {
      uint64_t a = (me << FGC_LG_APL) + j;
      app[j] = PermuteColumns{N, offsets[a * R + R], offsets[a * R], cols, cperm + a * R};
    }
    lane.run(app);
#else
    Rt rt(&arg->rt, me);
#if FGC_LG_LANES
    PermuteColumns app{N, my_off[R], my_off[0], cols, cperm + (uint64_t)me * R, R};
#else
    PermuteColumns app{N, my_off[R], my_off[0], cols, cperm + (uint64_t)me * R};
#endif
    rt.run(app);
#endif
  }

  vx_fence();
  __syncthreads();
  if (threadIdx.x == 0) {
    time[1] = csr_read(VX_CSR_MCYCLE);
  }
}
