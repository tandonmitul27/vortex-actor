#include <vx_spawn2.h>
#include "../fgc_common/fgc_actor.h"
#include "common.h"

using Rt = fgc::Actor<ig_pkt_t, NUM_MB>;

struct IndexGather {
  static constexpr uint32_t kSendsFrom[NUM_MB] = { 1u << MB_RESPONSE, 0 };

  uint32_t        lg;
  uint32_t        range;
  uint32_t        num_msgs;
  uint32_t        next;
  const uint32_t* mine;   // my slice of the table
  uint32_t*       tgt;    // my results
#if FGC_KEYS
  const uint32_t* keys;   // my draws
#endif

  void main_step(Rt& rt) {
    // @step main
    while (next < num_msgs) {
      uint32_t g = FGC_KEY(rt.id(), next, range);
      if (!rt.send(MB_REQUEST, ig_pkt_t{next, g & ((1u << lg) - 1)}, g >> lg)) {
        return;
      }
      ++next;
    }
    rt.done(MB_REQUEST);
    // @step end
  }

  void process(Rt& rt, uint32_t mb, ig_pkt_t pkt, uint32_t from) {
    // @step handler
    if (mb == MB_REQUEST) {
#if FGC_LG_LANES
      pkt.val = fgc::part_of(mine, rt, 1u << lg)[pkt.val];
#else
      pkt.val = mine[pkt.val];
#endif
      rt.handler_send(MB_RESPONSE, pkt, from);
    } else {
#if FGC_LG_LANES
      fgc::part_of(tgt, rt, num_msgs)[pkt.idx] = pkt.val;
#else
      tgt[pkt.idx] = pkt.val;
#endif
    }
    // @step end
  }
};

__kernel void kernel_main(kernel_arg_t* __UNIFORM__ arg) {
  auto table = reinterpret_cast<const uint32_t*>(arg->table_addr);
  auto tgt   = reinterpret_cast<uint32_t*>(arg->tgt_addr);
  uint32_t me    = blockIdx.x * blockDim.x + threadIdx.x;
#if FGC_ROLE
  // a role-split actor's two lanes: me becomes the actor, recv my role
  [[maybe_unused]] const bool recv = fgc::role_recv(&arg->rt, me);
  me = fgc::role_actor(&arg->rt, me);
#endif
#if FGC_KEYS
  const uint32_t* keys = reinterpret_cast<const uint32_t*>(arg->keys_addr) + (uint64_t)me * arg->num_msgs;
#endif
  uint32_t lg    = arg->log_entries;
  uint32_t range = arg->num_actors << lg;
  uint32_t M     = arg->num_msgs;
  auto time = reinterpret_cast<uint64_t*>(arg->time_addr) + 2 * blockIdx.x;

  // The core's span: from every warp present to every warp's memory done.
  __syncthreads();
  if (threadIdx.x == 0) {
    time[0] = csr_read(VX_CSR_MCYCLE);
  }

  if (arg->config == CFG_NON_ACTOR) {
    // @step gather
    uint32_t* out = tgt + (uint64_t)me * M;
    for (uint32_t i = 0; i < M; ++i) {
      out[i] = table[FGC_KEY(me, i, range)];
    }
    // @step end
  } else {
#if FGC_LG_APL
    fgc::Lane<Rt> lane(&arg->rt, me);
    IndexGather app[fgc::Lane<Rt>::K];
    for (uint32_t j = 0; j < fgc::Lane<Rt>::K; ++j) {
      uint32_t a = (me << FGC_LG_APL) + j;
      app[j] = IndexGather{lg, range, M, 0, table + ((uint64_t)a << lg), tgt + (uint64_t)a * M};
    }
    lane.run(app);
#else
    Rt rt(&arg->rt, me);
    IndexGather app{lg, range, M, 0, table + ((uint64_t)me << lg), tgt + (uint64_t)me * M FGC_KEYS_INIT};
    rt.run(app);
#endif
  }

  vx_fence();
  __syncthreads();
  if (threadIdx.x == 0) {
    time[1] = csr_read(VX_CSR_MCYCLE);
  }
}
