#ifndef _FGC_ACTOR_ARGS_H_
#define _FGC_ACTOR_ARGS_H_

#include <stdint.h>

// Runtime arguments shared by the host and the device side of fgc_actor.h.

// Mailboxes per actor; with two ring sets (epochs) each uses two entries.
#define FGC_MAX_MB 4

// Sender granularity: who claims ring slots. Each lane its own, the lanes of a
// warp sending to the same queue one claim, or the lanes of a CTA one claim.
#define FGC_SENDER_THREAD 0
#define FGC_SENDER_WARP   1
#define FGC_SENDER_CTA    2

// Topology: what one queue is. One per (producer, receiver) pair, where the
// producer is the sender unit (thread, warp or CTA); one per receiver actor;
// one per receiver warp; one per receiver CTA.
#define FGC_TOPO_SPSC       0
#define FGC_TOPO_MPSC_ACTOR 1
#define FGC_TOPO_MPSC_WARP  2
#define FGC_TOPO_MPSC_CTA   3

// Termination: a done marker to every actor (T0), global counters (T1), or
// counters aggregated per CTA before the global ones (T2).
#define FGC_TERM_T0 0
#define FGC_TERM_T1 1
#define FGC_TERM_T2 2

// The configuration a kernel and its host are built for (make FGC_TOPO=..
// FGC_SENDER=.. FGC_TERM=..): MPSC-actor, thread senders, T1 by default.
#ifndef FGC_TOPO
#define FGC_TOPO FGC_TOPO_MPSC_ACTOR
#endif
#ifndef FGC_SENDER
#define FGC_SENDER FGC_SENDER_THREAD
#endif
#ifndef FGC_TERM
#define FGC_TERM FGC_TERM_T1
#endif

// Actor granularity. By default one actor is one lane. With FGC_LG_LANES = g
// an actor is 1 << g lanes: its lanes' data and one queue (32 slots per lane),
// and any of its lanes runs any of its messages, so handlers that update a
// shared element use atomics. With FGC_LG_APL = a a lane runs 1 << a actors in
// turn, each with its own queue. Only for MPSC-actor, thread senders and T1.
#ifndef FGC_LG_LANES
#define FGC_LG_LANES 0
#endif
#ifndef FGC_LG_APL
#define FGC_LG_APL 0
#endif

// Role split: an actor is two lanes, one running its main body (sending),
// the other its handlers (receiving), placed in one warp, in two warps of a
// core, or on two cores. One bit of the lane's index picks the role: the top
// bit of its thread, warp or core index; the other bits name the actor. Only
// for MPSC-actor, thread senders and T1, and not with the two knobs above.
#define FGC_ROLE_NONE   0
#define FGC_ROLE_THREAD 1
#define FGC_ROLE_WARP   2
#define FGC_ROLE_CORE   3
#ifndef FGC_ROLE
#define FGC_ROLE FGC_ROLE_NONE
#endif

// Messages a receiver group (MPSC-warp, MPSC-CTA) takes off its queue per
// batch at most: the staging in local memory does not grow with the CTA.
#ifndef FGC_STAGE
#define FGC_STAGE 256
#endif

// Messages handlers may leave waiting in a mailbox's out-slot (a power of
// two); the main body sends one at a time. With room for a receive batch, a
// handler that replies serves a whole batch per pass, as one that does not.
#ifndef FGC_OUT
#define FGC_OUT 8
#endif

// Receive policy: when an actor processes its mail, relative to its own sends.
// Each pass of the actor loop publishes the main body's waiting message (one
// per mailbox) and lets the main body stage its next one; the policy decides
// whether the pass then receives, and how much.
//   FGC_RECV_INTERLEAVE (0, default): every pass receives up to R messages per
//     mailbox (-r), so sending and receiving alternate in small steps.
//   FGC_RECV_DRAIN (1): every pass receives until the mailbox is empty.
//   FGC_RECV_BLOCK (2): a pass receives only when the actor cannot send: its
//     main-body message could not be published (the receiver's queue is full,
//     or replies wait in a handler's out-FIFO), or the main body has nothing
//     more to send. With room for all its messages, an actor sends everything
//     first and then receives. Each lane decides for its own actor, except that
//     a receiver group (MPSC-warp, MPSC-CTA), whose receive is collective,
//     receives when any of its members would.
//   FGC_RECV_BLOCK_WARP (3): as FGC_RECV_BLOCK, but the lanes of a warp always
//     decide together: the whole warp receives when any lane would. An owner
//     that can still send then keeps serving requests while a lane of its warp
//     is blocked. On MPSC-warp and MPSC-CTA it builds the same kernel as 2.
// Built for the plain actor loop: one lane per actor, no role split.
#define FGC_RECV_INTERLEAVE 0
#define FGC_RECV_DRAIN      1
#define FGC_RECV_BLOCK      2
#define FGC_RECV_BLOCK_WARP 3
#ifndef FGC_RECV_POLICY
#define FGC_RECV_POLICY FGC_RECV_INTERLEAVE
#endif
// The host's description of the policy (fgc::rt_describe); empty for the
// default, so the default host program stays the sweep's, byte for byte.
#if FGC_RECV_POLICY == FGC_RECV_DRAIN
#define FGC_RECV_DESC + std::string(" recv_policy=drain")
#elif FGC_RECV_POLICY == FGC_RECV_BLOCK
#define FGC_RECV_DESC + std::string(" recv_policy=block")
#elif FGC_RECV_POLICY == FGC_RECV_BLOCK_WARP
#define FGC_RECV_DESC + std::string(" recv_policy=block_warp")
#else
#define FGC_RECV_DESC
#endif

// One mailbox: num_queues rings of 1 << lgcap slots.
typedef struct {
  uint64_t slots;      // slot[num_queues << lgcap], zeroed by the host
  uint64_t tail;       // uint32_t[num_queues], next ticket per queue
  uint64_t heads;      // SPSC: uint32_t[num_queues], the receiver's next ticket
  uint32_t lgcap;
  uint32_t pad;
} fgc_mb_args_t;

// Termination counters of one mailbox, alone on a 64-byte line.
typedef struct {
  uint32_t done;       // actors (T2: CTAs) that called done on this mailbox
  uint32_t sent;       // messages sent, added at done
  uint32_t recvd;      // messages processed, added in batches
  uint32_t pad[13];
} fgc_term_t;

typedef struct {
  uint32_t num_actors;
  uint32_t recv_batch;   // R: messages taken per receive pass
  uint32_t term_period;  // K: idle passes between termination checks
  uint32_t ring_sets;    // 2 if the app runs several epochs, else 1
  uint32_t sender;       // FGC_SENDER_*
  uint32_t topo;         // FGC_TOPO_*
  uint32_t term;         // FGC_TERM_*
  uint32_t lg_threads;   // log2 threads per warp
  uint32_t lg_block;     // log2 threads per CTA (one CTA per core)
  uint32_t lmem_size;    // local memory per CTA the runtime needs
  uint32_t lm_xchg;      // local memory offsets: the warps' word pairs,
  uint32_t lm_vote;      //   the CTA exit vote,
  uint32_t lm_claim;     //   the CTA claim table,
  uint32_t lm_term;      //   the T2 counters,
  uint32_t lm_stage[FGC_MAX_MB]; // the group receive staging per mailbox
  uint32_t lm_gbytes;    // staging bytes per receiver group
  uint32_t pad2;
  uint64_t term_addr;    // fgc_term_t[epochs][mailboxes]
  fgc_mb_args_t mb[2 * FGC_MAX_MB];
} fgc_rt_args_t;

#ifdef __cplusplus
namespace fgc {
// One ring slot: the sequence word (2 * lap free, 2 * lap + 1 published), the
// sender, the receiver (only where a queue serves a group, which alone reads
// it) and the message. 8-byte aligned so the sequence word and the sender are
// one 64-bit load.
template <typename T, bool kTo>
struct alignas(8) SlotOf {
  uint32_t seq;
  uint32_t from;
  uint32_t to;
  T        msg;
};

template <typename T>
struct alignas(8) SlotOf<T, false> {
  uint32_t seq;
  uint32_t from;
  T        msg;
};

template <typename T>
using Slot = SlotOf<T, FGC_TOPO == FGC_TOPO_MPSC_WARP || FGC_TOPO == FGC_TOPO_MPSC_CTA || FGC_LG_LANES != 0>;

// One staged message of a group receive: taken off the ring by any member of
// the group, then handed to its owner through a list in local memory.
template <typename T>
struct Staged {
  uint32_t next;       // the owner's next staged message
  uint32_t from;
  T        msg;
};

// The sender's done marker under T0 rides in the from word.
constexpr uint32_t kMarker = 0x80000000u;
} // namespace fgc
#endif

#endif
