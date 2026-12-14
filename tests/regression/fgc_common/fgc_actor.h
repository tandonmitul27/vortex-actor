#ifndef _FGC_ACTOR_H_
#define _FGC_ACTOR_H_
#ifndef FGC_HW_BITS
#define FGC_HW_BITS 0
#endif

// A GPU actor runtime with the semantics of HClib's bale_actor selectors.
//
// One actor is one thread. An actor has NMB mailboxes of messages of type T,
// each with a handler run by the owner, one message at a time. Sending is
// non-blocking: a message the buffer cannot take yet waits in the sender's
// out-slot (one from the main body's send(), up to FGC_OUT from handlers'
// handler_send() in a FIFO of their own) while the sender keeps processing
// its own mail. done(mb) says the
// actor sends nothing more on mailbox mb. A mailbox ends once every actor
// called done on it and every message sent on it was processed; then each
// actor calls done on the next mailbox. run() returns when every mailbox has
// ended. Sending and processing interleave; there is no barrier.
//
// An app that runs several finish scopes in a row (one per iteration, as
// HClib builds a new selector per iteration) calls next_epoch() between them:
// each epoch has its own termination counters, and epochs alternate between
// two ring sets, since an actor may start sending in epoch e + 1 while
// another still polls epoch e.
//
// Buffers. A mailbox is a set of queues, each a ring of 1 << lgcap slots. A
// sender takes a ticket on the queue's tail; the slot of ticket t is free when
// its sequence word holds 2 * lap(t) and published when it holds
// 2 * lap(t) + 1, so a zeroed ring is empty. The consumer frees a slot by
// writing 2 * lap + 2. The topology says what one queue is:
//   SPSC        one per (producer, receiver actor), the producer being the
//               sender unit (thread, warp or CTA), which alone owns the tail;
//               the receiver scans its queues round robin
//   MPSC-actor  one per receiver actor, which reads it alone
//   MPSC-warp   one per receiver warp: the warp takes up to a slot per lane,
//               then each lane processes the messages addressed to it
//   MPSC-CTA    one per receiver CTA, the same through the CTA's local memory
//
// send() only places the message in the sender's out-slot. The actor loop
// claims and publishes out-slots at one point where the warp (and, when a CTA
// works together, the CTA) is converged, so the sender granularity is a
// choice made there: each lane claims its own ticket (FGC_SENDER_THREAD); the
// lanes of a warp sending to the same queue share one claim, the leader
// handing out tickets through the warp's word pair in local memory
// (FGC_SENDER_WARP; shuffles do not span a warp on every machine); or the
// lanes of a CTA do, grouped by a hash table in local memory (FGC_SENDER_CTA).
//
// Termination: T0 sends a done marker to every actor after the actor's last
// message on the mailbox, and a mailbox has ended for an actor once it has a
// marker from everyone. T1 keeps per mailbox global counts of actors done,
// messages sent (added at done) and messages processed (added in batches),
// and has ended when every actor is done and processed == sent. T2 adds the
// done and sent counts per CTA in local memory first; the CTA's last actor
// publishes them.
//
// The L1 is not coherent across cores, so everything another core writes is
// read with LR, which the L2 answers like a plain read without touching the
// L1. Data only its owner touches (the app's state) uses plain accesses.

#include <vx_intrinsics.h>
#include <vx_spawn2.h>
#include "fgc_actor_args.h"

namespace fgc {

inline uint32_t l2_load32(const void* p) {
  uint32_t v;
  __asm__ volatile ("lr.w %0, (%1)" : "=r"(v) : "r"(p) : "memory");
  return v;
}

inline uint64_t l2_load64(const void* p) {
#if __riscv_xlen == 64
  uint64_t v;
  __asm__ volatile ("lr.d %0, (%1)" : "=r"(v) : "r"(p) : "memory");
  return v;
#else
  auto w = reinterpret_cast<const uint32_t*>(p);
  uint32_t lo = l2_load32(w);
  return ((uint64_t)l2_load32(w + 1) << 32) | lo;
#endif
}

template <typename T>
inline T l2_load(const T* p) {
  static_assert(sizeof(T) % 4 == 0, "messages are whole words");
  union { T t; uint32_t w[sizeof(T) / 4]; uint64_t d[(sizeof(T) + 7) / 8]; } u;
  if constexpr (sizeof(T) % 8 == 0 && alignof(T) >= 8) {
    for (uint32_t i = 0; i < sizeof(T) / 8; ++i)
      u.d[i] = l2_load64(reinterpret_cast<const uint64_t*>(p) + i);
  } else {
    for (uint32_t i = 0; i < sizeof(T) / 4; ++i)
      u.w[i] = l2_load32(reinterpret_cast<const uint32_t*>(p) + i);
  }
  return u.t;
}

// A zero computed from v: whatever uses it waits until v, typically an
// atomic's result, has come back.
inline uint32_t after(uint32_t v) {
  uint32_t z;
  __asm__ volatile ("sub %0, %1, %1" : "=r"(z) : "r"(v));
  return z;
}

// The lane running a message of a many-lane actor keeps which of the actor's
// lanes it is for; a one-lane actor's layout has no such word.
template <bool> struct TargetOf { uint32_t target_ = 0; };
template <> struct TargetOf<false> {};

// A role-split actor's lane keeps its role (1: the receiving lane); other
// actors' layout has no such word.
template <bool> struct RoleOf { uint32_t recv_ = 0; };
template <> struct RoleOf<false> {};

// Role split (FGC_ROLE): the bit of lane p's index that picks its role (the
// top bit of its thread, warp or core index; num_actors is half the lanes),
// the role (1: receiving) and the actor the other bits name.
inline uint32_t role_shift(const fgc_rt_args_t* rt) {
  return FGC_ROLE == FGC_ROLE_THREAD ? rt->lg_threads - 1
       : FGC_ROLE == FGC_ROLE_WARP   ? rt->lg_block - 1
       : (uint32_t)__builtin_ctz(rt->num_actors);
}

inline bool role_recv(const fgc_rt_args_t* rt, uint32_t p) {
  return (p >> role_shift(rt)) & 1;
}

inline uint32_t role_actor(const fgc_rt_args_t* rt, uint32_t p) {
  uint32_t k = role_shift(rt);
  return (p & ((1u << k) - 1)) | ((p >> (k + 1)) << k);
}

template <typename T, uint32_t NMB>
class Actor : private TargetOf<FGC_LG_LANES != 0 && sizeof(T) != 0>,
              private RoleOf<FGC_ROLE != FGC_ROLE_NONE && sizeof(T) != 0> {
  // the configuration is compiled in, so a kernel carries only its own path
  static constexpr uint32_t kTopo   = FGC_TOPO;
  static constexpr uint32_t kSender = FGC_SENDER;
  static constexpr uint32_t kTerm   = FGC_TERM;
  static constexpr bool kGroup = kTopo == FGC_TOPO_MPSC_WARP || kTopo == FGC_TOPO_MPSC_CTA;
  static constexpr bool kShared = FGC_LG_LANES != 0;
  static_assert(!(FGC_LG_LANES != 0 && FGC_LG_APL != 0), "lanes per actor or actors per lane, not both");
  static_assert((FGC_LG_LANES == 0 && FGC_LG_APL == 0)
                || (kTopo == FGC_TOPO_MPSC_ACTOR && kSender == FGC_SENDER_THREAD && kTerm == FGC_TERM_T1),
                "another actor granularity is built for MPSC-actor, thread senders and T1 only");
  static constexpr bool kRole = FGC_ROLE != FGC_ROLE_NONE;
  static_assert(!kRole || (FGC_LG_LANES == 0 && FGC_LG_APL == 0 && kTopo == FGC_TOPO_MPSC_ACTOR
                           && kSender == FGC_SENDER_THREAD && kTerm == FGC_TERM_T1),
                "the role split is built for one actor granularity, MPSC-actor, thread senders and T1 only");
  // the CTA works together each pass
  static constexpr bool kCta = kSender == FGC_SENDER_CTA || kTopo == FGC_TOPO_MPSC_CTA;
  static constexpr uint32_t kRecv = FGC_RECV_POLICY;
  static_assert(kRecv == FGC_RECV_INTERLEAVE || kRecv == FGC_RECV_DRAIN || kRecv == FGC_RECV_BLOCK
                || kRecv == FGC_RECV_BLOCK_WARP, "FGC_RECV_POLICY is 0, 1, 2 or 3");
  static_assert(kRecv == FGC_RECV_INTERLEAVE || (!kShared && FGC_LG_APL == 0 && !kRole),
                "a receive policy other than 0 is built for one lane per actor, without a role split");
  static constexpr uint32_t kOut = FGC_OUT;
  static_assert((kOut & (kOut - 1)) == 0, "FGC_OUT is a power of two");

public:
  static constexpr uint32_t kLgLanes = FGC_LG_LANES;  // log2 lanes per actor
  static constexpr uint32_t kLgApl   = FGC_LG_APL;    // log2 actors per lane

  Actor(const fgc_rt_args_t* rt, uint32_t me) : rt_(rt), me_(me) {
    term_     = reinterpret_cast<fgc_term_t*>(rt->term_addr);
    set_      = 0;
    epoch_    = 0;
    pass_     = 0;
    lane_     = vx_thread_id();
    if constexpr (kRole) {
      // me is the actor; the role and my thread in the CTA come from my index
      uint32_t p   = blockIdx.x * blockDim.x + threadIdx.x;
      this->recv_  = role_recv(rt, p);
      local_       = p & ((1u << rt->lg_block) - 1);
    } else {
      local_    = (me >> kLgApl) & ((1u << rt->lg_block) - 1);
    }
    lmem_     = reinterpret_cast<uint8_t*>(csr_read_nv(VX_CSR_CTA_LMEM_ADDR));
    xchg_     = reinterpret_cast<volatile uint32_t*>(lmem_ + rt->lm_xchg) + 2 * (local_ >> rt->lg_threads);
    lg_prod_  = kSender == FGC_SENDER_WARP ? rt->lg_threads
              : kSender == FGC_SENDER_CTA  ? rt->lg_block : 0;
    lg_group_ = kShared ? kLgLanes
              : kTopo == FGC_TOPO_MPSC_WARP ? rt->lg_threads
              : kTopo == FGC_TOPO_MPSC_CTA  ? rt->lg_block : 0;
    nprod_    = rt->num_actors >> lg_prod_;
    for (uint32_t mb = 0; mb < 2 * NMB; ++mb) {
      head_[mb] = 0;
    }
    for (uint32_t mb = 0; mb < NMB; ++mb) {
      rr_[mb]      = 0;
      pdst_[mb]    = 0;
      pend_[mb]    = false;
      claimed_[mb] = false;
      ofront_[mb]  = 0;
      on_[mb]      = 0;
      oc_[mb]      = 0;
      for (uint32_t e = 0; e < kOut; ++e) {
        odst_[mb][e] = 0;
      }
    }
    this->reset();
    // the runtime's local memory starts zeroed
    auto w = reinterpret_cast<volatile uint32_t*>(lmem_);
    for (uint32_t i = local_; i < rt->lmem_size / 4; i += 1u << rt->lg_block) {
      w[i] = 0;
    }
    __syncthreads();
  }

  // Ends this finish scope's bookkeeping; every mailbox must have ended.
  void next_epoch() {
    term_ += NMB;
    ++epoch_;
    if (rt_->ring_sets == 2) {
      set_ ^= 1;
    }
    this->reset();
  }

  // The main body's send: takes msg for actor dst unless mailbox mb's
  // out-slot still holds an earlier message.
  bool send(uint32_t mb, const T& msg, uint32_t dst) {
    if (pend_[mb]) {
      return false;
    }
    this->stage(mb, msg, dst, false);
    ++sent_[mb];
    return true;
  }

  // A handler's send, on a mailbox its App::kSendsFrom names: never fails,
  // since a message is taken only while that mailbox's FIFO has room. The
  // message waits in the FIFO for the next flush, where the warp is converged
  // (a claim from inside a handler would run with the lanes of a divergent
  // receive). Apart from send() so that neither path carries the other's code.
  void handler_send(uint32_t mb, const T& msg, uint32_t dst) {
    ++sent_[mb];
    this->enqueue(mb, msg, dst);
  }

  void done(uint32_t mb) {
    if (done_[mb]) {
      return;
    }
    done_[mb] = true;
    // @step done
    if (kTerm == FGC_TERM_T0) {
      mark_next_[mb] = 0;
    } else if (kTerm == FGC_TERM_T1) {
      __atomic_fetch_add(&term_[mb].sent, sent_[mb], __ATOMIC_RELAXED);
      __atomic_thread_fence(__ATOMIC_RELEASE);
      __atomic_fetch_add(&term_[mb].done, 1, __ATOMIC_RELAXED);
    } else {
      // the CTA's counts for this epoch's parity: done, sent
      auto c = reinterpret_cast<uint32_t*>(lmem_ + rt_->lm_term) + 2 * (mb + NMB * (epoch_ & 1));
      uint32_t s = __atomic_fetch_add(&c[1], sent_[mb], __ATOMIC_RELAXED);
      uint32_t n = __atomic_fetch_add(&c[0], 1 + after(s), __ATOMIC_RELAXED);
      if (n + 1 == (1u << rt_->lg_block)) {
        // the CTA's last: every other actor's sent is in
        auto vc = reinterpret_cast<volatile uint32_t*>(c);
        uint32_t total = vc[1];
        vc[0] = 0;
        vc[1] = 0;
        __atomic_fetch_add(&term_[mb].sent, total, __ATOMIC_RELAXED);
        __atomic_thread_fence(__ATOMIC_RELEASE);
        __atomic_fetch_add(&term_[mb].done, 1, __ATOMIC_RELAXED);
      }
    }
    // @step end
  }

  // The actor loop. App provides main_step(Actor&), which sends until a send
  // fails or its work is over (and then calls done), process(Actor&, mb, msg,
  // from), which sends with handler_send, and kSendsFrom[NMB], the mailboxes
  // each handler may send on.
  template <typename App>
  void run(App& app) {
    uint32_t idle = 0;
    if constexpr (kRole) {
      // the receiving lane sends nothing on a mailbox no handler sends on
      if (this->recv_) {
        for (uint32_t mb = 0; mb < NMB; ++mb) {
          if (!has_fifo<App>(mb)) {
            this->done(mb);
          }
        }
      }
    }
    for (;;) {
      // @step loop
      bool all_ended = true;
      for (uint32_t mb = 0; mb < NMB; ++mb) {
        all_ended = all_ended && ended_[mb];
      }
      // the warp (or the CTA) leaves together
      if (this->leave(all_ended)) {
        break;
      }
      // the whole warp (or CTA) is converged here
      if (kTerm == FGC_TERM_T0) {
        for (uint32_t mb = 0; mb < NMB; ++mb) {
          if (!pend_[mb] && !this->fifo_busy<App>(mb) && mark_next_[mb] < rt_->num_actors) {
            this->stage(mb, T{}, mark_next_[mb]++, true);
          }
        }
      }
      bool progress = false;
      bool pending = false;
      bool pub_main = false;  // the main body's message went out this pass (FGC_RECV_BLOCK)
      for (uint32_t mb = 0; mb < NMB; ++mb) {
        const bool had = pend_[mb];
        progress = this->flush<App>(mb) || progress;
        pub_main = pub_main || (had && !pend_[mb]);
        pending = pending || pend_[mb] || this->fifo_busy<App>(mb);
      }
      // @step loop
      if constexpr (kRole) {
        // the sending lane runs the main body, the receiving lane the handlers
        if (!this->recv_) {
          if (!all_ended && !pending) {
            app.main_step(*this);
          }
        } else {
          for (uint32_t mb = 0; mb < NMB; ++mb) {
            progress = this->receive(app, mb, all_ended) || progress;
          }
        }
      } else {
        if (!all_ended && !pending) {
          app.main_step(*this);
        }
        // @step loop
        if constexpr (kRecv == FGC_RECV_INTERLEAVE) {
          for (uint32_t mb = 0; mb < NMB; ++mb) {
            progress = this->receive(app, mb, all_ended) || progress;
          }
        } else {
          progress = this->receive_policy(app, all_ended, pending, pub_main) || progress;
        }
      }
      if (all_ended) {
        continue;
      }
      if (progress) {
        idle = 0;
      } else if (++idle >= rt_->term_period) {
        idle = 0;
        // @step term
        for (uint32_t mb = 0; mb < NMB; ++mb) {
          if (!ended_[mb] && done_[mb] && !pend_[mb] && !this->fifo_busy<App>(mb) && this->ended(mb)) {
            ended_[mb] = true;
            if (mb + 1 < NMB) {
              this->done(mb + 1);
            }
          }
        }
        // @step end
      }
    }
  }

  uint32_t id() const { return me_; }

  // The lane whose data the message being processed is for: the actor's own,
  // or with several lanes per actor the one the sender named.
  uint32_t target() const {
    if constexpr (kShared) {
      return this->target_;
    } else {
      return me_;
    }
  }

  // Several actors per lane: the lane's K actors a[0..K-1] each take one pass
  // in turn; the warp leaves once every actor of every lane has ended.
  template <typename App, uint32_t K>
  static void run_all(Actor* a, App* app) {
    uint32_t idle[K];
    for (uint32_t j = 0; j < K; ++j) {
      idle[j] = 0;
    }
    for (;;) {
      // @step loop
      bool all_ended = true;
      for (uint32_t j = 0; j < K; ++j) {
        for (uint32_t mb = 0; mb < NMB; ++mb) {
          all_ended = all_ended && a[j].ended_[mb];
        }
      }
      if (a[0].leave(all_ended)) {
        break;
      }
      for (uint32_t j = 0; j < K; ++j) {
        a[j].pass(app[j], idle[j]);
      }
    }
  }

private:
  // Places a main-body message (or a T0 marker) in mailbox mb's out-slot.
  // Kept apart from the handlers' FIFO: indexed by mailbox only, it stays in
  // registers, where a FIFO entry lives on the stack.
  void stage(uint32_t mb, const T& msg, uint32_t dst, bool marker) {
    pdst_[mb]    = dst;
    pmsg_[mb]    = msg;
    pmark_[mb]   = marker;
    pend_[mb]    = true;
    claimed_[mb] = false;
  }

  // True when mailbox mb has a FIFO, that is some handler of App sends on it;
  // the FIFO code is compiled for those mailboxes only.
  template <typename App>
  static constexpr bool has_fifo(uint32_t mb) {
    uint32_t m = 0;
    for (uint32_t i = 0; i < NMB; ++i) {
      m |= App::kSendsFrom[i];
    }
    return (m >> mb) & 1;
  }

  template <typename App>
  bool fifo_busy(uint32_t mb) const {
    return has_fifo<App>(mb) && on_[mb] != 0;
  }

  // Appends a handler's message to mailbox mb's FIFO.
  void enqueue(uint32_t mb, const T& msg, uint32_t dst) {
    uint32_t e = (ofront_[mb] + on_[mb]) & (kOut - 1);
    odst_[mb][e] = dst;
    omsg_[mb][e] = msg;
    ++on_[mb];
  }

  // One pass of run()'s loop for one of a lane's several actors (run_all).
  template <typename App>
  void pass(App& app, uint32_t& idle) {
    // @step loop
    bool all_ended = true;
    for (uint32_t mb = 0; mb < NMB; ++mb) {
      all_ended = all_ended && ended_[mb];
    }
    bool progress = false;
    bool pending = false;
    for (uint32_t mb = 0; mb < NMB; ++mb) {
      progress = this->flush<App>(mb) || progress;
      pending = pending || pend_[mb] || this->fifo_busy<App>(mb);
    }
    // @step loop
    if (!all_ended && !pending) {
      app.main_step(*this);
    }
    // @step loop
    for (uint32_t mb = 0; mb < NMB; ++mb) {
      progress = this->receive(app, mb, all_ended) || progress;
    }
    if (all_ended) {
      return;
    }
    if (progress) {
      idle = 0;
    } else if (++idle >= rt_->term_period) {
      idle = 0;
      // @step term
      for (uint32_t mb = 0; mb < NMB; ++mb) {
        if (!ended_[mb] && done_[mb] && !pend_[mb] && !this->fifo_busy<App>(mb) && this->ended(mb)) {
          ended_[mb] = true;
          if (mb + 1 < NMB) {
            this->done(mb + 1);
          }
        }
      }
      // @step end
    }
  }

  // True when the warp's lanes (or the CTA's threads) have all ended.
  bool leave(bool all_ended) {
    bool warp_ended = vx_vote_all(all_ended);
    if constexpr (kShared) {
      // an actor wider than a warp syncs its CTA each pass
      if (kLgLanes <= rt_->lg_threads) {
        return warp_ended;
      }
      return !this->cta_any(!warp_ended);
    }
    if constexpr (!kCta) {
      return warp_ended;
    }
    return !this->cta_any(!warp_ended);
  }

  // True when the warp-uniform w holds on any warp of the CTA. The vote
  // counts the warps in one of three words, so the word a vote resets is one
  // no warp still reads or already adds to.
  bool cta_any(bool w) {
    auto v = reinterpret_cast<volatile uint32_t*>(lmem_ + rt_->lm_vote);
    uint32_t p = pass_;
    pass_ = (p == 2) ? 0 : p + 1;
    if (w && lane_ == 0) {
      __atomic_fetch_add(&v[p], 1, __ATOMIC_RELAXED);
    }
    __syncthreads();
    bool any = v[p] != 0;
    if (local_ == 0) {
      v[pass_ == 2 ? 0 : pass_ + 1] = 0;
    }
    return any;
  }

  // The queue a message for actor dst goes to.
  uint32_t queue_of(uint32_t dst) const {
    switch (kTopo) {
      case FGC_TOPO_SPSC:      return dst * nprod_ + (me_ >> lg_prod_);
      case FGC_TOPO_MPSC_WARP: return dst >> rt_->lg_threads;
      case FGC_TOPO_MPSC_CTA:  return dst >> rt_->lg_block;
      default:                 return kShared ? dst >> kLgLanes : dst;
    }
  }

  // Takes n tickets of queue q: an atomic add, or a plain one where the
  // claimer alone owns the tail (SPSC).
  uint32_t take(uint32_t* tail, uint32_t q, uint32_t n) const {
    if (kTopo == FGC_TOPO_SPSC) {
      uint32_t t = tail[q];
      tail[q] = t + n;
      return t;
    }
    return __atomic_fetch_add(&tail[q], n, __ATOMIC_RELAXED);
  }

  // Claims a ticket for every message in mailbox mb's out-slot that has none
  // (the main body's, then the FIFO's in order), then publishes them while
  // their slots are free. Warp-converged (and CTA-converged with CTA senders).
  template <typename App>
  bool flush(uint32_t mb) {
    const bool fifo = has_fifo<App>(mb);
    // @step claim
    auto tail = reinterpret_cast<uint32_t*>(this->args(mb).tail);
    if (kSender == FGC_SENDER_THREAD) {
      if (pend_[mb] && !claimed_[mb]) {
        pq_[mb]      = this->queue_of(pdst_[mb]);
        pticket_[mb] = this->take(tail, pq_[mb], 1);
        claimed_[mb] = true;
      }
    } else {
      // each round claims every lane's next message
      for (;;) {
        bool main = pend_[mb] && !claimed_[mb];
        bool want = main || (fifo && oc_[mb] < on_[mb]);
        bool any  = vx_vote_any(want) != 0;
        if (kSender == FGC_SENDER_CTA) {
          any = this->cta_any(any);
        }
        if (!any) {
          break;
        }
        uint32_t e = (ofront_[mb] + oc_[mb]) & (kOut - 1);
        uint32_t q = this->queue_of(main ? pdst_[mb] : odst_[mb][e]);
        uint32_t t = kSender == FGC_SENDER_CTA ? this->cta_claim(want, q, tail)
                                               : this->warp_claim(want, q, tail);
        if (main) {
          pq_[mb]      = q;
          pticket_[mb] = t;
          claimed_[mb] = true;
        } else if (want) {
          oq_[mb][e]      = q;
          oticket_[mb][e] = t;
          ++oc_[mb];
        }
      }
    }
    // @step end
    bool sent = false;
    if (pend_[mb] && claimed_[mb]
     && this->write_slot(mb, pq_[mb], pticket_[mb], pmsg_[mb], pdst_[mb], pmark_[mb])) {
      pend_[mb] = false;
      sent = true;
    }
    if (fifo && on_[mb] != 0) {
      sent = this->flush_fifo(mb) || sent;
    }
    return sent;
  }

  // The FIFO's part of flush, out of line, so that only a pass with handler
  // messages waiting pays for its registers. Thread senders claim here (warp
  // and CTA senders claimed in flush's rounds, which need the whole group);
  // no collective, so lanes may call it apart.
  __attribute__((noinline)) bool flush_fifo(uint32_t mb) {
    if (kSender == FGC_SENDER_THREAD) {
      // @step claim
      auto tail = reinterpret_cast<uint32_t*>(this->args(mb).tail);
      while (oc_[mb] < on_[mb]) {
        uint32_t e = (ofront_[mb] + oc_[mb]) & (kOut - 1);
        oq_[mb][e]      = this->queue_of(odst_[mb][e]);
        oticket_[mb][e] = this->take(tail, oq_[mb][e], 1);
        ++oc_[mb];
      }
      // @step end
    }
    bool sent = false;
    while (oc_[mb] != 0 && this->publish(mb)) {
      ofront_[mb] = (ofront_[mb] + 1) & (kOut - 1);
      --on_[mb];
      --oc_[mb];
      sent = true;
    }
    return sent;
  }

  // bitc study: FGC_HW_BITS=1 counts bits with one Zbb instruction each (ctz,
  // cpop; decoded by simx since 12-09); 0 keeps the compiler's software
  // sequences (the build is rv64imafd, no Zbb), i.e. the sweep's binary.
  static uint32_t ctz64(size_t x) {
#if FGC_HW_BITS
    size_t r;
    __asm__ (".insn i 0x13, 1, %0, %1, 0x601" : "=r"(r) : "r"(x));
    return (uint32_t)r;
#else
    return __builtin_ctzl(x);
#endif
  }
  static uint32_t cpop64(size_t x) {
#if FGC_HW_BITS
    size_t r;
    __asm__ (".insn i 0x13, 1, %0, %1, 0x602" : "=r"(r) : "r"(x));
    return (uint32_t)r;
#else
    return __builtin_popcountl(x);
#endif
  }

  // Warp claims: the lanes sending to one queue share one take, the leader
  // handing out tickets through the warp's word pair in local memory.
  uint32_t warp_claim(bool want, uint32_t q, uint32_t* tail) {
    uint32_t ticket = 0;
    size_t todo = vx_vote_ballot(want);
    while (todo != 0) {
      uint32_t leader = ctz64(todo);
      if (lane_ == leader) {
        xchg_[0] = q;
      }
      uint32_t key = xchg_[0];
      bool mine = want && q == key;
      size_t group = vx_vote_ballot(mine);
      if (lane_ == leader) {
        xchg_[1] = this->take(tail, key, cpop64(group));
      }
      uint32_t base = xchg_[1];
      if (mine) {
        ticket = base + cpop64(group & (((size_t)1 << lane_) - 1));
        want = false;
      }
      todo &= ~group;
    }
    return ticket;
  }

  // CTA claims: lanes insert their queue into a hash table in local memory
  // (key q + 1, 0 empty) and take a rank in its group; after a barrier each
  // thread claims the tickets of its table entries and clears them; after a
  // second barrier each lane reads its group's base.
  uint32_t cta_claim(bool want, uint32_t q, uint32_t* tail) {
    const uint32_t lg_h = rt_->lg_block + 1;
    const uint32_t H = 1u << lg_h;
    auto key  = reinterpret_cast<uint32_t*>(lmem_ + rt_->lm_claim);
    auto cnt  = key + H;
    auto base = cnt + H;
    uint32_t e = 0, rank = 0;
    if (want) {
      e = (q * 0x9E3779B1u) >> (32 - lg_h);
      for (;;) {
        uint32_t expect = 0;
        if (__atomic_compare_exchange_n(&key[e], &expect, q + 1, false, __ATOMIC_RELAXED, __ATOMIC_RELAXED)
         || expect == q + 1) {
          break;
        }
        e = (e + 1) & (H - 1);
      }
      rank = __atomic_fetch_add(&cnt[e], 1, __ATOMIC_RELAXED);
    }
    __syncthreads();
    for (uint32_t i = local_; i < H; i += 1u << rt_->lg_block) {
      uint32_t k = key[i];
      if (k != 0) {
        base[i] = this->take(tail, k - 1, cnt[i]);
        key[i]  = 0;
        cnt[i]  = 0;
      }
    }
    __syncthreads();
    return want ? base[e] + rank : 0;
  }

  // Writes the oldest message of mailbox mb's FIFO (claimed) if its slot is
  // free.
  bool publish(uint32_t mb) {
    uint32_t e = ofront_[mb];
    return this->write_slot(mb, oq_[mb][e], oticket_[mb][e], omsg_[mb][e], odst_[mb][e], false);
  }

  // Writes a message into ticket t's slot of queue q if the slot is free.
  bool write_slot(uint32_t mb, uint32_t q, uint32_t t, const T& msg, uint32_t dst, bool marker) {
    // @step publish
    uint32_t lg  = this->args(mb).lgcap;
    auto ring    = reinterpret_cast<Slot<T>*>(this->args(mb).slots) + ((uint64_t)q << lg);
    auto slot    = ring + (t & ((1u << lg) - 1));
    uint32_t lap = (t >> lg) << 1;
    if (l2_load32(&slot->seq) != lap) {
      return false;
    }
    slot->from = marker ? (me_ | kMarker) : me_;
    if constexpr (kGroup || kShared) {
      slot->to = dst;
    }
    slot->msg = msg;
    __atomic_thread_fence(__ATOMIC_RELEASE);
    *reinterpret_cast<volatile uint32_t*>(&slot->seq) = lap + 1;
    // @step end
    return true;
  }

  // A message is taken only while the FIFOs of the mailboxes its handler
  // sends on (App::kSendsFrom[mb], a bit per mailbox) have room, so a
  // handler's send (one per call) never fails. A handler that sends nothing is
  // never held back, which keeps a request-reply chain free of deadlock.
  template <typename App>
  bool blocked(uint32_t mb) const {
    uint32_t pending = 0;
    for (uint32_t m = 0; m < NMB; ++m) {
      pending |= (uint32_t)(has_fifo<App>(m) && on_[m] == kOut) << m;
    }
    return (App::kSendsFrom[mb] & pending) != 0;
  }

  template <typename App>
  void deliver(App& app, uint32_t mb, const T& msg, uint32_t from) {
    if (from & kMarker) {
      ++marks_[mb];
      return;
    }
    ++unpub_[mb];
    // @step process
    app.process(*this, mb, msg, from);
    // @step recv
  }

  template <typename App>
  bool receive(App& app, uint32_t mb, bool all_ended) {
    if constexpr (kShared) {
      return this->shared_receive(app, mb);
    }
    if constexpr (kGroup) {
      return this->group_receive(app, mb);
    }
    if (all_ended) {
      return false;
    }
    if (kTopo == FGC_TOPO_SPSC) {
      return this->spsc_receive(app, mb);
    }
    return this->owner_receive(app, mb);
  }

  // The receive of a pass under a policy other than FGC_RECV_INTERLEAVE (see
  // fgc_actor_args.h): whether this pass receives, and for how long.
  // FGC_RECV_BLOCK(_WARP) skips the receive on a pass whose main-body message
  // went out; a blocked actor (pending) or one with nothing left to send
  // receives, so a full queue is always drained by its owner. FGC_RECV_DRAIN
  // receives until the mailbox gives nothing. A receiver group's receive is
  // collective, so its members decide together.
  template <typename App>
  bool receive_policy(App& app, bool all_ended, bool pending, bool pub_main) {
    // @step recv
    if constexpr (kRecv == FGC_RECV_BLOCK || kRecv == FGC_RECV_BLOCK_WARP) {
      bool want = pending || !pub_main;
      if constexpr (kGroup) {
        want = this->group_any(want);
      } else if constexpr (kRecv == FGC_RECV_BLOCK_WARP) {
        want = vx_vote_any(want) != 0;   // the warp receives when any lane would
      }
      if (!want) {
        return false;
      }
    }
    bool progress = false;
    for (uint32_t mb = 0; mb < NMB; ++mb) {
      if constexpr (kRecv == FGC_RECV_DRAIN) {
        for (;;) {
          bool got = this->receive(app, mb, all_ended);
          if constexpr (kGroup) {
            got = this->group_any(got);
          }
          if (!got) {
            break;
          }
          progress = true;
        }
      } else {
        progress = this->receive(app, mb, all_ended) || progress;
      }
    }
    return progress;
  }

  // True when w holds on any member of my receiver group (MPSC-warp: the
  // warp; MPSC-CTA: the CTA). Called where the group is converged.
  bool group_any(bool w) {
    bool any = vx_vote_any(w) != 0;
    if constexpr (kTopo == FGC_TOPO_MPSC_CTA) {
      any = this->cta_any(any);
    }
    return any;
  }

  // Takes up to R messages off the ring at head, while not held back.
  template <typename App>
  uint32_t drain(App& app, uint32_t mb, Slot<T>* ring, uint32_t& head, uint32_t k) {
    uint32_t lg   = this->args(mb).lgcap;
    uint32_t mask = (1u << lg) - 1;
    while (k < rt_->recv_batch && !this->blocked<App>(mb)) {
      auto slot    = ring + (head & mask);
      uint32_t lap = (head >> lg) << 1;
      uint64_t hdr = l2_load64(slot);
      if ((uint32_t)hdr != lap + 1) {
        break;
      }
      T msg = l2_load(&slot->msg);
      *reinterpret_cast<volatile uint32_t*>(&slot->seq) = lap + 2;
      ++head;
      ++k;
      this->deliver(app, mb, msg, (uint32_t)(hdr >> 32));
    }
    return k;
  }

  // MPSC-actor: my own queue.
  template <typename App>
  bool owner_receive(App& app, uint32_t mb) {
    // @step recv
    auto ring = reinterpret_cast<Slot<T>*>(this->args(mb).slots) + ((uint64_t)me_ << this->args(mb).lgcap);
    uint32_t k = this->drain(app, mb, ring, head_[mb + NMB * set_], 0);
    // @step end
    return k != 0;
  }

  // SPSC: my queue from every producer, round robin from where I stopped.
  template <typename App>
  bool spsc_receive(App& app, uint32_t mb) {
    // @step recv
    uint32_t lg = this->args(mb).lgcap;
    uint64_t q0 = (uint64_t)me_ * nprod_;
    auto heads  = reinterpret_cast<uint32_t*>(this->args(mb).heads) + q0;
    auto slots  = reinterpret_cast<Slot<T>*>(this->args(mb).slots);
    uint32_t k  = 0;
    for (uint32_t i = 0; i < nprod_ && k < rt_->recv_batch && !this->blocked<App>(mb); ++i) {
      uint32_t p = rr_[mb];
      rr_[mb] = (p + 1 == nprod_) ? 0 : p + 1;
      uint32_t head = heads[p];
      k = this->drain(app, mb, slots + ((q0 + p) << lg), head, k);
      if (head != heads[p]) {
        heads[p] = head;
      }
    }
    // @step end
    return k != 0;
  }

  // A receiver group's staging in local memory: control words (1: messages
  // of the current batch not yet processed, 2: the batch size), each
  // member's list head (staged index + 1, 0 empty), the staged messages.
  volatile uint32_t* group_ctl(uint32_t mb) const {
    return reinterpret_cast<volatile uint32_t*>(lmem_ + rt_->lm_stage[mb]
                                                + (local_ >> lg_group_) * rt_->lm_gbytes);
  }

  void group_sync() const {
    if constexpr (kTopo == FGC_TOPO_MPSC_CTA) {
      __syncthreads();
    } else {
      __asm__ volatile ("" ::: "memory");
    }
  }

  // MPSC-warp and MPSC-CTA: once the group's batch is processed, the first
  // min(G, FGC_STAGE) members each take one slot of the group's queue; the
  // published prefix is the new batch, each message pushed on its owner's
  // list. Then every member processes up to R messages of its list.
  template <typename App>
  bool group_receive(App& app, uint32_t mb) {
    // @step recv
    const uint32_t G = 1u << lg_group_;
    const uint32_t S = G < FGC_STAGE ? G : FGC_STAGE;
    const uint32_t m = local_ & (G - 1);
    auto ctl   = this->group_ctl(mb);
    auto list  = ctl + 4;
    auto stage = reinterpret_cast<volatile Staged<T>*>(list + G);
    bool took  = false;
    // every member reads the count before any member's processing lowers it
    this->group_sync();
    uint32_t rem = ctl[1];
    this->group_sync();
    if (rem == 0) {
      uint32_t lg   = this->args(mb).lgcap;
      auto ring     = reinterpret_cast<Slot<T>*>(this->args(mb).slots) + ((uint64_t)(me_ >> lg_group_) << lg);
      uint32_t& head = head_[mb + NMB * set_];
      if (m == 0) {
        ctl[2] = S;
      }
      this->group_sync();
      // the first S members each read one slot
      auto slot    = ring + ((head + m) & ((1u << lg) - 1));
      uint32_t lap = ((head + m) >> lg) << 1;
      uint64_t hdr = 0;
      uint32_t r   = 0;
      if (m < S) {
        hdr = l2_load64(slot);
        if ((uint32_t)hdr != lap + 1) {
          r = __atomic_fetch_min(const_cast<uint32_t*>(&ctl[2]), m, __ATOMIC_RELAXED);
        }
      }
      this->group_sync();
      uint32_t c = ctl[2 + after(r)];
      if (m < c) {
        T msg = l2_load(&slot->msg);
        uint32_t to = l2_load32(&slot->to);
        *reinterpret_cast<volatile uint32_t*>(&slot->seq) = lap + 2;
        stage[m].from = (uint32_t)(hdr >> 32);
        const_cast<Staged<T>&>(stage[m]).msg = msg;
        stage[m].next = __atomic_exchange_n(const_cast<uint32_t*>(&list[to & (G - 1)]), m + 1, __ATOMIC_RELAXED);
      }
      head += c;
      if (m == 0) {
        ctl[1] = c;
      }
      took = c != 0;
      this->group_sync();
    }
    uint32_t k = 0;
    while (k < rt_->recv_batch && !this->blocked<App>(mb)) {
      uint32_t i = list[m];
      if (i == 0) {
        break;
      }
      list[m] = stage[i - 1].next;
      T msg = const_cast<const Staged<T>&>(stage[i - 1]).msg;
      uint32_t from = stage[i - 1].from;
      ++k;
      this->deliver(app, mb, msg, from);
    }
    if (k != 0) {
      __atomic_fetch_sub(const_cast<uint32_t*>(&ctl[1]), k, __ATOMIC_RELAXED);
    }
    // @step end
    return took || k != 0;
  }

  void shared_sync() const {
    if (kLgLanes > rt_->lg_threads) {
      __syncthreads();
    } else {
      __asm__ volatile ("" ::: "memory");
    }
  }

  // A many-lane actor's queue: up to R rounds per pass. In a round each of
  // the actor's lanes reads one slot past head; the published prefix up to
  // the first lane whose handler could not send yet is taken, and each lane
  // runs its own message.
  template <typename App>
  bool shared_receive(App& app, uint32_t mb) {
    // @step recv
    const uint32_t G = 1u << kLgLanes;
    const uint32_t m = local_ & (G - 1);
    auto ctl       = this->group_ctl(mb);
    uint32_t lg    = this->args(mb).lgcap;
    auto ring      = reinterpret_cast<Slot<T>*>(this->args(mb).slots) + ((uint64_t)(me_ >> kLgLanes) << lg);
    uint32_t& head = head_[mb + NMB * set_];
    bool took      = false;
    for (uint32_t k = 0; k < rt_->recv_batch; ++k) {
      if (m == 0) {
        ctl[0] = G;
      }
      this->shared_sync();
      auto slot    = ring + ((head + m) & ((1u << lg) - 1));
      uint32_t lap = ((head + m) >> lg) << 1;
      uint64_t hdr = l2_load64(slot);
      uint32_t r   = 0;
      if ((uint32_t)hdr != lap + 1 || this->blocked<App>(mb)) {
        r = __atomic_fetch_min(const_cast<uint32_t*>(&ctl[0]), m, __ATOMIC_RELAXED);
      }
      uint32_t z = after(r);
      this->shared_sync();
      uint32_t c = ctl[z];
      // every lane has read c before the next round resets it
      this->shared_sync();
      if (c == 0) {
        break;
      }
      if (m < c) {
        T msg = l2_load(&slot->msg);
        this->target_ = l2_load32(&slot->to);
        *reinterpret_cast<volatile uint32_t*>(&slot->seq) = lap + 2;
        this->deliver(app, mb, msg, (uint32_t)(hdr >> 32));
      }
      head += c;
      took = true;
    }
    // @step end
    return took;
  }

  const fgc_mb_args_t& args(uint32_t mb) const {
    return rt_->mb[mb + NMB * set_];
  }

  void reset() {
    for (uint32_t mb = 0; mb < NMB; ++mb) {
      sent_[mb]      = 0;
      unpub_[mb]     = 0;
      marks_[mb]     = 0;
      mark_next_[mb] = rt_->num_actors;
      done_[mb]      = false;
      ended_[mb]     = false;
    }
  }

  // Mailbox end. T0: a marker from every actor, mine all sent, nothing of mine
  // staged. T1/T2: every actor (CTA) done and every sent message processed.
  bool ended(uint32_t mb) {
    if (kTerm == FGC_TERM_T0) {
      return marks_[mb] == rt_->num_actors && mark_next_[mb] == rt_->num_actors
          && (!kGroup || this->group_ctl(mb)[4 + (local_ & ((1u << lg_group_) - 1))] == 0);
    }
    if (unpub_[mb] != 0) {
      __atomic_fetch_add(&term_[mb].recvd, unpub_[mb], __ATOMIC_RELAXED);
      unpub_[mb] = 0;
    }
    // every lane calls done: a role-split actor's two
    uint32_t target = kTerm == FGC_TERM_T2 ? rt_->num_actors >> rt_->lg_block : rt_->num_actors << (kRole ? 1 : 0);
    if (l2_load32(&term_[mb].done) != target) {
      return false;
    }
    return l2_load32(&term_[mb].recvd) == l2_load32(&term_[mb].sent);
  }

  const fgc_rt_args_t* rt_;
  fgc_term_t* term_;
  uint32_t me_;
  uint32_t local_;     // my thread in the CTA
  uint32_t lane_;      // my lane in the warp
  uint32_t set_;
  uint32_t epoch_;
  uint32_t pass_;      // the CTA vote's word
  uint32_t lg_prod_;   // log2 actors per producer (SPSC)
  uint32_t lg_group_;  // log2 actors per receiver group
  uint32_t nprod_;     // producers (SPSC)
  uint8_t* lmem_;
  volatile uint32_t* xchg_;  // the warp's word pair in local memory
  uint32_t head_[2 * NMB];
  uint32_t rr_[NMB];
  uint32_t sent_[NMB];
  uint32_t unpub_[NMB];
  uint32_t marks_[NMB];
  uint32_t mark_next_[NMB];
  // the main body's out-slot: a message (claimed or not) per mailbox
  uint32_t pticket_[NMB];
  uint32_t pdst_[NMB];
  uint32_t pq_[NMB];
  T        pmsg_[NMB];
  bool     pmark_[NMB];
  bool     pend_[NMB];
  bool     claimed_[NMB];
  // the handlers' FIFOs: on_ messages from ofront_, the first oc_ claimed
  uint32_t ofront_[NMB];
  uint32_t on_[NMB];
  uint32_t oc_[NMB];
  uint32_t oticket_[NMB][kOut];
  uint32_t odst_[NMB][kOut];
  uint32_t oq_[NMB][kOut];
  T        omsg_[NMB][kOut];
  bool     done_[NMB];
  bool     ended_[NMB];
};

struct PlaceTag {};

} // namespace fgc

inline void* operator new(decltype(sizeof(0)), void* p, fgc::PlaceTag) noexcept { return p; }

namespace fgc {

// The 1 << FGC_LG_APL actors one lane runs, ids (lane << FGC_LG_APL) + j.
template <typename Rt>
class Lane {
public:
  static constexpr uint32_t K = 1u << Rt::kLgApl;

  Lane(const fgc_rt_args_t* rt, uint32_t lane) {
    for (uint32_t j = 0; j < K; ++j) {
      new (buf_ + j * sizeof(Rt), PlaceTag{}) Rt(rt, (lane << Rt::kLgApl) + j);
    }
  }

  Rt& operator[](uint32_t j) { return reinterpret_cast<Rt*>(buf_)[j]; }

  template <typename App>
  void run(App* app) {
    Rt::template run_all<App, K>(&(*this)[0], app);
  }

private:
  alignas(Rt) uint8_t buf_[K * sizeof(Rt)];
};

// p points at this lane's part of an array of parts of `stride` elements;
// returns the part of the lane the message being processed is for (the same
// part unless an actor has several lanes).
template <typename P, typename Rt>
inline P* part_of(P* p, const Rt& rt, uint64_t stride) {
  return p + ((int64_t)rt.target() - (int64_t)rt.id()) * (int64_t)stride;
}

// A role-split actor's lane reading a word its other lane writes: across
// cores at the L2 (the L1 is not coherent), else from the shared L1.
inline uint32_t role_load32(const uint32_t* p) {
  if constexpr (FGC_ROLE == FGC_ROLE_CORE) {
    return l2_load32(p);
  } else {
    return __atomic_load_n(p, __ATOMIC_RELAXED);
  }
}

// Orders a role-split actor's two lanes: what either wrote before is seen by
// the other after. In one warp the lanes run in step, so draining my stores
// is enough; in one core a CTA barrier; across cores the global barrier bar,
// each core dropping its L1 after it.
template <typename Bar>
inline void pair_sync([[maybe_unused]] Bar& bar) {
  if constexpr (FGC_ROLE == FGC_ROLE_THREAD) {
    __atomic_thread_fence(__ATOMIC_RELEASE);
  } else if constexpr (FGC_ROLE == FGC_ROLE_WARP) {
    __atomic_thread_fence(__ATOMIC_RELEASE);
    __syncthreads();
  } else {
    vx_fence();
    bar.arrive_and_wait();
    vx_fence();
  }
}

} // namespace fgc

#endif
