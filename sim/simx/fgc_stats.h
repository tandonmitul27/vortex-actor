// Copyright © 2019-2023
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
// http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

#pragma once

// Per-PC counters for fine-grained communication studies.
//
// Nothing is added to the kernel: each core counts per instruction address,
// and the analysis maps addresses to source lines through the kernel's debug
// info. Counting never feeds back into timing. Every counter lives in the core
// that updates it, so nothing is shared between simulation domains.
// VORTEX_FGC_STATS=<file> turns the counters on and writes them as JSON at the
// end of each run.
//
// Every cycle, each active warp is charged to exactly one PC and state:
//   issue  the warp issued a uop of this PC
//   scrb   the PC heads the warp's buffer and waits on the scoreboard
//   head   the PC heads the buffer and waits for anything else
//          (arbitration, a full unit queue, staging)
//   fetch  the buffer is empty and this PC is being fetched
//   wait   the buffer is empty and fetch is held by this PC, in flight
//          (a branch, a barrier or another warp-control op)
//   idle   the buffer is empty and the warp could fetch this PC but was not
//          picked
// so the states sum to the core's active warp-cycles.
//
// Phases: every counter is kept in one bank per phase of the launch, chosen
// by the cycle it is charged in. VORTEX_FGC_PHASES="t1 t2 t3 t4" gives the
// boundaries in launch cycles: start-up [0, t1), messaging [t1, t2),
// finishing [t2, t3), drain [t3, t4), termination [t4, end). A sixth bank
// takes what happens outside launches (uploads, readback). Without the
// variable every launch cycle is start-up. The analysis finds the boundaries
// from a first run's per-PC first and last issue cycles and its events; the
// simulator is deterministic, so a second run with them repeats the first
// one cycle for cycle.
//
// Events: VORTEX_FGC_EVENTS names a file of "pc kind" lines (hex PC,
// number); each core logs the cycle of every issue of those PCs.
//
// Timeline: VORTEX_FGC_TIMELINE=<cycles> also keeps, per window of that many
// launch cycles, the warp-cycles by PC group and state and the requests by
// tag at each memory level. VORTEX_FGC_PCGROUPS names a file of
// "pc group" lines (hex PC, group number); unlisted PCs are group 0.
//
// Messages: event kinds 3 and 4 mark the stores that set a queue slot's
// sequence word full (publish) and free again (release). The core does not
// log them; its LSU counts one message per active lane, per phase and per
// timeline window, so the queued messages at any time are the publishes less
// the releases so far. For a sample of slot lines (1 in VORTEX_FGC_MSGSAMPLE,
// default 16, 0 = none) the LSU also logs each such store's address and
// cycle; the analysis pairs a slot's publish with its next release, which may
// come from another core, to get the time each sampled message was queued.
//
// Contention: each cache keeps, per phase, the cycles a request was held for
// a full MSHR and the requests that lost a bank port to another; the memory
// keeps the cycles a request waited for its DRAM channel. Atomics are counted
// per cache line at every level, to find hot lines.

#include <array>
#include <cstdint>
#include <cstdlib>
#include <string>
#include <unordered_map>
#include <vector>
#include <fstream>
#include <sstream>
#include <limits>
#include "simobject.h"

namespace vortex {
namespace fgc {

// Output file, or nullptr when the counters are off.
inline const char* out_path() {
  static const char* path = std::getenv("VORTEX_FGC_STATS");
  return path;
}

enum State : uint8_t { ST_NONE, ST_ISSUE, ST_SCRB };

// timeline warp states, in this order
enum TlState : uint8_t { TL_ISSUE, TL_SCRB, TL_HEAD, TL_FETCH, TL_WAIT, TL_IDLE, TL_NUM };

enum Bank { B_START, B_MSG, B_FINISH, B_DRAIN, B_TERM, B_HOST, NUM_BANKS };

struct Clock {
  std::vector<uint64_t> bounds;     // first cycle of messaging, finishing, drain, termination
  std::unordered_map<uint64_t, uint8_t> events;  // PC -> event kind
  uint64_t window = 0;              // timeline window in cycles, 0 = off
  uint32_t num_groups = 1;
  std::unordered_map<uint64_t, uint8_t> groups;  // PC -> timeline group
  bool in_launch = false;           // set by the processor around each launch

  Clock() {
    if (const char* p = std::getenv("VORTEX_FGC_PHASES")) {
      std::istringstream is(p);
      uint64_t t;
      while (bounds.size() < B_HOST - 1 && is >> t) {
        bounds.push_back(t);
      }
    }
    if (const char* e = std::getenv("VORTEX_FGC_EVENTS")) {
      std::ifstream is(e);
      uint64_t pc;
      uint32_t kind;
      while (is >> std::hex >> pc >> std::dec >> kind) {
        events[pc] = uint8_t(kind);
      }
    }
    if (const char* w = std::getenv("VORTEX_FGC_TIMELINE")) {
      window = std::strtoull(w, nullptr, 0);
    }
    if (const char* g = std::getenv("VORTEX_FGC_PCGROUPS")) {
      std::ifstream is(g);
      uint64_t pc;
      uint32_t grp;
      while (is >> std::hex >> pc >> std::dec >> grp) {
        groups[pc] = uint8_t(grp);
        num_groups = std::max(num_groups, grp + 1);
      }
    }
  }
};

inline Clock& clock() {
  static Clock c;
  return c;
}

inline uint32_t bank() {
  auto& c = clock();
  if (!c.in_launch) {
    return B_HOST;
  }
  uint64_t now = SimPlatform::instance().cycles();
  uint32_t b = B_START;
  while (b < c.bounds.size() && now >= c.bounds[b]) {
    ++b;
  }
  return b;
}

// event kinds: logged by the core at issue (done, round) or counted by the
// LSU per lane (publish, release)
enum EvKind : uint32_t { EV_DONE = 1, EV_ROUND = 2, EV_PUBLISH = 3, EV_RELEASE = 4 };

// event kind of a PC, 0 = none
inline uint32_t event_of(uint64_t pc) {
  auto& e = clock().events;
  if (e.empty()) {
    return 0;
  }
  auto it = e.find(pc);
  return (it == e.end()) ? 0 : it->second;
}

// per core: (kind, cycle) of each event issue
using EventLog = std::vector<std::pair<uint32_t, uint64_t>>;

// timeline window of the current cycle, or -1 when the timeline is off
inline int64_t window() {
  auto& c = clock();
  if (c.window == 0 || !c.in_launch) {
    return -1;
  }
  return int64_t(SimPlatform::instance().cycles() / c.window);
}

inline uint32_t group_of(uint64_t pc) {
  auto& g = clock().groups;
  auto it = g.find(pc);
  return (it == g.end()) ? 0 : it->second;
}

struct PcStats {
  uint64_t issue = 0;       // warp-cycles issuing (= uops issued)
  uint64_t lanes = 0;       // active lanes over the issued uops
  uint64_t scrb = 0;        // warp-cycles at the head, blocked on the scoreboard
  uint64_t head = 0;        // warp-cycles at the head, blocked on anything else
  uint64_t fetch = 0;       // warp-cycles fetching this PC
  uint64_t wait = 0;        // warp-cycles with fetch held by this PC
  uint64_t idle = 0;        // warp-cycles ready to fetch this PC, not picked
  uint64_t commits = 0;     // uops committed
  uint64_t latency = 0;     // issue-to-commit cycles over the committed uops
  uint64_t disp = 0;        // cycles a collected uop waits for its unit's queue
  uint64_t first = std::numeric_limits<uint64_t>::max();  // first issue cycle
  uint64_t last = 0;        // last issue cycle
};

using PcMap = std::unordered_map<uint64_t, PcStats>;
using PcBanks = std::array<PcMap, NUM_BANKS>;

// per phase bank, per warp: warp-cycles by timeline state
using WarpBanks = std::array<std::vector<std::array<uint64_t, TL_NUM>>, NUM_BANKS>;

// 1 in this many slot lines is sampled for message latency, 0 = none
inline uint32_t msg_sample() {
  static uint32_t n = [] {
    const char* s = std::getenv("VORTEX_FGC_MSGSAMPLE");
    return s ? uint32_t(std::strtoul(s, nullptr, 0)) : 16u;
  }();
  return n;
}

// One LSU's messages: publishes and releases per phase bank and per timeline
// window, and the sampled (kind, address, cycle) stores.
struct MsgStats {
  std::array<std::array<uint64_t, 2>, NUM_BANKS> bank{};
  std::vector<std::array<uint64_t, 2>> tl;
  std::vector<std::array<uint64_t, 3>> sample;

  void count(uint32_t kind, uint64_t addr) {
    uint32_t k = kind - EV_PUBLISH;
    ++bank[fgc::bank()][k];
    int64_t w = window();
    if (w >= 0) {
      if (tl.size() <= size_t(w)) {
        tl.resize(w + 1);
      }
      ++tl[w][k];
    }
    uint32_t n = msg_sample();
    if (n != 0 && (((addr >> 6) * 0x9E3779B97F4A7C15ull) >> 32) % n == 0) {
      sample.push_back({kind, addr, SimPlatform::instance().cycles()});
    }
  }
};

// per timeline window: warp-cycles by group x state
using TlCore = std::vector<std::vector<uint64_t>>;

// Address tags name ranges of device memory. Tag 0 is everything untagged,
// tag 1 the thread stacks; the rest come from the file VORTEX_FGC_TAGS names,
// one "name base size" line per range, written by the host before launch.
// The table changes only between launches.
struct Tag {
  std::string name;
  uint64_t base;
  uint64_t size;
};

inline std::vector<Tag>& tags() {
  static std::vector<Tag> table;
  return table;
}

inline uint32_t tag_of(uint64_t addr) {
  auto& t = tags();
  for (uint32_t i = 1; i < t.size(); ++i) {
    if (addr - t[i].base < t[i].size) {
      return i;
    }
  }
  return 0;
}

// Requests through one side of a memory level: what arrives from above (in)
// or what leaves for the level below (out).
struct Flow {
  uint64_t rd = 0;
  uint64_t wr = 0;
  uint64_t wr_bytes = 0;  // enabled bytes over the writes
  uint64_t amo = 0;

  void count(bool is_amo, bool is_write, uint64_t byteen) {
    if (is_amo) {
      ++amo;
    } else if (is_write) {
      ++wr;
      wr_bytes += __builtin_popcountll(byteen);
    } else {
      ++rd;
    }
  }
  Flow& operator+=(const Flow& o) {
    rd += o.rd; wr += o.wr; wr_bytes += o.wr_bytes; amo += o.amo;
    return *this;
  }
};

enum Side { IN = 0, OUT = 1 };

// One memory level's requests by address tag and by the PC that issued them.
// A request carries the PC of its load or store from the LSU down to the
// fills it causes; write-backs carry none (PC 0).
struct MemStats {
  std::vector<std::array<Flow, 2>> by_tag;
  std::unordered_map<uint64_t, std::array<Flow, 2>> by_pc;

  void count(Side side, uint64_t addr, uint64_t pc, bool is_amo, bool is_write, uint64_t byteen) {
    uint32_t t = tag_of(addr);
    if (by_tag.size() <= t) {
      by_tag.resize(t + 1);
    }
    by_tag[t][side].count(is_amo, is_write, byteen);
    by_pc[pc][side].count(is_amo, is_write, byteen);
  }
  MemStats& operator+=(const MemStats& o) {
    if (by_tag.size() < o.by_tag.size()) {
      by_tag.resize(o.by_tag.size());
    }
    for (size_t t = 0; t < o.by_tag.size(); ++t) {
      by_tag[t][IN] += o.by_tag[t][IN];
      by_tag[t][OUT] += o.by_tag[t][OUT];
    }
    for (auto& [pc, f] : o.by_pc) {
      auto& d = by_pc[pc];
      d[IN] += f[IN];
      d[OUT] += f[OUT];
    }
    return *this;
  }
};

// contention counters of a memory level, per phase bank
enum Stall { STALL_MSHR, STALL_BANK, STALL_DRAM, NUM_STALLS };

// One memory level's counters per phase bank, plus the requests arriving
// (side IN) per timeline window and tag, the contention per phase bank and
// the atomics arriving per cache line.
struct MemBanks {
  std::array<MemStats, NUM_BANKS> bank;
  std::vector<std::vector<Flow>> tl;  // [window][tag]
  std::array<std::array<uint64_t, NUM_STALLS>, NUM_BANKS> stalls{};
  std::unordered_map<uint64_t, uint64_t> amo_lines;  // line address -> atomics

  void stall(Stall kind, uint64_t n = 1) {
    if (out_path()) {
      stalls[fgc::bank()][kind] += n;
    }
  }

  void count(Side side, uint64_t addr, uint64_t pc, bool is_amo, bool is_write, uint64_t byteen) {
    bank[fgc::bank()].count(side, addr, pc, is_amo, is_write, byteen);
    if (is_amo && side == IN) {
      ++amo_lines[addr >> 6];
    }
    int64_t w = window();
    if (w >= 0 && side == IN) {
      if (tl.size() <= size_t(w)) {
        tl.resize(w + 1);
      }
      uint32_t t = tag_of(addr);
      if (tl[w].size() <= t) {
        tl[w].resize(t + 1);
      }
      tl[w][t].count(is_amo, is_write, byteen);
    }
  }
  // every bank together
  MemStats total() const {
    MemStats m;
    for (auto& b : bank) {
      m += b;
    }
    return m;
  }
  MemBanks& operator+=(const MemBanks& o) {
    for (int b = 0; b < NUM_BANKS; ++b) {
      bank[b] += o.bank[b];
      for (int s = 0; s < NUM_STALLS; ++s) {
        stalls[b][s] += o.stalls[b][s];
      }
    }
    for (auto& [line, n] : o.amo_lines) {
      amo_lines[line] += n;
    }
    if (tl.size() < o.tl.size()) {
      tl.resize(o.tl.size());
    }
    for (size_t w = 0; w < o.tl.size(); ++w) {
      if (tl[w].size() < o.tl[w].size()) {
        tl[w].resize(o.tl[w].size());
      }
      for (size_t t = 0; t < o.tl[w].size(); ++t) {
        tl[w][t] += o.tl[w][t];
      }
    }
    return *this;
  }
};

} // namespace fgc
} // namespace vortex
