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

#include "processor.h"
#include "processor_impl.h"
#include "core.h"
#include "scheduler.h"
#include "socket.h"
#include <algorithm>
#include <VX_types.h>
#ifdef VX_CFG_EXT_RTU_ENABLE
#include "rtu_raylog.h"
#endif

#include <cstdlib>
#include <fstream>
#include <execinfo.h>

using namespace vortex;

static void simx_print_backtrace() {
  void* addrs[64];
  int count = ::backtrace(addrs, int(std::size(addrs)));
  char** symbols = ::backtrace_symbols(addrs, count);
  if (symbols == nullptr)
    return;
  std::cerr << "Backtrace (" << count << " frames):" << std::endl;
  for (int i = 0; i < count; ++i) {
    std::cerr << "  " << symbols[i] << std::endl;
  }
  std::free(symbols);
}

ProcessorImpl::ProcessorImpl()
  : clusters_(VX_CFG_NUM_CLUSTERS)
{
  SimPlatform::instance().initialize();
  SimPlatform::instance().set_num_workers(SIMX_NUM_WORKERS);
  SimPlatform::instance().set_quantum(SIMX_QUANTUM_CYCLES);

	assert(VX_CFG_PLATFORM_MEMORY_DATA_SIZE == VX_CFG_MEM_BLOCK_SIZE);

  // create kernel management unit (SimObject)
  constexpr uint32_t total_cores = VX_CFG_NUM_CLUSTERS * NUM_SOCKETS * VX_CFG_SOCKET_SIZE;
  kmu_ = Kmu::Create("kmu", total_cores);

  // create memory simulator; with the CP writing into the last-level cache,
  // the memory side carries a transfer's fills across the launch reset
  auto dram_config = DramSim::platform_config();
  dram_config.block_size = VX_CFG_MEM_BLOCK_SIZE;
  {
    SimPlatform::LaunchKeepScope keep(CP_ON_L2 != 0 || CP_ON_L3 != 0);
    memsim_ = Memory::Create("dram", Memory::Config{VX_CFG_L3_MEM_PORTS, dram_config});
  }

  char sname[100];

  // create clusters
  for (uint32_t i = 0; i < VX_CFG_NUM_CLUSTERS; ++i) {
    snprintf(sname, 100, "cluster%d", i);
    clusters_.at(i) = Cluster::Create(sname, i, this);
  }

  if constexpr (VX_CFG_NUM_CLUSTERS > 1) {
    gbar_unit_ = GbarUnit::Create("gbar", VX_CFG_NUM_CLUSTERS);
    for (uint32_t i = 0; i < VX_CFG_NUM_CLUSTERS; ++i) {
      clusters_.at(i)->gbar_fwd_out.bind(&gbar_unit_->arrive_in);
      gbar_unit_->resume_out.at(i).bind(&clusters_.at(i)->gbar_fwd_resume_in);
    }
  }

  // Launch bus: a registered, credit-gated lane from the KMU to each core's
  // dispatcher; CTAs cross into the core's domain through the slice, and
  // admission credits return to the KMU through a slice of their own.
  constexpr uint32_t cores_per_cluster = NUM_SOCKETS * VX_CFG_SOCKET_SIZE;
  for (uint32_t i = 0; i < total_cores; ++i) {
    snprintf(sname, 100, "kmu-lane%d", i);
    auto slice = RegSlice<kmu_req_t>::Create(sname, 1);
    auto* core = clusters_.at(i / cores_per_cluster)->get_core(i % cores_per_cluster);
    kmu_->bus_out.at(i).bind(&slice->In);
    slice->Out.bind(&core->scheduler().cta_dispatcher()->bus_in);
    snprintf(sname, 100, "kmu-credit%d", i);
    RegSlice<uint8_t>::Ptr cslice;
    {
      // The return slice is owned by the sending core's partition so its
      // output is the registered crossing back into the uncore domain.
      SimPlatform::DomainScope core_scope(core);
      cslice = RegSlice<uint8_t>::Create(sname, 1);
    }
    core->scheduler().cta_dispatcher()->credit_out.bind(&cslice->In);
    cslice->Out.bind(&kmu_->credit_in.at(i));
  }

  // create L3 cache; when L3 is enabled it is the LLC, otherwise it is a
  // transparent bypass arbiter and the L2 (or L1) is the LLC.
  {
    SimPlatform::LaunchKeepScope keep(CP_ON_L2 != 0 || CP_ON_L3 != 0);
    l3cache_ = Cache::Create("l3cache", Cache::Config{
      !VX_CFG_L3_ENABLED,
      VX_CFG_L3_SIZE,            // size
      log2ceil(VX_CFG_L3_LINE_SIZE),   // L
      log2ceil(VX_CFG_L3_SECTOR_SIZE), // S
      log2ceil(VX_CFG_L2_SECTOR_SIZE), // W
      VX_CFG_L3_NUM_WAYS,              // ways
      log2ceil(VX_CFG_L3_NUM_BANKS),   // B
      VX_CFG_XLEN,                     // address bits
      L3_CACHE_REQS,                   // request size
      VX_CFG_L3_MEM_PORTS,             // memory ports
      VX_CFG_L3_WRITEBACK,             // write-back
      false,                    // write response
      VX_CFG_L3_MSHR_SIZE,             // mshr size
      VX_CFG_L3_LATENCY,               // pipeline latency
      VX_CFG_L3_REPL_POLICY,           // replacement policy
      VX_CFG_L3_ENABLED != 0,          // is_llc when L3 is the LLC
      true,                            // non-cacheable bypass
      false,                           // bank_hash
      L3_SHARED_LLC,                   // shared_llc
      VX_CFG_L3_LAZY_FETCH != 0,       // lazy_fetch
      true,                            // core-response register (behind the bypass layer)
      0,                               // read_merge
      CP_ON_L3 != 0,                   // write_around
      VX_CFG_L3_MRSQ_SIZE != 0,        // memory-response queue
      }
    );
  }

#if VX_CFG_EXT_A_ENABLED
  // Build-time invariant: every cache above the LLC must be write-through.
  // A write-back intermediate could absorb a store without the LLC seeing it;
  // a later SC on the same line would spuriously succeed (RVA permits
  // spurious failure, not spurious success).
#if VX_CFG_L3_ENABLED
  static_assert(!VX_CFG_DCACHE_WRITEBACK, "AMO requires write-through L1 (VX_CFG_DCACHE_WRITEBACK=0) when L3 is the LLC");
  static_assert(!VX_CFG_L2_WRITEBACK,     "AMO requires write-through L2 (VX_CFG_L2_WRITEBACK=0) when L3 is the LLC");
#elif VX_CFG_L2_ENABLED
  static_assert(!VX_CFG_DCACHE_WRITEBACK, "AMO requires write-through L1 (VX_CFG_DCACHE_WRITEBACK=0) when L2 is the LLC");
  // L1 is unconstrained when L1 itself is the LLC.
#endif

  // Non-LLC AMO passthrough: AmoProbe entries probe-and-invalidate the local
  // line then forward via mem_req_out tagged with AMO_PASSTHRU_TAG_FLAG so
  // the response routes back to core_rsp_out without installing a fill.
  // L1-only builds keep the dcache as the LLC and never enter this path.
#endif

  // connect L3 core interfaces
  for (uint32_t i = 0; i < VX_CFG_NUM_CLUSTERS; ++i) {
    for (uint32_t j = 0; j < VX_CFG_L2_MEM_PORTS; ++j) {
      clusters_.at(i)->mem_req_out.at(j).bind(&l3cache_->core_req_in.at(i * VX_CFG_L2_MEM_PORTS + j));
      l3cache_->core_rsp_out.at(i * VX_CFG_L2_MEM_PORTS + j).bind(&clusters_.at(i)->mem_rsp_in.at(j));
    }
  }

#ifdef VX_CFG_VM_ENABLE
  // Device-level walker: every cluster's L2-TLB miss link folds through the
  // mux into one shared Ptw whose PTE fetches ride the LLC.
  dev_ptw_ = Ptw::Create("dev-ptw");
  dev_ptw_mux_ = PtwMux::Create("dev-ptwmux", VX_CFG_NUM_CLUSTERS);
  for (uint32_t i = 0; i < VX_CFG_NUM_CLUSTERS; ++i) {
    clusters_.at(i)->ptw_req_out().bind(&dev_ptw_mux_->ReqIn.at(i));
    dev_ptw_mux_->RspOut.at(i).bind(&clusters_.at(i)->ptw_rsp_in());
  }
  dev_ptw_mux_->ReqOut.bind(&dev_ptw_->ReqIn);
  dev_ptw_->RspOut.bind(&dev_ptw_mux_->RspIn);
  // PTE fetches ride the LLC: the single cluster's L2 when that L2 is the
  // LLC (PTW_ON_L2), the L3's dedicated client slot otherwise.
  if constexpr (PTW_ON_L2 != 0) {
    dev_ptw_->MemReqOut.bind(&clusters_.at(0)->ptw_mem_req_in());
    clusters_.at(0)->ptw_mem_rsp_out().bind(&dev_ptw_->MemRspIn);
  } else {
    dev_ptw_->MemReqOut.bind(&l3cache_->core_req_in.at(VX_CFG_L3_PTW_IDX));
    l3cache_->core_rsp_out.at(VX_CFG_L3_PTW_IDX).bind(&dev_ptw_->MemRspIn);
  }
#endif

  // The CP DMA's client slot on the shared last-level cache.
  if constexpr (CP_ON_L2 != 0 || CP_ON_L3 != 0) {
    SimPlatform::LaunchKeepScope keep(true);
    cp_llc_port_ = CpLlcPort::Create("cp-llc-port");
    if constexpr (CP_ON_L2 != 0) {
      cp_llc_port_->MemReqOut.bind(&clusters_.at(0)->cp_mem_req_in());
      clusters_.at(0)->cp_mem_rsp_out().bind(&cp_llc_port_->MemRspIn);
    } else {
      cp_llc_port_->MemReqOut.bind(&l3cache_->core_req_in.at(L3_CP_IDX));
      l3cache_->core_rsp_out.at(L3_CP_IDX).bind(&cp_llc_port_->MemRspIn);
    }
  }

  // connect L3 memory interfaces
  for (uint32_t i = 0; i < VX_CFG_L3_MEM_PORTS; ++i) {
    l3cache_->mem_req_out.at(i).bind(&memsim_->mem_req_in.at(i));
    memsim_->mem_rsp_out.at(i).bind(&l3cache_->mem_rsp_in.at(i));
  }

  // set up memory profiling
  for (uint32_t i = 0; i < VX_CFG_L3_MEM_PORTS; ++i) {
    memsim_->mem_req_in.at(i).tx_callback([&](const MemReq& req, uint64_t cycle){
      __unused (cycle);
      perf_mem_reads_  += !req.is_write();
      perf_mem_writes_ += req.is_write();
      perf_mem_pending_reads_ += !req.is_write();
    });
    memsim_->mem_rsp_out.at(i).tx_callback([&](const MemRsp&, uint64_t cycle){
      __unused (cycle);
      --perf_mem_pending_reads_;
    });
  }

#ifndef NDEBUG
  // dump device configuration
  std::cout << "CONFIGS:"
            << " num_threads=" << VX_CFG_NUM_THREADS
            << ", num_warps=" << VX_CFG_NUM_WARPS
            << ", num_cores=" << VX_CFG_NUM_CORES
            << ", num_clusters=" << VX_CFG_NUM_CLUSTERS
            << ", socket_size=" << VX_CFG_SOCKET_SIZE
            << ", local_mem_base=0x" << std::hex << VX_MEM_LMEM_BASE_ADDR << std::dec
            << ", num_barriers=" << VX_CFG_NUM_BARRIERS
            << std::endl;
#endif
  // reset the device
  this->reset();
}

ProcessorImpl::~ProcessorImpl() {
  // Written again at teardown, so the dirty lines the host's readback flushed
  // are counted.
  if (fgc::out_path() && fgc_runs_ != 0) {
    this->fgc_dump(fgc::out_path());
  }
  SimPlatform::instance().finalize();
}

void ProcessorImpl::attach_ram(RAM* ram) {
  ram_ = ram;
  memsim_->attach_ram(ram);
#ifdef VX_CFG_EXT_RTU_ENABLE
  rtu::raylog::attach_ram(ram);
#endif
}

void ProcessorImpl::flush_caches(uint32_t fence_op) {
  // Cache hierarchy is drained inside-out: issue all L1 flush_begin() calls
  // up-front so icache, dcache, and graphics caches flush in parallel, then
  // tick until all surfaces report flush_done().

  // L1 surfaces: dcache + icache + graphics caches.
  // Each walks, writing back and dropping its lines, under the fence rule.
  for (auto& cluster : clusters_) {
    cluster->dcache_flush_begin(fence_op);
    cluster->icache_flush_begin();
#ifdef VX_CFG_EXT_TEX_ENABLE
    cluster->tcache_flush_begin();
#endif
#ifdef VX_CFG_EXT_RASTER_ENABLE
    cluster->rcache_flush_begin();
#endif
#ifdef VX_CFG_EXT_OM_ENABLE
    cluster->ocache_flush_begin();
#endif
#ifdef VX_CFG_EXT_RTU_ENABLE
    cluster->rtcache_flush_begin();
#endif
  }
  while (true) {
    bool all_done = true;
    for (auto& cluster : clusters_) {
      if (!cluster->dcache_flush_done()) { all_done = false; break; }
      if (!cluster->icache_flush_done()) { all_done = false; break; }
#ifdef VX_CFG_EXT_TEX_ENABLE
      if (!cluster->tcache_flush_done()) { all_done = false; break; }
#endif
#ifdef VX_CFG_EXT_RASTER_ENABLE
      if (!cluster->rcache_flush_done()) { all_done = false; break; }
#endif
#ifdef VX_CFG_EXT_OM_ENABLE
      if (!cluster->ocache_flush_done()) { all_done = false; break; }
#endif
#ifdef VX_CFG_EXT_RTU_ENABLE
      if (!cluster->rtcache_flush_done()) { all_done = false; break; }
#endif
    }
    if (all_done && SimPlatform::instance().idle())
      break;
    SimPlatform::instance().tick();
  }

  // L2 caches.
  for (auto& cluster : clusters_) {
    cluster->l2_flush_begin(fence_op);
  }
  while (true) {
    bool all_done = true;
    for (auto& cluster : clusters_) {
      if (!cluster->l2_flush_done()) { all_done = false; break; }
    }
    if (all_done && SimPlatform::instance().idle())
      break;
    SimPlatform::instance().tick();
  }

  // L3 cache (single instance at processor level).
  l3cache_->flush_begin(fence_op);
  while (!l3cache_->flush_done() || !SimPlatform::instance().idle()) {
    SimPlatform::instance().tick();
  }
}

int ProcessorImpl::run() {
  if (fgc::out_path()) {
    this->fgc_load_tags();
  }
  this->launch_reset();
  fgc::clock().in_launch = true;
  kmu_->start();
  this->forward_delegated_launch();

  bool done;
  int exitcode = 0;
  do {
    SimPlatform::instance().tick();
    bool any_running = false;
    for (auto cluster : clusters_) {
      if (cluster->running()) {
        any_running = true;
      } else {
        exitcode |= cluster->get_exitcode();
      }
    }
#ifdef VX_CFG_VM_ENABLE
    // A walk in flight holds no channel packet while it waits on memory,
    // so quiescence must ask the device walker directly.
    if (dev_ptw_->busy()) {
      any_running = true;
    }
#endif
    // A page fault kills its accesses. Most warps drain on the kill
    // responses, but one on a path that owes no response (an instruction
    // fetch) would stall forever: end the launch as soon as a fault is
    // latched and the fabric is quiet, and let the host read the report.
    bool faulted = this->mmu_fault_pending();
    // Stop only when cores are idle AND the platform holds no undelivered
    // work: cache pipelines wrap a SimChannel inside TFifo, so cache-pipe
    // state (and any in-flight cache→memory writethrough) shows up in
    // idle(), as do launch-lane CTAs and barrier hops between domains.
    done = (!any_running || faulted) && SimPlatform::instance().idle();
    perf_mem_latency_ += perf_mem_pending_reads_;
  } while (!done);
  fgc::clock().in_launch = false;
  fgc_end_ = SimPlatform::instance().cycles();

  ++fgc_runs_;
  if (fgc::out_path()) {
    this->fgc_dump(fgc::out_path());
  }

  return exitcode;
}

// Tag 0 is everything untagged, tag 1 the thread stacks, then the ranges in
// the file VORTEX_FGC_TAGS names ("name base size" per line). Loaded before
// each launch, while nothing ticks.
void ProcessorImpl::fgc_load_tags() {
  constexpr uint64_t num_harts = uint64_t(VX_CFG_NUM_CLUSTERS) * NUM_SOCKETS * VX_CFG_SOCKET_SIZE
                               * VX_CFG_NUM_WARPS * VX_CFG_NUM_THREADS;
  constexpr uint64_t stack_size = num_harts << VX_MEM_STACK_LOG2_SIZE;
  auto& t = fgc::tags();
  t.clear();
  t.push_back({"untagged", 0, 0});
  t.push_back({"stack", uint64_t(VX_MEM_STACK_BASE_ADDR) - stack_size, stack_size});
  if (const char* path = std::getenv("VORTEX_FGC_TAGS")) {
    std::ifstream is(path);
    std::string name;
    uint64_t base, size;
    while (is >> name >> std::hex >> base >> size >> std::dec) {
      t.push_back({name, base, size});
    }
  }
}

static void fgc_flow(std::ostream& os, const fgc::Flow& f) {
  os << "[" << f.rd << ", " << f.wr << ", " << f.wr_bytes << ", " << f.amo << "]";
}

static void fgc_dump_mem(std::ostream& os, const char* level, const fgc::MemStats& m) {
  auto flow = [&](const fgc::Flow& f) { fgc_flow(os, f); };
  os << ",\n \"" << level << "\": {\"by_tag\": {";
  for (size_t t = 0; t < m.by_tag.size(); ++t) {
    os << (t ? ", " : "") << "\"" << fgc::tags().at(t).name << "\": {\"in\": ";
    flow(m.by_tag[t][fgc::IN]);
    os << ", \"out\": ";
    flow(m.by_tag[t][fgc::OUT]);
    os << "}";
  }
  os << "}, \"by_pc\": {";
  bool first = true;
  for (auto& [pc, f] : m.by_pc) {
    os << (first ? "" : ", ") << "\"0x" << std::hex << pc << std::dec << "\": {\"in\": ";
    flow(f[fgc::IN]);
    os << ", \"out\": ";
    flow(f[fgc::OUT]);
    os << "}";
    first = false;
  }
  os << "}}";
}

static void fgc_dump_pcs(std::ostream& os, const fgc::PcMap& pcs) {
  os << "{";
  bool first = true;
  for (auto& [pc, s] : pcs) {
    os << (first ? "" : ", ") << "\"0x" << std::hex << pc << std::dec << "\": ["
       << s.issue << ", " << s.lanes << ", " << s.scrb << ", " << s.head << ", "
       << s.fetch << ", " << s.wait << ", " << s.idle << ", " << s.commits << ", " << s.latency << ", "
       << s.disp << ", " << (s.issue ? int64_t(s.first) : -1) << ", " << (s.issue ? int64_t(s.last) : -1) << "]";
    first = false;
  }
  os << "}";
}

// every bank of one core's per-PC rows together
static fgc::PcMap fgc_pcs_total(const fgc::PcBanks& banks) {
  fgc::PcMap t;
  for (auto& b : banks) {
    for (auto& [pc, s] : b) {
      auto& d = t[pc];
      d.issue += s.issue; d.lanes += s.lanes; d.scrb += s.scrb; d.head += s.head;
      d.fetch += s.fetch; d.wait += s.wait; d.idle += s.idle; d.commits += s.commits;
      d.latency += s.latency; d.disp += s.disp;
      d.first = std::min(d.first, s.first);
      d.last = std::max(d.last, s.last);
    }
  }
  return t;
}

// Writes the counters of every run so far: the core perf counters and the
// per-PC rows of each core, then each memory level by tag and by PC, all
// phases together; then the same per phase bank, and the timeline.
void ProcessorImpl::fgc_dump(const char* path) const {
  std::ofstream os(path);
  if (!os) {
    std::cerr << "Error: cannot write " << path << std::endl;
    return;
  }
  constexpr uint32_t cores_per_cluster = NUM_SOCKETS * VX_CFG_SOCKET_SIZE;
  constexpr uint32_t num_cores = VX_CFG_NUM_CLUSTERS * cores_per_cluster;
  os << "{\"runs\": " << fgc_runs_
     << ", \"config\": {\"cores\": " << num_cores
     << ", \"warps\": " << VX_CFG_NUM_WARPS
     << ", \"threads\": " << VX_CFG_NUM_THREADS << "}"
     << ", \"mem\": {\"reads\": " << perf_mem_reads_
     << ", \"writes\": " << perf_mem_writes_
     << ", \"latency\": " << perf_mem_latency_ << "}"
     << ", \"pc_fields\": [\"issue\", \"lanes\", \"scrb\", \"head\", \"fetch\", \"wait\", \"idle\", \"commits\", \"latency\", \"disp\", \"first\", \"last\"]"
     << ", \"cores\": [";
  for (uint32_t c = 0; c < num_cores; ++c) {
    auto* core = clusters_.at(c / cores_per_cluster)->get_core(c % cores_per_cluster);
    auto& p = core->perf_stats();
    os << (c ? "," : "") << "\n {\"core\": " << c;
  #define FGC_OUT(name) os << ", \"" #name "\": " << p.name
    FGC_OUT(cycles); FGC_OUT(instrs); FGC_OUT(sched_idle);
    FGC_OUT(active_warps); FGC_OUT(stalled_warps);
    FGC_OUT(issued_warps); FGC_OUT(issued_threads);
    FGC_OUT(fetch_stalls); FGC_OUT(ibuf_stalls); FGC_OUT(scrb_stalls); FGC_OUT(opds_stalls);
    FGC_OUT(alu_stalls); FGC_OUT(fpu_stalls); FGC_OUT(lsu_stalls); FGC_OUT(sfu_stalls);
    FGC_OUT(branches); FGC_OUT(divergence);
    FGC_OUT(alu_instrs); FGC_OUT(fpu_instrs); FGC_OUT(lsu_instrs); FGC_OUT(sfu_instrs);
    FGC_OUT(ifetches); FGC_OUT(loads); FGC_OUT(stores);
    FGC_OUT(ifetch_latency); FGC_OUT(load_latency);
  #undef FGC_OUT
    os << ", \"warps\": [";
    for (int b = 0; b < fgc::NUM_BANKS; ++b) {
      os << (b ? ", " : "") << "[";
      auto& ws = core->fgc_warps()[b];
      for (size_t w = 0; w < ws.size(); ++w) {
        os << (w ? ", " : "") << "[";
        for (int i = 0; i < fgc::TL_NUM; ++i) {
          os << (i ? ", " : "") << ws[w][i];
        }
        os << "]";
      }
      os << "]";
    }
    os << "], \"msgs\": [";
    for (int b = 0; b < fgc::NUM_BANKS; ++b) {
      auto& m = core->fgc_msgs().bank[b];
      os << (b ? ", " : "") << "[" << m[0] << ", " << m[1] << "]";
    }
    os << "], \"pcs\": ";
    fgc_dump_pcs(os, fgc_pcs_total(core->fgc_pcs()));
    os << "}";
  }
  os << "]";
  // memory levels: L1 data caches (all sockets), L2 (all clusters), L3, DRAM
  Cache::PerfStats l1p, l2p;
  std::vector<const Socket*> seen;
  for (uint32_t c = 0; c < num_cores; ++c) {
    auto* socket = clusters_.at(c / cores_per_cluster)->get_core(c % cores_per_cluster)->socket();
    if (std::find(seen.begin(), seen.end(), socket) == seen.end()) {
      seen.push_back(socket);
      l1p += socket->perf_stats().dcache;
    }
  }
  for (auto& cluster : clusters_) {
    l2p += cluster->perf_stats().l2cache;
  }
  auto l3p = l3cache_->perf_stats();
  auto& l1 = l1p.fgc;
  auto& l2 = l2p.fgc;
  os << ",\n \"tags\": [";
  for (size_t t = 0; t < fgc::tags().size(); ++t) {
    auto& tag = fgc::tags().at(t);
    os << (t ? ", " : "") << "{\"name\": \"" << tag.name << "\", \"base\": " << tag.base << ", \"size\": " << tag.size << "}";
  }
  os << "], \"flow_fields\": [\"rd\", \"wr\", \"wr_bytes\", \"amo\"]";
  auto& l3 = l3p.fgc;
  auto dram = memsim_->perf_stats().fgc;
  // the caches' own totals, then contention per phase bank and hot atomic lines
  os << ",\n \"cache_fields\": [\"reads\", \"writes\", \"read_misses\", \"write_misses\", \"evictions\", \"bank_stalls\", \"mshr_stalls\", \"mem_latency\"], \"cache\": {";
  auto cache_perf = [&](const char* level, const Cache::PerfStats& p, bool first) {
    os << (first ? "" : ", ") << "\"" << level << "\": [" << p.reads << ", " << p.writes << ", " << p.read_misses << ", "
       << p.write_misses << ", " << p.evictions << ", " << p.bank_stalls << ", " << p.mshr_stalls << ", " << p.mem_latency << "]";
  };
  cache_perf("l1", l1p, true);
  cache_perf("l2", l2p, false);
  cache_perf("l3", l3p, false);
  os << ", \"dram_bank_stalls\": " << memsim_->perf_stats().bank_stalls << "}";
  os << ",\n \"stall_fields\": [\"mshr\", \"bank\", \"dram\"], \"stalls\": {";
  auto stalls = [&](const char* level, const fgc::MemBanks& m, bool first) {
    os << (first ? "" : ", ") << "\"" << level << "\": [";
    for (int b = 0; b < fgc::NUM_BANKS; ++b) {
      os << (b ? ", " : "") << "[";
      for (int i = 0; i < fgc::NUM_STALLS; ++i) {
        os << (i ? ", " : "") << m.stalls[b][i];
      }
      os << "]";
    }
    os << "]";
  };
  stalls("l1", l1, true);
  stalls("l2", l2, false);
  stalls("l3", l3, false);
  stalls("dram", dram, false);
  os << "},\n \"amo_lines\": {";
  auto amo_lines = [&](const char* level, const fgc::MemBanks& m, bool first) {
    std::vector<std::pair<uint64_t, uint64_t>> v(m.amo_lines.begin(), m.amo_lines.end());
    std::sort(v.begin(), v.end(), [](auto& x, auto& y) { return x.second != y.second ? x.second > y.second : x.first < y.first; });
    if (v.size() > 64) {
      v.resize(64);
    }
    os << (first ? "" : ", ") << "\"" << level << "\": [";
    for (size_t i = 0; i < v.size(); ++i) {
      os << (i ? ", " : "") << "[" << (v[i].first << 6) << ", " << v[i].second << "]";
    }
    os << "]";
  };
  amo_lines("l1", l1, true);
  amo_lines("l2", l2, false);
  amo_lines("l3", l3, false);
  amo_lines("dram", dram, false);
  os << "}";
  // sampled message stores of every core: kind (3 publish, 4 release), address, cycle
  os << ",\n \"msg_samples\": [";
  {
    bool first = true;
    for (uint32_t c = 0; c < num_cores; ++c) {
      auto* core = clusters_.at(c / cores_per_cluster)->get_core(c % cores_per_cluster);
      for (auto& e : core->fgc_msgs().sample) {
        os << (first ? "" : ", ") << "[" << e[0] << ", " << e[1] << ", " << e[2] << "]";
        first = false;
      }
    }
  }
  os << "]";
  fgc_dump_mem(os, "l1", l1.total());
  fgc_dump_mem(os, "l2", l2.total());
  fgc_dump_mem(os, "l3", l3.total());
  fgc_dump_mem(os, "dram", dram.total());
  // per phase bank
  auto& clk = fgc::clock();
  os << ",\n \"phase_names\": [\"start\", \"msg\", \"finish\", \"drain\", \"term\", \"host\"]"
     << ", \"phase_bounds\": [";
  for (size_t i = 0; i < clk.bounds.size(); ++i) {
    os << (i ? ", " : "") << clk.bounds[i];
  }
  os << "], \"launch_end\": " << fgc_end_
     << ",\n \"events\": [";
  for (uint32_t c = 0; c < num_cores; ++c) {
    auto* core = clusters_.at(c / cores_per_cluster)->get_core(c % cores_per_cluster);
    os << (c ? ", " : "") << "[";
    bool first = true;
    for (auto& [kind, cyc] : core->fgc_events()) {
      os << (first ? "" : ", ") << "[" << kind << ", " << cyc << "]";
      first = false;
    }
    os << "]";
  }
  os << "]"
     << ",\n \"phases\": [";
  for (int b = 0; b < fgc::NUM_BANKS; ++b) {
    os << (b ? "," : "") << "\n {\"cores\": [";
    for (uint32_t c = 0; c < num_cores; ++c) {
      auto* core = clusters_.at(c / cores_per_cluster)->get_core(c % cores_per_cluster);
      os << (c ? ", " : "");
      fgc_dump_pcs(os, core->fgc_pcs()[b]);
    }
    os << "]";
    fgc_dump_mem(os, "l1", l1.bank[b]);
    fgc_dump_mem(os, "l2", l2.bank[b]);
    fgc_dump_mem(os, "l3", l3.bank[b]);
    fgc_dump_mem(os, "dram", dram.bank[b]);
    os << "}";
  }
  os << "]";
  // timeline: warp-cycles by group x state summed over the cores, requests
  // arriving at each level by tag
  if (clk.window != 0) {
    os << ",\n \"timeline\": {\"window\": " << clk.window << ", \"groups\": " << clk.num_groups
       << ", \"states\": [\"issue\", \"scrb\", \"head\", \"fetch\", \"wait\", \"idle\"], \"warps\": [";
    fgc::TlCore sum;
    for (uint32_t c = 0; c < num_cores; ++c) {
      auto& t = clusters_.at(c / cores_per_cluster)->get_core(c % cores_per_cluster)->fgc_timeline();
      if (sum.size() < t.size()) {
        sum.resize(t.size());
      }
      for (size_t w = 0; w < t.size(); ++w) {
        sum[w].resize(clk.num_groups * fgc::TL_NUM);
        for (size_t i = 0; i < t[w].size(); ++i) {
          sum[w][i] += t[w][i];
        }
      }
    }
    for (size_t w = 0; w < sum.size(); ++w) {
      os << (w ? ", " : "") << "[";
      for (size_t i = 0; i < sum[w].size(); ++i) {
        os << (i ? ", " : "") << sum[w][i];
      }
      os << "]";
    }
    os << "]";
    auto mem_tl = [&](const char* level, const fgc::MemBanks& m) {
      os << ",\n  \"" << level << "\": [";
      for (size_t w = 0; w < m.tl.size(); ++w) {
        os << (w ? ", " : "") << "[";
        for (size_t t = 0; t < m.tl[w].size(); ++t) {
          os << (t ? ", " : "");
          fgc_flow(os, m.tl[w][t]);
        }
        os << "]";
      }
      os << "]";
    };
    os << ",\n  \"msgs\": [";
    {
      std::vector<std::array<uint64_t, 2>> msum;
      for (uint32_t c = 0; c < num_cores; ++c) {
        auto& t = clusters_.at(c / cores_per_cluster)->get_core(c % cores_per_cluster)->fgc_msgs().tl;
        if (msum.size() < t.size()) {
          msum.resize(t.size());
        }
        for (size_t w = 0; w < t.size(); ++w) {
          msum[w][0] += t[w][0];
          msum[w][1] += t[w][1];
        }
      }
      for (size_t w = 0; w < msum.size(); ++w) {
        os << (w ? ", " : "") << "[" << msum[w][0] << ", " << msum[w][1] << "]";
      }
    }
    os << "]";
    mem_tl("l1", l1);
    mem_tl("l2", l2);
    mem_tl("l3", l3);
    mem_tl("dram", dram);
    os << "}";
  }
  os << "}\n";
}

void ProcessorImpl::cp_mem_write(uint64_t addr, const void* src, uint64_t size, bool noalloc) {
  this->cp_mem_transfer(addr, static_cast<const uint8_t*>(src), nullptr, size, noalloc);
}

void ProcessorImpl::cp_mem_read(uint64_t addr, void* dst, uint64_t size) {
  this->cp_mem_transfer(addr, nullptr, static_cast<uint8_t*>(dst), size, false);
}

void ProcessorImpl::cp_mem_transfer(uint64_t addr, const uint8_t* src, uint8_t* dst, uint64_t size, bool noalloc) {
  __assert(cp_llc_port_, "no CP port on the last-level cache");
  if (!platform_reset_) {
    this->reset();
  }
  while (size != 0) {
    uint32_t offset = uint32_t(addr % CP_MEM_DATA_SIZE);
    uint32_t n = uint32_t(std::min<uint64_t>(size, CP_MEM_DATA_SIZE - offset));
    cp_llc_port_->push(addr - offset, src, dst, offset, n, noalloc);
    addr += n;
    size -= n;
    if (src) {
      src += n;
    }
    if (dst) {
      dst += n;
    }
  }
  while (!cp_llc_port_->idle()) {
    SimPlatform::instance().tick();
  }
}

void ProcessorImpl::launch_reset() {
  // The device resets once; a launch is not a device reset, so the caches keep
  // their lines and only the command processor's flushes drop them.
  if (!platform_reset_) {
    this->reset();
  }
  if (cp_llc_port_) {
    // The launch fence follows the CP's DMA writes, and the kernel starts once
    // the last-level cache has taken them. A write that missed still has its
    // line fill in flight, as on the hardware, so the memory side keeps its
    // state across the reset and the kernel meets those fills.
    if (cp_llc_port_->writes_pending()) {
      cp_llc_port_->fence();
    }
    while (!cp_llc_port_->idle()) {
      SimPlatform::instance().tick();
    }
  }
  SimPlatform::instance().reset_launch();
  // The perf_mem_* counters survive: the MPM counters run from device reset.
  is_cycle_initialized_ = false;
}

bool ProcessorImpl::mmu_fault_pending() const {
#ifdef VX_CFG_VM_ENABLE
  return dev_ptw_->fault_info().valid;
#else
  return false;
#endif
}

void ProcessorImpl::forward_delegated_launch() {
#ifdef VX_CFG_EXT_RASTER_ENABLE
  if (kmu_->launch_delegated()) {
    for (auto& cluster : clusters_) {
      cluster->raster_core()->frame_kick();
    }
  }
#endif
}

void ProcessorImpl::reset() {
  SimPlatform::instance().reset();
  platform_reset_ = true;
  // The perf_mem_* counters survive: the MPM counters run from device reset.
  perf_mem_pending_reads_ = 0;
  is_cycle_initialized_ = false;
}

bool ProcessorImpl::cycle() {
  // Lazy first-call init mirrors run()'s top-of-loop sequence so the
  // external driver doesn't need to choreograph reset + kmu start
  // separately. A reset clears is_cycle_initialized_ so a back-to-back
  // kernel launch re-dispatches.
  if (!is_cycle_initialized_) {
    this->launch_reset();
    kmu_->start();
    this->forward_delegated_launch();
    is_cycle_initialized_ = true;
  }
  SimPlatform::instance().tick();
  perf_mem_latency_ += perf_mem_pending_reads_;
  return this->any_running();
}

int ProcessorImpl::dcr_write(uint32_t addr, uint32_t value) {
  // KMU DCRs route to the KMU and are not broadcast to cores.
  bool is_kmu_dcr = (addr >= VX_DCR_KMU_STATE_BEGIN && addr < VX_DCR_KMU_STATE_END);
  if (is_kmu_dcr) {
    kmu_->dcr_write(addr, value);
    return 0;
  }
  if (addr == VX_DCR_BASE_CACHE_FLUSH) {
    // The flush itself runs on the per-core reads.
    flush_op_ = value & ((1u << VX_FENCE_OP_BITS) - 1);
    // a cache flush is ACQ|REL at device or system scope
    assert((flush_op_ | VX_FENCE_SYS) == (VX_FENCE_ACQ | VX_FENCE_REL | VX_FENCE_SYS));
    return 0;
  }
#ifdef VX_CFG_VM_ENABLE
  // Device SATP for the shared walker complex, assembled from two
  // 32-bit halves and fanned out to every cluster on the high write.
  if (addr == VX_DCR_MMU_SATP_LO) {
    mmu_satp_ = (mmu_satp_ & ~uint64_t(0xFFFFFFFF)) | value;
    return 0;
  }
  if (addr == VX_DCR_MMU_FAULT_INFO) {
    // Write-to-clear: the host drops the report once it has read it, so a
    // fault raised by one launch stays readable across the next one's reset.
    dev_ptw_->clear_fault();
    return 0;
  }
  if (addr == VX_DCR_MMU_SATP_HI) {
    mmu_satp_ = (mmu_satp_ & 0xFFFFFFFF) | ((uint64_t)value << 32);
    dev_ptw_->set_satp(mmu_satp_);
    for (auto& cluster : clusters_) {
      cluster->set_mmu_satp(mmu_satp_);
    }
    return 0;
  }
#endif
  for (auto& cluster : clusters_) {
    int ret = cluster->dcr_write(addr, value);
    if (ret != 0)
      return ret;
  }
  return 0;
}

int ProcessorImpl::dcr_read(uint32_t addr, uint32_t tag, uint32_t* value) {
  if (addr == VX_DCR_BASE_CACHE_FLUSH) {
    // After flush_caches() returns every dirty line of the flushed levels has
    // reached memsim_'s backing RAM; a device-scope flush leaves the shared
    // last-level cache in place.
    this->flush_caches(flush_op_);
    *value = 0;
    return 0;
  }
#ifdef VX_CFG_VM_ENABLE
  if (addr == VX_DCR_MMU_FAULT_VA
   || addr == VX_DCR_MMU_FAULT_VA_HI
   || addr == VX_DCR_MMU_FAULT_INFO) {
    // The device walker owns the (single) fault latch; it clears on
    // reset, so each launch starts with a clean report.
    *value = 0;
    const auto& f = dev_ptw_->fault_info();
    if (f.valid) {
      if (addr == VX_DCR_MMU_FAULT_INFO) {
        *value = VX_MMU_FAULT_VALID
               | (((uint32_t)f.access << VX_MMU_FAULT_ACCESS_SH) & VX_MMU_FAULT_ACCESS)
               | (f.amo ? VX_MMU_FAULT_AMO : 0u);
      } else if (addr == VX_DCR_MMU_FAULT_VA) {
        *value = (uint32_t)f.va;
      } else {
        *value = (uint32_t)(f.va >> 32);
      }
    }
    return 0;
  }
#endif
  for (auto& cluster : clusters_) {
    int ret = cluster->dcr_read(addr, tag, value);
    if (ret != 0)
      return ret;
  }
  return 0;
}

Core* ProcessorImpl::get_first_core() const {
  if (clusters_.empty()) return nullptr;
  return clusters_.at(0)->get_core(0);
}

bool ProcessorImpl::any_running() const {
  for (auto& cluster : clusters_) {
    if (cluster->running()) return true;
  }
  return !SimPlatform::instance().idle();
}

ProcessorImpl::PerfStats ProcessorImpl::perf_stats() const {
  ProcessorImpl::PerfStats perf;
  perf.mem_reads   = perf_mem_reads_;
  perf.mem_writes  = perf_mem_writes_;
  perf.mem_latency = perf_mem_latency_;
  perf.l3cache     = l3cache_->perf_stats();
  perf.memsim      = memsim_->perf_stats();
#ifdef VX_CFG_VM_ENABLE
  perf.ptw         = dev_ptw_->perf_stats();
#endif
  return perf;
}

///////////////////////////////////////////////////////////////////////////////

Processor::Processor()
  : impl_(new ProcessorImpl())
{}

Processor::~Processor() {
  delete impl_;
}

void Processor::attach_ram(RAM* mem) {
  impl_->attach_ram(mem);
}

void Processor::reset() {
  impl_->reset();
}

void Processor::cp_mem_write(uint64_t addr, const void* src, uint64_t size, bool noalloc) {
  impl_->cp_mem_write(addr, src, size, noalloc);
}

void Processor::cp_mem_read(uint64_t addr, void* dst, uint64_t size) {
  impl_->cp_mem_read(addr, dst, size);
}

bool Processor::cp_llc_client() const {
  return (CP_ON_L2 != 0) || (CP_ON_L3 != 0);
}

uint64_t Processor::cp_llc_size() const {
  return (CP_ON_L3 != 0) ? VX_CFG_L3_SIZE : VX_CFG_L2_SIZE;
}

void Processor::start_kmu() {
  impl_->kmu().start();
}

bool Processor::any_running() const {
  return impl_->any_running();
}

Core* Processor::get_first_core() const {
  return impl_->get_first_core();
}

int Processor::run() {
  try {
    return impl_->run();
  } catch (const std::exception& e) {
    std::cerr << "Error: exception: " << e.what() << std::endl;
    if (std::getenv("SIMX_BACKTRACE") != nullptr) {
      simx_print_backtrace();
    }
  } catch (...) {
    std::cerr << "Error: unknown exception." << std::endl;
    if (std::getenv("SIMX_BACKTRACE") != nullptr) {
      simx_print_backtrace();
    }
  }
  return -1;
}

bool Processor::cycle() {
  return impl_->cycle();
}

void Processor::set_mem_telemetry_hook(std::function<void(const MemReq&)> hook) {
  impl_->set_mem_telemetry_hook(std::move(hook));
}

int Processor::dcr_write(uint32_t addr, uint32_t value) {
  return impl_->dcr_write(addr, value);
}

int Processor::dcr_read(uint32_t addr, uint32_t tag, uint32_t* value) {
  return impl_->dcr_read(addr, tag, value);
}
