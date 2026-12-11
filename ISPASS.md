# ISPASS branch: a base Vortex for fine-grained communication studies

This branch is upstream Vortex (`ccf811e11`) with five additions. The first
three are in SimX, the fourth is software that runs on it, and the fifth is
the scripts of the study:

1. **Nine base machines** (`profiles/base_*.json`), from 1 to 16 cores.
2. **Per-PC counters.** Each warp-cycle is charged to one instruction and
   one state. Each memory request is counted at every level, by the
   instruction that issued it and by the buffer it touches. Every counter can
   be split by phase of the run (start-up, messaging, finishing, drain,
   termination) and over time, and the queues' messages and the memory
   contention are counted too.
3. **Two SimX bug fixes** that hang or abort large machines on upstream.
4. **An actor runtime and nine actor applications**: histogram, index gather,
   PageRank pull, PageRank push, topological sort, random permutation,
   transpose matrix, permute matrix and breadth-first search. The runtime has
   4 queue topologies, 3 sender granularities and 3 termination methods
   (36 designs), chosen at compile time. Compile-time and host options add the
   study's extra experiments: one-instruction bit counts, lanes per actor, a
   role split, skewed inputs and two L2 sizes (see
   [The extra studies](#the-extra-studies)).
5. **The study's scripts** (`ispass/`): building every design, running the
   sweeps, the extra experiments and the analysis.

Everything is off by default except in the `base_*` profiles, so upstream
behaviour is unchanged unless you opt in. The RTL is untouched and has not
been checked against these changes.

Details of the actor runtime and the applications:
[`tests/regression/fgc_common/README.md`](tests/regression/fgc_common/README.md).

## Quick start

```bash
# 1. build a 4-core machine (SimX only; a full `make` also needs Verilator)
mkdir build_b4c && cd build_b4c
../configure --xlen=64 --tooldir=$HOME/tools_v3 --profile=base_4c
make -s -j8 third_party software
make -s -j8 -C sim/simx
make -s -C sw/runtime/simx DESTDIR=$PWD/sw/runtime

# 2. build and run the actor histogram (default runtime configuration)
mkdir -p tests/regression/hs && cd tests/regression/hs
cp ../../../../tests/regression/fgc_hs/Makefile .
make -s fgc_hs kernel.vxbin
LD_LIBRARY_PATH=../../../sw/runtime VORTEX_DRIVER=simx \
  VORTEX_FGC_STATS=stats.json VORTEX_FGC_TAGS=tags.txt \
  ./fgc_hs -c1 -m16 -l16          # prints KERNEL: cycles=... and PASSED!

# 3. charge the counters to the tagged steps of the source
python3 ../../../../tests/regression/fgc_common/fgc_map.py stats.json kernel.elf
```

`-c0` runs the same problem without actors (a plain atomic or gather kernel),
so every actor run has a reference on the same machine.

## Reproducing a result

A run of the study is fixed by five settings. With all five as below, a run
gives exactly the study's cycles (`KERNEL: cycles=`); SimX is deterministic,
and the counter variables do not change the cycles.

1. **rv64:** configure with `--xlen=64`.
2. **The machine's profile:**

   | Machine (cores x warps x threads) | Profile | Group |
   |---|---|---|
   | 1 x 4 x 4 | `base_1c` | main |
   | 1 x 4 x 16 | `base_1c16t` | main |
   | 4 x 4 x 16 | `base_4c` | main |
   | 4 x 4 x 4 | `base_4c4t` | sensitivity |
   | 1 x 16 x 4 | `base_1c16w4t` | sensitivity |
   | 1 x 16 x 16 | `base_1c16w16t` | sensitivity |
   | 4 x 16 x 4 | `base_4c16w4t` | sensitivity |

3. **The kernel load address:** the default (4 GB) on the main machines;
   `STARTUP_ADDR=0x200000000` (8 GB) on the sensitivity machines, and for
   random permutation with SPSC and thread senders at `-l4096` on
   4 x 4 x 16. Pass it to `make` when building the kernel.
4. **The design:** `FGC_TOPO`, `FGC_SENDER` and `FGC_TERM` when building the
   kernel. The study names a design `o<T>s<S>e<E>`, e.g. `o1s0e1` is
   `FGC_TOPO=1 FGC_SENDER=0 FGC_TERM=1`.
5. **The options:** `-c1` and the input size below. Ring slots (`-q 32`),
   receive batch (`-r 8`) and termination period (`-t 16`) stay at their
   defaults.

   | Application | Small | Mid | Large | With |
   |---|---|---|---|---|
   | histogram, index gather | `-m16` | `-m256` | `-m4096` | `-l16` |
   | PageRank pull, PageRank push | `-l4` | `-l16` | `-l64` | `-z8 -i3` |
   | random permutation | `-l16` | `-l256` | `-l4096` | |
   | topological sort | `-l4` | `-l16` | `-l256` | `-z4` |
   | transpose matrix, permute matrix, BFS | `-l4` | `-l16` | `-l64` | `-z8` |

Example: histogram, design `o1s0e1`, small input, on 1 x 4 x 4.

```bash
mkdir build_b1c64 && cd build_b1c64
../configure --xlen=64 --tooldir=$HOME/tools_v3 --profile=base_1c
make -s -j8 third_party software
make -s -j8 -C sim/simx
make -s -C sw/runtime/simx DESTDIR=$PWD/sw/runtime
mkdir -p tests/regression/s1_fgc_hs_o1s0e1 && cd tests/regression/s1_fgc_hs_o1s0e1
cp ../../../../tests/regression/fgc_hs/Makefile .
make -s fgc_hs kernel.vxbin FGC_TOPO=1 FGC_SENDER=0 FGC_TERM=1
# on a sensitivity machine, add STARTUP_ADDR=0x200000000 to the line above
LD_LIBRARY_PATH=../../../sw/runtime VORTEX_DRIVER=simx ./fgc_hs -c1 -m16 -l16
# KERNEL: cycles=110469, as in the study
```

## The extra studies

Each study changes one thing against the sweep. Every option below is off by
default, and with all of them off the kernels are byte-identical to the
sweep's.

| Study | Machine | How to build or run it |
|---|---|---|
| One-instruction bit counts | 4 x 4 x 16 | kernel `FGC_HW_BITS=1`: warp claims count bits with one `ctz` or `cpop` (Zbb) instead of the compiler's software sequence. The build stays `rv64imafd`; SimX decodes `clz`, `ctz`, `cpop` and their W forms for this study. |
| Lanes per actor | 4 x 4 x 16 | kernel `FGC_LG_LANES=g`: an actor is `2^g` lanes with one queue. Kernel `FGC_LG_APL=a`: a lane runs `2^a` actors in turn. MPSC-actor, thread senders and T1 (`o1s0e1`) only. |
| Role split | 4 x 4 x 16 | kernel `FGC_ROLE=1`, `2` or `3`: an actor is two lanes, one sending and one receiving, in one warp, in two warps of a core, or on two cores. `o1s0e1` only, without the two knobs above. |
| Skewed inputs | 1 x 4 x 16, 4 x 4 x 16 | host `-a <alpha>`: Zipf(alpha) keys for histogram and index gather, and Zipf darts per actor for random permutation (needs kernel `FGC_KEYS=1`). Host `-g a:b:c`: an R-MAT graph with the same expected nonzeros for the six graph applications (Graph500 uses `0.57:0.19:0.19`). Generators: `tests/regression/fgc_common/fgc_skew.h`. `ispass/tools/skew_imb.cpp` prints each input's actor-level imbalance. |
| L2 capacity | 1 x 4 x 16, 4 x 4 x 16 | profiles `base_1c16t_l2s256k` (256 KB) and `base_4c_l2s4m` (4 MB): each machine gets the other's L2 per actor, at the same L2 latency. They run the sweep's kernels unchanged. |

For example, histogram with one-instruction bit counts and warp senders:

```bash
make -s fgc_hs kernel.vxbin FGC_DEFS="-DFGC_TOPO=1 -DFGC_SENDER=1 -DFGC_TERM=1 -DFGC_HW_BITS=1"
```

## Applications

Three applications for each communication motif:

| Motif | Applications | Messages |
|---|---|---|
| Move updates to data (fire-and-forget) | histogram (`fgc_hs`), PageRank push (`fgc_ps`), transpose matrix (`fgc_tm`) | one-way; the owner applies the update |
| Move fetches to data (active fetch) | index gather (`fgc_ig`), PageRank pull (`fgc_pl`), permute matrix (`fgc_pm`) | request and response; the owner's state is unchanged |
| Move continuations to data (stateful expansion) | random permutation (`fgc_rp`), topological sort (`fgc_ts`), breadth-first search (`fgc_bf`) | a message changes the owner's state, which produces more messages |

Each application checks its result on the host and has a non-actor version
(`-c0`). Options and sizes are in
[`tests/regression/fgc_common/README.md`](tests/regression/fgc_common/README.md).

## Base machines

| Profile | Cores x warps x threads | Actors | In the study |
|---|---|---|---|
| `base_1c` | 1 x 4 x 4 | 16 | main |
| `base_1c16t` | 1 x 4 x 16 | 64 | main |
| `base_4c` | 4 x 4 x 16 | 256 | main |
| `base_4c4t` | 4 x 4 x 4 | 64 | sensitivity |
| `base_1c16w4t` | 1 x 16 x 4 | 64 | sensitivity |
| `base_1c16w16t` | 1 x 16 x 16 | 256 | sensitivity |
| `base_4c16w4t` | 4 x 16 x 4 | 256 | sensitivity |
| `base_16c` | 16 x 4 x 16 | 1024 | no |
| `base_16c32t` | 16 x 16 x 32 | 8192 | no |

The study builds every machine for rv64 (`--xlen=64`).

Each profile uses the stock `VX_config.toml` core, caches and memory, plus:

- the L2 on (more than one core needs it, or atomics lose updates);
- atomics with compare-and-swap (A + Zacas);
- the divergent indirect-call split on;
- a 10M-cycle stall watchdog.

Every profile builds for rv32 and rv64 (`--xlen=64`).

For another shape, copy a profile and change `VX_CFG_NUM_CORES` (under
`chip`) or `VX_CFG_NUM_WARPS` / `VX_CFG_NUM_THREADS` (under `core`). After
any profile change, rebuild the tree from scratch with `rm -rf`, because an
in-place reconfigure leaves stale objects. `third_party` is built inside the
source tree and shared by every build tree, so build it from one tree before
building several trees in parallel.

## Where things are

| Path | What |
|---|---|
| `sim/simx/fgc_stats.h` | counter definitions (per-PC states, memory flows, address tags) |
| `sim/simx/processor.cpp` | `fgc_dump`: writes the counter JSON |
| `sim/simx/mem/memory.cpp`, `mem/cache.cpp` | the two bug fixes |
| `sim/simx/decode.cpp`, `alu_unit.cpp` | the Zbb bit counts of the bit-count study |
| `profiles/base_*.json` | the base machines, and the two L2-study profiles (`*_l2s*`) |
| `tests/regression/fgc_common/` | actor runtime (`fgc_actor.h`), host helpers, graph generator, skewed-input generators (`fgc_skew.h`), `fgc_map.py`, README |
| `tests/regression/fgc_{hs,ig,pl,ps,ts,rp,tm,pm,bf}` | the nine applications |
| `tests/regression/simt_div` | divergence patterns (see below) |
| `tests/regression/fgc_pcmap`, `fgc_memmap` | known-answer tests for the counters |
| `ispass/` | the study's scripts (see [The study's scripts](#the-studys-scripts)) |

## Counters

Set `VORTEX_FGC_STATS=<file>` and SimX writes JSON at the end of each run.
The JSON accumulates over all runs in the process. Without the variable the
counters are off and cost nothing.

**Per core, per PC** (`cores[i].pcs`, fields listed in `pc_fields`). Each
cycle, every active warp is charged to exactly one PC and one state, so the
states of a core sum to its warp-cycles.

| Field | Meaning |
|---|---|
| `issue` | warp-cycles issuing this PC (= uops issued) |
| `lanes` | active lanes summed over those uops; `lanes / issue` is the SIMT efficiency of the instruction |
| `scrb` | at the head of the warp, blocked on the scoreboard (waiting for an operand, usually a load) |
| `head` | at the head, blocked on anything else (a full unit queue, a barrier) |
| `fetch` | fetching this PC |
| `wait` | fetch held by this PC until it resolves: a branch or jump, a warp-control instruction (`tmc`, `split`/`join`, `wspawn`, barrier, `wsync`) or a system instruction |
| `idle` | ready to fetch this PC but not picked by the scheduler |
| `commits`, `latency` | uops committed, and their issue-to-commit cycles |
| `disp` | cycles a collected uop waited for its unit's queue |

Each core also reports the stock perf counters, among them `branches` and
`divergence`.

**Memory** (`l1`, `l2`, `l3`, `dram`). Each level counts what arrives from
above (`in`) and what it sends below (`out`) as `[rd, wr, wr_bytes, amo]`.
It counts them two ways:

- **`by_pc`**: by the load or store that caused them. The PC travels with
  the request down to the fills it causes; write-backs carry PC 0.
- **`by_tag`**: by buffer. Tag 0 is everything untagged and tag 1 is the
  thread stacks. With `VORTEX_FGC_TAGS=<file>`, the host writes one
  `name base size` line per buffer before launch (`fgc::Buffers::write_tags`
  in `fgc_host.h`), and SimX names the rest of the tags from that file.

What each memory level sees:

- `l1` is the data caches only. Instruction fetches reach the L2 without
  passing through `l1`.
- Host uploads and readbacks pass through the L2 with PC 0. Leave out PC 0
  to see the kernel's own traffic.
- Uncached (IO) requests bypass the caches, so they appear only at `dram`.
- `l3` stays zero unless the profile turns the L3 on.

**From PCs to source.** `fgc_map.py stats.json kernel.elf [--lines]
[--cores]` charges every PC to a step tagged in the source with comments.
The code itself has no markers.

- `// @step <name>`: the lines from here on belong to step `<name>`.
- `// @step end`: the lines from here on belong to no step; they take the
  step of their caller.
- `// @event <name>`: counts how often that line ran. Put it inside the
  branch you want to count.

The runtime is already tagged (`claim`, `publish`, `recv`, `process`, `term`,
`done`), and so are the applications. Kernels build with
`-gline-tables-only -gdwarf-4`, which adds line tables and leaves the code
unchanged.

**Phases, timeline, messages and contention.** These need a few more
variables. `ispass/tools/fgc_phase_run.sh` sets all of them; the comment at the
top of `sim/simx/fgc_stats.h` has the details.

| Variable | What it adds |
|---|---|
| `VORTEX_FGC_PHASES="t1 t2 t3 t4"` | every counter split into start-up, messaging, finishing, drain and termination (`phases`, `phase_bounds`), plus a bank for host work outside launches |
| `VORTEX_FGC_EVENTS=<file>` | the cycle of every issue of the listed PCs (`events`), e.g. each actor's `done` |
| `VORTEX_FGC_TIMELINE=<cycles>` | per window: warp-cycles by PC group and state, and requests by buffer at each memory level (`timeline`) |
| `VORTEX_FGC_PCGROUPS=<file>` | the PC groups of the timeline (e.g. one per runtime step) |
| `VORTEX_FGC_MSGSAMPLE=<n>` | messages published and released per phase and window (`msgs`), and for 1 in `n` slot lines (default 16) the cycle of each publish and release (`msg_samples`), giving the time a message waits in its queue |

Each cache also reports, per phase, cycles held on a full MSHR and requests
that lost a bank port (`stalls`), and the memory reports cycles waiting for a
DRAM channel. Atomics are counted per cache line at every level
(`amo_lines`), to find hot lines.

The phase boundaries come from a first run (`ispass/tools/fgc_phase.py
bounds`); SimX is deterministic, so the second run repeats the first cycle for
cycle, and `fgc_phase_run.sh` checks that it does.

## Starting points

**Branch divergence.**

- `lanes / issue` per PC, summed by step, shows where the warps lose lanes.
- `tests/regression/simt_div` has known patterns (`-m <mode>`):

  | Mode | Pattern |
  |---|---|
  | 0 | divergent indirect call |
  | 1 | per-lane while-loop exits |
  | 2 | loop on a per-lane done flag |
  | 3 | endless loop with an early break |
  | 4 | an actor-style drain loop |
  | 6 | uniform indirect call |
  | 8 | divergent jump table |
  | 9 | divergent tail call |

- The compiler emits no split/join around a divergent indirect call.
  `VX_CFG_ICALL_SPLIT_ENABLE` (on in `base_*`) splits it in SimX. Turn it
  off to see the failure.

**Queue overflow.**

- Every receiver queue is a ring. `-q` sets the slots per consumer actor
  (default 32), and `FGC_TOPO` sets how many senders share a ring.
- A sender always gets a ticket (`claim`). It writes the message only when
  that ticket's slot is free (`publish`). While the ring is full, the message
  waits in the sender's out-slot, a new `send` on that mailbox fails, and the
  actor processes its own mail before it retries. A full ring therefore
  shows up as repeated `publish` attempts and cycles in `recv`.
- To count the retries directly, add an `// @event` line on the
  `return false` path of `publish` in `fgc_actor.h`.

## Bug fixes

Both bugs reproduce on unmodified upstream `ccf811e11`.

1. **Uncached atomics hang** (`sim/simx/mem/memory.cpp`).
   - Cause: an atomic to an IO address bypasses every cache and reaches
     memory. Memory treated it as a write: it stored the raw operand and
     sent no response, so the warp's fence never released.
   - Where it shows: `printf` on 16 cores, once the print ring is full
     (`vx_putchar` counts lost characters with an `amoadd`).
   - Fix: memory now runs the atomic itself, with the LLC's semantics and
     its own LR/SC reservations, and answers like a read.
2. **MSHR overflow** (`sim/simx/mem/cache.cpp`, `assert(!mshr_.full())`).
   - Cause: a replay leaving the MSHR freed its slot, and admission gave the
     slot to a new request. If the replay's sector had been evicted
     meanwhile, the replay re-entered as a fresh miss into a full MSHR.
   - Where it shows: `lazy_fetch` and `dogfood` at 16 x 16 x 32, and the
     actor applications at 16 cores.
   - Fix: replays in the pipe keep their slot until they leave it.

## Validation

**The extra studies.**

- Rebuilt from this branch, the 913 distinct kernels of the sweep and the
  extra studies are byte-identical to the ones that ran (sweep designs at both
  load addresses, bit counts, lanes per actor, role split, skewed inputs).
- With this branch's SimX, the sweep's small runs (all 9 applications, two
  designs each, on 1 x 4 x 4) and the bit-count, lanes, role-split and
  skewed-input check runs give the studies' cycles exactly and pass their host
  checks.

**This version (the 9-application study).**

- Built from this branch: `base_1c` and `base_4c` (rv64), and all 9
  applications x 36 designs on `base_1c` (333 kernels, no failures).
- With the default load address, every kernel checked is byte-identical to
  the one the sweep ran (one design of each of the 9 applications), and a
  branch run gives the sweep's cycles exactly.
- At the smallest input, the 151 runs completed on `base_1c` (histogram,
  index gather, PageRank pull and push, random permutation) all pass their
  host check.
- The sweep itself checks every run on the host, and runs each one twice
  (`fgc_phase_run.sh`), the second time with the phase and timeline
  counters; the two must give the same cycles.

**The first version (6 applications, 11-24).** All runs below were built from
this branch, and all pass.

- **Applications.** On every base machine (rv32, plus `base_16c` on rv64),
  the six applications run in the default runtime configuration, both the
  actor version (`-c1`) and the non-actor reference (`-c0`). On `base_1c`
  they also run in all 12 runtime configurations. After the last runtime
  change, every SPSC configuration ran again on `base_4c`. Each run checks
  its result on the host.
- **Upstream regression suite.** On `base_1c`, every test in
  `tests/regression` passes except `probe`, a debug tool, and `spin`, an
  intentional livelock. The other machines passed the same suite on the tree
  this branch was cut from.
- **Counters,** on every base machine:
  - `fgc_pcmap`'s event counts are exact.
  - `fgc_memmap`'s bytes, line fills and atomics per buffer are exact, at
    the L1 and the L2.
  - Each core's per-PC states sum to the stock perf counters: states to
    active warp-cycles, issued uops to `issued_warps`, lanes to
    `issued_threads`, and commits to `instrs`.
  - At every memory level, the per-buffer totals equal the per-PC totals.
  - Every kernel store carries its PC below the L1.

## Known limits

- **SPSC queues and T0 termination grow as N^2.** This is a property of
  those designs, not a defect.
  - SPSC keeps one ring per (sender, receiver) pair. With thread senders,
    16 x 16 x 32 needs 8192 x 8192 rings, which do not fit in device memory.
  - With CTA senders there is one ring per (core, receiver) pair. Every
    receiver polls one ring from each core, and once the rings outgrow the L2,
    every empty poll is a DRAM read.
  - The counters show this on 16 cores, where 91% of warp-cycles are in
    `recv`, waiting on those reads. At 16 x 16 x 32, even the smallest inputs
    take 25M to 40M cycles (histogram and PageRank push), against 0.8M with
    the default queue.
- **Device memory.** On rv64 SimX has 32 GB of device memory (sparse, so
  only what is touched costs host memory).
- **Kernel load address.** On rv64 kernels load at 4 GB by default
  (`STARTUP_ADDR` in `tests/regression/common.mk`), as in the main sweep
  (1 x 4 x 4, 1 x 4 x 16, 4 x 4 x 16). The four sensitivity machines, and the
  random permutation SPSC thread-sender runs at the largest size on
  4 x 4 x 16, were built with `make STARTUP_ADDR=0x200000000` (8 GB), where the
  heap stays in one range. The address moves data between cache sets, so the
  same run at the other address differs by up to about 0.6% in cycles.
- **Some upstream tests need other sizes on big machines.** These are limits
  of the tests' own design, not of the machine or SimX.
  - `ldst_order` and `raw_order` split their buffer into one group per warp.
    From 16 cores up, the default 1024 words leave warps with nothing to
    test, so pass `-n65536`.
  - `wsync` steps through a 1024-line buffer that wraps at iteration 128,
    so pass `-i127`.
  - At 16 x 16 x 32, `amo`, `sort` and `diverge` pass at their default sizes
    but take hours to a day. Use `-n2` for `amo` and `-n4` for the other
    two.

## The study's scripts

`ispass/` holds the scripts of the study as they were run. They use the
absolute paths of the machine they ran on (`/home/mitul/hparch-actor/...`);
change `V` and `R` at the top of each to your source tree and results folder.

| Path | What |
|---|---|
| `ispass/tools/fgc_phase_run.sh` | one run in two passes: pass 1 finds the phase boundaries, pass 2 repeats it with every counter per phase and a timeline of about 500 windows; the two must agree on cycles |
| `ispass/tools/fgc_phase.py` | the events and PC groups of a kernel (`prep`) and the phase boundaries of a run (`bounds`) |
| `ispass/tools/fgc_map.py`, `fgc_study.py` | PCs to source steps; one row per run and the report |
| `ispass/sweep/build1.sh` | builds one design: `<tree> <app> <topology> <sender> <termination>` into `<tree>/tests/regression/s1_<app>_o<T>s<S>e<E>` |
| `ispass/sweep/one.sh`, `jobs*.txt` | one sweep job (`tree\|app\|design\|label\|options`), and the job lists |
| `ispass/sweep/sched*.sh`, `watch.sh` | memory-aware launchers and the watcher |
| `ispass/sweep/newapps/` | build and validation of transpose matrix, permute matrix and BFS |
| `ispass/xexp/` | the extra experiments (X1 to X5, see its README): termination period, receive batch, stage size, stack size |
| `ispass/analysis/` | figures and numbers from the collected runs |

**The sweep.** 9 applications x 36 designs x 3 input sizes, on the 3 main
machines and the 4 sensitivity machines. A design is `o<T>s<S>e<E>`:
topology T (0 SPSC, 1 MPSC-actor, 2 MPSC-warp, 3 MPSC-CTA), sender S
(0 thread, 1 warp, 2 CTA) and termination E (0 T0, 1 T1, 2 T2). The sizes
are in `jobs.txt` and `jobs_new.txt`, for example histogram `-m16`, `-m256`,
`-m4096` updates per actor with `-l16`.

## Running many simulations

`make run-simx` in one tree races on the runtime stamp. Build each test
once, then launch the binary directly; many can then run in parallel from
one tree:

```bash
LD_LIBRARY_PATH=<tree>/sw/runtime VORTEX_DRIVER=simx ./<test> <options>
```

Do not run an upstream test that sets `CONFIGS` in a shared tree, because
`run-simx` rebuilds the tree's SimX with them.

`VORTEX_CP_POLL_TIMEOUT_S` can fire on slow but correct runs when the host is
loaded. Set it generously.
