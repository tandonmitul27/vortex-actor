# Receive-policy study

An actor both sends messages and processes the messages sent to it. This study asks **when an
actor should process its mail relative to its own sends**, and measures four answers in the actor
runtime of this branch (`tests/regression/fgc_common/fgc_actor.h`).

## The four policies

Each pass of the actor loop (`Actor::run`) publishes the message the main body staged last pass
(one per mailbox), lets the main body stage its next one, and then may receive. The build option
`FGC_RECV_POLICY` decides whether a pass receives and how much:

| Value | Name | A pass receives | Effect |
|---|---|---|---|
| 0 | **interleave** (default, the sweep's runtime) | up to R messages per mailbox (`-r`, default 8), every pass | sending and receiving alternate in small steps |
| 1 | **drain** | until the mailbox is empty, every pass | mail is always handled at once, at the cost of a full poll after every send |
| 2 | **block** | only when the actor cannot send (the receiver's queue is full, or replies wait in a handler's out-FIFO) or has nothing left to send | an actor sends as much as it can first; with a ring large enough for all its messages it sends everything and then receives |
| 3 | **block_warp** | as **block**, but the lanes of a warp decide together: the whole warp receives when any lane would | an owner keeps serving requests while any lane of its warp is blocked |

Lanes run in lockstep, so a lane that skips the receive waits for those that take it. A receiver
group (MPSC-warp, MPSC-CTA) receives collectively, so under **block** its members already decide
together, and **block_warp** builds the same kernel there. **block** cannot deadlock: an actor that
skips a receive has just sent, its main body has finitely many messages, and a blocked actor always
receives. All four policies passed every host check, including a 2-slot ring as a stress test.

Only the plain actor loop supports a policy other than 0 (no `FGC_LG_LANES`, `FGC_LG_APL` or
`FGC_ROLE`). With the default, kernels and host programs are byte-identical to the sweep's.

### The default

The default is **interleave** (`FGC_RECV_POLICY=0`, nothing to pass), with R = 8 messages per
mailbox per pass (`-r 8`), a 32-slot ring (`-q 32`) and an 8-message out-FIFO per mailbox
(`FGC_OUT=8`). Every result in `ISPASS.md` and the sweep was measured with it. A build with another
policy says so in its description line (`recv_policy=drain`, `block` or `block_warp`); the
default's line is unchanged.

## Running it

Build trees as in `ISPASS.md` (here `build_b1c64` = 1x4x4 and `build_b1c16t64` = 1x4x16, rv64).

| Script | What |
|---|---|
| `build.sh "<tree> <app> <o> <s> <e> <policy>"` | builds one design into `<tree>/tests/regression/rp_<app>_o<o>s<s>e<e>_p<policy>` |
| `gen_jobs.sh` | writes the job lists into the current folder (`jobs_full.txt`: 3,240 runs of policies 0-2; `jobs_cwarp.txt`: 540 runs of policy 3) |
| `launch.sh <jobs>...` | runs job lists detached from the terminal (survives logout), 24 at a time (`P=`) |
| `status.sh [jobs]` | progress |
| `stop.sh <pgid>` | stops a runner and its simulations (each simulation has a process group of its own) |
| `one.sh` | one run (used by the runner); skips runs already done, so a list can be relaunched |
| `collect.py` | `runs.csv` (one row per run) and `compare.csv` (the four policies side by side) |

Results go to `$R` (default `~/ispass_results/recvpol`). A run is
`tree|app|design|policy|<size>_q<ring>|options`; rings are slots per receiver (`-q`, split over
the senders under SPSC, at least one per pair); sizes are `ISPASS.md`'s small, mid and large.

```bash
cd ~/ispass_results/recvpol
~/ispass/ispass/recvpol/gen_jobs.sh
P=32 ~/ispass/ispass/recvpol/launch.sh jobs_full.txt jobs_cwarp.txt
~/ispass/ispass/recvpol/status.sh jobs_full.txt
python3 ~/ispass/ispass/recvpol/collect.py
```

## The runs (2026-12-12 to 2026-12-14)

3,924 runs, every one passing its host check (`PASSED`). They are listed one per line in
`runs.txt` and `runs.csv` of the results folder.

A copy of the results is kept in [`results/`](results/) next to this file: `runs.txt` and
`runs.csv` (every run), `compare.csv` (the four policies side by side, one row per configuration),
`counters.csv` (the counter runs) and the job lists. The full simulator log of each run and the
raw counters are only in the results folder.

| Set | Job list | Machines | Apps | Designs | Policies | Rings (`-q`) | Inputs | Runs |
|---|---|---|---|---|---|---|---|---|
| Main | `jobs_full.txt` | 1x4x4, 1x4x16 | all 9 | o0, o1, o2, o3 | interleave, drain, block | 4, 8, 32, 256, 1024 | small, mid, large | 3,240 |
| block_warp | `jobs_cwarp.txt` | 1x4x4, 1x4x16 | all 9 | o0, o1 | block_warp | 4, 8, 32, 256, 1024 | small, mid, large | 540 |
| Stress check | `jobs_check.txt` | 1x4x4 | all 9 | o0, o1, o2, o3 | interleave, drain, block | 2 | small | 108 |
| Stress check | `jobs_check_p3.txt` | 1x4x4, 1x4x16 | all 9 | o0, o1 | block_warp | 2 | small | 36 |
| Counters | `jobs_counters.txt` | 1x4x16 | hs, ig, rp | o0, o1 | all 4 | 32, 256, 1024 | mid, large | 19 (repeats) |

The other job lists in the folder (`jobs_main`, `jobs_probe`, `jobs_warp`, the 32-slot half of
`jobs_check*`) are subsets of the first two sets, run first. The runner skipped any run it had
already done, so each run was counted once. The 19 counter runs repeat runs of the main sets with
SimX's counters on.

**Held fixed in every run:** one cluster (`-c1`), thread senders (`s0`), global-counter termination
(`e1`, every 16 idle passes, `-t 16`), R = 8 (`-r 8`), out-FIFO 8, toolchain v3.0.2 (rv64), SimX at
this branch's head. The designs are therefore `o0s0e1` (SPSC), `o1s0e1` (MPSC-actor), `o2s0e1`
(MPSC-warp) and `o3s0e1` (MPSC-CTA).

**Machines:** `base_1c` = 1x4x4 (1 core, 4 warps, 4 threads: 16 actors; tree `build_b1c64`) and
`base_1c16t` = 1x4x16 (16 threads: 64 actors; tree `build_b1c16t64`). Two more 64-actor machines,
1x16x4 and 4x4x4, were built and pass their checks, but they were left out because they would
have multiplied the run time by about 5.

**Inputs** (`ISPASS.md`'s three sizes):

| App | Motif | small | mid | large |
|---|---|---|---|---|
| histogram (`fgc_hs`) | update | `-m16 -l16` | `-m256 -l16` | `-m4096 -l16` |
| PageRank push (`fgc_ps`) | update | `-l4 -z8 -i3` | `-l16 -z8 -i3` | `-l64 -z8 -i3` |
| transpose matrix (`fgc_tm`) | update | `-l4 -z8` | `-l16 -z8` | `-l64 -z8` |
| index gather (`fgc_ig`) | fetch | `-m16 -l16` | `-m256 -l16` | `-m4096 -l16` |
| PageRank pull (`fgc_pl`) | fetch | `-l4 -z8 -i3` | `-l16 -z8 -i3` | `-l64 -z8 -i3` |
| permute matrix (`fgc_pm`) | fetch | `-l4 -z8` | `-l16 -z8` | `-l64 -z8` |
| random permutation (`fgc_rp`) | continuation | `-l16` | `-l256` | `-l4096` |
| topological sort (`fgc_ts`) | continuation | `-l4 -z4` | `-l16 -z4` | `-l256 -z4` |
| BFS (`fgc_bf`) | continuation | `-l4 -z8` | `-l16 -z8` | `-l64 -z8` |

**Rings:** `-q` is slots per receiving actor. Under SPSC it is split over the actor's senders (one
per actor), with at least one slot per pair. So under SPSC, 4 and 8 slots both mean 1 slot per
pair, and 32 means 2 per pair on 1x4x4 and 1 per pair on 1x4x16. Their results are identical
wherever they mean the same ring.

**block_warp on MPSC-warp and MPSC-CTA:** not run. There the receivers already decide as a group,
so block_warp builds kernels byte-identical to block (checked for all 36), and the tables use
block's cycles for those cells.

## Results (2026-12-14)

1,080 configurations (2 machines x 9 apps x 4 topologies x 5 rings x 3 inputs), each run under
every policy. Cycles relative to **interleave**, geometric mean:

| Policy | All configurations | SPSC and MPSC-actor |
|---|---|---|
| drain | 1.46 (never the fastest) | 1.48 |
| block | 1.32 (0.19-7.79) | 1.55 |
| block_warp | 0.91 | 0.74, faster in 428 of 540 |

- **drain** is slower everywhere: every send pays a poll of the mailbox, under SPSC a poll of
  every sender's queue.
- **block** depends on the ring. When the ring holds a receiver's messages it rarely blocks and
  can beat interleave (up to 5.4x under SPSC); with small rings it is slow, worst for
  request-reply traffic (index gather, PageRank pull, permute matrix: up to 7.8x), because an
  owner that can still send stops serving requests and its requesters wait for replies.
- **block_warp** removes that: it is about twice as fast as drain or block on SPSC and MPSC-actor
  queues, and faster than interleave already at the default 32-slot ring (0.82x on MPSC-actor).
- The fastest configuration for 40 of the 54 application x input x machine combinations is
  **block_warp with MPSC-actor queues and a 256- or 1,024-slot ring**: 1.30x faster on average,
  and up to 1.95x, than the sweep's setting (MPSC-actor, interleave, 32 slots). Interleave stays
  the fastest only for topological sort (small, mid) and BFS (small), by at most 1%.

Not covered: 4x4x16 (256 actors) and the sensitivity machines.

### Breakdowns

Geometric mean of cycles relative to interleave, and how often each policy was fastest (of all
four):

| By topology | drain | block | block_warp | fastest: interleave / block / block_warp |
|---|---|---|---|---|
| SPSC (o0) | 1.79 | 1.46 | **0.65** | 48 / 6 / 216 of 270 |
| MPSC-actor (o1) | 1.22 | 1.64 | **0.85** | 63 / 18 / 189 of 270 |
| MPSC-warp (o2) | 1.44 | 1.08 | 1.08 (= block) | 232 / 38 / - of 270 |
| MPSC-CTA (o3) | 1.45 | 1.16 | 1.16 (= block) | 270 / 0 / - of 270 |

| By ring, SPSC and MPSC-actor | drain | block | block_warp |
|---|---|---|---|
| 4 | 1.48 | 2.16 | 0.89 |
| 8 | 1.48 | 2.07 | 0.84 |
| 32 | 1.48 | 1.82 | 0.77 |
| 256 | 1.48 | 1.23 | 0.65 |
| 1,024 | 1.48 | 0.88 | **0.60** |

| By input, SPSC and MPSC-actor | drain | block | block_warp |
|---|---|---|---|
| small | 1.37 | 1.33 | 0.96 |
| mid | 1.51 | 1.53 | 0.73 |
| large | 1.57 | 1.82 | **0.59** |

| By app, SPSC and MPSC-actor | drain | block | block_warp |
|---|---|---|---|
| histogram | 1.53 | 1.25 | 0.59 |
| PageRank push | 1.52 | 1.31 | 0.67 |
| transpose matrix | 1.53 | 1.27 | 0.65 |
| index gather | 1.42 | **2.20** | 0.80 |
| PageRank pull | 1.45 | **2.04** | 0.72 |
| permute matrix | 1.46 | **2.26** | 0.81 |
| random permutation | 1.45 | 1.52 | 0.74 |
| topological sort | 1.50 | 1.23 | 0.88 |
| BFS | 1.45 | 1.29 | 0.88 |

The two machines agree (block_warp 0.93 on 1x4x4, 0.90 on 1x4x16, all topologies).

Each policy's sensitivity to the ring, as cycles at a ring relative to the same configuration at
32 slots (all topologies):

| Ring | 4 | 8 | 256 | 1,024 |
|---|---|---|---|---|
| interleave | 1.01 | 1.00 | 1.00 | 1.01 |
| drain | 1.00 | 1.00 | 1.00 | 1.00 |
| block | 1.12 | 1.09 | 0.82 | 0.69 |
| block_warp | 1.11 | 1.07 | 0.92 | 0.88 |

### Analysis

1. **Interleave and drain do not care about the ring.** They receive every pass, so a queue rarely
   fills and the extra slots go unused. Their cycles at 4 and at 1,024 slots are within 1% of those
   at 32. A bigger ring helps only a policy that lets messages pile up.
2. **drain costs about 1.46x everywhere** and was never the fastest. Draining after every send
   means a poll that finds the mailbox empty after nearly every send (4.8 queue reads per
   delivered message against 4.0 under interleave). SPSC is worst (1.79x), since a drain there
   reads every sender's queue.
3. **block works only with big rings and one-way traffic.** It gains the most from a bigger ring (a
   ring that holds all of an actor's messages lets it send everything and then receive in bulk):
   0.88 at 1,024 slots, down to 0.19 for histogram under SPSC. With small rings, and above all in the
   request-reply apps (index gather, PageRank pull, permute matrix: 2.0-2.3x, up to 7.8x), it is
   slow. A lane decides for itself, so the warp splits into lanes that send and lanes that receive
   (27% active lanes in `recv`), and owners that can still send leave requests unserved (median
   reply wait 610k cycles against 6k).
4. **block_warp keeps block's batching without its cost.** Letting the warp decide together keeps
   all lanes in the receive (98% active), and owners serve requests whenever any lane of their warp
   is blocked. On SPSC and MPSC-actor it is 0.74x interleave (faster in 428 of 540
   configurations), about 2x faster than drain or block. Its gain grows with input size (0.96 small
   to 0.59 large) and ring (0.89 to 0.60), and is largest for one-way updates (histogram 0.59). It
   is up to 9.9x faster (histogram, SPSC, large, 1,024 slots, 64 actors). It is slower than
   interleave in 112 configurations, mostly small inputs (81) and small rings, at worst 1.64x
   (index gather, SPSC, small input, 1 slot per pair), where there is too little work to batch.
5. **Receiver groups gain nothing.** MPSC-warp and MPSC-CTA already receive collectively, with a
   vote or a barrier at every step. Holding the receive back only delays it (block 1.08x and
   1.16x), and interleave is the fastest in 502 of their 540 configurations.
6. **What it means for the study.** The study's setting (MPSC-actor, interleave, 32 slots) is not
   the fastest receive schedule. block_warp with MPSC-actor queues and 256 or 1,024 slots is
   faster in 47 of the 54 app x input x machine combinations, by 1.29x on average (up to 1.95x, at
   worst 0.89x), and it is the fastest configuration for 40 of them. MPSC-actor stays faster than
   SPSC under every policy, but the gap shrinks under block_warp, because SPSC gains the most (SPSC
   takes 8.8x MPSC-actor's cycles under interleave and 6.7x under block_warp).

## Why: per-step counters

`counters.sh` repeats a run with SimX's per-PC counters (two passes, as `ispass/tools/fgc_phase_run.sh`)
and `counters_summary.py` maps them to the runtime's steps. 19 runs on 1x4x16 (64 actors):
histogram, index gather and random permutation at mid size, MPSC-actor queues, 32-slot ring, all four
policies; histogram with SPSC queues and a 1,024-slot ring; index gather at the large size with a
256-slot ring. Every second pass repeated its first pass's cycles exactly.

| Index gather, large, MPSC-actor, ring 256 | interleave | drain | block | block_warp |
|---|---|---|---|---|
| cycles (M) | 46.0 | 55.9 | 124.3 | 23.6 |
| warp-cycles in `recv` | 34% | 45% | 44% | 29% |
| queue reads in `recv` per delivered message | 4.0 | 4.8 | 3.9 | 3.0 |
| active lanes per `recv` instruction | 58% | 59% | 27% | 98% |
| cycles after the main bodies stopped sending | 1% | 2% | 30% | 4% |
| reply wait in queue, median / p99 (k cycles) | 6 / 13 | 7 / 15 | 610 / 4,557 | 209 / 680 |

- **drain** reads the queue more often per message it gets (4.8 vs 4.0: the extra reads find it
  empty) and spends more of its time in `recv`.
- **block** (each lane for itself) splits the warp: lanes that are sending skip the receive while
  blocked lanes take it, so only 27% of the lanes are active in `recv`. Owners that can still send
  leave requests unserved: replies wait a median 610k cycles (6k under interleave), and 30% of the
  run comes after all sending is over.
- **block_warp** keeps the warp together: whenever it receives, all lanes do (98% active), so the
  mail is taken in full-warp batches with the fewest reads per message (3.0) and the smallest share
  of time in `recv`. Messages wait longer in the queue than under interleave, but the receive work
  is done far more efficiently.
- The other runs agree (histogram and random permutation at mid size: block_warp at 85-88% active
  lanes in `recv`, block at 23-32%, interleave at 49-59%). Under SPSC, interleave polls every
  sender's queue on every pass: 73 queue reads per delivered message and 91% of warp-cycles in
  `recv`; block and block_warp send first and cut that to 11, which is their 5.4x speedup there.

Per-run numbers: `counters/counters.csv` in the results folder (copy: [`results/counters.csv`](results/counters.csv)).

## Paper draft

A subsection for the paper's evaluation. It uses the study's terms (topologies, motifs, machines)
and the numbers above. Edit to fit the paper's figure numbers and space.

> **Receive policy.** Every configuration so far receives in the same way: on each pass of its
> loop an actor publishes at most one message per mailbox and then processes up to R = 8 incoming
> messages (*interleave*). We asked whether the order of sending and receiving matters, and
> compared three alternatives. *Drain* processes the mailbox until it is empty after every send.
> *Block* receives only when the actor cannot send, because the destination queue is full or its
> handlers' replies are waiting, or when it has nothing left to send, so an actor sends as much as
> it can and then receives in bulk. *Block-warp* is block with the decision made by the warp: all
> lanes receive when any lane would. We ran all nine applications at three input sizes with each
> queue topology, rings of 4 to 1,024 slots per receiver, on 1x4x4 and 1x4x16 (1,080
> configurations, 3,924 runs, all validated).
>
> Drain is 1.46x slower than interleave (geometric mean) and never the fastest: the poll after each
> send mostly finds the mailbox empty. Block depends on the ring. With 1,024 slots an actor seldom
> blocks and block is 0.88x interleave on SPSC and MPSC-actor queues (0.19x for histogram under
> SPSC). With small rings, and in the active-fetch applications, it is up to 7.8x slower. Per-PC
> counters show why. Lanes decide on their own, so the warp splits: only 27% of the lanes are
> active in the receive step (58% under interleave). Owners that can still send leave requests
> unserved, so the median reply waits 610k cycles in the queue, against 6k. Block-warp removes
> both. With the warp deciding together, 98% of the lanes are active in the receive, a delivered
> message costs 3.0 queue reads instead of 4.0, and the share of time spent receiving drops from 34%
> to 29% (index gather, large input, 64 actors). On SPSC and MPSC-actor queues it is 0.74x
> interleave (faster in 428 of 540 configurations) and about 2x faster than drain or block. Its
> gain grows with the input (0.96x small, 0.59x large) and with the ring (0.89x at 4 slots, 0.60x
> at 1,024), since a larger ring lets more messages accumulate for a full-warp batch.
> Interleave, by contrast, is insensitive to the ring (within 1% from 4 to 1,024 slots). Receiver
> groups (MPSC-warp, MPSC-CTA) already receive collectively and gain nothing: holding their receive
> back costs 1.08x and 1.16x.
>
> Two lessons follow. First, on a SIMT machine a receive policy must be decided per warp: the same
> send-first schedule is 1.55x slower than interleave when each lane decides and 0.74x when the warp
> does. Second, the receive schedule is a design dimension in its own right. With
> block-warp, MPSC-actor queues and a 256- or 1,024-slot ring, 47 of the 54 application, input and
> machine combinations run faster than in the study's setting (MPSC-actor, interleave, 32 slots),
> by 1.29x on average and up to 1.95x, and it is the fastest of all the designs, rings and policies
> for 40 of them. MPSC-actor queues stay faster than SPSC under every policy (6.7x to 12.9x fewer
> cycles).
