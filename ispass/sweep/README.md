# ISPASS sweep v2 (started 2026-11-28, user go: "start from scratch, up to 4 cores")
Same 1944 jobs as ispass_final (36 designs x 6 apps x 3 sizes x 3 machines: 1x4x4, 1x4x16, 4x4x16), same runtime, same kernels, same sizes and options.
Only change: simx records the extra counters of ispass/ANALYSIS.md section 3 (per-warp states, messages + sampled queued time, contention, hot atomic lines). Cycles are identical to v1 (checked; cmp_v1.py checks every run).
4x4x16 random permutation SPSC thread at the large size (o0s0e*, l4096) runs on build_b4c64m (32 GB device memory, capacity only; PARAMS C6) because it does not fit 4 GB.
16 cores: not run (user 2026-11-28).
jobs.txt is ordered longest first (v1 wall times). sched.sh = memory-aware launcher (MAXJ=31). watch.sh wakes on a DIFF vs v1, a FAIL, or ALL DONE.
runs.txt: PASS / FAIL / TIMEOUT (7 d) / NOFIT; later line per job wins. val/ = the 42-run validation.
