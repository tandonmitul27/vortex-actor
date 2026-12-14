#!/bin/bash
# Writes the job lists of the receive-policy study into the current folder:
#   jobs_check.txt  correctness: 9 apps x 4 designs x 3 policies on 1x4x4, small input,
#                   at the default ring (q32) and a 2-slot ring (q2, the stress case)
#   jobs_main.txt   the experiment: 2 machines x 3 apps (one per motif) x 4 designs
#                   x 3 policies x 3 ring sizes x 2 inputs = 432 runs
# Policies (FGC_RECV_POLICY, see README.md): 0 = interleave, the sweep's (up to R per pass);
# 1 = drain (until the mailbox is empty, every pass); 2 = block (only when the actor cannot send
# or has nothing left to send); 3 = block_warp (as 2, the whole warp receives when any lane would).
# Designs: one per topology with thread senders and T1 (o0s0e1 SPSC, o1s0e1 MPSC-actor,
# o2s0e1 MPSC-warp, o3s0e1 MPSC-CTA), as the extra experiments' probe designs.
# Inputs: ISPASS.md's small and mid sizes.
declare -A SMALL=( [fgc_hs]="-m16 -l16" [fgc_ig]="-m16 -l16" [fgc_pl]="-l4 -z8 -i3" [fgc_ps]="-l4 -z8 -i3"
                   [fgc_rp]="-l16" [fgc_ts]="-l4 -z4" [fgc_tm]="-l4 -z8" [fgc_pm]="-l4 -z8" [fgc_bf]="-l4 -z8" )
declare -A MID=(   [fgc_hs]="-m256 -l16" [fgc_ig]="-m256 -l16" [fgc_pl]="-l16 -z8 -i3" [fgc_ps]="-l16 -z8 -i3"
                   [fgc_rp]="-l256" [fgc_ts]="-l16 -z4" [fgc_tm]="-l16 -z8" [fgc_pm]="-l16 -z8" [fgc_bf]="-l16 -z8" )
DESIGNS="o0s0e1 o1s0e1 o2s0e1 o3s0e1"
POLICIES="0 1 2"

: > jobs_check.txt
for q in 32 2; do
  for a in fgc_hs fgc_ig fgc_pl fgc_ps fgc_ts fgc_rp fgc_tm fgc_pm fgc_bf; do
    for d in $DESIGNS; do for p in $POLICIES; do
      echo "build_b1c64|$a|$d|$p|small_q$q|-c1 ${SMALL[$a]} -q$q" >> jobs_check.txt
    done; done
  done
done

: > jobs_main.txt
for b in build_b1c64 build_b1c16t64; do
  for a in fgc_hs fgc_ig fgc_rp; do
    for d in $DESIGNS; do for p in $POLICIES; do
      for q in 8 32 256; do
        echo "$b|$a|$d|$p|small_q$q|-c1 ${SMALL[$a]} -q$q" >> jobs_main.txt
        echo "$b|$a|$d|$p|mid_q$q|-c1 ${MID[$a]} -q$q"     >> jobs_main.txt
      done
    done; done
  done
done
# jobs_full.txt: every app at the study's three sizes, rings 4 to 1024, on the two 1-core main
# machines: 2 x 9 x 4 x 3 x 5 x 3 = 3240 runs, large inputs first (the longest). SENS=1 adds the two
# 64-actor sensitivity machines (1x16x4, 4x4x4; 6480 runs, about 5x the time). Runs already in
# runs.txt keep their labels, so they are skipped.
TREES="build_b1c16t64 build_b1c64"
[ "${SENS:-0}" = 1 ] && TREES="build_b1c16t64 build_b1c16w4t64 build_b4c4t64 build_b1c64"
declare -A LARGE=( [fgc_hs]="-m4096 -l16" [fgc_ig]="-m4096 -l16" [fgc_pl]="-l64 -z8 -i3" [fgc_ps]="-l64 -z8 -i3"
                   [fgc_rp]="-l4096" [fgc_ts]="-l256 -z4" [fgc_tm]="-l64 -z8" [fgc_pm]="-l64 -z8" [fgc_bf]="-l64 -z8" )
: > jobs_full.txt
for size in large mid small; do
  for b in $TREES; do
    for a in fgc_rp fgc_ig fgc_pl fgc_ps fgc_hs fgc_ts fgc_tm fgc_pm fgc_bf; do
      case $size in large) o=${LARGE[$a]} ;; mid) o=${MID[$a]} ;; small) o=${SMALL[$a]} ;; esac
      for d in $DESIGNS; do for p in $POLICIES; do for q in 4 8 32 256 1024; do
        echo "$b|$a|$d|$p|${size}_q$q|-c1 $o -q$q" >> jobs_full.txt
      done; done; done
    done
  done
done
# jobs_cwarp.txt: policy 3 (block_warp) at the coverage of jobs_full.txt. Only SPSC and
# MPSC-actor: on MPSC-warp and MPSC-CTA its kernels are byte-identical to policy 2 (checked), so
# those cells reuse the block results. 2 machines x 9 apps x 2 designs x 5 rings x 3 sizes = 540 runs.
: > jobs_cwarp.txt
for size in large mid small; do
  for b in $TREES; do
    for a in fgc_rp fgc_ig fgc_pl fgc_ps fgc_hs fgc_ts fgc_tm fgc_pm fgc_bf; do
      case $size in large) o=${LARGE[$a]} ;; mid) o=${MID[$a]} ;; small) o=${SMALL[$a]} ;; esac
      for d in o0s0e1 o1s0e1; do for q in 4 8 32 256 1024; do
        echo "$b|$a|$d|3|${size}_q$q|-c1 $o -q$q" >> jobs_cwarp.txt
      done; done
    done
  done
done
wc -l jobs_check.txt jobs_main.txt jobs_full.txt jobs_cwarp.txt
