#!/bin/bash
# Writes the job lists of the 4 x 4 x 16 (256 actors, tree build_b4c64, profile base_4c) runs into
# the current folder. All runs: thread senders, global-counter termination (s0e1), one cluster (-c1).
#   jobs_b4_check.txt     stress check: 9 apps, small input, 2-slot ring; MPSC-actor under interleave,
#                         block and block_warp, SPSC under interleave and block_warp (45 runs)
#   jobs_b4_main.txt      MPSC-actor, 9 apps x 3 inputs: block_warp at rings 32, 256 and 1024;
#                         interleave at 32 (the study's setting), 256 and 1024; block at 32 (189 runs)
#   jobs_b4_counters.txt  the per-step counter runs (counters.sh), MPSC-actor, interleave, block and
#                         block_warp: index gather large at rings 32 and 256, histogram large and
#                         random permutation mid at ring 32 (12 runs)
#   jobs_b4_spsc.txt      SPSC, block_warp, rings 32 and 1024, 9 apps x 3 inputs without random
#                         permutation large, which needs more than 4 GB of device memory (52 runs)
# Large inputs come first: they take the longest.
declare -A SMALL=( [fgc_hs]="-m16 -l16" [fgc_ig]="-m16 -l16" [fgc_pl]="-l4 -z8 -i3" [fgc_ps]="-l4 -z8 -i3"
                   [fgc_rp]="-l16" [fgc_ts]="-l4 -z4" [fgc_tm]="-l4 -z8" [fgc_pm]="-l4 -z8" [fgc_bf]="-l4 -z8" )
declare -A MID=(   [fgc_hs]="-m256 -l16" [fgc_ig]="-m256 -l16" [fgc_pl]="-l16 -z8 -i3" [fgc_ps]="-l16 -z8 -i3"
                   [fgc_rp]="-l256" [fgc_ts]="-l16 -z4" [fgc_tm]="-l16 -z8" [fgc_pm]="-l16 -z8" [fgc_bf]="-l16 -z8" )
declare -A LARGE=( [fgc_hs]="-m4096 -l16" [fgc_ig]="-m4096 -l16" [fgc_pl]="-l64 -z8 -i3" [fgc_ps]="-l64 -z8 -i3"
                   [fgc_rp]="-l4096" [fgc_ts]="-l256 -z4" [fgc_tm]="-l64 -z8" [fgc_pm]="-l64 -z8" [fgc_bf]="-l64 -z8" )
APPS="fgc_rp fgc_ig fgc_pl fgc_ps fgc_hs fgc_ts fgc_tm fgc_pm fgc_bf"
b=build_b4c64
opt() { case $1 in large) echo "${LARGE[$2]}" ;; mid) echo "${MID[$2]}" ;; small) echo "${SMALL[$2]}" ;; esac; }

: > jobs_b4_check.txt
for a in $APPS; do
  for p in 0 2 3; do echo "$b|$a|o1s0e1|$p|small_q2|-c1 ${SMALL[$a]} -q2" >> jobs_b4_check.txt; done
  for p in 0 3;   do echo "$b|$a|o0s0e1|$p|small_q2|-c1 ${SMALL[$a]} -q2" >> jobs_b4_check.txt; done
done

: > jobs_b4_main.txt
for size in large mid small; do
  for a in $APPS; do
    o=$(opt $size $a)
    for pq in 3:32 3:256 3:1024 0:32 0:256 0:1024 2:32; do
      p=${pq%:*}; q=${pq#*:}
      echo "$b|$a|o1s0e1|$p|${size}_q$q|-c1 $o -q$q" >> jobs_b4_main.txt
    done
  done
done

: > jobs_b4_counters.txt
for p in 0 2 3; do
  for q in 32 256; do echo "$b|fgc_ig|o1s0e1|$p|large_q$q|-c1 ${LARGE[fgc_ig]} -q$q" >> jobs_b4_counters.txt; done
  echo "$b|fgc_hs|o1s0e1|$p|large_q32|-c1 ${LARGE[fgc_hs]} -q32" >> jobs_b4_counters.txt
  echo "$b|fgc_rp|o1s0e1|$p|mid_q32|-c1 ${MID[fgc_rp]} -q32"     >> jobs_b4_counters.txt
done

: > jobs_b4_spsc.txt
for size in large mid small; do
  for a in $APPS; do
    [ $size = large ] && [ $a = fgc_rp ] && continue
    o=$(opt $size $a)
    for q in 32 1024; do echo "$b|$a|o0s0e1|3|${size}_q$q|-c1 $o -q$q" >> jobs_b4_spsc.txt; done
  done
done
wc -l jobs_b4_check.txt jobs_b4_main.txt jobs_b4_counters.txt jobs_b4_spsc.txt
