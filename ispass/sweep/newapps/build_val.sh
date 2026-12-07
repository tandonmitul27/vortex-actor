#!/bin/bash
# new apps (transpose matrix, permute matrix column relabeling, BFS): build 36 designs x 3 apps on the 7 shape trees,
# then the validation set: all 36 designs on 1x4x4, and 4 designs covering every topology, sender and termination on the other 6 shapes
R=/home/mitul/hparch-actor/results/ispass_v2; N=$R/newapps; B=/home/mitul/hparch-actor/results/ispass_params/spsc_q/build1.sh
trees="build_b1c64 build_b1c16t64 build_b4c64 build_b4c4t64 build_b1c16w4t64 build_b4c16w4t64 build_b1c16w64"
for b in $trees; do for a in tm pm bf; do for o in 0 1 2 3; do for s in 0 1 2; do for e in 0 1 2; do echo "$b fgc_$a $o $s $e"; done; done; done; done; done \
  | tr '\n' '\0' | xargs -0 -P 4 -n1 $B > $N/build.log 2>&1
echo "BUILT ok=$(grep -c '^OK' $N/build.log) fail=$(grep -c BUILD_FAIL $N/build.log)"
{ for a in tm pm bf; do for o in 0 1 2 3; do for s in 0 1 2; do for e in 0 1 2; do echo "build_b1c64|fgc_$a|o${o}s${s}e${e}|l4|-l4 -z8"; done; done; done; done
  for b in $trees; do [ $b = build_b1c64 ] && continue; for a in tm pm bf; do for d in o0s2e0 o1s0e1 o2s1e2 o3s0e0; do echo "$b|fgc_$a|$d|l4|-l4 -z8"; done; done; done; } > $N/val_jobs.txt
cat $N/val_jobs.txt | xargs -P 6 -I{} $R/one_val.sh "{}"
echo "VALDONE"; grep -E "fgc_(tm|pm|bf) " $R/val/runs.txt | awk '{print $5}' | sort | uniq -c
