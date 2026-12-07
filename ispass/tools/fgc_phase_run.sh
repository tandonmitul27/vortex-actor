#!/bin/bash
# Two-pass phase run: fgc_phase_run.sh <run dir with the app binary> <out dir> <app> <opts...>
# pass 1 finds the phase boundaries, pass 2 repeats the run with every counter per phase
# and a timeline of about 500 windows; the two passes must agree on cycles.
d=$1; out=$2; app=$3; shift 3
T=$(dirname $(readlink -f $0)); V=/home/mitul/hparch-actor/ispass/vortex
b=$(echo $d | sed 's#.*/\(build_[^/]*\)/.*#\1#')
mkdir -p $out/src; cp $d/kernel.elf $out/
# the runtime source the binary was built from, for line lookups later
cp $V/tests/regression/fgc_common/fgc_actor.h $out/src/
python3 $T/fgc_phase.py prep $out/kernel.elf $out || exit 2
env="LD_LIBRARY_PATH=$V/$b/sw/runtime VORTEX_DRIVER=simx VORTEX_FGC_EVENTS=$out/events.txt"
(cd $d && env $env VORTEX_FGC_STATS=$out/p1.stats.json VORTEX_FGC_TAGS=$out/p1.tags.txt ./$app -c1 "$@" > $out/p1.log 2>&1)
c1=$(grep -o "KERNEL: cycles=[0-9]*" $out/p1.log | cut -d= -f2)
grep -q PASSED $out/p1.log || { echo "pass 1 FAIL"; exit 1; }
python3 $T/fgc_phase.py bounds $out/p1.stats.json $out/kernel.elf > $out/bounds.txt || exit 2
win=$(( (c1 / 500 + 99) / 100 * 100 ))
(cd $d && env $env VORTEX_FGC_STATS=$out/S.stats.json VORTEX_FGC_TAGS=$out/S.tags.txt \
   VORTEX_FGC_PHASES="$(cat $out/bounds.txt)" VORTEX_FGC_TIMELINE=$win VORTEX_FGC_PCGROUPS=$out/groups.txt \
   ./$app -c1 "$@" > $out/S.log 2>&1)
c2=$(grep -o "KERNEL: cycles=[0-9]*" $out/S.log | cut -d= -f2)
grep -q PASSED $out/S.log || { echo "pass 2 FAIL"; exit 1; }
[ "$c1" = "$c2" ] || { echo "MISMATCH pass1=$c1 pass2=$c2"; exit 3; }
rm -f $out/p1.stats.json; gzip -f $out/S.stats.json
echo "cycles=$c1 bounds=$(cat $out/bounds.txt) window=$win"
