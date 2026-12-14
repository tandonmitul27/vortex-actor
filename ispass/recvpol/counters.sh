#!/bin/bash
# Per-step counters for one run of the receive-policy study, in two passes, as ispass/tools/fgc_phase_run.sh:
# pass 1 finds the phase boundaries, pass 2 repeats the run with every counter per phase, a timeline of
# about 500 windows and sampled queue wait times; the two passes must agree on cycles.
#   counters.sh "<tree>|<app>|<design>|<policy>|<label>|<options>"     (a line of a job list)
# Output: $R/counters/<tree>/<app>/<design>_p<policy>/<label>/ (S.stats.json.gz, kernel.elf, src/, logs)
# Map it to the runtime's steps with: python3 ispass/tools/fgc_map.py <out>/S.stats.json.gz <out>/kernel.elf
V=${V:-$(cd "$(dirname "$0")/../.." && pwd)}
R=${R:-$HOME/ispass_results/recvpol}
T=$V/ispass/tools
IFS='|' read -r b app des p lab opts <<< "$1"
d=$V/$b/tests/regression/rp_${app}_${des}_p${p}
out=$R/counters/$b/$app/${des}_p${p}/$lab
mkdir -p "$out/src"
[ -e "$out/S.stats.json.gz" ] && { echo "done already: $out"; exit 0; }
cp "$d/kernel.elf" "$out/"
cp "$V/tests/regression/fgc_common/fgc_actor.h" "$out/src/"   # the source the kernel was built from
python3 "$T/fgc_phase.py" prep "$out/kernel.elf" "$out" || exit 2
run() { (cd "$out" && env LD_LIBRARY_PATH=$V/$b/sw/runtime VORTEX_DRIVER=simx VORTEX_FGC_EVENTS=$out/events.txt "$@" \
         "$d/$app" -k "$d/kernel.vxbin" $opts); }
run VORTEX_FGC_STATS=$out/p1.stats.json VORTEX_FGC_TAGS=$out/p1.tags.txt > "$out/p1.log" 2>&1
c1=$(grep -o "KERNEL: cycles=[0-9]*" "$out/p1.log" | cut -d= -f2)
grep -q PASSED "$out/p1.log" || { echo "pass 1 FAIL $1"; exit 1; }
python3 "$T/fgc_phase.py" bounds "$out/p1.stats.json" "$out/kernel.elf" > "$out/bounds.txt" || exit 2
win=$(( (c1 / 500 + 99) / 100 * 100 ))
run VORTEX_FGC_STATS=$out/S.stats.json VORTEX_FGC_TAGS=$out/S.tags.txt VORTEX_FGC_PHASES="$(cat "$out/bounds.txt")" \
    VORTEX_FGC_TIMELINE=$win VORTEX_FGC_PCGROUPS=$out/groups.txt VORTEX_FGC_MSGSAMPLE=16 > "$out/S.log" 2>&1
c2=$(grep -o "KERNEL: cycles=[0-9]*" "$out/S.log" | cut -d= -f2)
grep -q PASSED "$out/S.log" || { echo "pass 2 FAIL $1"; exit 1; }
[ "$c1" = "$c2" ] || { echo "MISMATCH pass1=$c1 pass2=$c2 $1"; exit 3; }
rm -f "$out/p1.stats.json"; gzip -f "$out/S.stats.json"
echo "OK cycles=$c1 bounds=$(cat "$out/bounds.txt") $1"
