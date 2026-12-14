#!/bin/bash
# One run of the receive-policy study: one.sh "<tree>|<app>|<design>|<policy>|<label>|<options>"
# runs <tree>/tests/regression/rp_<app>_<design>_p<policy> in its own folder
# $R/<tree>/<app>/<design>_p<policy>/<label> and appends one line to $R/runs.txt:
#   tree app design policy label PASS|FAIL|TIMEOUT cycles=<n> wall=<s> [options]
# A run with a `done` file is skipped, so a job list can be rerun after an interruption.
# V: source tree (default: two levels above this script); R: results; TMO: seconds per run.
V=${V:-$(cd "$(dirname "$0")/../.." && pwd)}
R=${R:-$HOME/ispass_results/recvpol}
TMO=${TMO:-86400}
IFS='|' read -r b app des p lab opts <<< "$1"
d=$V/$b/tests/regression/rp_${app}_${des}_p${p}
out=$R/$b/$app/${des}_p${p}/$lab
mkdir -p "$out"
[ -e "$out/done" ] && exit 0
mkdir "$out/claim" 2>/dev/null || exit 0   # another runner has it (launch.sh clears stale claims)
t0=$(date +%s)
( cd "$out" && LD_LIBRARY_PATH=$V/$b/sw/runtime VORTEX_DRIVER=simx VORTEX_CP_POLL_TIMEOUT_S=$((TMO + 3600)) \
  timeout $TMO "$d/$app" -k "$d/kernel.vxbin" $opts ) > "$out/log.txt" 2>&1
rc=$?
# killed by a signal (stop.sh, out of memory): not a result; release the run so it is redone
if [ $rc -gt 128 ] && [ $rc -ne 124 ]; then rmdir "$out/claim"; exit 1; fi
cyc=$(grep -oP 'KERNEL: cycles=\K[0-9]+' "$out/log.txt")
if [ $rc -eq 124 ]; then st=TIMEOUT
elif [ $rc -eq 0 ] && [ -n "$cyc" ] && grep -q 'PASSED' "$out/log.txt"; then st=PASS
else st=FAIL; fi
line="$b $app $des $p $lab $st cycles=${cyc:-NA} wall=$(( $(date +%s) - t0 ))s [$opts]"
flock "$R/runs.lock" -c "echo '$line' >> '$R/runs.txt'"
touch "$out/done"
rmdir "$out/claim"
