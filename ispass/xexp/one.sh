#!/bin/bash
# one two-pass phase run: "tree|app|design|size|opts"; exit 1 only when the sim was killed (rerun later)
V=/home/mitul/hparch-actor/ispass/vortex; R=/home/mitul/hparch-actor/results/ispass_v2/xexp
IFS='|' read -r b app des lab opts <<< "$1"
out=$R/$b/$app/$des/$lab; mkdir -p $out
[ -e $out/S.done ] && exit 0
mkdir $out/claim 2>/dev/null || exit 0
t0=$(date +%s)
r=$(timeout 604800 /home/mitul/hparch-actor/ispass/tools/fgc_phase_run.sh $V/$b/tests/regression/s1_${app}_$des $out $app $opts 2>&1); rc=$?
last=$(echo "$r" | tail -1)
if [[ "$last" == cycles=* ]]; then st=PASS
elif [ $rc -eq 124 ]; then st=TIMEOUT
elif echo "$r" | grep -qE "OUT_OF_DEVICE_MEMORY|address range overlaps"; then st=NOFIT
elif [ $rc -ge 128 ] || echo "$r" | grep -q Killed; then rmdir $out/claim; exit 1
else st=FAIL; fi
echo "$b $app $des $lab $st $(echo "$last" | tr '\n' ' ' | cut -c1-200) wall=$(( $(date +%s)-t0 ))s [$opts]" >> $R/runs.txt
touch $out/S.done
