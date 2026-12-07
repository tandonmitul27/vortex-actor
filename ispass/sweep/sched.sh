#!/bin/bash
# memory-aware launcher: starts the next job only when there is room; kills the newest job if RAM runs out (it reruns later)
R=/home/mitul/hparch-actor/results/ispass_v2; MAXJ=${MAXJ:-30}; MAXH=${MAXH:-3}
heavy() { local b a o l; IFS="|" read -r b a o l _ <<< "$1"; [[ $o == o0* && $b == build_b4c64* && $a == fgc_rp && $l == l4096 ]]; }
running_heavy() { local n=0 p d; for p in $(pgrep -f "^\./fgc_"); do d=$(readlink /proc/$p/cwd); [[ $d == */build_b4c64*/tests/regression/s1_fgc_rp_o0s* && $(tr "\0" " " < /proc/$p/cmdline) == *-l4096* ]] && n=$((n+1)); done; echo $n; }
others() { local n=0 p pp; for p in $(pgrep -f "^/bin/bash $R/one.sh "); do pp=$(ps -o ppid= -p $p) || continue; [[ $(ps -o args= -p $pp) == *one.sh* ]] || n=$((n+1)); done; echo $(( n - ${#pid2job[@]} )); }   # every other top-level one.sh (other sweep, runs left by an earlier scheduler) shares MAXJ
big() { local b a o l; IFS="|" read -r b a o l _ <<< "$1"; [[ $a == fgc_rp && $l == l4096 ]]; }   # ~5-10 GB each; everything else stays under ~100 MB
skip() { [ -n "$SKIP" ] && grep -qxF "$1" "$SKIP"; }
avail() { awk '/MemAvailable/{print int($2/1024)}' /proc/meminfo; }
declare -A pid2job; queue=(); while IFS= read -r j; do skip "$j" || queue+=("$j"); done < $R/jobs.txt
log() { echo "$(date +%T) $*" >> $R/sched.log; }
while [ ${#queue[@]} -gt 0 ] || [ ${#pid2job[@]} -gt 0 ]; do
  for p in "${!pid2job[@]}"; do
    if ! kill -0 $p 2>/dev/null; then wait $p; rc=$?
      [ $rc -ne 0 ] && { queue+=("${pid2job[$p]}"); log "requeue ${pid2job[$p]}"; }; unset pid2job[$p]
    fi; done; nh=$(running_heavy)
  a=$(avail)
  if [ $a -lt 1200 ] && [ ${#pid2job[@]} -gt 1 ]; then          # emergency: kill the newest job's sim
    v=$(ps -eo pid,etimes,args --sort=etimes | awk '$3~/^\.\/fgc_/{print $1; exit}')
    [ -n "$v" ] && kill -KILL $v
    log "low mem $a MB: killed sim $v"; sleep 20; continue
  fi
  if [ ${#queue[@]} -gt 0 ] && [ $a -gt 1500 ] && [ $(( ${#pid2job[@]} + $(others) )) -lt $MAXJ ]; then   # small jobs need 1.5 GB free, random permutation l4096 needs 5 GB
    started=0
    for i in "${!queue[@]}"; do j=${queue[$i]}
      if big "$j" && [ $a -le 5000 ]; then continue; fi
      if heavy "$j" && [ $nh -ge $MAXH ]; then continue; fi
      $R/one.sh "$j" & pid2job[$!]=$j; unset 'queue[i]'; queue=("${queue[@]}"); started=1; break; done
    [ $started = 1 ] && { sleep 1; continue; }
  fi
  sleep 15
done
echo "ALL DONE $(date)" >> $R/runs.txt; log "all done"
