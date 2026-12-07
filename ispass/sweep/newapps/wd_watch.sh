#!/bin/bash
# reruns every new-app run that the simx 10M-cycle stall watchdog aborted, in <tree>wd: a copy of the tree whose
# only difference is VX_DBG_STALL_TIMEOUT=4000000000 (same profile, same STARTUP_ADDR, kernel sha checked); results land
# in runs.txt under the tree name <tree>wd. Runs until both new-app schedulers have exited and nothing is pending.
V=/home/mitul/hparch-actor/ispass/vortex; R=/home/mitul/hparch-actor/results/ispass_v2; L=$R/newapps/wd_watch.log
log() { echo "$(date '+%m-%d %T') $*" >> $L; }
mktree() {  # $1 = sweep tree
  local b=$1 W=$V/${1}wd prof addr
  [ -e $W/.wd_ok ] && return 0
  prof=$(sed -n 's/^PROFILE ?= //p' $V/$b/config.mk); addr=$(sed -n '64s/.*STARTUP_ADDR ?= //p' $V/$b/tests/regression/common.mk)
  mkdir -p $W && cd $W || return 1
  { ../configure --xlen=64 --tooldir=$HOME/tools_v3 --profile=$prof && make -s -j6 third_party software \
    && make -s -j6 -C sim/simx CONFIGS="-DVX_DBG_STALL_TIMEOUT=4000000000" \
    && make -s -C sw/runtime/simx DESTDIR=$PWD/sw/runtime CONFIGS="-DVX_DBG_STALL_TIMEOUT=4000000000"; } >> $L 2>&1 || { log "TREE_FAIL $b"; return 1; }
  sed -i "64s/STARTUP_ADDR ?= .*/STARTUP_ADDR ?= $addr/" tests/regression/common.mk
  tr ' ' '\n' < sim/simx/simx_config.stamp | grep -qx -- "-DVX_DBG_STALL_TIMEOUT=4000000000" || { log "STAMP_FAIL $b"; return 1; }
  touch .wd_ok; log "tree ${b}wd ready (profile $prof, STARTUP_ADDR $addr)"
}
fix() {  # $1 = "tree app design size opts"
  local b a d l opts W s1 s2; read -r b a d l opts <<< "$1"; W=$V/${b}wd
  ( flock 9; mktree $b ) 9> $R/newapps/wd_$b.lock || return 1   # one tree build at a time
  local o=${d:1:1} s=${d:3:1} e=${d:5:1}
  [ -e $W/tests/regression/s1_${a}_$d/kernel.vxbin ] || /home/mitul/hparch-actor/results/ispass_params/spsc_q/build1.sh "${b}wd $a $o $s $e" >> $L 2>&1
  s1=$(sha256sum < $V/$b/tests/regression/s1_${a}_$d/kernel.vxbin); s2=$(sha256sum < $W/tests/regression/s1_${a}_$d/kernel.vxbin)
  [ "$s1" = "$s2" ] || { log "SHA_MISMATCH $1"; return 1; }
  log "start $1"; $R/one.sh "${b}wd|$a|$d|$l|$opts" || log "killed $1 (retried next scan)"; log "end $1: $(grep "^${b}wd $a $d $l " $R/runs.txt | tail -1 | cut -c1-120)"
}
mkdir -p $R/newapps/wd_pending; rm -f $R/newapps/wd_pending/*
while :; do
  while read -r b a d l; do k="$b $a $d $l"; P=$R/newapps/wd_pending/${k// /_}; [ -e $P ] && continue   # in progress
    grep -q "scheduler timeout" $R/$b/$a/$d/$l/p*.log 2>/dev/null || continue
    [ -e $R/${b}wd/$a/$d/$l/S.done ] && continue
    opts=$(grep "^$b|$a|$d|$l|" $R/jobs_new.txt | head -1 | cut -d'|' -f5)
    while [ $(jobs -r | wc -l) -ge 4 ]; do sleep 30; done
    touch $P; { fix "$k $opts"; rm -f $P; } &   # a killed rerun has no S.done, so the next scan starts it again
  done < <(grep -E "^build_[a-z0-9]+ fgc_(tm|pm|bf) \S+ \S+ FAIL" $R/runs.txt | awk '{print $1,$2,$3,$4}' | sort -u)
  if ! pgrep -f "^/bin/bash ./sched_new.sh" > /dev/null && [ $(jobs -r | wc -l) -eq 0 ]; then
    grep -E "^build_[a-z0-9]+ fgc_(tm|pm|bf) \S+ \S+ FAIL" $R/runs.txt | awk '{print $1,$2,$3,$4}' | sort -u | while read -r b a d l; do
      [ -e $R/${b}wd/$a/$d/$l/S.done ] || log "STILL_FAILED $b $a $d $l"; done
    log "WD ALL DONE"; break; fi
  sleep 300
done
