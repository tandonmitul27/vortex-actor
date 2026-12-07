#!/bin/bash
# BFS o0s0e0 l64 on 4x4x16 with the simx stall watchdog raised 10M -> 4G cycles (copy tree build_b4c64wd; sweep trees untouched)
V=/home/mitul/hparch-actor/ispass/vortex; B=$V/build_b4c64wd; R=/home/mitul/hparch-actor/results/ispass_v2
cd $B || exit 1
sed -i 's/#define VX_DBG_STALL_TIMEOUT 10000000$/#define VX_DBG_STALL_TIMEOUT 4000000000ull/' sw/VX_config.h
make -s -j6 third_party software && make -s -j6 -C sim/simx && make -s -C sw/runtime/simx DESTDIR=$PWD/sw/runtime || { echo TREE_FAIL; exit 1; }
grep -n "define VX_DBG_STALL_TIMEOUT" sw/VX_config.h
/home/mitul/hparch-actor/results/ispass_params/spsc_q/build1.sh "build_b4c64wd fgc_bf 0 0 0"
sha256sum $V/build_b4c64/tests/regression/s1_fgc_bf_o0s0e0/kernel.vxbin $B/tests/regression/s1_fgc_bf_o0s0e0/kernel.vxbin | awk '{print $1}' | uniq | wc -l | sed 's/^/distinct kernel shas: /'
$R/one.sh "build_b4c64wd|fgc_bf|o0s0e0|l64|-l64 -z8"; echo "rc=$?"
grep "^build_b4c64wd " $R/runs.txt | tail -1; tail -12 $R/build_b4c64wd/fgc_bf/o0s0e0/l64/p*.log
