#!/bin/bash
# X2: build_b4c64sk = build_b4c64 (base_4c) with 2 KB thread stacks (VX_MEM_STACK_LOG2_SIZE 13 -> 11).
# The generated sw/VX_types.h is edited after configure; simx, runtime and kernels include it from there.
V=/home/mitul/hparch-actor/ispass/vortex; W=$V/build_b4c64sk
set -e
addr=$(sed -n '64s/.*STARTUP_ADDR ?= //p' $V/build_b4c64/tests/regression/common.mk)
mkdir -p $W && cd $W
../configure --xlen=64 --tooldir=$HOME/tools_v3 --profile=base_4c
sed -i 's/^#define VX_MEM_STACK_LOG2_SIZE 13$/#define VX_MEM_STACK_LOG2_SIZE 11/; s/<< (13))/<< (11))/' sw/VX_types.h
grep -n "STACK_LOG2_SIZE\|STACK_BASE_ADDR" sw/VX_types.h
make -s -j6 third_party software
make -s -j6 -C sim/simx
make -s -C sw/runtime/simx DESTDIR=$PWD/sw/runtime
sed -i "64s/STARTUP_ADDR ?= .*/STARTUP_ADDR ?= $addr/" tests/regression/common.mk
grep -rn "STACK_LOG2_SIZE" kernel/include/VX_types.h sw/VX_types.h
for j in "fgc_hs 1 0 1" "fgc_ig 1 0 1" "fgc_pl 1 0 1" "fgc_ts 1 0 1" "fgc_ig 3 2 1"; do
  /home/mitul/hparch-actor/results/ispass_params/spsc_q/build1.sh "build_b4c64sk $j"; done
echo MK_SK_DONE
