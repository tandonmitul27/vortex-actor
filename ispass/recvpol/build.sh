#!/bin/bash
# Builds one design dir of the receive-policy study: build.sh "<tree> <app> <o> <s> <e> <policy>"
# into <tree>/tests/regression/rp_<app>_o<o>s<s>e<e>_p<policy>. Policy 0 is built exactly as the
# sweep builds it (ispass/sweep/build1.sh); 1 (drain), 2 (block) and 3 (block_warp) add
# -DFGC_RECV_POLICY (see tests/regression/fgc_common/fgc_actor_args.h).
# V: the source tree (default: two levels above this script).
V=${V:-$(cd "$(dirname "$0")/../.." && pwd)}
read -r b app o s e p <<< "$1"
d=$V/$b/tests/regression/rp_${app}_o${o}s${s}e${e}_p${p}
mkdir -p $d; cp $V/tests/regression/$app/Makefile $d/
cd $d && rm -f $app kernel.elf kernel.o kernel.vxbin *.o
# the sensitivity machines load kernels at 8 GB, as in the study (ISPASS.md, "Reproducing a result")
case $b in
  build_b4c4t64|build_b1c16w4t64|build_b1c16w64|build_b4c16w4t64) sa="STARTUP_ADDR=0x200000000" ;;
  *) sa="" ;;
esac
if [ "$p" = 0 ]; then
  make -s $app kernel.vxbin FGC_TOPO=$o FGC_SENDER=$s FGC_TERM=$e $sa > build.log 2>&1
else
  make -s $app kernel.vxbin FGC_DEFS="-DFGC_TOPO=$o -DFGC_SENDER=$s -DFGC_TERM=$e -DFGC_RECV_POLICY=$p" $sa > build.log 2>&1
fi && echo "OK $1" || echo "BUILD_FAIL $1"
