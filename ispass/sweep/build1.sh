#!/bin/bash
# build one design dir: "tree app o s e"
V=/home/mitul/hparch-actor/ispass/vortex; read -r b app o s e <<< "$1"
d=$V/$b/tests/regression/s1_${app}_o${o}s${s}e${e}
mkdir -p $d; cp $V/tests/regression/$app/Makefile $d/
cd $d && rm -f $app kernel.elf kernel.o kernel.vxbin *.o
make -s $app kernel.vxbin FGC_TOPO=$o FGC_SENDER=$s FGC_TERM=$e > build.log 2>&1 && echo "OK $1" || echo "BUILD_FAIL $1"
