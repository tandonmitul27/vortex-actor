#!/bin/bash
# runs a job list 8 at a time through xexp/one.sh: run.sh <jobs file>
cd /home/mitul/hparch-actor/results/ispass_v2/xexp
echo "$(date '+%m-%d %T') start $1" >> run.log
tr '\n' '\0' < $1 | xargs -0 -P 8 -I{} ./one.sh "{}"
echo "$(date '+%m-%d %T') done $1" >> run.log
