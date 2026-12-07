#!/bin/bash
# exits (and so wakes Claude) on the first cycle DIFF vs v1, a FAIL, or both sweeps ALL DONE
cd /home/mitul/hparch-actor/results/ispass_v2
while sleep 900; do
  python3 cmp_v1.py 2>/dev/null | grep -q '^DIFF' && { echo "DIFF found"; python3 cmp_v1.py | tail -5; exit 1; }
  grep -qs " FAIL " runs.txt && { echo "FAIL found"; grep " FAIL " runs.txt; exit 1; }
  [ "$(grep -c "ALL DONE" runs.txt 2>/dev/null)" -ge 2 ] && { echo "ALL DONE"; python3 cmp_v1.py | tail -1; exit 0; }
done
