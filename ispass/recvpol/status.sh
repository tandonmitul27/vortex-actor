#!/bin/bash
# status.sh [jobs file]: progress of the receive-policy runs (counts by status, the runner's log, live sims).
R=${R:-$HOME/ispass_results/recvpol}
[ -n "$1" ] && echo "jobs in $1: $(wc -l < "$1")"
echo "finished: $(wc -l < "$R/runs.txt" 2>/dev/null || echo 0)"
awk '{print $6}' "$R/runs.txt" 2>/dev/null | sort | uniq -c
echo "simulations running now: $(pgrep -fc '^/.*/rp_fgc_[a-z]+_o[0-9]s[0-9]e[0-9]_p[0-9]/fgc_')"
tail -3 "$R/run.log" 2>/dev/null
pid=$(cat "$R/launch.pid" 2>/dev/null)
[ -n "$pid" ] && { kill -0 "$pid" 2>/dev/null && echo "runner (pgid $pid) is running" || echo "runner (pgid $pid) has exited"; }
exit 0
