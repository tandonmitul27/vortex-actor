#!/bin/bash
# run.sh <jobs file>...: runs the job lists in order through one.sh, P at a time (env P, default 24).
# Use launch.sh to run it detached from the terminal.
here=$(dirname "$(readlink -f "$0")")
export R=${R:-$HOME/ispass_results/recvpol}
P=${P:-24}
mkdir -p "$R"
for j in "$@"; do
  J=$(readlink -f "$j")
  echo "$(date '+%F %T') start $J ($(wc -l < "$J") jobs, $P at a time)" >> "$R/run.log"
  tr '\n' '\0' < "$J" | xargs -0 -P "$P" -I{} "$here/one.sh" "{}"
  echo "$(date '+%F %T') done $J" >> "$R/run.log"
done
echo "$(date '+%F %T') ALL DONE" >> "$R/run.log"
