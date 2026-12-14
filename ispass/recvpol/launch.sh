#!/bin/bash
# launch.sh <jobs file>...: starts run.sh detached (new session, no terminal), so the runs go on
# after the SSH session or the shell closes. Prints the process group id; stop everything with
#   stop.sh <pgid>   (not kill -- -<pgid>: each simulation runs in a process group of its own)
here=$(dirname "$(readlink -f "$0")")
export R=${R:-$HOME/ispass_results/recvpol}
export P=${P:-24}
mkdir -p "$R"
# a run stopped midway leaves its claim; clear them, but only when no run is going
if ! pgrep -f "$here/one.sh" > /dev/null; then
  find "$R" -type d -name claim -prune -exec rmdir {} + 2>/dev/null
fi
jobs=(); for j in "$@"; do jobs+=("$(readlink -f "$j")"); done
setsid nohup "$here/run.sh" "${jobs[@]}" > "$R/nohup.log" 2>&1 < /dev/null &
pid=$!
echo "$pid" > "$R/launch.pid"
echo "started pgid $pid; results in $R (runs.txt, run.log); stop with: $here/stop.sh $pid"
