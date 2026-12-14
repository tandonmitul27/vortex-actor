#!/bin/bash
# stop.sh <runner pgid>...: stops a runner and every simulation it started. Each simulation runs under
# `timeout`, which puts it in a process group of its own, so killing the runner's group alone leaves the
# simulations running. Their unfinished runs keep a claim; the next launch.sh clears it and reruns them.
desc() { local c; for c in $(ps -o pid= --ppid "$1"); do echo "$c"; desc "$c"; done; }
for g in "$@"; do
  # the runner first, so it starts nothing new; then its tree, until nothing is left
  kill -STOP -- -"$g" 2>/dev/null
  n=0
  for pass in 1 2 3 4 5; do
    pids=$(for p in $(pgrep -g "$g"); do echo "$p"; desc "$p"; done | sort -u)
    [ -z "$pids" ] && break
    n=$((n + $(echo "$pids" | wc -w)))
    kill -TERM $pids 2>/dev/null; kill -CONT $pids 2>/dev/null
    sleep 2
  done
  echo "pgid $g: stopped $n processes"
done
