#!/bin/bash
# POD-SIDE queue runner for the dashboard: pops one line at a time from /workspace/dash/queue.txt and hands
# it to worker.sh, until the queue is empty.  Each line is worker.sh's nine arguments, space separated.
# The dashboard starts this in the tmux session `dash` and appends lines under the same lock (queue.lock).
ROOT=/workspace/dash; Q=$ROOT/queue.txt; HERE="$(cd "$(dirname "$0")" && pwd)"
mkdir -p $ROOT/runs
while :; do
  line=$(flock $ROOT/queue.lock bash -c "[ -s $Q ] || exit 0; head -n 1 $Q; tail -n +2 $Q > $Q.tmp; mv $Q.tmp $Q")
  [ -z "$line" ] && break
  echo "$line" > $ROOT/current
  # shellcheck disable=SC2086
  bash "$HERE/worker.sh" $line
  rm -f $ROOT/current
done
echo "[$(date +%H:%M:%S)] queue empty" >> $ROOT/STATUS
