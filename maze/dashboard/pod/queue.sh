#!/bin/bash
# POD-SIDE queue runner for the dashboard: pops one line at a time from /workspace/dash/queue.txt and hands
# it to worker.sh, until the queue is empty.  Each line is worker.sh's arguments, space separated
# (nine, plus the optional path length of the length-generalisation experiment and the optional positional embedding).
# The dashboard starts this in the tmux session `dash` and appends lines under the same lock (queue.lock).
# When the queue is empty it calls finish.sh, which may upload the results and shut the pod down.
ROOT=/workspace/dash; Q=$ROOT/queue.txt; HERE="$(cd "$(dirname "$0")" && pwd)"
mkdir -p $ROOT/runs
while :; do
  line=$(flock $ROOT/queue.lock bash -c "[ -s $Q ] || exit 0; head -n 1 $Q; tail -n +2 $Q > $Q.tmp; mv $Q.tmp $Q")
  if [ -z "$line" ]; then
    echo "[$(date +%H:%M:%S)] queue empty" >> $ROOT/STATUS
    rm -f $ROOT/current
    bash "$HERE/finish.sh"       # upload + shut down, if the dashboard asked for it (see finish.sh)
    [ $? -eq 10 ] && continue    # new jobs arrived while it was uploading
    break
  fi
  echo "$line" > $ROOT/current
  # shellcheck disable=SC2086
  bash "$HERE/worker.sh" $line
  rm -f $ROOT/current
done
