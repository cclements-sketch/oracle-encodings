#!/bin/bash
# POD-SIDE: what happens when the queue has drained.  Called by queue.sh; works with your computer off.
#
# Reads /workspace/dash/finish.conf (written by the dashboard):
#   MODE=none | download-stop | upload-terminate      MODELS=1|0      TRAIN_ONLINE=1|0
# Only MODE=upload-terminate does anything here:
#   1. upload.py puts every finished run in Weights & Biases and reads each one back to check it;
#   2. only if that check passed: TERMINATE the pod (this deletes the pod and its /workspace);
#   3. if the upload failed or could not be checked: STOP the pod instead, so the results stay on
#      /workspace and nothing is lost.
# Exit code 10 = new jobs were queued meanwhile: queue.sh goes back to work instead.
ROOT=/workspace/dash; HERE="$(cd "$(dirname "$0")" && pwd)"
say() { echo "[$(date +%H:%M:%S)] $1" >> $ROOT/STATUS; }
MODE=none; MODELS=1
[ -f $ROOT/finish.conf ] && . $ROOT/finish.conf
[ "$MODE" = upload-terminate ] || exit 0

# RunPod puts the pod id and a key limited to this pod in the container's environment; a tmux/ssh shell
# does not always inherit them.
[ -f /etc/rp_environment ] && . /etc/rp_environment 2>/dev/null
if [ -z "$RUNPOD_POD_ID" ] && [ -r /proc/1/environ ]; then
  while IFS= read -r -d '' kv; do
    case "$kv" in RUNPOD_POD_ID=*|RUNPOD_API_KEY=*) export "$kv";; esac
  done < /proc/1/environ
fi
stop_pod() {   # keeps /workspace
  runpodctl pod stop "$RUNPOD_POD_ID" >> $ROOT/finish.log 2>&1 || runpodctl stop pod "$RUNPOD_POD_ID" >> $ROOT/finish.log 2>&1
}
terminate_pod() {   # deletes the pod; `pod delete` is the current runpodctl spelling, `remove pod` the older one
  runpodctl pod delete "$RUNPOD_POD_ID" >> $ROOT/finish.log 2>&1 || runpodctl remove pod "$RUNPOD_POD_ID" >> $ROOT/finish.log 2>&1
}

say "runs finished: uploading results to Weights & Biases"
args=""; [ "$MODELS" = 0 ] && args="--no-models"
python -u "$HERE/upload.py" $args >> $ROOT/upload.log 2>&1; rc=$?

# jobs queued while uploading? then the pod is still needed
flock $ROOT/queue.lock bash -c "[ -s $ROOT/queue.txt ]" && { say "new runs were queued: not shutting down"; exit 10; }

if [ -z "$RUNPOD_POD_ID" ] || ! command -v runpodctl >/dev/null; then
  say "CANNOT SHUT DOWN: RUNPOD_POD_ID or runpodctl is missing. The pod is STILL RUNNING (upload exit code $rc)."
  exit 1
fi
sync
if [ $rc -eq 0 ]; then
  say "upload verified: terminating the pod"
  terminate_pod && exit 0
  say "terminate did not work (see finish.log): stopping the pod instead"
else
  say "UPLOAD FAILED or unverified (exit code $rc, see upload.log): stopping the pod instead of terminating, results stay on /workspace"
fi
stop_pod && exit 0
say "COULD NOT STOP THE POD EITHER (see finish.log). The pod is STILL RUNNING."
exit 1
