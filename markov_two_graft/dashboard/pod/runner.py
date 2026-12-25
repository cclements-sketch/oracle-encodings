#!/usr/bin/env python3
"""POD-SIDE queue runner for the two-graft dashboard (standard library only).

Started by the dashboard in the tmux session `mtg`.  Takes lines from /workspace/mtg-dash/queue.txt
(`<run id> <train.py arguments ...>`, appended by the dashboard under queue.lock) and trains up to N runs
at once, N = the number in /workspace/mtg-dash/parallel (default 4).  Exits when the queue is empty and
nothing is training.

Per run, in /workspace/mtg-dash/runs/<id>/:  state (queued | training | done | failed: ...), args, train.log.
Results are train.py's own files in /workspace/mtg-dash/results/ (<id>.json, and <id>.json.partial while training).
A run queued with --save-ckpt also leaves checkpoints/<id>.pt and attention/<id>.json there, and counts as done
only once both exist: a run that was trained before without a checkpoint is trained again.

With N > 1 the runs share the GPU through CUDA MPS, as markov_graft/pod_launch.sh does: without it several
small runs on one GPU are slower than one after another.  The MPS daemon is restarted whenever the runner
starts with nothing training (a killed client can leave it refusing new ones).  If the daemon cannot be
started the runs go ahead without it.
"""
import fcntl
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path("/workspace/mtg-dash")
CODE = Path("/workspace/mtg/markov_two_graft")
MPS = {"CUDA_MPS_PIPE_DIRECTORY": "/tmp/mps_pipe", "CUDA_MPS_LOG_DIRECTORY": "/tmp/mps_log"}


def say(text):
    with open(ROOT / "STATUS", "a") as f:
        f.write(f"[{time.strftime('%H:%M:%S')}] {text}\n")


def pop():
    """Take the first line off the queue, under the lock the dashboard appends with."""
    with open(ROOT / "queue.lock", "w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        q = ROOT / "queue.txt"
        lines = [ln for ln in q.read_text().splitlines() if ln.strip()] if q.exists() else []
        if not lines:
            return None
        q.write_text("".join(ln + "\n" for ln in lines[1:]))
        return lines[0]


def complete(job, args):
    """Is everything this run was asked for on disk?"""
    if not (ROOT / "results" / f"{job}.json").exists():
        return False
    return "--save-ckpt" not in args or ((ROOT / "checkpoints" / f"{job}.pt").exists()
                                         and (ROOT / "attention" / f"{job}.json").exists())


def parallel():
    try:
        return max(1, min(16, int((ROOT / "parallel").read_text().strip())))
    except (OSError, ValueError):
        return 4


def start_mps():
    """-> extra environment for the training processes ({} = run without MPS)."""
    if shutil.which("nvidia-cuda-mps-control") is None:
        say("nvidia-cuda-mps-control not found: runs share the GPU without MPS")
        return {}
    env = {**os.environ, **MPS}
    for d in MPS.values():
        os.makedirs(d, exist_ok=True)
    subprocess.run("echo quit | nvidia-cuda-mps-control", shell=True, env=env, capture_output=True)
    time.sleep(2)
    rc = subprocess.run(["nvidia-cuda-mps-control", "-d"], env=env, capture_output=True).returncode
    time.sleep(2)
    if rc != 0:
        say("could not start the MPS daemon: runs share the GPU without it")
        return {}
    return dict(MPS)


def main():
    (ROOT / "runs").mkdir(parents=True, exist_ok=True)
    (ROOT / "results").mkdir(exist_ok=True)
    extra = start_mps() if parallel() > 1 else {}
    env = {**os.environ, **extra, "PYTHONUNBUFFERED": "1", "OMP_NUM_THREADS": "4", "MKL_NUM_THREADS": "4"}
    live = {}                                                   # run id -> (process, log file, arguments)
    while True:
        for job, (proc, log, args) in list(live.items()):
            rc = proc.poll()
            if rc is None:
                continue
            log.close()
            del live[job]
            ok = rc == 0 and complete(job, args)
            (ROOT / "runs" / job / "state").write_text("done\n" if ok else f"failed: train.py exited with code {rc}\n")
            say(f"{job}: {'done' if ok else f'FAILED (exit code {rc}, see runs/{job}/train.log)'}")
        while len(live) < parallel():
            line = pop()
            if line is None:
                break
            job, *args = line.split()
            d = ROOT / "runs" / job
            d.mkdir(parents=True, exist_ok=True)
            if complete(job, args):
                (d / "state").write_text("done\n")
                say(f"{job}: already done, skipped")
                continue
            (d / "args").write_text(" ".join(args) + "\n")
            (d / "state").write_text("training\n")
            log = open(d / "train.log", "w")
            cmd = [sys.executable, "-u", str(CODE / "train.py"), *args, "--out", str(ROOT / "results")]
            live[job] = (subprocess.Popen(cmd, cwd=CODE, env=env, stdout=log, stderr=subprocess.STDOUT), log, args)
            say(f"{job}: training ({len(live)} at once)")
        if not live:
            say("queue empty")
            return
        time.sleep(2)


if __name__ == "__main__":
    main()
