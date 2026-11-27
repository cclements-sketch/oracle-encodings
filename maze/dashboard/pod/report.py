#!/usr/bin/env python3
"""POD-SIDE status report for the dashboard: one JSON object on stdout (standard library only).

  python3 /workspace/maze/dashboard/pod/report.py

  jobs     {id: {state, progress "iter i/n loss=x", n_steps, rows}}   one per /workspace/dash/runs/<id>
           rows = eval_ckpts.py's metrics.json rows (written checkpoint by checkpoint, so partial while scoring)
           n_steps = training steps taken (lines of train_loss.csv): the x position of the final checkpoint
  queue    job ids still waiting          current  id being worked on (or null)
  running  is the tmux session `dash` alive
  status   last lines of /workspace/dash/STATUS        gpu  nvidia-smi one-liner
"""
import json
import re
import subprocess
from pathlib import Path

ROOT = Path("/workspace/dash")


def sh(cmd):
    try:
        return subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=20).stdout.strip()
    except Exception:
        return ""


def tail(path, n_bytes=20000):
    try:
        with open(path, "rb") as f:
            f.seek(0, 2)
            f.seek(max(0, f.tell() - n_bytes))
            return f.read().decode("utf-8", "replace")
    except OSError:
        return ""


def clean(x):  # NaN (len_ratio before anything is solved) is not valid JSON
    return None if isinstance(x, float) and x != x else x


def job(d):
    out = {"state": (d / "state").read_text().strip() if (d / "state").exists() else "queued",
           "progress": "", "n_steps": None, "rows": []}
    hits = re.findall(r"iter \d+/\d+ loss=[0-9.]+", tail(d / "train.log"))
    if hits:
        out["progress"] = hits[-1]
    for run in sorted((d / "run").glob("*/")):
        loss = run / "train_loss.csv"
        if loss.exists():
            last = tail(loss, 200).strip().splitlines()[-1].split(",")[0]
            if last.isdigit():
                out["n_steps"] = int(last) + 1
        m = run / "eval" / "metrics.json"
        if m.exists():
            try:
                rows = json.loads(m.read_text())["rows"]
                out["rows"] = [{k: clean(v) for k, v in r.items()} for r in rows]
            except (ValueError, KeyError):
                pass  # caught mid-write; the next poll gets it
    if out["state"] == "evaluating":
        out["progress"] = f"{len({r['iteration'] for r in out['rows']})} checkpoints scored"
    return out


def main():
    q = ROOT / "queue.txt"
    cur = ROOT / "current"
    running = subprocess.run("tmux has-session -t dash", shell=True, capture_output=True).returncode == 0
    jobs = {d.name: job(d) for d in sorted((ROOT / "runs").glob("*")) if d.is_dir()}
    if not running:  # the session died under a job (pod restart, Stop): don't show it as still going
        for j in jobs.values():
            if j["state"] in ("testing", "dataset", "training", "evaluating"):
                j["state"] = "failed: interrupted during " + j["state"]
    queue = [ln.split()[0] for ln in q.read_text().splitlines() if ln.strip()] if q.exists() else []
    for name, j in jobs.items():  # queued on paper but no longer in the queue (Stop cleared it)
        if j["state"] == "queued" and name not in queue and not running:
            j["state"] = "failed: cancelled before it started"
    print(json.dumps({
        "jobs": jobs,
        "queue": queue,
        "current": cur.read_text().split()[0] if running and cur.exists() and cur.read_text().strip() else None,
        "running": running,
        "status": tail(ROOT / "STATUS", 3000).splitlines()[-12:],
        "gpu": sh("nvidia-smi --query-gpu=name,utilization.gpu,memory.used,memory.total --format=csv,noheader"),
    }))


if __name__ == "__main__":
    main()
