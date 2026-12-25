#!/usr/bin/env python3
"""POD-SIDE status report for the two-graft dashboard: one JSON object on stdout (standard library only).

server.py pipes this file to `python3 - [run ids ...] [--attn run ids ...]` over ssh, so the pod always answers with the version in
the checkout.  It must never raise: anything it cannot read is left out.

  setup    has "Set up pod" completed since this pod last started (marker on the container disk)
  running  is the tmux session `mtg` (pod/runner.py) alive        queue   run ids still waiting
  jobs     {id: {state, step, steps, has_result, has_ckpt, has_attn, curve}}  one per /workspace/mtg-dash/runs/<id>
           has_ckpt / has_attn: checkpoints/<id>.pt and attention/<id>.json exist (runs queued with --save-ckpt)
           curve = train.py's curve so far, cut down to answer accuracy and loss per evaluation condition
  results  {id: the whole results file} for the run ids given on the command line that have finished
  attention  {id: the whole attention file} for the run ids given after --attn
  status   last lines of /workspace/mtg-dash/STATUS       gpu   nvidia-smi one-liner
"""
import json
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path("/workspace/mtg-dash")


def sh(cmd):
    try:
        return subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=20).stdout.strip()
    except Exception:
        return ""


def tail(path, n_bytes=6000):
    try:
        with open(path, "rb") as f:
            f.seek(0, 2)
            f.seek(max(0, f.tell() - n_bytes))
            return f.read().decode("utf-8", "replace")
    except OSError:
        return ""


def slim(curve):
    return [{"step": c["step"], **{k: {"ans_acc": v.get("ans_acc"), "ans_loss": v.get("ans_loss")}
                                   for k, v in c.items() if isinstance(v, dict)}} for c in curve]


def job(d):
    out = {"state": "queued", "step": None, "steps": None, "has_result": False, "has_ckpt": False, "has_attn": False,
           "curve": [], "error": ""}
    try:
        out["state"] = (d / "state").read_text().strip() or "queued"
    except OSError:
        pass
    m = re.search(r"--steps (\d+)", tail(d / "args"))
    if m:
        out["steps"] = int(m.group(1))
    log = tail(d / "train.log")
    hits = re.findall(r" step (\d+) train ans", log)
    if hits:
        out["step"] = int(hits[-1])
    res = ROOT / "results" / f"{d.name}.json"
    out["has_result"] = res.exists()
    out["has_ckpt"] = (ROOT / "checkpoints" / f"{d.name}.pt").exists()
    out["has_attn"] = (ROOT / "attention" / f"{d.name}.json").exists()
    if out["state"].startswith("failed"):
        lines = [ln for ln in log.strip().splitlines() if ln.strip()]
        out["error"] = lines[-1][-300:] if lines else ""
    if out["state"] == "training":
        try:
            out["curve"] = slim(json.loads(Path(str(res) + ".partial").read_text())["curve"])
        except (OSError, ValueError, KeyError, TypeError, AttributeError):
            pass
    return out


def main():
    argv = sys.argv[1:]
    cut = argv.index("--attn") if "--attn" in argv else len(argv)
    wanted = [a for a in argv[:cut] if re.fullmatch(r"[A-Za-z0-9_.-]+", a)]
    wanted_attn = [a for a in argv[cut + 1:] if re.fullmatch(r"[A-Za-z0-9_.-]+", a)]
    running = subprocess.run("tmux has-session -t mtg", shell=True, capture_output=True).returncode == 0
    jobs = {}
    for d in sorted((ROOT / "runs").glob("*")):
        if d.is_dir():
            try:
                jobs[d.name] = job(d)
            except Exception as e:      # one unreadable run must not hide the others
                jobs[d.name] = {"state": "queued", "step": None, "steps": None, "has_result": False, "has_ckpt": False,
                                "has_attn": False, "curve": [],
                                "error": f"status unreadable ({type(e).__name__})"}
    q = ROOT / "queue.txt"
    queue = [ln.split()[0] for ln in q.read_text().splitlines() if ln.strip()] if q.exists() else []
    for name, j in jobs.items():
        if not running and j["state"] == "training":       # the session died under it (pod restart, Cancel runs)
            j["state"] = "failed: interrupted during training"
        if not running and j["state"] == "queued" and name not in queue:
            j["state"] = "failed: cancelled before it started"
    results = {}
    for name in wanted[:60]:
        try:
            results[name] = json.loads((ROOT / "results" / f"{name}.json").read_text())
        except (OSError, ValueError):
            pass
    attention = {}
    for name in wanted_attn[:20]:
        try:
            attention[name] = json.loads((ROOT / "attention" / f"{name}.json").read_text())
        except (OSError, ValueError):
            pass
    print(json.dumps({
        "setup": Path("/root/.mtg-dashboard-setup-ok").exists(),
        "wandb_key": (Path.home() / ".netrc").exists() and "api.wandb.ai" in tail(Path.home() / ".netrc"),
        "running": running, "queue": queue, "jobs": jobs, "results": results, "attention": attention,
        "parallel": tail(ROOT / "parallel", 20).strip(),
        "status": tail(ROOT / "STATUS", 3000).splitlines()[-14:],
        "gpu": sh("nvidia-smi --query-gpu=name,utilization.gpu,memory.used,memory.total --format=csv,noheader"),
    }))


if __name__ == "__main__":
    main()
