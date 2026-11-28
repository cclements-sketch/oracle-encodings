#!/usr/bin/env python3
"""POD-SIDE: upload every finished run folder to Weights & Biases as an artifact, and CHECK each upload.

  python /workspace/maze/dashboard/pod/upload.py [--no-models]

One artifact per run: project `maze-dashboard-results`, type `maze-run`, name `run-<run id>`, holding
/workspace/dash/runs/<run id>/ (logs, train_loss.csv, eval/metrics.json, per_maze.npz and, unless
--no-models, the *.pt / *.zanj files).  Runs that are done or failed are uploaded; a run whose marker
file UPLOADED.json already matches is skipped.

Exit code 0 means: every finished run is in W&B AND was read back from the server with the same number
of files and the same total size.  finish.sh terminates the pod only on 0 -- anything else (no key, no
network, an API that behaves differently from what this script expects) must end non-zero, so a problem
here can only ever leave the pod's data in place.
"""
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path("/workspace/dash")
PROJECT = "maze-dashboard-results"
MODEL_SUFFIXES = (".pt", ".zanj")


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def files_of(run_dir: Path, models: bool):
    out = []
    for f in sorted(run_dir.rglob("*")):
        rel = f.relative_to(run_dir)
        if not f.is_file() or f.is_symlink() or "wandb" in rel.parts or f.name == "UPLOADED.json":
            continue
        if not models and f.suffix in MODEL_SUFFIXES:
            continue
        out.append((f, rel.as_posix()))
    return out


def main() -> int:
    models = "--no-models" not in sys.argv
    netrc = Path.home() / ".netrc"
    if not (os.environ.get("WANDB_API_KEY") or (netrc.exists() and "api.wandb.ai" in netrc.read_text())):
        log("no W&B key on this pod (run 'Set up pod' with the key): nothing uploaded")
        return 2
    os.environ["WANDB_MODE"] = "online"
    os.environ.setdefault("WANDB_SILENT", "true")
    import wandb

    api = wandb.Api()
    todo = []
    for d in sorted((ROOT / "runs").glob("*")):
        state = (d / "state").read_text().strip() if (d / "state").exists() else ""
        if d.is_dir() and (state == "done" or state.startswith("failed")):
            todo.append((d, state))
    log(f"{len(todo)} finished run(s); models {'included' if models else 'left out'}")
    for d, state in todo:
        files = files_of(d, models)
        size = sum(f.stat().st_size for f, _ in files)
        try:
            mark = json.loads((d / "UPLOADED.json").read_text())
        except (OSError, ValueError):
            mark = {}
        if mark.get("state") == state and mark.get("files") == len(files) and mark.get("size") == size:
            log(f"{d.name}: already uploaded ({mark.get('artifact')})")
            continue
        log(f"{d.name}: uploading {len(files)} files, {size / 1e6:.1f} MB")
        run = wandb.init(project=PROJECT, name=f"upload-{d.name}", job_type="upload-results",
                         config={"run_id": d.name, "state": state, "models": models})
        art = wandb.Artifact(f"run-{d.name}", type="maze-run",
                             metadata={"run_id": d.name, "state": state, "models": models})
        for f, rel in files:
            art.add_file(str(f), name=rel)
        run.log_artifact(art)
        art.wait()                                  # blocks until the server has committed every file
        entity = run.entity
        run.finish()
        # read it back through the public API: this is the check the terminate decision rests on
        remote = api.artifact(f"{entity}/{PROJECT}/run-{d.name}:latest", type="maze-run")
        got_files, got_size = len(remote.manifest.entries), sum(e.size for e in remote.manifest.entries.values())
        if got_files != len(files) or got_size != size:
            log(f"{d.name}: VERIFY FAILED: sent {len(files)} files / {size} bytes, "
                f"W&B has {got_files} files / {got_size} bytes")
            return 1
        name = f"{entity}/{PROJECT}/run-{d.name}:{remote.version}"
        (d / "UPLOADED.json").write_text(json.dumps(
            {"state": state, "files": len(files), "size": size, "artifact": name, "time": time.strftime("%F %T")}))
        log(f"{d.name}: verified in W&B as {name}")
    log("all finished runs are in W&B")
    return 0


if __name__ == "__main__":
    try:
        code = main()
    except BaseException as e:  # noqa: BLE001 -- any surprise must read as "not uploaded"
        log(f"UPLOAD ERROR: {type(e).__name__}: {e}")
        code = 1
    sys.exit(code)
