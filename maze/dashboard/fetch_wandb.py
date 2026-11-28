#!/usr/bin/env python3
"""Download the run folders that a pod uploaded to Weights & Biases (pod/upload.py) to this computer.

    python maze/dashboard/fetch_wandb.py --out <folder>

Needs the wandb package on THIS computer (`pip install wandb`) and a W&B login: either `wandb login`
done once, or the key in the WANDB_API_KEY environment variable (server.py passes it that way when
you type it into the page).  Each artifact `run-<run id>` of type `maze-run` in the project
`maze-dashboard-results` lands in <folder>/<run id>/.  A run already fetched at the same version is
skipped.  Progress is printed one JSON object per line for server.py.
"""
import argparse
import json
import sys
from pathlib import Path

PROJECT = "maze-dashboard-results"


def say(**kw):
    print(json.dumps(kw), flush=True)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    out = Path(ap.parse_args().out)
    try:
        import wandb
    except ImportError:
        say(error="The wandb package is not installed on this computer. Run:  pip install wandb")
        return 2
    try:
        api = wandb.Api(timeout=60)
        entity = api.default_entity
        collections = list(api.artifact_collections(project_name=f"{entity}/{PROJECT}", type_name="maze-run"))
    except Exception as e:  # noqa: BLE001 -- not logged in, no such project yet, no network
        say(error=f"Could not list results in W&B ({type(e).__name__}: {e}). "
                  "Check the API key, and that a pod has uploaded results.")
        return 1
    fetched = []
    for c in collections:
        if not c.name.startswith("run-"):
            continue
        run_id = c.name[4:]
        art = api.artifact(f"{entity}/{PROJECT}/{c.name}:latest", type="maze-run")
        dest = out / run_id
        mark = dest / "WANDB.json"
        try:
            if json.loads(mark.read_text(encoding="utf-8")).get("digest") == art.digest:
                continue
        except (OSError, ValueError):
            pass
        say(progress=f"fetching {run_id} ({art.size / 1e6:.0f} MB)")
        dest.mkdir(parents=True, exist_ok=True)
        art.download(root=str(dest))
        mark.write_text(json.dumps({"artifact": f"{entity}/{PROJECT}/{c.name}:{art.version}", "digest": art.digest,
                                    "state": (art.metadata or {}).get("state", "")}), encoding="utf-8")
        fetched.append(run_id)
    say(done=fetched, total=len(collections))
    return 0


if __name__ == "__main__":
    sys.exit(main())
