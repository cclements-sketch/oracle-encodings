#!/usr/bin/env python3
"""Local dashboard for the graft-code experiments (maze/core/codes_*.py) on a RunPod pod.

    python maze/dashboard/server.py            # then open http://127.0.0.1:8765
    python maze/dashboard/server.py --port 9000 --no-browser

Standard library only, runs on Windows / macOS / Linux.  The only outside program it needs is the
OpenSSH client (`ssh`, built into Windows 10+).  The page (static/) talks to this server; this
server talks to the pod over ssh.  It listens on 127.0.0.1 only.

What it does
  Pod tab          store the pod's ssh address (local/pod.json, git-ignored), test it, and set the pod up:
                   ship maze/core + the evaluator + pod/ scripts, install maze-transformer, tmux.
  Experiments tab  every graft code registered in maze/core/codes_*.py is one experiment.  Launching one
                   queues two training runs on the pod -- the grafted model and the ungrafted baseline with
                   the same grid / seed / data / epochs (the baseline is trained once and shared) -- each
                   followed by maze/paper/curves/eval_ckpts.py over its checkpoints.
  Results tab      solve rate (eval_ckpts "solved", true world) against training step, grafted vs ungrafted.
                   Results are cached under local/results/ so the tab still works once the pod is gone.

Pod layout: code in /workspace/maze, everything this dashboard writes in /workspace/dash (see pod/worker.sh).
"""

from __future__ import annotations

import argparse
import ast
import io
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
import tarfile
import tempfile
import threading
import time
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path, PurePosixPath

HERE = Path(__file__).resolve().parent
MAZE_ROOT = HERE.parent
REPO_ROOT = MAZE_ROOT.parent
STATIC = HERE / "static"
LOCAL = HERE / "local"                  # git-ignored: pod address, cached results
RESULTS = LOCAL / "results"
POD_CFG = LOCAL / "pod.json"
KNOWN_HOSTS = LOCAL / "known_hosts"     # private to the dashboard; wiped when the pod address changes

AUTO_CFG = LOCAL / "auto.json"          # "when the runs finish" settings

REMOTE_DASH = "/workspace/dash"
# "Set up pod" completed.  Kept on the container disk on purpose: stopping a pod wipes that disk (and with
# it the pip packages and tmux that setup installed) while /workspace survives, so a restarted pod must
# read as "not set up".
SETUP_MARK = "/root/.maze-dashboard-setup-ok"
REMOTE_POD = "/workspace/maze/dashboard/pod"
ACTIVE = ("testing", "dataset", "training", "evaluating")
JOB_RE = re.compile(r"^g(\d+)-s(\d+)-n(\d+)-e(\d+)-(?:base|([a-z0-9]+)-(fixed|trainable)-(ae|oe))$")
TEXT_SUFFIXES = {".py", ".sh", ".md", ".txt", ".json", ".toml", ".cfg", ".yaml", ".yml", ".lock", ".ini"}


# ---------------------------------------------------------------------------------------------
# experiments = graft codes registered in maze/core/codes_*.py
# ---------------------------------------------------------------------------------------------
def discover_codes() -> list[dict]:
    """One entry per @register class in maze/core/codes_*.py (read with ast: no torch needed here).
    `wired` says whether maze/core/train.py accepts the name as --inject_code."""
    train_src = (MAZE_ROOT / "core" / "train.py").read_text(encoding="utf-8")
    m = re.search(r"^GRAFT_CODES\s*=\s*\(([^)]*)\)", train_src, re.M)
    wired = set(re.findall(r"[\"']([\w-]+)[\"']", m.group(1))) if m else set()
    out = []
    for path in sorted((MAZE_ROOT / "core").glob("codes_*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        module_doc = (ast.get_docstring(tree) or "").strip().splitlines()
        for node in tree.body:
            if not isinstance(node, ast.ClassDef):
                continue
            if not any(getattr(d, "id", getattr(d, "attr", None)) == "register" for d in node.decorator_list):
                continue
            name = None
            for stmt in node.body:
                if (isinstance(stmt, ast.Assign) and len(stmt.targets) == 1
                        and getattr(stmt.targets[0], "id", None) == "name"
                        and isinstance(stmt.value, ast.Constant)):
                    name = str(stmt.value.value)
            if not name or not re.fullmatch(r"[a-z0-9]+", name):
                continue
            doc = re.split(r"(?<=\.)\s", " ".join((ast.get_docstring(node) or "").split()), maxsplit=1)[0]  # first sentence
            out.append({
                "name": name, "cls": node.name, "file": f"maze/core/{path.name}",
                "summary": doc or (module_doc[0] if module_doc else ""),
                "module_summary": module_doc[0] if module_doc else "",
                "wired": name in wired,
            })
    for c in out:   # a file with a single code describes it best in its module docstring's first line
        if c["module_summary"] and sum(o["file"] == c["file"] for o in out) == 1:
            c["summary"] = c["module_summary"]
    return out


# ---------------------------------------------------------------------------------------------
# pod address + ssh
# ---------------------------------------------------------------------------------------------
def load_cfg() -> dict:
    try:
        return json.loads(POD_CFG.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {"host": "", "port": "", "user": "root", "key": ""}


def clean_cfg(d: dict) -> dict:
    host, user = str(d.get("host", "")).strip(), str(d.get("user", "")).strip()
    port, key = str(d.get("port", "")).strip(), str(d.get("key", "")).strip().strip('"')
    if not re.fullmatch(r"[A-Za-z0-9._-]+", host) or host.startswith("-"):
        raise ValueError("Host must be an IP address, a host name or an ssh alias.")
    if user and not re.fullmatch(r"[A-Za-z0-9._-]+", user):
        raise ValueError("User may only contain letters, digits, dot, dash and underscore.")
    if port and not (port.isdigit() and 0 < int(port) < 65536):
        raise ValueError("Port must be a number between 1 and 65535.")
    if key and not Path(key).expanduser().is_file():
        raise ValueError(f"Key file not found: {key}")
    return {"host": host, "port": port, "user": user, "key": key}


class PassphraseNeeded(RuntimeError):
    """The ssh key is locked: the page answers this by asking for the passphrase and retrying."""


PASSPHRASE: dict = {"value": None}      # memory only: asked again after the server restarts


def key_files(cfg: dict) -> list[Path]:
    """The key ssh will offer: the configured file, else the usual defaults that exist."""
    if cfg.get("key"):
        return [Path(cfg["key"]).expanduser()]
    return [p for n in ("id_ed25519", "id_rsa", "id_ecdsa") if (p := Path.home() / ".ssh" / n).is_file()]


def key_locked(path: Path) -> bool:
    """Does this key file need a passphrase?  (ssh-keygen can read it with an empty one if not.)"""
    if shutil.which("ssh-keygen") is None:
        return True
    try:
        return subprocess.run(["ssh-keygen", "-y", "-P", "", "-f", str(path)], capture_output=True,
                              stdin=subprocess.DEVNULL, timeout=20, **detached()).returncode != 0
    except (OSError, subprocess.SubprocessError):
        return True


def detached() -> dict:
    """Popen arguments that leave ssh without a console, so it asks SSH_ASKPASS instead of the terminal
    this server was started from (and never blocks there waiting for typing)."""
    if os.name == "nt":
        return {"creationflags": 0x08000000}        # CREATE_NO_WINDOW
    return {"start_new_session": True}


def ssh_env() -> dict:
    """Environment for one ssh call.  With a passphrase in memory, ssh is pointed at askpass.py."""
    env = os.environ.copy()
    if PASSPHRASE["value"] is None:
        return env
    LOCAL.mkdir(exist_ok=True)
    helper = HERE / "askpass.py"
    if os.name == "nt":
        wrapper = LOCAL / "askpass.cmd"
        text = f'@"{sys.executable}" "{helper}" %*\r\n'
    else:
        wrapper = LOCAL / "askpass.sh"
        text = f"#!/bin/sh\nexec {shlex.quote(sys.executable)} {shlex.quote(str(helper))} \"$@\"\n"
    if not wrapper.exists() or wrapper.read_text(encoding="utf-8") != text:
        wrapper.write_text(text, encoding="utf-8", newline="")
        wrapper.chmod(0o700)
    env.update(SSH_ASKPASS=str(wrapper), SSH_ASKPASS_REQUIRE="force", MAZE_DASH_PASSPHRASE=PASSPHRASE["value"])
    env.setdefault("DISPLAY", "localhost:0")        # older ssh only uses SSH_ASKPASS when DISPLAY is set
    return env


def check_auth(rc: int, text: str):
    """Turn ssh's 'Permission denied' into PassphraseNeeded when a locked key is the likely reason."""
    if rc != 255 or "Permission denied" not in text:
        return
    cfg = load_cfg()
    if PASSPHRASE["value"] is not None:
        PASSPHRASE["value"] = None
        raise PassphraseNeeded("That passphrase did not work (or the pod does not accept this key). Try again.")
    locked = [p for p in key_files(cfg) if key_locked(p)]
    if locked:
        raise PassphraseNeeded(f"The ssh key {locked[0]} is protected by a passphrase.")


def ssh_argv(cfg: dict, remote_cmd: str) -> list[str]:
    if not cfg.get("host"):
        raise RuntimeError("No pod address yet. Fill in the Pod tab first.")
    if shutil.which("ssh") is None:
        raise RuntimeError("`ssh` was not found on PATH. Install the OpenSSH client "
                           "(Windows: Settings > Optional features > OpenSSH Client).")
    LOCAL.mkdir(exist_ok=True)
    # BatchMode stops ssh from asking anything; with a passphrase in memory it may ask (askpass.py answers),
    # but only once and never for a password
    ask = (["-o", "BatchMode=yes"] if PASSPHRASE["value"] is None else
           ["-o", "BatchMode=no", "-o", "NumberOfPasswordPrompts=1", "-o", "PasswordAuthentication=no",
            "-o", "KbdInteractiveAuthentication=no"])
    argv = ["ssh", *ask, "-o", "ConnectTimeout=15", "-o", "StrictHostKeyChecking=no",
            "-o", f"UserKnownHostsFile={KNOWN_HOSTS}", "-o", "LogLevel=ERROR", "-o", "ServerAliveInterval=30"]
    if cfg.get("port"):
        argv += ["-p", str(cfg["port"])]
    if cfg.get("key"):
        argv += ["-i", str(Path(cfg["key"]).expanduser()), "-o", "IdentitiesOnly=yes"]
    argv.append(f"{cfg['user']}@{cfg['host']}" if cfg.get("user") else cfg["host"])
    argv.append(remote_cmd)
    return argv


def ssh(remote_cmd: str, stdin: bytes | None = None, timeout: int = 60) -> tuple[int, str]:
    """Run one command on the pod. -> (exit code, stdout + stderr)."""
    try:
        p = subprocess.run(ssh_argv(load_cfg(), remote_cmd), input=stdin, timeout=timeout,
                           stdout=subprocess.PIPE, stderr=subprocess.STDOUT, env=ssh_env(),
                           stdin=None if stdin is not None else subprocess.DEVNULL, **detached())
    except subprocess.TimeoutExpired:
        return 124, f"ssh timed out after {timeout}s"
    text = p.stdout.decode("utf-8", "replace")
    check_auth(p.returncode, text)
    return p.returncode, text


# ---------------------------------------------------------------------------------------------
# background task (pod setup) with a log the page polls
# ---------------------------------------------------------------------------------------------
class Task:
    def __init__(self):
        self.lock = threading.Lock()
        self.name, self.running, self.ok, self.lines = "", False, None, []

    def log(self, line: str):
        with self.lock:
            self.lines.extend(line.rstrip("\n").splitlines() or [""])
            del self.lines[:-400]

    def snapshot(self) -> dict:
        with self.lock:
            return {"name": self.name, "running": self.running, "ok": self.ok, "lines": list(self.lines)}

    def start(self, name: str, fn, *args) -> bool:
        with self.lock:
            if self.running:
                return False
            self.name, self.running, self.ok, self.lines = name, True, None, []

        def run():
            ok = False
            try:
                fn(*args)
                ok = True
            except Exception as e:  # shown in the page's log
                self.log(f"FAILED: {e}")
            with self.lock:
                self.running, self.ok = False, ok

        threading.Thread(target=run, daemon=True).start()
        return True


TASK = Task()


def stream(remote_cmd: str, stdin: bytes | None = None, timeout: int = 1800):
    """Run on the pod, copying its output to the task log line by line; raise on a non-zero exit."""
    p = subprocess.Popen(ssh_argv(load_cfg(), remote_cmd), stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                         stdin=subprocess.PIPE if stdin is not None else subprocess.DEVNULL,
                         env=ssh_env(), **detached())
    if stdin is not None:
        def feed():
            try:
                p.stdin.write(stdin)
                p.stdin.close()
            except OSError:
                pass
        threading.Thread(target=feed, daemon=True).start()
    killer = threading.Timer(timeout, p.kill)
    killer.start()
    try:
        for raw in p.stdout:
            TASK.log(raw.decode("utf-8", "replace"))
        rc = p.wait()
    finally:
        killer.cancel()
    if rc != 0:
        raise RuntimeError(f"remote command exited with code {rc}")


def pack(paths: list[tuple[Path, str]], skip_dirs: set[str]) -> bytes:
    """tar.gz of (local path, name on the pod) pairs.  Text files are shipped with LF line endings
    and scripts as executable, so a Windows checkout (CRLF, no mode bits) still runs on the pod."""
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tar:
        def add(src: Path, arc: str):
            if src.is_dir():
                if src.name in skip_dirs:
                    return
                for child in sorted(src.iterdir()):
                    add(child, f"{arc}/{child.name}")
                return
            if src.suffix in (".pyc", ".pt", ".zanj", ".npz") or not src.is_file():
                return
            data = src.read_bytes()
            if src.suffix in TEXT_SUFFIXES:
                data = data.replace(b"\r\n", b"\n")
            info = tarfile.TarInfo(arc)
            info.size, info.mtime = len(data), int(src.stat().st_mtime)
            info.mode = 0o755 if src.suffix == ".sh" else 0o644
            tar.addfile(info, io.BytesIO(data))
        for src, arc in paths:
            if not src.exists():
                raise RuntimeError(f"missing in this checkout: {src}")
            add(src, arc)
    return buf.getvalue()


UNTAR = "mkdir -p /workspace && tar -C /workspace --no-same-owner --no-same-permissions -xzf -"


def submodule_pin(name: str) -> tuple[str, str]:
    """(url, commit) of a submodule as recorded in this checkout ('' when git can't tell)."""
    url = ""
    try:
        text = (REPO_ROOT / ".gitmodules").read_text(encoding="utf-8")
        m = re.search(r'\[submodule "%s"\][^\[]*?url\s*=\s*(\S+)' % re.escape(name), text)
        url = m.group(1) if m else ""
        out = subprocess.run(["git", "-C", str(REPO_ROOT), "ls-tree", "HEAD", name],
                             capture_output=True, text=True, timeout=20).stdout.split()
        return url, (out[2] if len(out) >= 3 and re.fullmatch(r"[0-9a-f]{40}", out[2]) else "")
    except (OSError, subprocess.SubprocessError):
        return url, ""


# maze-transformer's dependencies keep numpy at 1.x, but pip also pulls the newest pyarrow (through
# `datasets`, which transformer_lens imports), and new pyarrow releases refuse to load without numpy 2.
# pyarrow's package metadata does not say so, so pip cannot notice.  If pyarrow does not import, step
# back through older releases until `datasets` loads; numpy and everything else are left alone.
PYARROW_FIX = (
    "python -c 'import pyarrow' 2>/dev/null || { "
    "echo '     pyarrow does not load with the installed numpy; looking for an older pyarrow that does'; "
    "for v in 21.0.0 20.0.0 19.0.1 18.1.0 17.0.0; do "
    "pip install -q --break-system-packages pyarrow==$v 2>&1 | grep -v -i 'warning\\|notice' | tail -1; "
    "if python -c 'import pyarrow, datasets' 2>/dev/null; then echo \"     using pyarrow $v\"; break; fi; "
    "done; }; "
)


def setup_pod(wandb_key: str):
    TASK.log("1/5  checking the connection")
    stream("echo connected to $(hostname); nvidia-smi --query-gpu=name,memory.total --format=csv,noheader", timeout=60)

    TASK.log("2/5  shipping maze/core, the checkpoint evaluator and the pod scripts")
    code = pack([
        (MAZE_ROOT / "__init__.py", "maze/__init__.py"),
        (MAZE_ROOT / "_pathsetup.py", "maze/_pathsetup.py"),
        (MAZE_ROOT / "core", "maze/core"),
        (MAZE_ROOT / "paper" / "curves" / "eval_ckpts.py", "maze/paper/curves/eval_ckpts.py"),
        (HERE / "pod", "maze/dashboard/pod"),
    ], skip_dirs={"__pycache__", "_ref"})
    TASK.log(f"     {len(code) / 1024:.0f} KB")
    stream(UNTAR, stdin=code, timeout=300)

    TASK.log("3/5  maze-transformer")
    mt = REPO_ROOT / "maze-transformer"
    if (mt / "pyproject.toml").exists():
        TASK.log("     shipping this checkout's copy")
        blob = pack([(mt, "maze-transformer")],
                    skip_dirs={".git", "examples", "notebooks", "tests", "__pycache__", ".venv", "docs"})
        TASK.log(f"     {len(blob) / 1e6:.1f} MB")
        stream(UNTAR, stdin=blob, timeout=900)
    else:
        url, sha = submodule_pin("maze-transformer")
        if not url:
            raise RuntimeError("maze-transformer is not checked out here and .gitmodules has no URL for it. "
                               "Run: git submodule update --init maze-transformer")
        TASK.log(f"     submodule not checked out here; cloning {url} on the pod"
                 + (f" at {sha[:10]}" if sha else " (default branch: the pinned commit could not be read)"))
        stream("set -e; cd /workspace; [ -d maze-transformer/.git ] || git clone -q %s maze-transformer; "
               "cd maze-transformer; %s git log -1 --format='     at %%h %%s'"
               % (shlex.quote(url), f"git fetch -q origin; git checkout -q {sha};" if sha else ""), timeout=600)

    if wandb_key:
        TASK.log("4/5  writing the W&B key to the pod's ~/.netrc")
        stream("read -r WKEY; touch ~/.netrc; chmod 600 ~/.netrc; "
               "printf 'machine api.wandb.ai\\n  login user\\n  password %s\\n' \"$WKEY\" > ~/.netrc; echo '     ok'",
               stdin=(wandb_key + "\n").encode(), timeout=60)
    else:
        TASK.log("4/5  no W&B key given: runs log offline unless the pod already has one in ~/.netrc")

    TASK.log("5/5  installing python packages and tmux (a few minutes on a fresh pod)")
    stream(
        "set -e; cd /workspace/maze-transformer; "
        "pip install -q --break-system-packages -e . 2>&1 | grep -v -i 'warning\\|notice' | tail -2; "
        "pip install -q --break-system-packages fire zanj 2>&1 | grep -v -i 'warning\\|notice' | tail -1; "
        # maze-transformer's dependencies leave an old wandb in place, and old clients can no longer start
        # a run against wandb.ai (wandb.init dies with CommError: 'NoneType' object has no attribute 'get').
        "pip install -q --break-system-packages -U 'wandb>=0.24.2' 2>&1 | grep -v -i 'warning\\|notice' | tail -1; "
        "python -c \"import wandb; print('     wandb', wandb.__version__)\"; "
        + PYARROW_FIX +
        "command -v tmux >/dev/null || (apt-get update -qq && apt-get install -y -qq tmux >/dev/null); "
        "command -v flock >/dev/null || (apt-get install -y -qq util-linux >/dev/null); "
        "cd /workspace && python -c \"import maze._pathsetup, maze.core.train, torch; "
        "print('     torch', torch.__version__, '|', torch.cuda.get_device_name(0))\"; "
        f"mkdir -p {REMOTE_DASH}/runs; date > {SETUP_MARK}; echo '     nproc' $(nproc)",
        timeout=2400)
    TASK.log("pod setup complete")


# ---------------------------------------------------------------------------------------------
# jobs
# ---------------------------------------------------------------------------------------------
def parse_job(job_id: str) -> dict | None:
    m = JOB_RE.match(job_id)
    if not m:
        return None
    g, s, n, e, code, mode, start = m.groups()
    return {"id": job_id, "grid": int(g), "seed": int(s), "n_mazes": int(n), "epochs": int(e),
            "code": code or "base", "mode": mode or "none", "start": start or "ae",
            "group": f"g{g}-s{s}-n{n}-e{e}"}


def series(rows: list[dict], n_steps: int | None) -> list[list[float]]:
    """eval_ckpts rows -> [[training step, solve rate]] for the true world.  The final checkpoint is
    stored as iteration -1; it sits at the number of steps taken."""
    pts = {}
    for r in rows:
        if r.get("world") != "true" or r.get("solved") is None:
            continue
        it = int(r["iteration"])
        if it == -1:
            if n_steps is None:
                continue
            it = int(n_steps)
        pts[it] = float(r["solved"])
    return [[k, pts[k]] for k in sorted(pts)]


def cached_results() -> dict:
    out = {}
    for f in sorted(RESULTS.glob("*.json")):
        try:
            out[f.stem] = json.loads(f.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
    return out


def view(job_id: str, j: dict, on_pod: bool) -> dict | None:
    meta = parse_job(job_id)
    if meta is None:
        return None
    rows = j.get("rows", [])
    return {**meta, "state": j.get("state", "queued"), "progress": j.get("progress", ""),
            "n_steps": j.get("n_steps"), "on_pod": on_pod, "series": series(rows, j.get("n_steps")),
            "n_eval_mazes": next((r.get("n_mazes") for r in rows if r.get("world") == "true"), None)}


def pod_report() -> dict:
    """Run pod/report.py on the pod (piped to `python3 -`, so nothing has to be installed there first)."""
    rc, out = ssh("python3 -", stdin=(HERE / "pod" / "report.py").read_bytes(), timeout=60)
    start = out.rfind("\n{") + 1 if not out.startswith("{") else 0
    try:
        rep = json.loads(out[start:]) if rc == 0 else None
    except ValueError:
        rep = None
    if not isinstance(rep, dict):
        lines = out.strip().splitlines()
        if "Traceback" in out:      # the pod answered, the status script broke: say that, not "unreachable"
            raise RuntimeError("the status script failed on the pod: " + (lines[-1] if lines else ""))
        raise RuntimeError(lines[-1] if lines else f"ssh failed (exit code {rc})")
    return rep


def sync() -> dict:
    """Ask the pod where things stand, refresh the local result cache, return everything the page shows."""
    reachable, error, rep = True, "", None
    try:
        rep = pod_report()
    except PassphraseNeeded:
        raise
    except RuntimeError as e:
        reachable, error = False, str(e)
    jobs = {}
    if rep:
        RESULTS.mkdir(parents=True, exist_ok=True)
        for job_id, j in rep["jobs"].items():
            if parse_job(job_id) is None:
                continue
            if j.get("rows"):  # keep a local copy of anything scored, so results outlive the pod
                (RESULTS / f"{job_id}.json").write_text(json.dumps(j), encoding="utf-8")
            jobs[job_id] = view(job_id, j, True)
    for job_id, j in cached_results().items():
        if job_id not in jobs and (v := view(job_id, j, False)):
            jobs[job_id] = v
    if rep and (rep.get("running") or rep.get("queue")):
        FINISHER.arm()      # runs are under way: "when the runs finish" now has something to wait for
    rep = rep or {}
    return {"reachable": reachable, "error": error, "setup": rep.get("setup", False), "jobs": jobs,
            "finish": FINISHER.snapshot(), "wandb_key": bool(rep.get("wandb_key")),
            "uploaded": rep.get("uploaded", []), "pod_conf": rep.get("finish_conf", []),
            "queue": rep.get("queue", []), "current": rep.get("current"), "running": rep.get("running", False),
            "stalled": bool(rep.get("queue")) and not rep.get("running", False),
            "status": rep.get("status", []), "gpu": rep.get("gpu", ""), "time": time.strftime("%H:%M:%S")}


START_QUEUE = (f"tmux has-session -t dash 2>/dev/null || tmux new-session -d -s dash "
               f"\"bash {REMOTE_POD}/queue.sh 2>&1 | tee -a {REMOTE_DASH}/queue.log\"")


def launch(body: dict) -> dict:
    known = {c["name"]: c for c in discover_codes()}
    codes = [str(c) for c in body.get("codes", [])]
    for c in codes:
        if c not in known:
            raise ValueError(f"Unknown graft code: {c}")
        if not known[c]["wired"]:
            raise ValueError(f"'{c}' is not in GRAFT_CODES in maze/core/train.py, so the trainer rejects it.")

    def num(key, lo, hi):
        try:
            v = int(body.get(key))
        except (TypeError, ValueError):
            raise ValueError(f"{key} must be a whole number.")
        if not lo <= v <= hi:
            raise ValueError(f"{key} must be between {lo} and {hi}.")
        return v

    g, s, e = num("grid", 3, 20), num("seed", 0, 10 ** 6), num("epochs", 1, 100)
    n, ck = num("n_mazes", 1000, 20_000_000), num("ckpt_every", 1, 10 ** 6)
    mode, start = body.get("mode"), body.get("start")
    if mode not in ("fixed", "trainable") or start not in ("ae", "oe"):
        raise ValueError("Pick a graft mode and an injection start.")
    if not codes and not body.get("baseline"):
        raise ValueError("Tick at least one experiment.")

    group = f"g{g}-s{s}-n{n}-e{e}"
    wanted = []
    if body.get("baseline", True):
        wanted.append((f"{group}-base", "base", "none", "ae"))
    wanted += [(f"{group}-{c}-{mode}-{start}", c, mode, start) for c in codes]

    rep = pod_report()
    if not rep["setup"]:
        raise RuntimeError("The pod is not set up yet. Run 'Set up pod' on the Pod tab first.")
    if FINISHER.snapshot()["mode"] == "upload-terminate" and not rep.get("wandb_key"):
        raise RuntimeError("'Upload to W&B, then terminate' is selected, but this pod has no W&B key. "
                           "Run 'Set up pod' with your key, or change the setting on the Runs tab.")
    FINISHER.push()     # a fresh pod has not been told what to do when the runs finish
    busy = set(rep["queue"])
    saved = {k for k, j in cached_results().items() if j.get("state") == "done"}   # finished on an earlier pod
    queued, skipped = [], []
    for job_id, code, m, st in wanted:
        state = rep["jobs"].get(job_id, {}).get("state")
        if job_id in busy or job_id in saved or state == "done" or state in ACTIVE:
            skipped.append(job_id)
        else:
            queued.append(f"{job_id} {g} {s} {code} {m} {st} {e} {n} {ck}")
    if queued:
        ids = " ".join(shlex.quote(q.split()[0]) for q in queued)
        cmd = (f"set -e; mkdir -p {REMOTE_DASH}/runs; cd {REMOTE_DASH}; "
               f"for j in {ids}; do mkdir -p runs/$j; rm -f runs/$j/DONE; echo queued > runs/$j/state; done; "
               f"flock queue.lock bash -c 'cat >> queue.txt'; {START_QUEUE}; tmux ls")
        rc, out = ssh(cmd, stdin=("\n".join(queued) + "\n").encode(), timeout=60)
        if rc != 0:
            raise RuntimeError("could not queue the jobs: " + out.strip()[-300:])
        FINISHER.arm()
    return {"queued": [q.split()[0] for q in queued], "skipped": skipped}


def stop() -> dict:
    rc, out = ssh(f"cd {REMOTE_DASH} 2>/dev/null || exit 0; flock queue.lock bash -c ': > queue.txt'; "
                  # [x] patterns: pkill -f must not match this very command line
                  "tmux kill-session -t dash 2>/dev/null; pkill -f 'maze/core/[t]rain.py'; pkill -f '[e]val_ckpts.py'; "
                  "pkill -9 -f '[w]andb-service'; rm -f current; "
                  "echo \"[$(date +%H:%M:%S)] stopped from the dashboard\" >> STATUS; true", timeout=60)
    if rc != 0:
        raise RuntimeError(out.strip()[-300:] or "ssh failed")
    return {"stopped": True}


def resume() -> dict:
    rc, out = ssh(START_QUEUE, timeout=60)
    if rc != 0:
        raise RuntimeError(out.strip()[-300:] or "ssh failed")
    return {"resumed": True}


# ---------------------------------------------------------------------------------------------
# when the runs finish: copy the run folders to Downloads, then stop the pod
# ---------------------------------------------------------------------------------------------
def downloads_dir() -> Path:
    """This user's Downloads folder (on Windows asked from the registry, because it can be relocated)."""
    if os.name == "nt":
        try:
            import winreg
            with winreg.OpenKey(winreg.HKEY_CURRENT_USER,
                                r"Software\Microsoft\Windows\CurrentVersion\Explorer\User Shell Folders") as key:
                value = winreg.QueryValueEx(key, "{374DE290-123F-4565-9164-39C4925E467B}")[0]
            return Path(os.path.expandvars(value))
        except OSError:
            pass
    return Path.home() / "Downloads"


def save_dir() -> Path:
    return downloads_dir() / "maze-runs"


def download_runs(models: bool, note) -> list[str]:
    """Copy every finished (done or failed) run folder from the pod to Downloads/maze-runs/<run id>/.
    A run already saved in its finished state is skipped.  -> the run ids copied."""
    rep = pod_report()
    dest = save_dir()
    wanted = []
    for job_id, j in sorted(rep["jobs"].items()):
        state = j.get("state", "")
        if parse_job(job_id) is None or not (state == "done" or state.startswith("failed")):
            continue
        try:
            mark = json.loads((dest / job_id / "DOWNLOADED.json").read_text(encoding="utf-8"))
        except (OSError, ValueError):
            mark = {}
        if mark.get("state") == "done" and state == "done" and (mark.get("models") or not models):
            continue
        wanted.append((job_id, state))
    if not wanted:
        note("nothing new to save")
        return []
    ids = [w[0] for w in wanted]
    skip = "" if models else "--exclude='*.pt' --exclude='*.zanj' "
    cmd = f"cd {REMOTE_DASH}/runs && tar -cf - {skip}-- " + " ".join(shlex.quote(i) for i in ids)
    dest.mkdir(parents=True, exist_ok=True)
    n_files = n_bytes = 0
    with tempfile.TemporaryFile() as err:
        p = subprocess.Popen(ssh_argv(load_cfg(), cmd), stdout=subprocess.PIPE, stderr=err,
                             stdin=subprocess.DEVNULL, env=ssh_env(), **detached())
        try:
            with tarfile.open(fileobj=p.stdout, mode="r|") as tar:
                for m in tar:
                    parts = PurePosixPath(m.name).parts
                    # only plain files and folders, only inside the run folders that were asked for
                    if not parts or parts[0] not in ids or ".." in parts or m.name.startswith("/"):
                        continue
                    target = dest.joinpath(*parts)
                    if m.isdir():
                        target.mkdir(parents=True, exist_ok=True)
                    elif m.isfile():
                        target.parent.mkdir(parents=True, exist_ok=True)
                        with tar.extractfile(m) as src, open(target, "wb") as out:
                            shutil.copyfileobj(src, out, 1 << 20)
                        n_files += 1
                        n_bytes += m.size
                        note(f"saving {parts[0]} ({n_files} files, {n_bytes / 1e6:.0f} MB)")
        except tarfile.TarError:
            pass    # an empty or cut-off stream: the exit code and stderr below say why
        finally:
            p.stdout.close()
            rc = p.wait()
        err.seek(0)
        text = err.read().decode("utf-8", "replace").strip()
    if rc != 0:
        check_auth(rc, text)
        raise RuntimeError(text.splitlines()[-1] if text else f"copy failed (exit code {rc})")
    for job_id, state in wanted:    # written last: a copy that was cut off is not marked as saved
        (dest / job_id / "DOWNLOADED.json").write_text(json.dumps(
            {"state": state, "models": models, "time": time.strftime("%Y-%m-%d %H:%M:%S")}), encoding="utf-8")
    return ids


# Runs ON the pod.  RunPod puts the pod's id and a key limited to that pod in the container's environment;
# an ssh session does not always inherit them, so they are read from /etc/rp_environment or from process 1.
# Both runpodctl spellings are tried (`pod stop` is the current one, `stop pod` the older one).
# Stop only -- never terminate/delete: a stopped pod keeps /workspace.
STOP_POD = (
    "[ -f /etc/rp_environment ] && . /etc/rp_environment 2>/dev/null; "
    "if [ -z \"$RUNPOD_POD_ID\" ] && [ -r /proc/1/environ ]; then while IFS= read -r -d '' kv; do "
    "case \"$kv\" in RUNPOD_POD_ID=*|RUNPOD_API_KEY=*) export \"$kv\";; esac; done < /proc/1/environ; fi; "
    "[ -n \"$RUNPOD_POD_ID\" ] || { echo 'RUNPOD_POD_ID is not set here, so the pod cannot stop itself'; exit 3; }; "
    "command -v runpodctl >/dev/null || { echo 'runpodctl is not installed on this pod'; exit 4; }; "
    "sync; echo \"stopping pod $RUNPOD_POD_ID\"; "
    "runpodctl pod stop \"$RUNPOD_POD_ID\" 2>&1 || runpodctl stop pod \"$RUNPOD_POD_ID\" 2>&1"
)


def stop_pod(note):
    """Ask RunPod to stop this pod, then wait until it really stops answering."""
    note("asking RunPod to stop the pod")
    rc, out = ssh(STOP_POD, timeout=90)
    said = out.strip().splitlines()
    if rc in (3, 4):
        raise RuntimeError(said[-1])
    for _ in range(12):     # up to ~2 minutes for the container to go away
        time.sleep(10)
        try:
            alive = ssh("true", timeout=15)[0] == 0
        except RuntimeError:
            alive = False
        if not alive:
            return
        note("waiting for the pod to stop")
    raise RuntimeError("the pod is still running after the stop request"
                       + (f" (runpodctl said: {said[-1]})" if said else ""))


class Finisher:
    """Holds the "when the runs finish" setting, and does the work in a background thread.

    mode     "none"              nothing happens when the runs finish
             "download-stop"     this server copies the run folders to Downloads, then stops the pod
                                 (needs this computer on: watch() below)
             "upload-terminate"  the POD uploads the run folders to Weights & Biases, checks them, and
                                 terminates itself (pod/finish.sh; works with this computer off)
    models   also save model files (*.pt, *.zanj)
    train_online  let the trainer log to W&B live as well (worker.sh)
    armed    runs were started (or seen running) since the last finish.  Only an armed finisher acts, so
             switching "download-stop" on while the pod sits idle does not stop it straight away.
    The pod needs to know the mode too: push() writes it to /workspace/dash/finish.conf.
    """

    def __init__(self):
        self.lock = threading.Lock()
        self.mode, self.armed, self.models, self.train_online = "none", False, True, False
        self.busy, self.phase, self.message = False, "idle", ""
        try:
            saved = json.loads(AUTO_CFG.read_text(encoding="utf-8"))
            mode = saved.get("mode") or ("download-stop" if saved.get("enabled") else "none")
            self.mode = mode if mode in FINISH_MODES else "none"
            self.armed, self.models = bool(saved.get("armed")), bool(saved.get("models", True))
            self.train_online = bool(saved.get("train_online"))
        except (OSError, ValueError):
            pass

    def save(self):
        LOCAL.mkdir(exist_ok=True)
        AUTO_CFG.write_text(json.dumps({"mode": self.mode, "armed": self.armed, "models": self.models,
                                        "train_online": self.train_online}), encoding="utf-8")

    def conf(self) -> bytes:
        """finish.conf for the pod (sourced by pod/finish.sh and pod/worker.sh)."""
        with self.lock:
            return (f"MODE={self.mode}\nMODELS={int(self.models)}\n"
                    f"TRAIN_ONLINE={int(self.train_online)}\n").encode()

    def push(self):
        """Tell the pod.  Raises RuntimeError if the pod cannot be reached."""
        rc, out = ssh(f"mkdir -p {REMOTE_DASH} && cat > {REMOTE_DASH}/finish.conf", stdin=self.conf(), timeout=40)
        if rc != 0:
            raise RuntimeError("could not send the setting to the pod: " + (out.strip()[-200:] or "ssh failed"))

    def configure(self, mode: str, models: bool, train_online: bool, armed: bool | None = None):
        with self.lock:
            self.mode, self.models, self.train_online = mode, models, train_online
            if armed is not None:
                self.armed = armed
            if not self.busy:
                self.phase, self.message = "idle", ""
            self.save()

    def arm(self):
        with self.lock:
            if not self.armed:
                self.armed = True
                self.save()

    def snapshot(self) -> dict:
        with self.lock:
            return {"mode": self.mode, "armed": self.armed, "models": self.models, "busy": self.busy,
                    "train_online": self.train_online,
                    "phase": self.phase, "message": self.message, "dir": str(save_dir())}

    def note(self, message: str, phase: str | None = None):
        with self.lock:
            self.message = message
            if phase:
                self.phase = phase

    def start(self, download: bool, stop: bool) -> bool:
        with self.lock:
            if self.busy:
                return False
            self.busy = True
        threading.Thread(target=self.run, args=(download, stop), daemon=True).start()
        return True

    def run(self, download: bool, stop: bool):
        now = lambda: time.strftime("%H:%M")
        saved, problems = "", []
        try:
            if download:
                self.note("checking what to save", "saving")
                try:
                    sync()      # refreshes local/results, so the Results tab has the final scores too
                    ids = download_runs(self.models, self.note)
                    saved = (f"Saved {len(ids)} run{'' if len(ids) == 1 else 's'} to {save_dir()} at {now()}."
                             if ids else f"Results were already saved in {save_dir()}.")
                except RuntimeError as e:
                    problems.append(f"Saving failed: {e}")
            if stop:
                # The pod is stopped even if saving failed: a stopped pod keeps /workspace, so nothing is
                # lost, while leaving it running keeps costing money.
                self.note("stopping the pod", "stopping")
                try:
                    stop_pod(self.note)
                    saved += f" Pod stopped at {now()}."
                    if problems:
                        problems.append("The run folders are still on the stopped pod's /workspace.")
                except RuntimeError as e:
                    problems.append(f"The pod was NOT stopped: {e}. Stop it in the RunPod console.")
        finally:
            with self.lock:
                self.busy = False
                self.phase = "error" if problems else ("stopped" if stop else "saved")
                self.message = " ".join([saved.strip()] + problems).strip()
                if stop:
                    self.armed = False
                    self.save()

    def watch(self):
        """Background loop: once the armed queue has drained, save and stop.  Runs without the page open."""
        while True:
            time.sleep(20)
            with self.lock:
                due = self.mode == "download-stop" and self.armed and not self.busy
            if not due or not load_cfg().get("host"):
                continue
            try:
                rep = pod_report()
            except PassphraseNeeded:
                self.note("Waiting: the ssh key is locked. Open the dashboard and enter the passphrase.", "waiting")
                continue
            except RuntimeError as e:
                self.note(f"Waiting: could not reach the pod ({e}).", "waiting")
                continue
            active = any(j.get("state") in ACTIVE for j in rep["jobs"].values())
            if rep.get("running") or rep.get("queue") or active:
                self.note("Waiting for the runs to finish.", "waiting")
                continue
            self.start(download=True, stop=True)


FINISH_MODES = ("none", "download-stop", "upload-terminate")
FINISHER = Finisher()
WANDB_KEY: dict = {"value": None}       # memory only; used to fetch results back from W&B


def import_saved_runs(dest: Path) -> list[str]:
    """Make the Results tab aware of run folders saved under `dest` (Downloads/maze-runs): build the
    score cache (local/results/<id>.json) from each folder's eval/metrics.json and train_loss.csv."""
    done = []
    for d in sorted(dest.glob("*")):
        if not d.is_dir() or parse_job(d.name) is None:
            continue
        metrics = sorted(d.glob("run/*/eval/metrics.json"))
        if not metrics:
            continue
        try:
            rows = json.loads(metrics[0].read_text(encoding="utf-8"))["rows"]
            rows = [{k: (None if isinstance(v, float) and v != v else v) for k, v in r.items()} for r in rows]
            n_steps = None
            loss = metrics[0].parent.parent / "train_loss.csv"
            if loss.exists():
                lines = loss.read_text(encoding="utf-8").strip().splitlines()
                last = lines[-1].split(",")[0] if lines else ""
                n_steps = int(last) + 1 if last.isdigit() else None
            state = (d / "state").read_text(encoding="utf-8").strip() if (d / "state").exists() else "done"
        except (OSError, ValueError, KeyError):
            continue
        RESULTS.mkdir(parents=True, exist_ok=True)
        (RESULTS / f"{d.name}.json").write_text(json.dumps(
            {"state": state, "progress": "", "n_steps": n_steps, "rows": rows}), encoding="utf-8")
        done.append(d.name)
    return done


def fetch_from_wandb():
    """Background job: run fetch_wandb.py (needs `pip install wandb` here), then refresh the score cache."""
    dest = save_dir()
    env = os.environ.copy()
    if WANDB_KEY["value"]:
        env["WANDB_API_KEY"] = WANDB_KEY["value"]
    env["WANDB_SILENT"] = "true"
    FINISHER.note("asking Weights & Biases what is there", "saving")
    problem, fetched = "", []
    try:
        p = subprocess.Popen([sys.executable, str(HERE / "fetch_wandb.py"), "--out", str(dest)], env=env,
                             stdout=subprocess.PIPE, stderr=subprocess.PIPE, stdin=subprocess.DEVNULL,
                             text=True, **detached())
        for line in p.stdout:
            try:
                msg = json.loads(line)
            except ValueError:
                continue
            if "progress" in msg:
                FINISHER.note(msg["progress"])
            if "error" in msg:
                problem = msg["error"]
            if "done" in msg:
                fetched = msg["done"]
        err = p.stderr.read().strip().splitlines()
        if p.wait() != 0 and not problem:
            problem = "Fetching from W&B failed: " + (err[-1] if err else "unknown error")
    except OSError as e:
        problem = f"Could not start the fetch: {e}"
    known = import_saved_runs(dest)
    with FINISHER.lock:
        FINISHER.busy = False
        FINISHER.phase = "error" if problem else "saved"
        FINISHER.message = problem or (
            f"Fetched {len(fetched)} new run{'' if len(fetched) == 1 else 's'} from W&B into {dest} "
            f"at {time.strftime('%H:%M')} ({len(known)} run{'' if len(known) == 1 else 's'} there with scores).")


def test_connection() -> dict:
    rc, out = ssh("echo ok; hostname; nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>&1 | head -4; "
                  f"[ -f {SETUP_MARK} ] && echo SETUP_OK || echo SETUP_MISSING", timeout=40)
    lines = out.strip().splitlines()
    if rc != 0 or not lines or lines[0] != "ok":
        raise RuntimeError(lines[-1] if lines else f"ssh failed (exit code {rc})")
    return {"hostname": lines[1] if len(lines) > 1 else "", "setup": "SETUP_OK" in lines,
            "gpu": [ln for ln in lines[2:] if not ln.startswith("SETUP_")]}


# ---------------------------------------------------------------------------------------------
# http
# ---------------------------------------------------------------------------------------------
STATIC_FILES = {"/": ("index.html", "text/html"), "/style.css": ("style.css", "text/css"),
                "/app.js": ("app.js", "text/javascript")}


class Handler(BaseHTTPRequestHandler):
    server_version = "MazeDashboard/1"

    def log_message(self, *a):  # quiet: the page polls
        pass

    def local_only(self) -> bool:
        """This server runs ssh for whoever asks, so only pages it served itself may ask: the Host
        header must be this machine's loopback name and POSTs must come from the same origin."""
        host = (self.headers.get("Host") or "").rsplit(":", 1)[0]
        if host not in ("127.0.0.1", "localhost"):
            return False
        origin = self.headers.get("Origin")
        if self.command == "POST":
            if origin and origin not in (f"http://127.0.0.1:{self.server.server_port}",
                                         f"http://localhost:{self.server.server_port}"):
                return False
            if (self.headers.get("Content-Type") or "").split(";")[0].strip() != "application/json":
                return False
        return True

    def send_json(self, obj, code=200):
        data = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        if not self.local_only():
            return self.send_json({"error": "forbidden"}, 403)
        path = self.path.split("?")[0]
        if path in STATIC_FILES:
            name, ctype = STATIC_FILES[path]
            data = (STATIC / name).read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", f"{ctype}; charset=utf-8")
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(data)
        elif path == "/api/state":
            self.send_json({"config": load_cfg(), "codes": discover_codes(), "task": TASK.snapshot(),
                            "unlocked": PASSPHRASE["value"] is not None, "finish": FINISHER.snapshot(),
                            "jobs": {k: v for k, j in cached_results().items() if (v := view(k, j, False))}})
        elif path == "/api/task":
            self.send_json(TASK.snapshot())
        else:
            self.send_json({"error": "not found"}, 404)

    def do_POST(self):
        if not self.local_only():
            return self.send_json({"error": "forbidden"}, 403)
        try:
            n = int(self.headers.get("Content-Length") or 0)
            body = json.loads(self.rfile.read(n) or b"{}") if n < 1_000_000 else {}
            path = self.path.split("?")[0]
            if path == "/api/config":
                cfg = clean_cfg(body)
                LOCAL.mkdir(exist_ok=True)
                if cfg != load_cfg():
                    KNOWN_HOSTS.unlink(missing_ok=True)   # a new pod has a new host key
                if cfg.get("key") != load_cfg().get("key"):
                    PASSPHRASE["value"] = None            # a different key has a different passphrase
                POD_CFG.write_text(json.dumps(cfg, indent=1), encoding="utf-8")
                out = {"config": cfg}
            elif path == "/api/test":
                out = test_connection()
            elif path == "/api/passphrase":     # {"passphrase": "..."} unlocks, {} forgets
                value = body.get("passphrase")
                if value is None or value == "":
                    PASSPHRASE["value"] = None
                    out = {"unlocked": False}
                else:
                    if not isinstance(value, str) or len(value) > 1000 or "\n" in value or "\r" in value:
                        raise ValueError("A passphrase is a single line of text.")
                    PASSPHRASE["value"] = value
                    out = {"unlocked": True, **test_connection()}   # raises PassphraseNeeded if it is wrong
            elif path == "/api/setup":
                key = str(body.get("wandb_key", "")).strip()
                if key and not re.fullmatch(r"[A-Za-z0-9_-]{20,200}", key):
                    raise ValueError("That does not look like a W&B API key.")
                ssh("true", timeout=40)     # a locked key is reported here, where the page can ask for it
                if key:
                    WANDB_KEY["value"] = key
                if not TASK.start("Pod setup", setup_pod, key):
                    raise RuntimeError("Setup is already running.")
                out = {"started": True}
            elif path == "/api/sync":
                out = sync()
            elif path == "/api/launch":
                out = launch(body)
            elif path == "/api/stop":
                out = stop()
            elif path == "/api/resume":
                out = resume()
            elif path == "/api/finish":      # the "when the runs finish" setting
                mode = body.get("mode")
                if mode not in FINISH_MODES:
                    raise ValueError("Unknown setting.")
                before = FINISHER.snapshot()
                armed = None
                if mode == "download-stop" and before["mode"] != "download-stop":
                    # switching on: wait for runs only if some are going right now, so that choosing this
                    # on an idle pod does not stop it straight away
                    try:
                        rep = pod_report()
                        armed = bool(rep.get("running") or rep.get("queue"))
                    except PassphraseNeeded:
                        raise
                    except RuntimeError:
                        armed = False
                FINISHER.configure(mode, bool(body.get("models", True)), bool(body.get("train_online")), armed)
                out = FINISHER.snapshot()
                try:
                    FINISHER.push()
                    out["pushed"] = True
                except PassphraseNeeded:
                    raise
                except RuntimeError as e:   # saved here; launch() sends it again before queueing anything
                    out["pushed"], out["push_error"] = False, str(e)
            elif path == "/api/wandb/fetch":  # {"key": optional}: copy what pods uploaded to W&B into Downloads
                key = str(body.get("key", "")).strip()
                if key:
                    if not re.fullmatch(r"[A-Za-z0-9_-]{20,200}", key):
                        raise ValueError("That does not look like a W&B API key.")
                    WANDB_KEY["value"] = key
                with FINISHER.lock:
                    if FINISHER.busy:
                        raise RuntimeError("Already saving or stopping.")
                    FINISHER.busy = True
                threading.Thread(target=fetch_from_wandb, daemon=True).start()
                out = FINISHER.snapshot()
            elif path == "/api/finish/now":  # {"stop": bool, "force": bool}: save now, optionally stop the pod
                want_stop = bool(body.get("stop"))
                rep = pod_report()           # also surfaces a locked key here, where the page can ask
                if want_stop and not body.get("force") and (rep.get("running") or rep.get("queue")):
                    raise ValueError("Runs are still going on the pod.")
                if not FINISHER.start(download=True, stop=want_stop):
                    raise RuntimeError("Already saving or stopping.")
                out = FINISHER.snapshot()
            else:
                return self.send_json({"error": "not found"}, 404)
            self.send_json(out)
        except PassphraseNeeded as e:
            self.send_json({"error": str(e), "need": "passphrase"}, 401)
        except (ValueError, RuntimeError) as e:
            self.send_json({"error": str(e)}, 400)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--no-browser", action="store_true")
    args = ap.parse_args()
    httpd = ThreadingHTTPServer(("127.0.0.1", args.port), Handler)
    threading.Thread(target=FINISHER.watch, daemon=True).start()
    url = f"http://127.0.0.1:{args.port}"
    print(f"maze dashboard: {url}   (Ctrl+C to stop)")
    if not args.no_browser:
        threading.Timer(0.5, webbrowser.open, [url]).start()
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print()


if __name__ == "__main__":
    main()
