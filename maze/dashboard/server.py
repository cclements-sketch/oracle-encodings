#!/usr/bin/env python3
"""Local dashboard for the graft-code experiments (maze/core/codes_*.py) on up to five RunPod pods.

    python maze/dashboard/server.py            # then open http://127.0.0.1:8765
    python maze/dashboard/server.py --port 9000 --no-browser

Standard library only, runs on Windows / macOS / Linux.  The only outside program it needs is the
OpenSSH client (`ssh`, built into Windows 10+).  The page (static/) talks to this server; this
server talks to the pod over ssh.  It listens on 127.0.0.1 only.

What it does
  Pod tab          store the ssh address of up to MAX_PODS pods (local/pods.json, git-ignored), test them,
                   and set them up: ship maze/core + the evaluator + pod/ scripts, install maze-transformer, tmux.
  Experiments tab  every graft code registered in maze/core/codes_*.py is one experiment.  Launching one
                   queues two training runs on the pod -- the grafted model and the ungrafted baseline with
                   the same grid / seed / data / epochs (the baseline is trained once and shared) -- each
                   followed by maze/paper/curves/eval_ckpts.py over its checkpoints.  The runs are spread over
                   the pods that are set up: one run per pod, and only when there are more runs than pods does a
                   pod get a second one (launch()).  Each pod works through its own queue, one run at a time.
  Results tab      solve rate (eval_ckpts "solved", true world) against training step, grafted vs ungrafted.
                   Results are cached under local/results/ so the tab still works once the pod is gone.

Length generalisation (the "Train only on solutions shorter than" setting, L).  Run ids of such runs carry
  -L<L> after the epochs (g6-s0-n2000000-e1-L12-solpath-fixed-as); the baseline with the same L is their
  baseline.  The pod trains on mazes whose solution has fewer than L cells (train.py --path_len_lt) and
  scores held-out mazes with shorter / longer solutions apart (eval_ckpts.py --split_len: worlds "short"
  and "long").  The Results tab then shows both solve rates, and the accuracy along long solutions step by step.

Rotation offset test (solpath runs; eval_ckpts.py --shift_offsets, always asked for by pod/worker.sh): the final
  checkpoint scored again with every rotated vector turned s extra steps.  The Results tab shows the solve rate
  against s next to the same mazes without the turn (shift_profile()).

Positional embedding (the "Positional embedding" setting): the model every run of the settings is built with,
  the baseline included.  "standard" is the learned absolute table of the jirpy model; "rope1d" is ordinary RoPE
  over the sequence index, "rope2d" and "rope2d-seq" are the 2D rotary models of maze/core/model.py
  (train.py --pos_emb).  Run ids of rotary runs carry -rope1d / -rope2d / -rope2dseq before the code (g6-s0-n2000000-e1-rope2d-manhattan-fixed-ae), so they are a setup of their own:
  a grafted rotary model is compared with the ungrafted rotary baseline, never with a standard one.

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
POD_CFG = LOCAL / "pod.json"            # the single pod of earlier versions: read once, as pod 1
PODS_CFG = LOCAL / "pods.json"          # the pod slots
MAX_PODS = 5
KNOWN_HOSTS = LOCAL / "known_hosts"     # private to the dashboard; wiped when a pod address changes

AUTO_CFG = LOCAL / "auto.json"          # "when the runs finish" settings

REMOTE_DASH = "/workspace/dash"
# "Set up pod" completed.  Kept on the container disk on purpose: stopping a pod wipes that disk (and with
# it the pip packages and tmux that setup installed) while /workspace survives, so a restarted pod must
# read as "not set up".
SETUP_MARK = "/root/.maze-dashboard-setup-ok"
REMOTE_POD = "/workspace/maze/dashboard/pod"
ACTIVE = ("testing", "dataset", "training", "evaluating")
# train.py --pos_emb value -> what a run id carries for it (nothing for the standard model, so the ids of
# runs made before the setting existed still mean what they meant)
POS_SHORT = {"standard": "", "rope1d": "rope1d", "rope2d": "rope2d", "rope2d-seq": "rope2dseq"}
POS_LONG = {v: k for k, v in POS_SHORT.items()}
JOB_RE = re.compile(r"^g(\d+)-s(\d+)-n(\d+)-e(\d+)(?:-L(\d+))?(?:-(rope1d|rope2d|rope2dseq))?"
                    r"-(?:base|([a-z0-9]+)-(fixed|trainable)-(ae|oe|as))$")
START_SHORT = {"adjlist_start": "as", "adjlist_end": "ae", "origin_end": "oe"}     # graft.py START_RULES -> run-id suffix
TEXT_SUFFIXES = {".py", ".sh", ".md", ".txt", ".json", ".toml", ".cfg", ".yaml", ".yml", ".lock", ".ini"}


# ---------------------------------------------------------------------------------------------
# experiments = graft codes registered in maze/core/codes_*.py
# ---------------------------------------------------------------------------------------------
def discover_codes() -> list[dict]:
    """One entry per @register class in maze/core/codes_*.py (read with ast: no torch needed here).
    `wired` says whether maze/core/train.py accepts the name as --inject_code.
    `starts` lists the start rules the code can be run with, as run-id suffixes, the default first:
    ["ae", "oe"], unless the class sets `start_rules` itself (solpath, solmem: ["as"]).  They fill the code's
    "Graft starts at" dropdown."""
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
            name, starts = None, ["ae", "oe"]
            for stmt in node.body:
                if (isinstance(stmt, ast.Assign) and len(stmt.targets) == 1
                        and getattr(stmt.targets[0], "id", None) == "name"
                        and isinstance(stmt.value, ast.Constant)):
                    name = str(stmt.value.value)
                if (isinstance(stmt, ast.Assign) and len(stmt.targets) == 1
                        and getattr(stmt.targets[0], "id", None) == "start_rules"
                        and isinstance(stmt.value, ast.Tuple) and stmt.value.elts
                        and all(isinstance(e, ast.Constant) and e.value in START_SHORT for e in stmt.value.elts)):
                    starts = [START_SHORT[e.value] for e in stmt.value.elts]
            if not name or not re.fullmatch(r"[a-z0-9]+", name):
                continue
            doc = re.split(r"(?<=\.)\s", " ".join((ast.get_docstring(node) or "").split()), maxsplit=1)[0]  # first sentence
            out.append({
                "name": name, "cls": node.name, "file": f"maze/core/{path.name}",
                "summary": doc or (module_doc[0] if module_doc else ""),
                "module_summary": module_doc[0] if module_doc else "",
                "wired": name in wired, "starts": starts,
            })
    for c in out:   # a file with a single code describes it best in its module docstring's first line
        if c["module_summary"] and sum(o["file"] == c["file"] for o in out) == 1:
            c["summary"] = c["module_summary"]
    return out


# ---------------------------------------------------------------------------------------------
# pod address + ssh
# ---------------------------------------------------------------------------------------------
EMPTY_POD = {"host": "", "port": "", "user": "root", "key": ""}


def load_pods() -> list[dict]:
    """The pod slots: always MAX_PODS entries, pod i of the page is entry i.  An unused slot has no host."""
    try:
        saved = json.loads(PODS_CFG.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        try:
            saved = [json.loads(POD_CFG.read_text(encoding="utf-8"))]
        except (OSError, ValueError):
            saved = []
    pods = [{k: str(p.get(k, v)) for k, v in EMPTY_POD.items()} if isinstance(p, dict) else dict(EMPTY_POD)
            for p in (saved if isinstance(saved, list) else [])][:MAX_PODS]
    return pods + [dict(EMPTY_POD) for _ in range(MAX_PODS - len(pods))]


def save_pods(pods: list[dict]):
    LOCAL.mkdir(exist_ok=True)
    PODS_CFG.write_text(json.dumps(pods, indent=1), encoding="utf-8")


def load_cfg(pod: int) -> dict:
    return load_pods()[pod]


def configured() -> list[int]:
    """Indices of the slots that hold a pod address."""
    return [i for i, p in enumerate(load_pods()) if p["host"]]


def pod_name(pod: int) -> str:
    return f"pod {pod + 1}"


def names(pods) -> str:
    return ", ".join(pod_name(i) for i in sorted(pods))


def pod_index(value) -> int:
    """A slot number sent by the page."""
    if isinstance(value, bool) or not isinstance(value, int) or not 0 <= value < MAX_PODS:
        raise ValueError(f"Pick one of the {MAX_PODS} pod slots.")
    return value


def in_parallel(fn, pods) -> dict:
    """{pod: fn(pod) or the RuntimeError it raised}, all pods at once (each call is one ssh round trip)."""
    out = {}

    def one(i):
        try:
            out[i] = fn(i)
        except RuntimeError as e:
            out[i] = e

    threads = [threading.Thread(target=one, args=(i,), daemon=True) for i in pods]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    for e in out.values():      # a locked key stops everything: the page asks for the passphrase and retries
        if isinstance(e, PassphraseNeeded):
            raise e
    return out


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
    """A pod's ssh key is locked: the page answers this by asking for that pod's passphrase and retrying."""

    def __init__(self, message: str, pod: int):
        super().__init__(f"{pod_name(pod).capitalize()}: {message}")
        self.pod = pod


PASSPHRASES: dict[int, str] = {}        # pod slot -> its key's passphrase.  Memory only: asked again after the server restarts


def passphrase(pod: int) -> str | None:
    """The passphrase to offer for this pod's key: the one entered for this pod, else the one entered for
    another pod that uses the same key file (one file has one passphrase), else None."""
    if pod in PASSPHRASES:
        return PASSPHRASES[pod]
    pods = load_pods()
    for other, value in sorted(PASSPHRASES.items()):
        if pods[other]["host"] and pods[other]["key"] == pods[pod]["key"]:
            return value
    return None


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


def ssh_env(pod: int) -> dict:
    """Environment for one ssh call to a pod.  With a passphrase for it in memory, ssh is pointed at askpass.py."""
    env = os.environ.copy()
    secret = passphrase(pod)
    if secret is None:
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
    env.update(SSH_ASKPASS=str(wrapper), SSH_ASKPASS_REQUIRE="force", MAZE_DASH_PASSPHRASE=secret)
    env.setdefault("DISPLAY", "localhost:0")        # older ssh only uses SSH_ASKPASS when DISPLAY is set
    return env


def check_auth(rc: int, text: str, pod: int, cfg: dict, had_passphrase: bool):
    """Turn ssh's 'Permission denied' into PassphraseNeeded when a locked key is the likely reason.
    had_passphrase: was one offered on this call (the pod's own, or one borrowed through a shared key file)."""
    if rc != 255 or "Permission denied" not in text:
        return
    if had_passphrase:
        PASSPHRASES.pop(pod, None)      # only this pod's own entry: another pod's passphrase stays
        raise PassphraseNeeded("That passphrase did not work (or the pod does not accept this key). Try again.", pod)
    locked = [p for p in key_files(cfg) if key_locked(p)]
    if locked:
        raise PassphraseNeeded(f"The ssh key {locked[0]} is protected by a passphrase.", pod)


def ssh_argv(pod: int, cfg: dict, remote_cmd: str) -> list[str]:
    if not cfg.get("host"):
        raise RuntimeError("This pod has no address yet. Fill it in on the Pod tab first.")
    if shutil.which("ssh") is None:
        raise RuntimeError("`ssh` was not found on PATH. Install the OpenSSH client "
                           "(Windows: Settings > Optional features > OpenSSH Client).")
    LOCAL.mkdir(exist_ok=True)
    # BatchMode stops ssh from asking anything; with a passphrase in memory it may ask (askpass.py answers),
    # but only once and never for a password
    ask = (["-o", "BatchMode=yes"] if passphrase(pod) is None else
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


def ssh(pod: int, remote_cmd: str, stdin: bytes | None = None, timeout: int = 60) -> tuple[int, str]:
    """Run one command on pod `pod` (slot index). -> (exit code, stdout + stderr)."""
    cfg = load_cfg(pod)
    had = passphrase(pod) is not None
    try:
        p = subprocess.run(ssh_argv(pod, cfg, remote_cmd), input=stdin, timeout=timeout,
                           stdout=subprocess.PIPE, stderr=subprocess.STDOUT, env=ssh_env(pod),
                           stdin=None if stdin is not None else subprocess.DEVNULL, **detached())
    except subprocess.TimeoutExpired:
        return 124, f"ssh timed out after {timeout}s"
    text = p.stdout.decode("utf-8", "replace")
    check_auth(p.returncode, text, pod, cfg, had)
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


def plog(pod: int, text: str):
    """One pod's lines in the task log (several pods are set up at once, so each line says whose it is)."""
    for line in text.rstrip("\n").splitlines() or [""]:
        TASK.log(f"[{pod_name(pod)}] {line}")


def stream(pod: int, remote_cmd: str, stdin: bytes | None = None, timeout: int = 1800):
    """Run on the pod, copying its output to the task log line by line; raise on a non-zero exit."""
    p = subprocess.Popen(ssh_argv(pod, load_cfg(pod), remote_cmd), stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                         stdin=subprocess.PIPE if stdin is not None else subprocess.DEVNULL,
                         env=ssh_env(pod), **detached())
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
            plog(pod, raw.decode("utf-8", "replace"))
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


def setup_pod(pod: int, wandb_key: str):
    plog(pod, "1/5  checking the connection")
    stream(pod, "echo connected to $(hostname); nvidia-smi --query-gpu=name,memory.total --format=csv,noheader", timeout=60)

    plog(pod, "2/5  shipping maze/core, the checkpoint evaluator and the pod scripts")
    code = pack([
        (MAZE_ROOT / "__init__.py", "maze/__init__.py"),
        (MAZE_ROOT / "_pathsetup.py", "maze/_pathsetup.py"),
        (MAZE_ROOT / "core", "maze/core"),
        (MAZE_ROOT / "paper" / "curves" / "eval_ckpts.py", "maze/paper/curves/eval_ckpts.py"),
        (HERE / "pod", "maze/dashboard/pod"),
    ], skip_dirs={"__pycache__", "_ref"})
    plog(pod, f"     {len(code) / 1024:.0f} KB")
    stream(pod, UNTAR, stdin=code, timeout=300)

    plog(pod, "3/5  maze-transformer")
    mt = REPO_ROOT / "maze-transformer"
    if (mt / "pyproject.toml").exists():
        plog(pod, "     shipping this checkout's copy")
        blob = pack([(mt, "maze-transformer")],
                    skip_dirs={".git", "examples", "notebooks", "tests", "__pycache__", ".venv", "docs"})
        plog(pod, f"     {len(blob) / 1e6:.1f} MB")
        stream(pod, UNTAR, stdin=blob, timeout=900)
    else:
        url, sha = submodule_pin("maze-transformer")
        if not url:
            raise RuntimeError("maze-transformer is not checked out here and .gitmodules has no URL for it. "
                               "Run: git submodule update --init maze-transformer")
        plog(pod, f"     submodule not checked out here; cloning {url} on the pod"
                 + (f" at {sha[:10]}" if sha else " (default branch: the pinned commit could not be read)"))
        stream(pod, "set -e; cd /workspace; [ -d maze-transformer/.git ] || git clone -q %s maze-transformer; "
               "cd maze-transformer; %s git log -1 --format='     at %%h %%s'"
               % (shlex.quote(url), f"git fetch -q origin; git checkout -q {sha};" if sha else ""), timeout=600)

    if wandb_key:
        plog(pod, "4/5  writing the W&B key to the pod's ~/.netrc")
        stream(pod, "read -r WKEY; touch ~/.netrc; chmod 600 ~/.netrc; "
               "printf 'machine api.wandb.ai\\n  login user\\n  password %s\\n' \"$WKEY\" > ~/.netrc; echo '     ok'",
               stdin=(wandb_key + "\n").encode(), timeout=60)
    else:
        plog(pod, "4/5  no W&B key given: runs log offline unless the pod already has one in ~/.netrc")

    plog(pod, "5/5  installing python packages and tmux (a few minutes on a fresh pod)")
    stream(
        pod,
        "set -e; cd /workspace/maze-transformer; "
        "pip install -q --break-system-packages -e . 2>&1 | grep -v -i 'warning\\|notice' | tail -2; "
        "pip install -q --break-system-packages fire zanj 2>&1 | grep -v -i 'warning\\|notice' | tail -1; "
        # maze-transformer's dependencies leave an old wandb in place, and old clients can no longer start
        # a run against wandb.ai (wandb.init dies with CommError: 'NoneType' object has no attribute 'get').
        # wandb >= 0.23 in turn no longer has wandb.sdk.wandb_run.Artifact, which maze-transformer imports;
        # maze/core/wandb_compat.py (imported first by the trainers) puts it back.
        "pip install -q --break-system-packages -U 'wandb>=0.24.2' 2>&1 | grep -v -i 'warning\\|notice' | tail -1; "
        "python -c \"import wandb; print('     wandb', wandb.__version__)\"; "
        + PYARROW_FIX +
        "command -v tmux >/dev/null || (apt-get update -qq && apt-get install -y -qq tmux >/dev/null); "
        "command -v flock >/dev/null || (apt-get install -y -qq util-linux >/dev/null); "
        "cd /workspace && python -c \"import maze._pathsetup, maze.core.train, torch; "
        "print('     torch', torch.__version__, '|', torch.cuda.get_device_name(0))\"; "
        f"mkdir -p {REMOTE_DASH}/runs; date > {SETUP_MARK}; echo '     nproc' $(nproc)",
        timeout=2400)
    plog(pod, "pod setup complete")


def setup_pods(pods: list[int], wandb_key: str):
    """Set up several pods at once (the Task's function).  One pod failing does not stop the others."""
    failed = []

    def one(i):
        try:
            setup_pod(i, wandb_key)
        except Exception as e:      # shown in the page's log
            plog(i, f"FAILED: {e}")
            failed.append(i)

    threads = [threading.Thread(target=one, args=(i,), daemon=True) for i in pods]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    if failed:
        raise RuntimeError(f"setup did not finish on {names(failed)} (see the lines above)")
    TASK.log(f"setup complete on {names(pods)}")


# ---------------------------------------------------------------------------------------------
# jobs
# ---------------------------------------------------------------------------------------------
def parse_job(job_id: str) -> dict | None:
    m = JOB_RE.match(job_id)
    if not m:
        return None
    g, s, n, e, plen, pos, code, mode, start = m.groups()
    return {"id": job_id, "grid": int(g), "seed": int(s), "n_mazes": int(n), "epochs": int(e),
            "path_len": int(plen or 0),     # L of the length-generalisation experiment; 0 = trained on every maze
            "pos": POS_LONG[pos or ""],     # the model's positional embedding (train.py --pos_emb)
            "code": code or "base", "mode": mode or "none", "start": start or "ae",
            "group": f"g{g}-s{s}-n{n}-e{e}" + (f"-L{plen}" if plen else "") + (f"-{pos}" if pos else "")}


def series(rows: list[dict], n_steps: int | None, world: str = "true") -> list[list[float]]:
    """eval_ckpts rows -> [[training step, solve rate]] for one world ("true": every held-out maze; "short" /
    "long": those with a solution shorter / longer than the run's L).  The final checkpoint is
    stored as iteration -1; it sits at the number of steps taken."""
    pts = {}
    for r in rows:
        if r.get("world") != world or r.get("solved") is None:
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


def step_profile(rows: list[dict], world: str = "long") -> dict | None:
    """Accuracy along the solution at the last scored checkpoint (the final one once it is scored):
    {"iteration", "p": [mean p_sp at path step k, or None], "n": [mazes with a step k]} from that
    checkpoint's `world` row (eval_ckpts.py --split_len), or None if there is none."""
    have = [r for r in rows if r.get("world") == world and isinstance(r.get("p_sp_by_step"), list)]
    if not have:
        return None
    r = next((r for r in have if r.get("iteration") == -1), None) or max(have, key=lambda r: int(r["iteration"]))
    p = [float(v) if isinstance(v, (int, float)) and v == v else None for v in r["p_sp_by_step"]]
    n = r.get("n_by_step") if isinstance(r.get("n_by_step"), list) else []
    return {"iteration": int(r["iteration"]), "p": p, "n": [int(v) for v in n][:len(p)]}


def shift_profile(rows: list[dict]) -> list[dict]:
    """The rotation offset test of the final checkpoint: one entry per offset s, in order,
    {"offset", "n_seen", "solved_seen", "solved_ref", "p_sp_seen", "p_sp_ref", "max_seen_step"} from the
    "shift<s>" rows of eval_ckpts.py (the *_ref values are its *_seen_unshifted: the same mazes, no offset).
    Empty when the run has no such rows (not a solpath run, or scored before the test existed)."""
    num = lambda v: float(v) if isinstance(v, (int, float)) and not isinstance(v, bool) and v == v else None
    out = {}
    for r in rows:
        s = r.get("step_offset")
        if r.get("iteration") != -1 or isinstance(s, bool) or not isinstance(s, int) or not str(r.get("world", "")).startswith("shift"):
            continue
        out[s] = {"offset": s, "n_seen": int(r.get("n_seen") or 0), "solved_seen": num(r.get("solved_seen")),
                  "solved_ref": num(r.get("solved_seen_unshifted")), "p_sp_seen": num(r.get("p_sp_seen")),
                  "p_sp_ref": num(r.get("p_sp_seen_unshifted")), "max_seen_step": r.get("max_seen_step")}
    return [out[s] for s in sorted(out)]


def view(job_id: str, j: dict, on_pod: bool) -> dict | None:
    meta = parse_job(job_id)
    if meta is None:
        return None
    rows = j.get("rows", [])
    n_in = lambda world: next((r.get("n_mazes") for r in rows if r.get("world") == world), None)
    out = {**meta, "state": j.get("state", "queued"), "progress": j.get("progress", ""),
           "n_steps": j.get("n_steps"), "on_pod": on_pod, "series": series(rows, j.get("n_steps")),
           "dataset": str(j.get("dataset") or ""), "n_eval_mazes": n_in("true")}
    if meta["path_len"]:    # length generalisation: held-out mazes with shorter / longer solutions than L, apart
        out["split"] = {w: {"series": series(rows, j.get("n_steps"), w), "n_mazes": n_in(w)} for w in ("short", "long")}
        out["steps"] = step_profile(rows)
    if shift := shift_profile(rows):
        out["shift"] = shift
    return out


def pod_report(pod: int) -> dict:
    """Run pod/report.py on the pod (piped to `python3 -`, so nothing has to be installed there first)."""
    rc, out = ssh(pod, "python3 -", stdin=(HERE / "pod" / "report.py").read_bytes(), timeout=60)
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


def pod_reports(pods: list[int] | None = None) -> dict:
    """{pod: its report, or the RuntimeError that kept us from getting one}; default: every pod with an address."""
    return in_parallel(pod_report, configured() if pods is None else pods)


def going(rep: dict) -> bool:
    """Is this pod still working: a queue runner alive, runs waiting, or a run in an active state."""
    return bool(rep.get("running") or rep.get("queue")
                or any(j.get("state") in ACTIVE for j in rep.get("jobs", {}).values()))


def dataset_check(jobs: dict) -> list[dict]:
    """Did the runs that are compared with each other train on the same mazes?  One entry per training
    setup (group) with at least one known dataset fingerprint (worker.sh writes it, report.py sends it):
    {"group", "same", "sets": [{"sha", "runs": [{"id", "pod"}]}]}.  same = one fingerprint in the group."""
    groups: dict = {}
    for job_id, v in sorted(jobs.items()):
        if v.get("dataset"):
            groups.setdefault(v["group"], {}).setdefault(v["dataset"], []).append({"id": job_id, "pod": v.get("pod")})
    return [{"group": g, "same": len(sets) == 1, "sets": [{"sha": sha, "runs": runs} for sha, runs in sorted(sets.items())]}
            for g, sets in sorted(groups.items())]


def job_rank(state: str) -> int:
    """When two pods know the same run id, the lower rank is the one shown."""
    return 0 if state in ACTIVE else 1 if state == "queued" else 2 if state == "done" else 3


def sync() -> dict:
    """Ask every pod where things stand, refresh the local result cache, return everything the page shows.
    `pods` has one entry per pod with an address; the top-level reachable / setup / running / queue / ...
    are those entries taken together (any pod, or all the lists joined)."""
    reps = pod_reports()
    pods, jobs, raw = [], {}, {}
    for i, rep in sorted(reps.items()):
        ok = isinstance(rep, dict)
        r = rep if ok else {}
        if ok:
            for job_id, j in r.get("jobs", {}).items():
                v = view(job_id, j, True)
                if v is None:
                    continue
                if job_id in jobs and job_rank(jobs[job_id]["state"]) <= job_rank(v["state"]):
                    continue        # e.g. failed here earlier, queued again on another pod
                jobs[job_id], raw[job_id] = {**v, "pod": i}, j
            if r.get("running") or r.get("queue"):
                FINISHER.arm(i)     # runs are under way: "when the runs finish" now has something to wait for
        pods.append({"pod": i, "reachable": ok, "error": "" if ok else str(rep), "setup": bool(r.get("setup")),
                     "wandb_key": bool(r.get("wandb_key")), "uploaded": r.get("uploaded", []),
                     "pod_conf": r.get("finish_conf", []), "queue": r.get("queue", []),
                     "current": r.get("current"), "running": bool(r.get("running")),
                     "stalled": bool(r.get("queue")) and not r.get("running", False),
                     "status": r.get("status", []), "gpu": r.get("gpu", "")})
    if raw:
        RESULTS.mkdir(parents=True, exist_ok=True)
    for job_id, j in raw.items():
        if j.get("rows"):  # keep a local copy of anything scored, so results outlive the pod
            (RESULTS / f"{job_id}.json").write_text(json.dumps(j), encoding="utf-8")
    for job_id, j in cached_results().items():
        if job_id not in jobs and (v := view(job_id, j, False)):
            jobs[job_id] = v
    up = [p for p in pods if p["reachable"]]
    return {"pods": pods, "jobs": jobs, "finish": FINISHER.snapshot(), "datasets": dataset_check(jobs),
            "reachable": bool(up), "error": "; ".join(f"{pod_name(p['pod'])}: {p['error']}" for p in pods if p["error"]),
            "setup": any(p["setup"] for p in up), "wandb_key": bool(up) and all(p["wandb_key"] for p in up if p["setup"]),
            "uploaded": sorted({u for p in up for u in p["uploaded"]}),
            "queue": [q for p in up for q in p["queue"]], "running": any(p["running"] for p in up),
            "stalled": any(p["stalled"] for p in up), "time": time.strftime("%H:%M:%S")}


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
    mode = body.get("mode")
    if mode not in ("fixed", "trainable"):
        raise ValueError("Pick a graft mode.")
    try:    # length generalisation: train only on mazes whose solution has fewer than L cells.  0 / missing = off
        plen = int(body.get("path_len") or 0)
    except (TypeError, ValueError):
        raise ValueError("path_len must be a whole number.")
    if plen and not 3 <= plen <= g * g:
        raise ValueError(f"'Train only on solutions shorter than' must be 0 (off) or between 3 and {g * g} "
                         f"(a {g}x{g} solution has at most {g * g} cells).")
    pos = body.get("pos") or "standard"     # the model's positional embedding, for every run of these settings
    if pos not in POS_SHORT:
        raise ValueError(f"Unknown positional embedding {pos!r}; pick one of: {', '.join(POS_SHORT)}.")
    starts = body.get("starts")             # {code: "ae" | "oe" | "as"}, one "Graft starts at" choice per code
    starts = starts if isinstance(starts, dict) else {}
    if not codes and not body.get("baseline"):
        raise ValueError("Tick at least one experiment.")

    group = f"g{g}-s{s}-n{n}-e{e}" + (f"-L{plen}" if plen else "") + (f"-{POS_SHORT[pos]}" if POS_SHORT[pos] else "")
    wanted = []
    if body.get("baseline", True):
        wanted.append((f"{group}-base", "base", "none", "ae"))
    for c in codes:
        st = starts.get(c, known[c]["starts"][0])
        if st not in known[c]["starts"]:
            raise ValueError(f"'{c}' cannot start at {st!r}; pick one of: {', '.join(known[c]['starts'])}.")
        wanted.append((f"{group}-{c}-{mode}-{st}", c, mode, st))

    reps = pod_reports()
    if not reps:
        raise RuntimeError("No pod yet. Add one on the Pod tab first.")
    live = {i: r for i, r in reps.items() if isinstance(r, dict)}
    ready = sorted(i for i, r in live.items() if r.get("setup"))
    if not ready:
        raise RuntimeError("No pod is reachable and set up. Run 'Set up' on the Pod tab first"
                           + "".join(f"; {pod_name(i)}: {e}" for i, e in sorted(reps.items()) if i not in live) + ".")
    if FINISHER.snapshot()["mode"] == "upload-terminate" and (nokey := [i for i in ready if not live[i].get("wandb_key")]):
        raise RuntimeError(f"'Upload to W&B, then terminate' is selected, but {names(nokey)} "
                           f"{'has' if len(nokey) == 1 else 'have'} no W&B key. "
                           "Run 'Set up' with your key, or change the setting on the Runs tab.")
    # a run that some pod already has (waiting, under way or finished) is not queued again, on any pod
    taken = {k for k, j in cached_results().items() if j.get("state") == "done"}    # finished on an earlier pod
    for r in live.values():
        taken |= set(r.get("queue", []))
        taken |= {k for k, j in r.get("jobs", {}).items() if j.get("state") == "done" or j.get("state") in ACTIVE}
    skipped = [w[0] for w in wanted if w[0] in taken]
    todo = [w for w in wanted if w[0] not in taken]

    # Spread the runs: each goes to the pod with the least work waiting (its queue + the run it is on),
    # the lowest-numbered pod first among equals.  With idle pods that is one run per pod; a pod only gets
    # a second run once every pod has one, i.e. when there are more runs than pods.
    load = {i: len(live[i].get("queue", [])) + (1 if live[i].get("current") else 0) for i in ready}
    lines, assigned = {i: [] for i in ready}, {}
    for job_id, code, m, st in todo:
        i = min(ready, key=lambda k: (load[k], k))
        load[i] += 1
        assigned[job_id] = i
        lines[i].append(f"{job_id} {g} {s} {code} {m} {st} {e} {n} {ck} {plen} {pos}")

    def queue_on(i):
        FINISHER.push(i)    # a fresh pod has not been told what to do when the runs finish
        ids = " ".join(shlex.quote(q.split()[0]) for q in lines[i])
        cmd = (f"set -e; mkdir -p {REMOTE_DASH}/runs; cd {REMOTE_DASH}; "
               f"for j in {ids}; do mkdir -p runs/$j; rm -f runs/$j/DONE; echo queued > runs/$j/state; done; "
               f"flock queue.lock bash -c 'cat >> queue.txt'; {START_QUEUE}; tmux ls")
        rc, out = ssh(i, cmd, stdin=("\n".join(lines[i]) + "\n").encode(), timeout=60)
        if rc != 0:
            raise RuntimeError(out.strip()[-300:] or "ssh failed")
        FINISHER.arm(i)
        return True

    done = in_parallel(queue_on, [i for i in ready if lines[i]])
    failed = {i: e for i, e in done.items() if e is not True}
    queued = [job_id for job_id, i in assigned.items() if i not in failed]
    if failed:
        raise RuntimeError("could not queue the runs on " + "; ".join(f"{pod_name(i)}: {e}" for i, e in sorted(failed.items()))
                           + (f". {len(queued)} run{'' if len(queued) == 1 else 's'} queued on the other pods." if queued else "."))
    return {"queued": queued, "skipped": skipped, "assigned": assigned, "pods": sorted(set(assigned.values()))}


STOP_RUNS = (f"cd {REMOTE_DASH} 2>/dev/null || exit 0; flock queue.lock bash -c ': > queue.txt'; "
             # [x] patterns: pkill -f must not match this very command line
             "tmux kill-session -t dash 2>/dev/null; pkill -f 'maze/core/[t]rain.py'; pkill -f '[e]val_ckpts.py'; "
             "pkill -9 -f '[w]andb-service'; rm -f current; "
             "echo \"[$(date +%H:%M:%S)] stopped from the dashboard\" >> STATUS; true")


def on_each(pods: list[int], remote_cmd: str) -> list[int]:
    """Run one command on several pods. -> the pods where it worked; raises if it worked on none."""
    def one(i):
        rc, out = ssh(i, remote_cmd, timeout=60)
        if rc != 0:
            raise RuntimeError(out.strip()[-300:] or "ssh failed")
        return True

    done = in_parallel(one, pods)
    ok = sorted(i for i, r in done.items() if r is True)
    if pods and not ok:
        raise RuntimeError("; ".join(f"{pod_name(i)}: {e}" for i, e in sorted(done.items())))
    return ok


def stop() -> dict:
    """Cancel the runs and clear the queue on every pod (the pods stay on)."""
    return {"stopped": on_each(configured(), STOP_RUNS)}


def resume() -> dict:
    """Restart the queue runner on the pods that have runs waiting but no runner.  Never on a pod with an
    empty queue: an empty queue makes queue.sh call finish.sh, which may upload and terminate the pod."""
    reps = pod_reports()
    stalled = [i for i, r in reps.items() if isinstance(r, dict) and r.get("queue") and not r.get("running")]
    return {"resumed": on_each(stalled, START_QUEUE)}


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


def download_runs(models: bool, note, pod: int) -> list[str]:
    """Copy every finished (done or failed) run folder from one pod to Downloads/maze-runs/<run id>/.
    A run already saved in its finished state is skipped.  -> the run ids copied."""
    rep = pod_report(pod)
    cfg = load_cfg(pod)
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
        had = passphrase(pod) is not None
        p = subprocess.Popen(ssh_argv(pod, cfg, cmd), stdout=subprocess.PIPE, stderr=err,
                             stdin=subprocess.DEVNULL, env=ssh_env(pod), **detached())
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
        check_auth(rc, text, pod, cfg, had)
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


def stop_pod(note, pod: int):
    """Ask RunPod to stop this pod, then wait until it really stops answering."""
    note("asking RunPod to stop the pod")
    rc, out = ssh(pod, STOP_POD, timeout=90)
    said = out.strip().splitlines()
    if rc in (3, 4):
        raise RuntimeError(said[-1])
    for _ in range(12):     # up to ~2 minutes for the container to go away
        time.sleep(10)
        try:
            alive = ssh(pod, "true", timeout=15)[0] == 0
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
             "download-stop"     this server copies each pod's run folders to Downloads, then stops that pod,
                                 as soon as that pod's own runs have finished (needs this computer on: watch())
             "upload-terminate"  each POD uploads its run folders to Weights & Biases, checks them, and
                                 terminates itself (pod/finish.sh; works with this computer off)
    models   also save model files (*.pt, *.zanj)
    train_online  let the trainer log to W&B live as well (worker.sh)
    armed    the pods (slot indices) on which runs were started, or seen running, since they were last
             finished.  Only an armed pod is acted on, so switching "download-stop" on while a pod sits idle
             does not stop it straight away.
    Every pod needs to know the mode too: push() writes it to /workspace/dash/finish.conf.
    """

    def __init__(self):
        self.lock = threading.Lock()
        self.mode, self.armed, self.models, self.train_online = "none", set(), True, False
        self.busy, self.phase, self.message = False, "idle", ""
        try:
            saved = json.loads(AUTO_CFG.read_text(encoding="utf-8"))
            mode = saved.get("mode") or ("download-stop" if saved.get("enabled") else "none")
            self.mode = mode if mode in FINISH_MODES else "none"
            armed = saved.get("armed")      # a list of pods; True in files written when there was one pod
            self.armed = ({int(i) for i in armed if isinstance(i, int) and 0 <= i < MAX_PODS}
                          if isinstance(armed, list) else {0} if armed else set())
            self.models = bool(saved.get("models", True))
            self.train_online = bool(saved.get("train_online"))
        except (OSError, ValueError):
            pass

    def save(self):
        LOCAL.mkdir(exist_ok=True)
        AUTO_CFG.write_text(json.dumps({"mode": self.mode, "armed": sorted(self.armed), "models": self.models,
                                        "train_online": self.train_online}), encoding="utf-8")

    def conf(self) -> bytes:
        """finish.conf for a pod (sourced by pod/finish.sh and pod/worker.sh)."""
        with self.lock:
            return (f"MODE={self.mode}\nMODELS={int(self.models)}\n"
                    f"TRAIN_ONLINE={int(self.train_online)}\n").encode()

    def push(self, pod: int):
        """Tell one pod.  Raises RuntimeError if the pod cannot be reached."""
        rc, out = ssh(pod, f"mkdir -p {REMOTE_DASH} && cat > {REMOTE_DASH}/finish.conf", stdin=self.conf(), timeout=40)
        if rc != 0:
            raise RuntimeError("could not send the setting to the pod: " + (out.strip()[-200:] or "ssh failed"))

    def configure(self, mode: str, models: bool, train_online: bool, armed: set | None = None):
        with self.lock:
            self.mode, self.models, self.train_online = mode, models, train_online
            if armed is not None:
                self.armed = set(armed)
            if not self.busy:
                self.phase, self.message = "idle", ""
            self.save()

    def arm(self, pod: int):
        with self.lock:
            if pod not in self.armed:
                self.armed.add(pod)
                self.save()

    def snapshot(self) -> dict:
        with self.lock:
            return {"mode": self.mode, "armed": bool(self.armed), "armed_pods": sorted(self.armed),
                    "models": self.models, "busy": self.busy, "train_online": self.train_online,
                    "phase": self.phase, "message": self.message, "dir": str(save_dir())}

    def note(self, message: str, phase: str | None = None):
        with self.lock:
            self.message = message
            if phase:
                self.phase = phase

    def start(self, download: bool, stop: bool, pods: list[int]) -> bool:
        with self.lock:
            if self.busy:
                return False
            self.busy = True
        threading.Thread(target=self.run, args=(download, stop, list(pods)), daemon=True).start()
        return True

    def run(self, download: bool, stop: bool, pods: list[int]):
        now = lambda: time.strftime("%H:%M")
        n_saved, stopped, problems = 0, [], []
        try:
            if download:
                self.note("checking what to save", "saving")
                try:
                    sync()      # refreshes local/results, so the Results tab has the final scores too
                except RuntimeError:
                    pass        # an unreachable pod is reported by its own copy below
            for i in pods:
                who = pod_name(i).capitalize()
                note = lambda message, phase=None, who=who: self.note(f"{who}: {message}", phase)
                if download:
                    note("checking what to save", "saving")
                    try:
                        n_saved += len(download_runs(self.models, note, i))
                    except RuntimeError as e:
                        problems.append(f"{who}: saving failed: {e}.")
                if stop:
                    # The pod is stopped even if saving failed: a stopped pod keeps /workspace, so nothing is
                    # lost, while leaving it running keeps costing money.
                    note("stopping the pod", "stopping")
                    try:
                        stop_pod(note, i)
                        stopped.append(i)
                    except RuntimeError as e:
                        problems.append(f"{who} was NOT stopped: {e}. Stop it in the RunPod console.")
        finally:
            said = []
            if download:
                said.append(f"Saved {n_saved} run{'' if n_saved == 1 else 's'} to {save_dir()} at {now()}."
                            if n_saved else f"Nothing new to save in {save_dir()}.")
            if stopped:
                said.append(f"Stopped {names(stopped)} at {now()}.")
                if any("saving failed" in p for p in problems):
                    problems.append("The run folders are still on a stopped pod's /workspace.")
            with self.lock:
                self.busy = False
                self.phase = "error" if problems else ("stopped" if stop else "saved")
                self.message = " ".join(said + problems).strip()
                if stop:
                    self.armed -= set(pods)
                    self.save()

    def watch(self):
        """Background loop: once an armed pod's queue has drained, save its runs and stop it.  Each pod is
        handled when its own runs finish, so a pod that is done does not wait for the others.  Runs without
        the page open."""
        while True:
            time.sleep(20)
            with self.lock:
                due = self.mode == "download-stop" and bool(self.armed) and not self.busy
                armed = sorted(self.armed)
            have = configured()
            armed = [i for i in armed if i in have]
            if not due or not armed:
                continue
            try:
                reps = pod_reports(armed)
            except PassphraseNeeded:
                self.note("Waiting: an ssh key is locked. Open the dashboard and enter the passphrase.", "waiting")
                continue
            finished = [i for i in armed if isinstance(reps[i], dict) and not going(reps[i])]
            lost = {i: reps[i] for i in armed if not isinstance(reps[i], dict)}
            if finished:
                self.start(download=True, stop=True, pods=finished)
            elif lost:
                self.note("Waiting: could not reach " + "; ".join(f"{pod_name(i)} ({e})" for i, e in sorted(lost.items()))
                          + ".", "waiting")
            else:
                self.note("Waiting for the runs to finish.", "waiting")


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


def test_connection(pod: int) -> dict:
    rc, out = ssh(pod, "echo ok; hostname; nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>&1 | head -4; "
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
            self.send_json({"pods": load_pods(), "codes": discover_codes(), "task": TASK.snapshot(),
                            "unlocked": sorted(PASSPHRASES), "finish": FINISHER.snapshot(),
                            "jobs": (saved := {k: v for k, j in cached_results().items() if (v := view(k, j, False))}),
                            "datasets": dataset_check(saved)})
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
            if path == "/api/config":     # {"pod": slot, host, port, user, key}; an empty host empties the slot
                pod = pod_index(body.get("pod", 0))
                pods = load_pods()
                cfg = clean_cfg(body) if str(body.get("host", "")).strip() else dict(EMPTY_POD)
                same = [i for i, p in enumerate(pods) if i != pod and cfg["host"] and
                        (p["host"], p["port"] or "22") == (cfg["host"], cfg["port"] or "22")]
                if same:
                    raise ValueError(f"That address is already {pod_name(same[0])}.")
                if cfg != pods[pod]:
                    KNOWN_HOSTS.unlink(missing_ok=True)   # a new pod has a new host key
                if cfg.get("key") != pods[pod].get("key") or not cfg["host"]:
                    PASSPHRASES.pop(pod, None)            # a different key has a different passphrase
                pods[pod] = cfg
                save_pods(pods)
                out = {"config": cfg, "pods": pods, "unlocked": sorted(PASSPHRASES)}
            elif path == "/api/test":       # {"pod": slot}
                out = test_connection(pod_index(body.get("pod", 0)))
            elif path == "/api/passphrase":
                # {"pod": slot, "passphrase": "..."} keeps that pod's passphrase and tries it;
                # {"pod": slot} forgets that pod's; {} forgets them all
                value = body.get("passphrase")
                if value is None or value == "":
                    if body.get("pod") is None:
                        PASSPHRASES.clear()
                    else:
                        PASSPHRASES.pop(pod_index(body["pod"]), None)
                else:
                    if not isinstance(value, str) or len(value) > 1000 or "\n" in value or "\r" in value:
                        raise ValueError("A passphrase is a single line of text.")
                    pod = pod_index(body.get("pod"))
                    if pod not in configured():
                        raise ValueError("Save the pod's address on the Pod tab first.")
                    PASSPHRASES[pod] = value
                    test_connection(pod)   # raises PassphraseNeeded (and forgets it again) if it is wrong
                out = {"unlocked": sorted(PASSPHRASES)}
            elif path == "/api/setup":      # {"wandb_key": optional, "pods": [slots], default every pod with an address}
                key = str(body.get("wandb_key", "")).strip()
                if key and not re.fullmatch(r"[A-Za-z0-9_-]{20,200}", key):
                    raise ValueError("That does not look like a W&B API key.")
                have = configured()
                pods = sorted({pod_index(i) for i in body["pods"]}) if isinstance(body.get("pods"), list) else have
                if not pods or any(i not in have for i in pods):
                    raise ValueError("Save the pod's address on the Pod tab first.")
                ssh(pods[0], "true", timeout=40)     # a locked key is reported here, where the page can ask for it
                if key:
                    WANDB_KEY["value"] = key
                if not TASK.start("Pod setup", setup_pods, pods, key):
                    raise RuntimeError("Setup is already running.")
                out = {"started": True, "pods": pods}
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
                    armed = {i for i, r in pod_reports().items()
                             if isinstance(r, dict) and (r.get("running") or r.get("queue"))}
                FINISHER.configure(mode, bool(body.get("models", True)), bool(body.get("train_online")), armed)
                out = FINISHER.snapshot()
                # saved here; launch() sends it again to each pod before queueing anything on it
                failed = {i: e for i, e in in_parallel(lambda i: FINISHER.push(i) or True, configured()).items()
                          if e is not True}
                out["pushed"] = not failed
                if failed:
                    out["push_error"] = "; ".join(f"{pod_name(i)}: {e}" for i, e in sorted(failed.items()))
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
            elif path == "/api/finish/now":  # {"stop": bool, "force": bool}: save now, optionally stop the pods
                want_stop = bool(body.get("stop"))
                reps = pod_reports()         # also surfaces a locked key here, where the page can ask
                up = sorted(i for i, r in reps.items() if isinstance(r, dict))
                if not up:
                    raise RuntimeError("No pod can be reached"
                                       + "".join(f"; {pod_name(i)}: {e}" for i, e in sorted(reps.items())) + ".")
                if want_stop and not body.get("force") and any(reps[i].get("running") or reps[i].get("queue") for i in up):
                    raise ValueError("Runs are still going on the pods.")
                if not FINISHER.start(download=True, stop=want_stop, pods=up):
                    raise RuntimeError("Already saving or stopping.")
                out = FINISHER.snapshot()
            else:
                return self.send_json({"error": "not found"}, 404)
            self.send_json(out)
        except PassphraseNeeded as e:
            self.send_json({"error": str(e), "need": "passphrase", "pod": e.pod}, 401)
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
