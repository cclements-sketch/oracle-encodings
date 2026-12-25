#!/usr/bin/env python3
"""Local dashboard for the two-graft generalisation experiments (markov_two_graft/) on up to five RunPod pods.

    python markov_two_graft/dashboard/server.py            # then open http://127.0.0.1:8766
    python markov_two_graft/dashboard/server.py --port 9000 --no-browser

Modelled on maze/dashboard: standard library only, runs on Windows / macOS / Linux, needs only the OpenSSH
client (`ssh`).  The page (static/) talks to this server; this server talks to the pods over ssh.  It listens
on 127.0.0.1 only.  The pod, ssh, passphrase and file-shipping code is maze/dashboard/server.py's.

What it does
  Pod tab         the ssh address of up to MAX_PODS pods (local/pods.json, git-ignored; the first time, the pods
                  of maze/dashboard are offered), test them, set them up: ship markov_graft/{dgp,model}.py,
                  markov_two_graft/*.py and pod/, install tmux.
  Experiment tab  a grid of train.py runs: Markov orders x answer counts x arms x offset shares x seeds, with the
                  run length and the offset range (plan()).  Run ids are train.py's own file names (naming.py).
  Runs tab        the queues: each pod trains several runs at once (pod/runner.py), spread by launch().
  Results tab     answer accuracy by evaluation offsets, and against training step.  Results are cached under
                  local/results/ so the tab still works once the pod is gone; markov_two_graft/results/ is read too.
  Attention tab   for runs queued with "Save the model and measure attention" (train.py --save-ckpt): per head and
                  answer, the attention on the correct marked token (attention.py).  The measurement is made on the
                  pod at the end of the run and cached under local/attention/; markov_two_graft/attention/ is read too.

Pod layout: code in /workspace/mtg, everything this dashboard writes in /workspace/mtg-dash (see pod/runner.py).
"""

from __future__ import annotations

import argparse
import io
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
import tarfile
import threading
import time
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

HERE = Path(__file__).resolve().parent
EXP_ROOT = HERE.parent                   # markov_two_graft/
REPO_ROOT = EXP_ROOT.parent
sys.path.insert(0, str(EXP_ROOT))
import naming  # noqa: E402  (no torch: run names and the offset range, shared with train.py)

STATIC = HERE / "static"
LOCAL = HERE / "local"                  # git-ignored: pod addresses, cached results
RESULTS = LOCAL / "results"
EXTRA_RESULTS = EXP_ROOT / "results"    # results copied from a pod by hand (the first sweep) are shown too
ATTENTION = LOCAL / "attention"         # attention.py's files, one per run that saved its model
EXTRA_ATTENTION = EXP_ROOT / "attention"
PODS_CFG = LOCAL / "pods.json"
MAZE_PODS_CFG = REPO_ROOT / "maze" / "dashboard" / "local" / "pods.json"    # offered until this dashboard has its own
MAX_PODS = 5
KNOWN_HOSTS = LOCAL / "known_hosts"     # private to the dashboard; wiped when a pod address changes
AUTO_CFG = LOCAL / "auto.json"          # "when the runs finish" setting

REMOTE_CODE = "/workspace/mtg"
REMOTE_DASH = "/workspace/mtg-dash"
REMOTE_POD = f"{REMOTE_CODE}/markov_two_graft/dashboard/pod"
# "Set up pod" completed.  On the container disk on purpose: stopping a pod wipes that disk (and tmux with it)
# while /workspace survives, so a restarted pod reads as "not set up".
SETUP_MARK = "/root/.mtg-dashboard-setup-ok"
TEXT_SUFFIXES = {".py", ".sh", ".md", ".txt", ".json", ".toml", ".cfg", ".yaml", ".yml", ".lock", ".ini"}


# ---------------------------------------------------------------------------------------------
# pod address + ssh, background task, file shipping (from maze/dashboard/server.py)
# ---------------------------------------------------------------------------------------------
EMPTY_POD = {"host": "", "port": "", "user": "root", "key": ""}


def load_pods() -> list[dict]:
    """The pod slots: always MAX_PODS entries, pod i of the page is entry i.  An unused slot has no host."""
    saved = []
    for path in (PODS_CFG, MAZE_PODS_CFG):
        try:
            saved = json.loads(path.read_text(encoding="utf-8"))
            break
        except (OSError, ValueError):
            pass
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
    env.update(SSH_ASKPASS=str(wrapper), SSH_ASKPASS_REQUIRE="force", MTG_DASH_PASSPHRASE=secret)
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


# ---------------------------------------------------------------------------------------------
# pod setup
# ---------------------------------------------------------------------------------------------
SHIPPED = ["naming.py", "task.py", "model2.py", "train.py", "sweep.py", "attention.py"]
WANDB_KEY = {"value": ""}


def setup_pod(pod: int, wandb_key: str):
    plog(pod, "1/4  checking the connection")
    stream(pod, "echo connected to $(hostname); nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>&1 | head -4",
           timeout=60)

    plog(pod, "2/4  shipping markov_graft/dgp.py and model.py, markov_two_graft/*.py and the pod scripts")
    code = pack([(REPO_ROOT / "markov_graft" / n, f"mtg/markov_graft/{n}") for n in ("dgp.py", "model.py")]
                + [(EXP_ROOT / n, f"mtg/markov_two_graft/{n}") for n in SHIPPED]
                + [(HERE / "pod", "mtg/markov_two_graft/dashboard/pod")], skip_dirs={"__pycache__"})
    plog(pod, f"     {len(code) / 1024:.0f} KB")
    stream(pod, UNTAR, stdin=code, timeout=300)

    if wandb_key:
        plog(pod, "3/4  writing the W&B key to the pod's ~/.netrc and installing wandb")
        stream(pod, "read -r WKEY; touch ~/.netrc; chmod 600 ~/.netrc; "
               "printf 'machine api.wandb.ai\\n  login user\\n  password %s\\n' \"$WKEY\" > ~/.netrc; "
               "pip install -q --break-system-packages wandb 2>&1 | grep -v -i 'warning\\|notice' | tail -1; echo '     ok'",
               stdin=(wandb_key + "\n").encode(), timeout=600)
    else:
        plog(pod, "3/4  no W&B key given: runs are not logged to W&B")

    plog(pod, "4/4  tmux, and a check that the trainer imports")
    stream(pod,
           "set -e; command -v tmux >/dev/null || (apt-get update -qq && apt-get install -y -qq tmux >/dev/null); "
           f"cd {REMOTE_CODE}/markov_two_graft && python -c \"import torch, numpy, naming, task, model2; "
           "print('     torch', torch.__version__, '|', torch.cuda.get_device_name(0) if torch.cuda.is_available() "
           "else 'WARNING: no GPU visible, runs will train on the CPU')\"; "
           f"mkdir -p {REMOTE_DASH}/runs {REMOTE_DASH}/results; date > {SETUP_MARK}; echo '     nproc' $(nproc)",
           timeout=900)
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


def test_connection(pod: int) -> dict:
    rc, out = ssh(pod, "echo ok; hostname; nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>&1 | head -4; "
                  f"[ -f {SETUP_MARK} ] && echo SETUP_OK || echo SETUP_MISSING", timeout=40)
    lines = out.strip().splitlines()
    if rc != 0 or not lines or lines[0] != "ok":
        raise RuntimeError(lines[-1] if lines else f"ssh failed (exit code {rc})")
    return {"hostname": lines[1] if len(lines) > 1 else "", "setup": "SETUP_OK" in lines,
            "gpu": [ln for ln in lines[2:] if not ln.startswith("SETUP_")]}


# ---------------------------------------------------------------------------------------------
# the run plan: a grid of train.py runs
# ---------------------------------------------------------------------------------------------
ALPHABET = 8
ID_RE = re.compile(r"^A(\d+)_k(\d+)_m(\d+)_L(\d+)_n(\d+)_(xs|s|m|l)_(none|oracle|rot|both)_p([0-9.e-]+)_s(\d+)"
                   r"(?:_o(\d+))?(?:_st(\d+))?(?:_lam([0-9.]+))?(?:_(anc))?(?:_([A-Za-z0-9.-]+))?$")
ROT_ARMS = ("rot", "both")


def parse_id(job_id: str) -> dict | None:
    m = ID_RE.match(job_id)
    if not m:
        return None
    A, k, mm, L, n, size, arm, p, seed, o, st, lam, anc, tag = m.groups()
    return {"A": int(A), "k": int(k), "m": int(mm), "L": int(L), "n_ans": int(n), "size": size, "arm": arm,
            "offset_p": float(p), "seed": int(seed), "offset_max": int(o or 16), "steps": int(st or 6000),
            "lam_max": float(lam or 56), "anchor": bool(anc), "tag": tag or ""}


def group_of(meta: dict) -> str:
    """Runs that belong on one chart: everything equal except arm, offset share, offset range and seed."""
    return (f"order {meta['k']} · {meta['n_ans']} answers · {meta['steps']:,} steps · size {meta['size']} · L {meta['L']}"
            + (f" · sparse m={meta['m']}" if meta["m"] != meta["k"] else "")
            + (f" · λmax {meta['lam_max']:g}" if meta["lam_max"] != 56 else "") + (" · anchor on |" if meta["anchor"] else "")
            + (f" · {meta['tag']}" if meta["tag"] else ""))


def plan(body: dict) -> dict:
    """The runs a settings form asks for.  -> {"runs": [{id, args, arm, k, n_ans, offset_p, seed, offset_max,
    n_train_offsets, samples_per_offset, ckpt}], "notes": [...]}
    ckpt (the "Save the model and measure attention" box) adds --save-ckpt.  It is not part of the run name: the
    same run with and without a checkpoint is one run, complete only once its attention file exists."""
    def ints(key, lo, hi, what, most=12):
        raw = body.get(key)
        vals = raw if isinstance(raw, list) else re.split(r"[,\s]+", str(raw if raw is not None else "").strip())
        try:
            out = sorted({int(v) for v in vals if str(v).strip() != ""})
        except (TypeError, ValueError):
            raise ValueError(f"{what}: whole numbers separated by commas.")
        if not out or len(out) > most or not all(lo <= v <= hi for v in out):
            raise ValueError(f"{what}: between 1 and {most} values from {lo} to {hi}.")
        return out

    def num(key, lo, hi, what, kind=int):
        try:
            v = kind(body.get(key))
        except (TypeError, ValueError):
            raise ValueError(f"{what} must be a number.")
        if not lo <= v <= hi:
            raise ValueError(f"{what} must be between {lo:g} and {hi:g}.")
        return v

    ks, n_answers = ints("ks", 1, 8, "Markov order"), ints("n_ans", 1, 32, "Answer tokens")
    seeds = ints("seeds", 0, 10 ** 6, "Seeds", most=10)
    raw = body.get("shares")
    try:
        shares = sorted({float(v) for v in (raw if isinstance(raw, list) else re.split(r"[,\s]+", str(raw or "").strip()))
                         if str(v).strip() != ""})
    except (TypeError, ValueError):
        raise ValueError("Offset shares: numbers between 0 and 1 separated by commas.")
    if not shares or len(shares) > 12 or not all(0 <= p <= 1 for p in shares):
        raise ValueError("Offset shares: between 1 and 12 numbers from 0 to 1.")
    arms = [a for a in naming.ARMS if a in (body.get("arms") or [])]
    if not arms:
        raise ValueError("Tick at least one arm.")
    size = body.get("size")
    if size not in naming.SIZES:
        raise ValueError("Unknown model size.")
    steps, batch = num("steps", 10, 5_000_000, "Training steps"), num("batch", 8, 4096, "Batch size")
    L = num("L", 8, 512, "Markov tokens per sequence")
    every = num("holdout_every", 0, 1000, "Hold out every")
    seq_weight = num("seq_weight", 0, 100, "Markov-token loss weight", float)
    mode = body.get("offset_mode")
    if mode not in ("max", "spo"):
        raise ValueError("Unknown offset range setting.")
    offset_max = num("offset_max", max(2, every), 50_000_000, "Largest offset") if mode == "max" else 16
    spo = num("spo", 1e-6, 1e9, "Samples per offset", float) if mode == "spo" else None
    if max(ks) + 1 > L or max(n_answers) > L:
        raise ValueError("Markov tokens per sequence must exceed the Markov order and the number of answers.")
    ckpt = bool(body.get("ckpt"))
    tag = "-".join(t for t in (f"b{batch}" if batch != 128 else "", f"h{every}" if every != 4 else "",
                               f"sw{seq_weight:g}" if seq_weight != 1 else "") if t)

    def rng_for(p):     # the offset range of a run with offset share p
        return naming.resolve_offset_max(steps, batch, p, spo, offset_max, every)
    widest = max(rng_for(p) for p in shares)
    runs, seen = [], set()
    for seed in seeds:
        for k in ks:
            for n in n_answers:
                for arm in arms:
                    # without the rotation graft the offsets reach the model nowhere: one run, not one per share
                    for p in (shares if arm in ROT_ARMS else [0.0]):
                        o = rng_for(p) if p > 0 else widest      # a run with no offset sequences is still scored on the range
                        anchor = bool(body.get("anchor")) and arm in ROT_ARMS       # nothing to anchor without the rotation graft
                        job_id = naming.run_name(ALPHABET, k, None, L, n, size, arm, p, seed, o, steps, 56.0, tag, anchor)
                        if job_id in seen:
                            continue
                        seen.add(job_id)
                        n_train = o - (o // every if every > 1 else 0)
                        args = ["--A", ALPHABET, "--k", k, "--n-ans", n, "--L", L, "--arm", arm, "--offset-p", f"{p:g}",
                                "--seed", seed, "--size", size, "--steps", steps, "--batch", batch, "--offset-max", o,
                                "--offset-holdout-every", every, "--seq-weight", f"{seq_weight:g}",
                                "--eval-every", max(1, steps // 12)]
                        args += ["--tag", tag] if tag else []
                        args += ["--sep-anchor"] if anchor else []
                        args += [] if body.get("wandb") else ["--no-wandb"]
                        args += ["--save-ckpt"] if ckpt else []
                        runs.append({"id": job_id, "args": [str(a) for a in args], "arm": arm, "k": k, "n_ans": n,
                                     "offset_p": p, "seed": seed, "offset_max": o, "n_train_offsets": n_train, "anchor": anchor, "ckpt": ckpt,
                                     "samples_per_offset": steps * batch * p / n_train if arm in ROT_ARMS else None})
    for r in runs:
        if not ID_RE.match(r["id"]) or not all(re.fullmatch(r"[A-Za-z0-9_.-]+", a) for a in r["args"]):
            raise ValueError("These settings give a run name the dashboard cannot handle.")
    notes = []
    if len(runs) > 400:
        raise ValueError(f"That is {len(runs)} runs; the dashboard queues at most 400 at a time.")
    gb = steps * batch * (L + 1 + max(n_answers) + 2 * max(n_answers) + 16) / 1e9
    if gb > 4:
        notes.append(f"Each run keeps its training data on the GPU: about {gb:.1f} GB at these settings.")
    if spo is not None and 0 in shares and len(shares) > 1:
        notes.append(f"Runs with offset share 0 are scored on offsets 1..{widest:,}, the widest range of the other shares.")
    if ckpt and not body.get("wandb"):
        notes.append("Without \"Log training to Weights & Biases\" the checkpoints stay on the pod only "
                     f"({REMOTE_DASH}/checkpoints) and go when the pod is deleted. Attention is still measured.")
    if any(a not in ROT_ARMS for a in arms):
        notes.append("Arms without the rotation graft are trained once per order, answer count and seed: "
                     "the offsets do not reach them.")
    return {"runs": runs, "notes": notes, "seq_per_run": steps * batch}


# ---------------------------------------------------------------------------------------------
# results: local cache + what the page needs from a results file
# ---------------------------------------------------------------------------------------------
CONDS = ("offset_0", "offset_train", "offset_heldout", "offset_extrap")
_VIEWS: dict = {}       # path -> (mtime, view)


def describe(offsets) -> str:
    """A set of offsets in a few words."""
    if isinstance(offsets, dict):
        return f"{offsets.get('n', 0):,} offsets from {offsets.get('min', 0):,} to {offsets.get('max', 0):,}"
    offsets = list(offsets or [])
    if not offsets:
        return ""
    steps = {b - a for a, b in zip(offsets, offsets[1:])}
    if len(offsets) > 2 and steps == {1}:
        return f"{offsets[0]:,} to {offsets[-1]:,}"
    if len(offsets) <= 6:
        return ", ".join(f"{o:,}" for o in offsets)
    if len(steps) == 1:
        return f"{len(offsets):,} offsets, every {steps.pop()} from {offsets[0]:,} to {offsets[-1]:,}"
    return f"{len(offsets):,} offsets from {offsets[0]:,} to {offsets[-1]:,}"


def result_view(r: dict) -> dict:
    """What the Results tab draws, from one results file of train.py."""
    fin = r.get("final") or {}
    conds = r.get("eval_conditions") or {}
    return {
        "final": {c: {"acc": v.get("ans_acc"), "loss": v.get("ans_loss"), "swap": v.get("swap_rate"),
                      "by_index": v.get("ans_loss_by_index"), "seq_loss": v.get("seq_loss"),
                      "shuf_rot": v.get("ans_loss_shuf_rot"), "shuf_oracle": v.get("ans_loss_shuf_oracle")}
                  for c, v in fin.items() if isinstance(v, dict)},
        "curve": [{"step": c.get("step"), **{k: v.get("ans_acc") for k, v in c.items() if isinstance(v, dict)}}
                  for c in r.get("curve") or []],
        "ref": r.get("ref") or {}, "conds": {c: describe(conds.get(c)) for c in CONDS if c in conds},
        "n_train_offsets": r.get("n_train_offsets", len(r.get("train_offsets") or []) if isinstance(r.get("train_offsets"), list) else None),
        "samples_per_offset": r.get("samples_per_trained_offset"), "seconds": r.get("seconds"),
        "n_params": r.get("n_params"),
    }


def cached_results() -> dict:
    """{run id: view} for every results file kept on this computer (the dashboard's cache, then results/)."""
    out = {}
    for folder in (EXTRA_RESULTS, RESULTS):          # the cache wins when both have a run
        if not folder.is_dir():
            continue
        for f in sorted(folder.glob("*.json")):
            if not ID_RE.match(f.stem):
                continue
            try:
                mtime = f.stat().st_mtime
                if _VIEWS.get(str(f), (None,))[0] != mtime:
                    _VIEWS[str(f)] = (mtime, result_view(json.loads(f.read_text(encoding="utf-8"))))
                out[f.stem] = _VIEWS[str(f)][1]
            except (OSError, ValueError, AttributeError, TypeError):
                continue
    return out


def attention_files() -> dict:
    """{run id: path} of the attention files kept on this computer (the dashboard's cache wins over attention/)."""
    out = {}
    for folder in (EXTRA_ATTENTION, ATTENTION):
        if folder.is_dir():
            out.update({f.stem: f for f in sorted(folder.glob("*.json")) if ID_RE.match(f.stem)})
    return out


def attention_summary(path: Path) -> dict | None:
    """What the page lists about an attention file without loading all of it."""
    try:
        mtime = path.stat().st_mtime
        if _VIEWS.get(str(path), (None,))[0] != mtime:
            a = json.loads(path.read_text(encoding="utf-8"))
            _VIEWS[str(path)] = (mtime, {"conds": [c for c in CONDS if c in (a.get("conds") or {})],
                                         "checkpoint": a.get("checkpoint") or {}})
        return _VIEWS[str(path)][1]
    except (OSError, ValueError, AttributeError, TypeError):
        return None


def with_attention(jobs: dict) -> dict:
    """Mark the job views whose run has an attention file here."""
    for job_id, path in attention_files().items():
        if job_id in jobs and (summary := attention_summary(path)):
            jobs[job_id]["attention"] = summary
    return jobs


def job_view(job_id: str, state: str, result: dict | None, extra: dict | None = None) -> dict | None:
    meta = parse_id(job_id)
    if meta is None:
        return None
    v = {"state": state, "meta": meta, "group": group_of(meta), "step": None, "steps": meta["steps"], "error": "",
         "final": None, "curve": [], "pod": None, "attention": None}
    if extra:
        v.update(extra)
    if result:
        v.update(result)
    return v


# ---------------------------------------------------------------------------------------------
# status of the pods
# ---------------------------------------------------------------------------------------------
def pod_report(pod: int, wanted: list[str] | None = None, attn: list[str] | None = None) -> dict:
    """Run pod/report.py on the pod (piped to `python3 -`); `wanted` = finished run ids whose results file to
    send, `attn` = run ids whose attention file to send."""
    args = " ".join(shlex.quote(w) for w in (wanted or []) if ID_RE.match(w))
    if attn:
        args += " --attn " + " ".join(shlex.quote(w) for w in attn if ID_RE.match(w))
    rc, out = ssh(pod, f"python3 - {args}", stdin=(HERE / "pod" / "report.py").read_bytes(), timeout=90)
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
    return bool(rep.get("running") or rep.get("queue")
                or any(j.get("state") == "training" for j in rep.get("jobs", {}).values()))


def fetch_attention(pod: int, rep: dict) -> list[str]:
    """Copy the attention files this computer does not have yet from one pod, each together with its run's
    results file: the run may have been trained before without a checkpoint, and the results kept here should
    be those of the model the attention was measured on.  -> run ids still missing."""
    have = {f.stem for f in ATTENTION.glob("*.json")} if ATTENTION.is_dir() else set()
    want = sorted(j for j, v in rep.get("jobs", {}).items()
                  if v.get("has_attn") and v.get("has_result") and v.get("state") == "done" and j not in have and ID_RE.match(j))
    while want:
        got = pod_report(pod, want[:20], want[:20])
        att, res = got.get("attention", {}), got.get("results", {})
        ATTENTION.mkdir(parents=True, exist_ok=True)
        RESULTS.mkdir(parents=True, exist_ok=True)
        done = [j for j in want[:20] if isinstance(att.get(j), dict) and isinstance(res.get(j), dict)]
        for job_id in done:
            (RESULTS / f"{job_id}.json").write_text(json.dumps(res[job_id]), encoding="utf-8")
            (ATTENTION / f"{job_id}.json").write_text(json.dumps(att[job_id]), encoding="utf-8")
        if not done:
            return want                 # nothing came back: do not loop for ever
        want = [j for j in want if j not in done]
    return []


def fetch_results(pod: int, rep: dict) -> list[str]:
    """Copy the results files (and attention files) this computer does not have yet from one pod.
    -> run ids still missing."""
    missing = fetch_attention(pod, rep)
    have = {f.stem for f in RESULTS.glob("*.json")} if RESULTS.is_dir() else set()
    want = sorted(j for j, v in rep.get("jobs", {}).items() if v.get("has_result") and j not in have and ID_RE.match(j))
    return missing + _fetch_plain(pod, want)


def _fetch_plain(pod: int, want: list[str]) -> list[str]:
    while want:
        got = pod_report(pod, want[:60]).get("results", {})
        RESULTS.mkdir(parents=True, exist_ok=True)
        for job_id, content in got.items():
            if ID_RE.match(job_id) and isinstance(content, dict):
                (RESULTS / f"{job_id}.json").write_text(json.dumps(content), encoding="utf-8")
        if not any(j in got for j in want[:60]):
            return want                 # nothing came back: do not loop for ever
        want = [j for j in want if j not in got]
    return []


def job_rank(state: str) -> int:
    """When two pods know the same run id, the lower rank is the one shown."""
    return 0 if state == "training" else 1 if state == "queued" else 2 if state == "done" else 3


def sync() -> dict:
    """Ask every pod where things stand, copy new results here, return everything the page shows."""
    reps = pod_reports()
    for i, rep in reps.items():
        if isinstance(rep, dict):
            try:
                fetch_results(i, rep)
            except RuntimeError:
                pass                    # shown as missing results; the next poll tries again
    saved = cached_results()
    pods, jobs = [], {}
    for i, rep in sorted(reps.items()):
        ok = isinstance(rep, dict)
        r = rep if ok else {}
        for job_id, j in r.get("jobs", {}).items():
            state = j.get("state", "queued")
            if job_id in jobs and job_rank(jobs[job_id]["state"]) <= job_rank(state):
                continue                # e.g. failed here earlier, queued again on another pod
            curve = [{"step": c.get("step"), **{k: v.get("ans_acc") for k, v in c.items() if isinstance(v, dict)}}
                     for c in j.get("curve") or []]
            v = job_view(job_id, state, saved.get(job_id) if state == "done" else None,
                         {"pod": i, "step": j.get("step"), "error": j.get("error", ""), "curve": curve})
            if v:
                if j.get("steps"):
                    v["steps"] = j["steps"]
                jobs[job_id] = v
        if ok and (r.get("running") or r.get("queue")):
            FINISHER.arm(i)             # runs are under way: "when the runs finish" now has something to wait for
        pods.append({"pod": i, "reachable": ok, "error": "" if ok else str(rep), "setup": bool(r.get("setup")),
                     "wandb_key": bool(r.get("wandb_key")), "queue": r.get("queue", []), "running": bool(r.get("running")),
                     "training": sorted(k for k, j in r.get("jobs", {}).items() if j.get("state") == "training"),
                     "stalled": bool(r.get("queue")) and not r.get("running", False),
                     "parallel": r.get("parallel", ""), "status": r.get("status", []), "gpu": r.get("gpu", "")})
    for job_id, res in saved.items():
        if job_id not in jobs and (v := job_view(job_id, "done", res)):
            jobs[job_id] = v
    up = [p for p in pods if p["reachable"]]
    with_attention(jobs)
    return {"pods": pods, "jobs": jobs, "finish": FINISHER.snapshot(), "reachable": bool(up),
            "error": "; ".join(f"{pod_name(p['pod'])}: {p['error']}" for p in pods if p["error"]),
            "running": any(p["running"] for p in up), "stalled": any(p["stalled"] for p in up),
            "time": time.strftime("%H:%M:%S")}


# ---------------------------------------------------------------------------------------------
# queueing and cancelling
# ---------------------------------------------------------------------------------------------
START_QUEUE = (f"tmux has-session -t mtg 2>/dev/null || tmux new-session -d -s mtg "
               f"\"python {REMOTE_POD}/runner.py 2>&1 | tee -a {REMOTE_DASH}/runner.log\"")


def launch(body: dict) -> dict:
    p = plan(body)
    try:
        at_once = int(body.get("parallel", 4))
    except (TypeError, ValueError):
        raise ValueError("Runs at once must be a whole number.")
    if not 1 <= at_once <= 16:
        raise ValueError("Runs at once must be between 1 and 16.")
    only = body.get("only")
    runs = [r for r in p["runs"] if not isinstance(only, list) or r["id"] in only]
    reps = pod_reports()
    ready = sorted(i for i, r in reps.items() if isinstance(r, dict) and r.get("setup"))
    if not ready:
        why = "; ".join(f"{pod_name(i)}: {r if not isinstance(r, dict) else 'not set up'}" for i, r in sorted(reps.items()))
        raise RuntimeError("No pod is ready (" + (why or "no pod has an address") + "). Use the Pod tab first.")
    saved, measured = cached_results(), attention_files()
    known = {}                          # run id -> its job on a pod, where it is queued, training or done
    for r in reps.values():
        for j, v in (r.get("jobs", {}) if isinstance(r, dict) else {}).items():
            if v.get("state") in ("queued", "training", "done") and job_rank(v["state"]) < job_rank(known.get(j, {}).get("state", "failed")):
                known[j] = v

    def settled(r):
        """Nothing to do for this run: it is under way, or everything asked of it already exists."""
        j = known.get(r["id"], {})
        if j.get("state") in ("queued", "training"):
            return True
        if r["ckpt"]:                   # trained before without a checkpoint: train it again
            return r["id"] in measured or bool(j.get("has_attn"))
        return r["id"] in saved or j.get("state") == "done"

    skipped = [r["id"] for r in runs if settled(r)]
    todo = [r for r in runs if not settled(r)]
    load = {i: len(reps[i].get("queue", [])) + sum(j.get("state") == "training" for j in reps[i].get("jobs", {}).values())
            for i in ready}
    lines, assigned = {i: [] for i in ready}, {}
    for r in todo:
        i = min(ready, key=lambda k: (load[k], k))
        load[i] += 1
        assigned[r["id"]] = i
        lines[i].append(" ".join([r["id"], *r["args"]]))

    def queue_on(i):
        ids = " ".join(shlex.quote(q.split()[0]) for q in lines[i])
        cmd = (f"set -e; mkdir -p {REMOTE_DASH}/runs {REMOTE_DASH}/results; cd {REMOTE_DASH}; echo {at_once} > parallel; "
               f"for j in {ids}; do mkdir -p runs/$j; echo queued > runs/$j/state; done; "
               f"flock queue.lock bash -c 'cat >> queue.txt'; {START_QUEUE}; tmux ls")
        rc, out = ssh(i, cmd, stdin=("\n".join(lines[i]) + "\n").encode(), timeout=60)
        if rc != 0:
            raise RuntimeError(out.strip()[-300:] or "ssh failed")
        FINISHER.arm(i)
        return True

    done = in_parallel(queue_on, [i for i in ready if lines[i]])
    failed = {i: e for i, e in done.items() if e is not True}
    queued = [j for j, i in assigned.items() if i not in failed]
    if failed:
        raise RuntimeError("could not queue the runs on " + "; ".join(f"{pod_name(i)}: {e}" for i, e in sorted(failed.items()))
                           + (f". {len(queued)} run{'' if len(queued) == 1 else 's'} queued on the other pods." if queued else "."))
    return {"queued": queued, "skipped": skipped, "assigned": assigned, "pods": sorted(set(assigned.values()))}


STOP_RUNS = (f"cd {REMOTE_DASH} 2>/dev/null || exit 0; flock queue.lock bash -c ': > queue.txt'; "
             # [x] patterns: pkill -f must not match this very command line
             "tmux kill-session -t mtg 2>/dev/null; pkill -f 'markov_two_graft/[t]rain.py'; pkill -9 -f '[w]andb-service'; "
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
    """Restart the queue runner on the pods that have runs waiting but no runner."""
    reps = pod_reports()
    stalled = [i for i, r in reps.items() if isinstance(r, dict) and r.get("queue") and not r.get("running")]
    return {"resumed": on_each(stalled, START_QUEUE)}


# ---------------------------------------------------------------------------------------------
# when the runs finish: make sure the results are on this computer, then stop the pod
# ---------------------------------------------------------------------------------------------
class Finisher:
    """mode "none": pods keep running.  mode "stop": once a pod's queue has drained, copy its results here and
    stop it (runpodctl; never delete).  Only pods that had runs going since the setting was chosen are stopped
    (`armed`), so choosing it on an idle pod does not stop it straight away.  server.py has to stay running."""

    def __init__(self):
        self.lock = threading.Lock()
        self.mode, self.armed, self.busy, self.message, self.phase = "none", set(), False, "", ""
        try:
            self.mode = json.loads(AUTO_CFG.read_text(encoding="utf-8")).get("mode", "none")
        except (OSError, ValueError, AttributeError):
            pass
        if self.mode not in FINISH_MODES:
            self.mode = "none"

    def configure(self, mode: str, armed: set | None = None):
        with self.lock:
            self.mode = mode
            if armed is not None:
                self.armed = set(armed)
        LOCAL.mkdir(exist_ok=True)
        AUTO_CFG.write_text(json.dumps({"mode": mode}), encoding="utf-8")

    def arm(self, pod: int):
        with self.lock:
            self.armed.add(pod)

    def snapshot(self) -> dict:
        with self.lock:
            return {"mode": self.mode, "armed": sorted(self.armed), "busy": self.busy, "message": self.message,
                    "phase": self.phase}

    def note(self, message: str, phase: str | None = None):
        with self.lock:
            self.message = f"{time.strftime('%H:%M:%S')} {message}"
            if phase is not None:
                self.phase = phase

    def finish(self, pods: list[int], stop_pods: bool):
        """Copy results from these pods; stop each one whose results all arrived."""
        with self.lock:
            if self.busy:
                return False
            self.busy = True

        def run():
            try:
                for i in pods:
                    say = lambda text, i=i: self.note(f"{pod_name(i)}: {text}", "working")
                    try:
                        say("copying results")
                        missing = fetch_results(i, pod_report(i))
                        if missing:
                            raise RuntimeError(f"{len(missing)} results file(s) could not be copied; the pod was left running")
                        if stop_pods:
                            stop_pod(say, i)
                            self.note(f"{pod_name(i)}: results saved, pod stopped", "done")
                        else:
                            self.note(f"{pod_name(i)}: results saved", "done")
                    except RuntimeError as e:
                        self.note(f"{pod_name(i)}: {e}", "failed")
                    with self.lock:
                        self.armed.discard(i)
            finally:
                with self.lock:
                    self.busy = False

        threading.Thread(target=run, daemon=True).start()
        return True

    def watch(self):
        while True:
            time.sleep(45)
            with self.lock:
                due = self.mode == "stop" and not self.busy and sorted(self.armed)
            if not due:
                continue
            try:
                reps = pod_reports(due)
            except RuntimeError:        # a locked key: nothing can be done until the page supplies the passphrase
                self.note("waiting: an ssh key needs its passphrase (open the dashboard page)", "failed")
                continue
            idle = [i for i, r in reps.items() if isinstance(r, dict) and not going(r)]
            if idle:
                self.finish(idle, stop_pods=True)


FINISH_MODES = ("none", "stop")
FINISHER = Finisher()


# ---------------------------------------------------------------------------------------------
# http
# ---------------------------------------------------------------------------------------------
STATIC_FILES = {"/": ("index.html", "text/html"), "/style.css": ("style.css", "text/css"),
                "/app.js": ("app.js", "text/javascript")}


class Handler(BaseHTTPRequestHandler):
    server_version = "TwoGraftDashboard/1"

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
            self.send_json({"pods": load_pods(), "own_pods": PODS_CFG.exists(), "task": TASK.snapshot(),
                            "unlocked": sorted(PASSPHRASES), "finish": FINISHER.snapshot(),
                            "jobs": with_attention({k: v for k, r in cached_results().items() if (v := job_view(k, "done", r))})})
        elif path == "/api/attention":      # ?id=<run id>: that run's attention file
            job_id = (re.search(r"[?&]id=([A-Za-z0-9_.-]+)", self.path) or [None, ""])[1]
            f = attention_files().get(job_id) if ID_RE.match(job_id) else None
            if f is None:
                return self.send_json({"error": "no attention measurement for that run"}, 404)
            try:
                self.send_json(json.loads(f.read_text(encoding="utf-8")))
            except (OSError, ValueError):
                self.send_json({"error": "that attention file cannot be read"}, 404)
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
                if not PODS_CFG.exists():
                    save_pods(load_pods())               # the addresses offered from maze/dashboard become this dashboard's
                ssh(pods[0], "true", timeout=40)     # a locked key is reported here, where the page can ask for it
                if not TASK.start("Pod setup", setup_pods, pods, key):
                    raise RuntimeError("Setup is already running.")
                out = {"started": True, "pods": pods}
            elif path == "/api/sync":
                out = sync()
            elif path == "/api/plan":
                out = plan(body)
                saved = cached_results()
                measured = attention_files()
                for r in out["runs"]:
                    r["saved"] = r["id"] in saved
                    r["measured"] = r["id"] in measured
            elif path == "/api/launch":
                out = launch(body)
            elif path == "/api/stop":
                out = stop()
            elif path == "/api/resume":
                out = resume()
            elif path == "/api/finish":      # {"mode": "none" | "stop"}
                mode = body.get("mode")
                if mode not in FINISH_MODES:
                    raise ValueError("Unknown setting.")
                armed = None
                if mode == "stop" and FINISHER.snapshot()["mode"] != "stop":
                    # switching on: wait only for pods with runs going right now, so an idle pod is not stopped at once
                    armed = {i for i, r in pod_reports().items() if isinstance(r, dict) and going(r)}
                FINISHER.configure(mode, armed)
                out = FINISHER.snapshot()
            elif path == "/api/finish/now":  # {"stop": bool, "force": bool}: copy results now, optionally stop the pods
                want_stop = bool(body.get("stop"))
                reps = pod_reports()         # also surfaces a locked key here, where the page can ask
                up = sorted(i for i, r in reps.items() if isinstance(r, dict))
                if not up:
                    raise RuntimeError("No pod can be reached"
                                       + "".join(f"; {pod_name(i)}: {e}" for i, e in sorted(reps.items())) + ".")
                if want_stop and not body.get("force") and any(going(reps[i]) for i in up):
                    raise ValueError("Runs are still going on the pods.")
                if not FINISHER.finish(up, stop_pods=want_stop):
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
    ap.add_argument("--port", type=int, default=8766)
    ap.add_argument("--no-browser", action="store_true")
    args = ap.parse_args()
    httpd = ThreadingHTTPServer(("127.0.0.1", args.port), Handler)
    threading.Thread(target=FINISHER.watch, daemon=True).start()
    url = f"http://127.0.0.1:{args.port}"
    print(f"two-graft dashboard: {url}   (Ctrl+C to stop)")
    if not args.no_browser:
        threading.Timer(0.5, webbrowser.open, [url]).start()
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print()


if __name__ == "__main__":
    main()
