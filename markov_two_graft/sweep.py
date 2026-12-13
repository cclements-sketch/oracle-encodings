"""Run a grid of train.py cells as P concurrent processes on one GPU (resumable: cells with
a results/<name>.json are skipped by train.py).

Default grid, size m:
  k         2 (table learnable from the Markov tokens: oracle redundant) and 5 (at the cliff of
            markov_graft/REPORT.md, where the oracle is what makes the completion available)
  offset_p  0, 0.02, 0.1, 0.5   size of the general reading's advantage, arm `both`
  arms      `both` at every offset_p; `none`, `oracle`, `rot` at offset_p 0.1 as references
"""
import argparse, os, subprocess, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))


def cells(a):
    out = []
    for seed in range(a.seeds):
        for k in [int(v) for v in a.ks.split(",")]:
            for p in [float(v) for v in a.offset_ps.split(",")]:
                out.append((k, "both", p, seed))
            for arm in ("none", "oracle", "rot"):
                out.append((k, arm, a.ref_offset_p, seed))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ks", default="2,5")
    ap.add_argument("--offset-ps", default="0,0.02,0.1,0.5")
    ap.add_argument("--ref-offset-p", type=float, default=0.1)
    ap.add_argument("--seeds", type=int, default=2)
    ap.add_argument("--size", default="m")
    ap.add_argument("--steps", type=int, default=6000)
    ap.add_argument("--procs", type=int, default=4)
    ap.add_argument("--dry", action="store_true")
    ap.add_argument("extra", nargs="*", help="after --, passed to every train.py call")
    a = ap.parse_args()
    todo, running = cells(a), []
    os.makedirs(os.path.join(HERE, "logs"), exist_ok=True)
    while todo or running:
        while todo and len(running) < a.procs:
            k, arm, p, seed = todo.pop(0)
            cmd = [sys.executable, os.path.join(HERE, "train.py"), "--k", str(k), "--arm", arm, "--offset-p", str(p),
                   "--seed", str(seed), "--size", a.size, "--steps", str(a.steps)] + a.extra
            tag = f"k{k}_{arm}_p{p:g}_s{seed}"
            if a.dry:
                print(" ".join(cmd)); continue
            log = open(os.path.join(HERE, "logs", tag + ".log"), "w")
            running.append((tag, subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, cwd=HERE), log))
            print(time.strftime("%H:%M:%S"), "start", tag, flush=True)
        if a.dry:
            return
        time.sleep(5)
        still = []
        for tag, proc, log in running:
            if proc.poll() is None:
                still.append((tag, proc, log))
            else:
                log.close(); print(time.strftime("%H:%M:%S"), "done", tag, "rc", proc.returncode, flush=True)
        running = still


if __name__ == "__main__":
    main()
