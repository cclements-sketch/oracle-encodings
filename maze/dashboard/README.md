# Maze graft dashboard

A small local web page for running the graft-code experiments (`maze/core/codes_*.py`) on a RunPod pod
and comparing each grafted model with an ungrafted one.

```
python maze/dashboard/server.py        # opens http://127.0.0.1:8765
```

Needs Python 3.10+ and the OpenSSH client (`ssh`; built into Windows 10+, macOS and Linux). No Python
packages. The server listens on 127.0.0.1 only.

## Tabs

**Pod.** Paste the "SSH over exposed TCP" line from the RunPod console (or type host / port / user / key
file), then *Save and test*. *Set up pod* is needed once per pod: it copies `maze/core`,
`maze/paper/curves/eval_ckpts.py` and `maze/dashboard/pod/` to `/workspace/maze`, installs
maze-transformer (this checkout's submodule if it is checked out, otherwise a clone of the pinned commit
made on the pod), `fire wandb zanj`, and tmux. Run it again after editing anything in `maze/core`.

**Select.** One row per graft code registered with `@register` in `maze/core/codes_*.py` (found by
reading the files, so a new `codes_foo.py` shows up by itself; it also has to be listed in `GRAFT_CODES`
in `maze/core/train.py` before the trainer accepts it). Tick the experiments to run; each row shows
whether that experiment has already been run with the settings below it (grid / seed / maze count /
epochs / graft mode / start). *Select not yet run* ticks everything that still needs running. The run
plan lists exactly what will be queued:

- one ungrafted baseline (`train.py --inject none`), trained once and shared by every experiment with
  the same settings;
- one grafted run per ticked code (`train.py --inject fixed|trainable --inject_code <code>`).

Runs that are already done (on this pod, or saved in `local/results/` from an earlier one) or under way
are skipped; delete a run's file in `local/results/` to train it again on a new pod. The ticks and settings are remembered in
the browser.

**Runs.** The queue on the pod: state and progress of every run, the pod log, *Stop all*. Runs train one
after another in the tmux session `dash` on the pod, so they keep going if this page, the server or your
computer is closed. After each training run, `eval_ckpts.py` scores its checkpoints (steps 0, 100, 200,
400, then every *Checkpoint every* steps, and the final model).

**Results.** One chart per experiment: solve rate against training step, grafted vs ungrafted. Solve rate
is `eval_ckpts.py`'s `solved` in the true world: the share of 2,000 held-out mazes where the greedy
rollout reaches the target with every move legal. Curves fill in while checkpoints are being scored
(scoring starts when training ends). Everything scored is copied to `maze/dashboard/local/results/`, so
the tab keeps working after the pod is deleted.

## Files

| | |
|---|---|
| `server.py` | local web server: serves the page, runs `ssh` |
| `static/` | the page (`index.html`, `style.css`, `app.js`) |
| `askpass.py` | hands a key passphrase to `ssh` when the page has asked for one |
| `pod/worker.sh` | pod side: train one model, score its checkpoints |
| `pod/queue.sh` | pod side: run queued jobs in order |
| `pod/report.py` | pod side: status + scores as JSON |
| `local/` | git-ignored: `pod.json` (pod address), `results/` (score cache), askpass wrapper script |

On the pod everything the dashboard writes is under `/workspace/dash/` (`runs/<id>/train.log`,
`eval.log`, `state`; `STATUS`; `queue.txt`). Datasets go to `/workspace/data` and eval sets to
`/workspace/evalsets`, the same places `maze/paper/codes/worker.sh` uses, so an existing 2M-maze
dataset on the volume is reused.

## Notes

- The trainer flags are those of `maze/paper/codes/worker.sh` (bf16, right padding, checkpoints every
  800 steps plus 0/100/200/400). Unlike that worker, only `eval_ckpts.py` runs afterwards: no wall
  probes, ablations, distance or one-swap sets.
- Passphrase-protected ssh keys: when ssh refuses because the key is locked, the page asks for the
  passphrase and repeats what it was doing. The passphrase stays in the server's memory until the server
  stops (or *Forget passphrase* on the Pod tab); it is not written to disk. ssh gets it through
  `SSH_ASKPASS` (`askpass.py`, which answers passphrase prompts only). Keys already loaded in ssh-agent
  are used without asking.
- W&B: give a key during setup to log online to the project `maze-codes`; otherwise runs log offline.
- The dashboard does not create, stop or delete pods. Stop the pod in the RunPod console when the queue
  is finished.
- For a quick end-to-end check, run one code with *Training mazes* set to about 20,000 and *Checkpoint
  every* set to 20.
