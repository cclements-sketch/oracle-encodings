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

*When the runs finish* (on the Runs tab) has three settings.

1. **Nothing.** The pod keeps running.
2. **Save the results to my Downloads folder, then stop the pod.** `server.py` watches the queue; once it
   has drained it copies every finished run folder (`/workspace/dash/runs/<id>/`: logs,
   `train_loss.csv`, `eval/metrics.json`, and optionally the model files) to `Downloads/maze-runs/<id>/`,
   then stops the pod by running `runpodctl pod stop $RUNPOD_POD_ID` on it. The two buttons do the same
   on demand.
   - `server.py` does this, so it has to stay running on an awake computer (the page can be closed). If
     the ssh key has a passphrase, enter it in the page before leaving.
   - The pod is stopped, never deleted. `/workspace` survives a stop (RunPod keeps billing its storage);
     the container disk does not, so after restarting the pod run *Set up pod* again.
   - The pod is stopped even when saving failed, because the run folders are still on its `/workspace`.
   - Choosing this while nothing is running does nothing until the next runs you start.
3. **Upload the results to Weights & Biases, then terminate the pod.** Done by the pod itself
   (`pod/finish.sh`, called by `pod/queue.sh` when the queue is empty), so it works with this computer
   off. Needs a W&B key on the pod: give it in *Set up pod*.
   - `pod/upload.py` logs one artifact per finished run (`run-<id>`, type `maze-run`, project
     `maze-dashboard-results`) and reads each one back from W&B, comparing file count and total size.
   - Only if every run checked out does the pod terminate itself (`runpodctl pod delete $RUNPOD_POD_ID`).
     Terminating deletes the pod and its `/workspace`, including the generated maze dataset.
   - If the upload fails or cannot be checked, the pod is **stopped** instead and the results stay on
     `/workspace`. If it cannot be stopped either, the pod log says so and the pod keeps running.
   - *Cancel runs* does not trigger any of this. Jobs queued while it uploads are run first.
   - *Get results from W&B* copies everything uploaded into `Downloads/maze-runs/` and fills the Results
     tab from it (`fetch_wandb.py`; needs `pip install wandb` on this computer, and either `wandb login`
     or the key typed into the page).
   - W&B's free plan has a storage limit. With model files a run is about 70 MB; without, under 1 MB.

Training logs to W&B offline by default even when the pod has a key; *Also log training live* turns
online logging on (the trainer then uploads each final model as well).

A pod created with a network volume may not offer "stop" at all; then the pod log reports that it was
not stopped and you terminate it in the RunPod console.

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
| `fetch_wandb.py` | copies results a pod uploaded to W&B into Downloads (needs the `wandb` package) |
| `pod/worker.sh` | pod side: train one model, score its checkpoints |
| `pod/queue.sh` | pod side: run queued jobs in order |
| `pod/finish.sh`, `pod/upload.py` | pod side: when the queue is empty, upload results to W&B, check them, shut the pod down |
| `pod/report.py` | pod side: status + scores as JSON |
| `local/` | git-ignored: `pod.json` (pod address), `auto.json` (when-finished setting), `results/` (score cache), askpass wrapper script |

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
- The dashboard does not create or delete pods.
- For a quick end-to-end check, run one code with *Training mazes* set to about 20,000 and *Checkpoint
  every* set to 20.
