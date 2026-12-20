# Two-graft dashboard

A small local web page for running the two-graft generalisation experiments (`markov_two_graft/train.py`) on up to five RunPod pods and reading the results. Modelled on `maze/dashboard`; the pod, ssh and passphrase handling is that dashboard's code.

```
python markov_two_graft/dashboard/server.py        # opens http://127.0.0.1:8766
```

Needs Python 3.10+ and the OpenSSH client (`ssh`; built into Windows 10+, macOS and Linux). No Python packages. The server listens on 127.0.0.1 only, on a different port from the maze dashboard, so both can run at once.

Status: every path was exercised end to end against a stand-in for `ssh` that runs the pod commands on one machine (CPU). It has not been run against a real pod; the parts that could not be exercised are GPU sharing through MPS and stopping a pod.

## Tabs

**Pod.** Five pod slots. Paste a pod's "SSH over exposed TCP" line, then *Save and test*. Until this dashboard has addresses of its own, it offers the ones saved in the maze dashboard. *Set up all pods* copies `markov_graft/dgp.py`, `markov_graft/model.py`, `markov_two_graft/*.py` and `pod/` to `/workspace/mtg` and installs tmux. Run it again after changing the training code, and after a stopped pod is restarted.

**Experiment.** A grid of training runs: Markov orders × answer counts × arms × offset shares × seeds, plus the run length and the offset range.

- *Offsets used in training* is either one range for every run (`--offset-max`), or *Keep each offset to N samples*, which widens the range with the run length and the offset share so that longer runs do not mean more samples per offset.
- *Anchor on |* (ticked by default) adds the first marked token's rotated vector to the separator as well (`train.py --sep-anchor`; run names gain `_anc`, and such runs are a training setup of their own on the Results tab). Untick it to reproduce the first sweep's design.
- Arms without the rotation graft (*Oracle only*, *No graft*) are trained once per order, answer count and seed: the offsets do not reach them.
- The run plan lists every run with its file name, its offset range and how many samples each trained offset gets, and whether it has already been run. *Queue* skips runs that are done or under way and queues failed ones again.
- The settings are remembered in the browser.

**Runs.** The queue on each pod, with progress. Each pod trains several runs at once (*Runs at once per pod*, default 4) in the tmux session `mtg`, so they keep going if the page, the server or this computer is closed. *Cancel runs* clears every queue and stops the training processes; the pods stay on.

*When the runs finish* has two settings: nothing, or copy each pod's results here and then stop that pod (`runpodctl`, never delete). The second needs `server.py` to stay running. A pod is only stopped if it had runs going since the setting was chosen.

**Results.** Per training setup and arm:

- *Answer accuracy by evaluation offsets*: offset 0, trained offsets, held-out offsets, offsets past training. One bar per offset share (mean over seeds, dots for seeds). A model that reads the rotation as "one turn further" scores the same in all four groups.
- *Answer accuracy during training*: the same four groups against training step. It fills in while a run trains.
- A table of the runs behind the charts.

Results files are copied to `local/results/` whenever the page refreshes, so the tab keeps working after a pod is gone. Results files in `markov_two_graft/results/` (copied from a pod by hand) are shown too.

## Files

| | |
|---|---|
| `server.py` | local web server: serves the page, runs `ssh` |
| `static/` | the page (`index.html`, `style.css`, `app.js`) |
| `askpass.py` | hands a key passphrase to `ssh` when the page has asked for one |
| `pod/runner.py` | pod side: takes runs off the queue, trains several at once |
| `pod/report.py` | pod side: status and results as JSON |
| `local/` | git-ignored: `pods.json`, `auto.json` (when-finished setting), `results/` |

On the pod everything the dashboard writes is under `/workspace/mtg-dash/` (`queue.txt`, `runs/<id>/train.log` and `state`, `results/<id>.json`, `STATUS`).

Run ids are `train.py`'s own file names. `markov_two_graft/naming.py` builds them for both the trainer and the dashboard, so the dashboard knows a run's file name before the run exists.

## Notes

- With more than one run at once, `pod/runner.py` starts the CUDA MPS daemon the way `markov_graft/pod_launch.sh` does, and carries on without it if the daemon cannot be started (the pod log says so).
- Each run keeps its training data on the GPU, about 90 bytes per sequence. The run plan warns when that passes 4 GB per run.
- With *Keep each offset to N samples*, runs with different offset shares have different offset ranges. A run with offset share 0 is scored on the widest of them.
- Settings that are not part of `train.py`'s file name (batch size, hold-out spacing, Markov-loss weight) go into the name's tag when they differ from the defaults, so such runs never overwrite each other.
- Passphrase-protected ssh keys work as in the maze dashboard: the page asks, the passphrase stays in the server's memory only.
- The dashboard does not create or delete pods.
- For a quick end-to-end check: size xs, 300 steps, batch 32, one seed.
