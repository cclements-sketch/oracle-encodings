# Maze graft dashboard

A small local web page for running the graft-code experiments (`maze/core/codes_*.py`) on up to five
RunPod pods and comparing each grafted model with an ungrafted one.

```
python maze/dashboard/server.py        # opens http://127.0.0.1:8765
```

Needs Python 3.10+ and the OpenSSH client (`ssh`; built into Windows 10+, macOS and Linux). No Python
packages. The server listens on 127.0.0.1 only.

## Tabs

**Pod.** Five pod slots (*Pod 1* … *Pod 5*); use as many as you have pods. Pick a slot, paste that pod's
"SSH over exposed TCP" line from the RunPod console (or type host / port / user / key file), then *Save
and test*. The dot on each slot is green when the pod answers, blue while it is running experiments and
red when it cannot be reached; *Remove this pod* empties a slot without touching the pod. Each pod has its
own ssh key and passphrase (pods that use the same key file share the passphrase). *Set up all pods* (or *Set up pod N only*) is needed once per pod, and the
pods are set up at the same time: it copies `maze/core`,
`maze/paper/curves/eval_ckpts.py` and `maze/dashboard/pod/` to `/workspace/maze`, installs
maze-transformer (this checkout's submodule if it is checked out, otherwise a clone of the pinned commit
made on the pod), `fire wandb zanj`, and tmux. Run it again after editing anything in `maze/core`.

**Select.** One row per graft code registered with `@register` in `maze/core/codes_*.py` (found by
reading the files, so a new `codes_foo.py` shows up by itself; it also has to be listed in `GRAFT_CODES`
in `maze/core/train.py` before the trainer accepts it). Tick the experiments to run; each row shows
whether that experiment has already been run with the settings below it (grid / seed / maze count /
epochs / graft mode, and the start chosen in its row). *Select not yet run* ticks everything that still needs running. The run
plan lists exactly what will be queued:

- one ungrafted baseline (`train.py --inject none`), trained once and shared by every experiment with
  the same settings;
- one grafted run per ticked code (`train.py --inject fixed|trainable --inject_code <code>`).

Each row has its own "Graft starts at" dropdown: `<ADJLIST_END>` or `<ORIGIN_END>` (run ids ending in
`-ae` / `-oe`) for every code except `solpath` and `solmem`, whose only choice is `<ADJLIST_START>` (`-as`). The
choices come from the code class's `start_rules` in `maze/core/codes_*.py`.

`compassdummy` is `compass` with the adjacency list hidden: every adjacency-list token is replaced by
`;` in training and in the evaluation prompts (the `dummy` data variant, `train.py --dummy_data`). The
code class sets `dummy_data = True` and the trainer turns the variant on for it, so the row needs no
extra setting. The compass graft never touches the adjacency list, so the graft is the same as in the
`compass` run; only the prompt the model reads differs. It keeps `compass`'s two start choices, which
give the same graft (it is silent until the target token under either). Its chart still compares
against the ordinary baseline, which reads the full prompt.

**Positional embedding (RoPE base models).** *Positional embedding* in the settings picks the model every
run of those settings is built with, the baseline included (`train.py --pos_emb`):

- *Learned absolute positions* (`standard`, the default): the jirpy model, a learned table added to the token
  embedding. Run ids are what they always were.
- *1D RoPE* (`rope1d`): ordinary RoPE. No positional table; every attention layer turns its queries and keys
  by the token's index in the sequence, on all of each head's pairs, so an attention score depends on how far
  apart two tokens are in the sequence. The model is told nothing about maze cells beyond the token embedding.
- *2D RoPE* (`rope2d`): no positional table. Every attention layer turns its queries and keys by the row and
  column of the maze cell the token names, so an attention score depends on how far apart two cells are on the
  grid (half of each head's pairs follow the row, half the column). Tokens that name no cell
  (`<ADJLIST_START>`, `<-->`, `;`, `<PATH_START>`, …) are not turned. The model is told nothing about the order
  of the tokens; what it knows of it, it has to work out from causal attention.
- *2D RoPE + sequence index* (`rope2d-seq`): the same on half of each head's pairs (a quarter row, a quarter
  column); the other half turn with the token's index in the sequence, as in ordinary 1D RoPE.

Run ids get `-rope1d` / `-rope2d` / `-rope2dseq` before the code (`g6-s0-n2000000-e1-rope2d-manhattan-fixed-ae`,
`g6-s0-n2000000-e1-rope2d-base`), after `-L<L>` when there is one. These runs are a setup of their own on the
Results tab: a grafted rotary model is drawn against the ungrafted rotary baseline, never against a standard
one, and the "already run" marks on the Select tab are per positional embedding. The token embedding, the
blocks and the unembedding start from the same numbers as the standard model with the same seed; the graft is
added to the residual stream exactly as before. Details and the frequencies are in `maze/core/model.py`;
`maze/core/tests/test_rope.py` runs on the pod before every rotary run.

What does not carry over: TransformerLens has no 2D rotary model, and the conversion of `rope1d` to its own 1D
rotary is not written, so a rotary run writes torch checkpoints only (no
`model.final.zanj`; `train.log` says so) and the TransformerLens analysis scripts do not apply to it. Scoring is
unaffected: `eval_ckpts.py` reads the scheme from the checkpoint. Scripts elsewhere in `maze/` that build the
forward pass by hand read `model.pos_embed`, which a rotary model does not have; they stop with an error that
says what to use instead.

**Length generalisation (does `solpath` learn the rotation?).** *Train only on solutions shorter than* in
the settings takes a number L (0 = off; 12 is a reasonable start on a 6×6 grid, where roughly 55% of the
mazes have a shorter solution and 40% a longer one). Every run queued with it, the baseline included,
trains only on the mazes whose solution path has fewer than L cells, origin and target counted
(`train.py --path_len_lt L`; the dataset file is the usual one, the trainer just skips the other mazes, so a
run takes fewer steps: its `train.log` says how many mazes were kept). Run ids get `-L<L>` after the
epochs (`g6-s0-n2000000-e1-L12-solpath-fixed-as`), so these runs never mix with the ordinary ones and have
their own baseline. After training, `eval_ckpts.py --split_len L` scores the held-out mazes in two parts:
solutions shorter than L (the lengths trained on) and longer than L (never trained on); mazes with exactly L
cells are in neither.

Why: `solpath` marks step k of the solution with a fixed vector rotated k times. A model trained this way
sees the vectors of steps 0 … L−2 only. If it has learned "the next cell is the one whose vector is one
rotation further", it can follow a longer solution; if it has learned one answer per rotated vector (or per
token position, which is the same thing here: the prompt has a fixed length, so step k of the path always
sits at the same position), it cannot. The baseline trained on the same short mazes shows how much of a
drop comes from long paths by themselves: among other things the position embeddings of path positions
past step L−1 are never trained, for either model.

**Rotation offset test (`solpath`).** Scoring always asks for it (`eval_ckpts.py --shift_offsets 1,2,4,8`); it
only does something for `solpath` runs, with or without a length limit. The final checkpoint is scored again
with every rotated vector of the graft turned s extra steps: step k of the solution carries the vector of
step k+s. The mazes, prompts, token positions and solution lengths are the ordinary ones, so unlike the
length test nothing else is out of distribution: no untrained position embeddings, no solution longer than
any trained on. The next step's vector is still the current one turned once, so a model that reads the
rotation is unaffected; a model that tied each vector to a step number or a token position is not. The
Results tab draws the solve rate against s over the held-out mazes whose turned steps were all seen in
training, next to the same mazes without the turn (`shift<s>` rows of `eval/metrics.json`: `solved_seen`,
`solved_seen_unshifted`, `n_seen`). The cleanest reading comes from a `solpath` run trained on every maze
(length limit 0), which has seen all 36 steps. To add the test to a run that was scored before, on a pod
that still has its `model.final.pt` and `injector.final.pt`:
`python maze/paper/curves/eval_ckpts.py --run_dir <run> --grid_n 6 --shift_offsets 1,2,4,8 --out_name shift`
(writes `eval/shift.json`, leaves `metrics.json` alone; add `--split_len L` for a run trained with a limit).

**Several pods.** The runs to queue are spread over the pods that answer and are set up: each run goes to
the pod with the least work waiting (its queue plus the run it is on), the lowest-numbered pod first among
equals. With idle pods that is one run per pod, the baseline included; a pod gets a second run only when
there are more runs than pods. A pod that is unreachable or not set up is left out.

**Same mazes on every pod.** Each pod builds its own copy of the maze dataset, so the copies have to be
identical for a grafted run on one pod to be comparable with the baseline on another. maze-dataset's
parallel generator (what `train.py` uses by default) does not give that: its mazes depend on the number
of CPU cores and on process scheduling, and differ from one run to the next even on one machine. The
dashboard's worker therefore passes `--gen_reproducible True`, which builds the dataset with
`maze/core/mazegen.py` (mazes seeded per block of 1,024 from the seed and the block number; checked by
`maze/core/tests/test_mazegen.py`), and keeps it in `/workspace/data/reproducible`, apart from datasets
built the old way. Every run also records the sha256 of its dataset's contents; the Runs tab compares
them per training setup and says "Same mazes", or "DIFFERENT MAZES" with the pods and runs concerned (the
Results tab repeats the warning). A difference can still happen if pods have different maze-dataset,
numpy or Python versions.

Runs that are already done (on any pod, or saved in `local/results/` from an earlier one) or under way
are skipped; delete a run's file in `local/results/` to train it again on a new pod. The ticks and settings are remembered in
the browser.

**Runs.** The queues on the pods: which pod has each run, its state and progress, the pod logs, *Cancel
runs* (on every pod). On each pod, runs train one
after another in the tmux session `dash`, so they keep going if this page, the server or your
computer is closed. After each training run, `eval_ckpts.py` scores its checkpoints (steps 0, 100, 200,
400, then every *Checkpoint every* steps, and the final model).

*When the runs finish* (on the Runs tab) has three settings.

With several pods each pod is handled on its own, when its own queue has drained.

1. **Nothing.** The pods keep running.
2. **Save the results to my Downloads folder, then stop the pod.** `server.py` watches each pod's queue; once it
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

A run of the length-generalisation experiment (see above) gets three charts instead, each grafted vs
ungrafted: the solve rate on held-out mazes with solutions longer than L, the same for solutions shorter
than L, and, for the last scored checkpoint, the accuracy along the longer solutions step by step: the
teacher-forced chance of naming a correct next step at step k of the path (`p_sp_by_step` in
`eval/metrics.json`). A dotted line marks where training solutions stopped. Steps that fewer than 20
held-out mazes reach are not drawn.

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
| `local/` | git-ignored: `pods.json` (pod addresses; an older `pod.json` is read as pod 1), `auto.json` (when-finished setting), `results/` (score cache), askpass wrapper script |

On the pod everything the dashboard writes is under `/workspace/dash/` (`runs/<id>/train.log`,
`eval.log`, `state`, `dataset.sha256`; `STATUS`; `queue.txt`). Datasets go to `/workspace/data/reproducible`
(not `/workspace/data`, where `maze/paper/codes/worker.sh` keeps datasets that differ from machine to
machine; those are not reused) and eval sets to `/workspace/evalsets`.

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
