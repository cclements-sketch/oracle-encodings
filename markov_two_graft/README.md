# Two grafts, two readings: Markov completion + rotated pointers

Built on `markov_graft/` (same sources, same GPT blocks). Status: code written and smoke-tested on CPU; no GPU runs yet.

## Task

    0 2 4 1 7 | 4 5          answer j = (c_j + x[p_j]) mod A        (two answers shown; default is four)

- `c_j`: the best next symbol under the true table for the sequence as written so far: the Markov tokens followed by answers 0..j-1 (separator skipped). The shifted answers, not the unshifted completions, continue the chain. At answer j the model reads answer j-1 from its input as the latest Markov symbol, completes from there, then shifts.
- `p_j`: the j-th marked position, distinct, uniform, in random order.
- **Graft `oracle`**: learned embedding of `c_j` at the position that predicts answer j.
- **Graft `rot`**: fixed vector `R^(s+j) v` at position `p_j` (RoPE-like rotation, as in `maze/core/codes_solpath.py`). `s` is the sequence's offset.

Two readings of `rot`:

- **specific**: "`v` marks addend 0, `R v` marks addend 1, ...". Right only at `s = 0`.
- **general**: "the next addend is the marked token one turn further". Right at any `s`.

In training `s = 0` on a share `1 - offset_p` of sequences and is drawn from the training offsets on the rest, so `offset_p` sets the general reading's advantage in training loss. A specific reader that still finds the marked tokens but not their order pays about `offset_p × ans_order_blind` nats per answer token (`ans_order_blind` ≈ 1.14 at A = 8 with four answers, 0.62 with two).

## Files

- `task.py`: data, grafts, exact reference losses.
- `model2.py`: `TwoGraftGPT` (two input-graft channels).
- `train.py`: one run → `results/<name>.json`. Arms `none | oracle | rot | both`.
- `sweep.py`: grid of runs on one GPU.
- `naming.py`: run file names and the offset range (no torch; shared with the dashboard).
- `dashboard/`: local web page to queue runs on RunPod pods and chart the results (`python markov_two_graft/dashboard/server.py`; see `dashboard/README.md`).

## What a run reports

Per offset condition (`offset_0`, `offset_train`, `offset_heldout`, `offset_extrap`):

- `ans_loss`, `ans_acc`, `ans_loss_by_index` (first vs later answers), `seq_loss`.
- `swap_rate`: share of answers that used another marked symbol, i.e. found the marks and mis-ordered them. With four marks a uniform guess already scores about 0.3 here, so compare against that.
- `ans_loss_shuf_rot`, `ans_loss_shuf_oracle`: answer loss with that graft taken from another sequence.

Reading the result: general = `offset_heldout` and `offset_extrap` match `offset_0`; specific = good at `offset_0` only; a lookup table over seen offsets = good at `offset_train`, bad at the other two.

## Choices made

- Loss = answer loss + `--seq-weight` × Markov-token loss (default 1), each averaged over its own positions. With the Markov loss on, a model below the cliff learns the table itself and the oracle is redundant; at the cliff (k = 5) the oracle is the available route to `c_j`. `--seq-weight 0` trains on the answers only.
- The separator target is not scored (the model has no absolute positions).
- Default offsets: train on 1..16 except 3, 7, 11, 15 (held out); extrapolation = the 8 offsets past the largest one (17..24).
- Rotated vector norm 1 (`--rot-scale`); token embeddings start near norm 0.23 at d = 128.
- `L = 64` Markov tokens per sequence, so a step carries a quarter of the Markov tokens of a `markov_graft` step (T = 256); the cliff may sit at a smaller table for the same step count.

## More samples over a wider offset range

The first sweep showed the model memorising the 12 trained offsets (100% on them, near chance on unseen ones). These options widen the offset range so that longer runs do not mean more samples per offset.

- `--steps N`: training length. Every sequence is freshly sampled, so samples = steps × batch.
- `--offset-max M`: training offsets are 1..M minus the held-out ones. M can be in the millions; nothing is tabulated per offset.
- `--samples-per-offset X`: sets `--offset-max` from the run size, so that the `steps × batch × offset_p` offset sequences give each trained offset X samples on average. `X <= 1` means each offset is seen about once or never. Ignored when `offset_p` is 0 (then `--offset-max` sets the range used at evaluation).
- `--offset-holdout-every N` (default 4): every N-th offset is held out for evaluation (offsets 3, 7, 11, ... at N = 4). `0` holds none out. `--offset-holdout 3,7,11,15` gives an explicit list instead.
- `--lam-max` (default 56): longest rotation wavelength. It no longer grows with the offset range, so offsets past it wrap around and the absolute angle stops identifying the step.
- `--n-ans J`: number of answer tokens (default 4).
- `--sep-anchor`: also add the first marked token's vector (`R^s v`) to the separator `|`. The position that predicts the first answer can then find its addend by matching its own vector, and "one turn past the last one" covers every later answer. Off by default; run names gain `_anc`. Ignored for arms without the rotation graft. Answer tokens still carry no rotated vector.

The run prints, and the results file records (`n_train_offsets`, `samples_per_trained_offset`), how many offsets are trained and how many samples each gets. Offset lists longer than 64 are stored as `{n, min, max}`.

Run names gain `_o<offset_max>` and `_st<steps>` when those differ from 16 and 6000, so new runs do not collide with the first sweep's files.

For reference, the first sweep had 6,400 samples per trained offset at `offset_p` 0.1 (1,280 at 0.02; 32,000 at 0.5).

    # 10x the samples, same 6,400 samples per offset as before (120 trained offsets instead of 12)
    python train.py --k 2 --steps 60000 --offset-p 0.1 --samples-per-offset 6400
    # same run length as before, each offset seen about once (76,800 trained offsets)
    python train.py --k 2 --offset-p 0.1 --samples-per-offset 1
    # a whole sweep with options passed to every run after "--"
    python sweep.py --steps 60000 -- --samples-per-offset 64 --n-ans 8

Training data is generated up front and held on the GPU at about 90 bytes per sequence (0.7 GB for 60,000 steps at batch 128).

Defaults are unchanged: `python train.py` with no new options reproduces the first sweep's runs (checked on CPU to 2e-7 in every final metric).

## Saving the model and measuring attention

- `--save-ckpt`: at the end of the run, save the model to `checkpoints/<name>.pt` (weights and the run's settings) and write `attention/<name>.json`. With W&B on, the checkpoint is also logged to the run as the artifact `model-<name>` (type `model`). Both folders sit next to `--out`; `checkpoints/` is git-ignored.
- A run whose results file exists is skipped as before, unless `--save-ckpt` is given and its checkpoint or attention file is missing: then it is trained again. The run name does not change, and the results file is rewritten from the new model.
- `attention.py` holds the measurement. For every head and every answer, from the input position that predicts that answer (the separator for the first answer, the previous answer token after that), over fresh sequences of each evaluation condition:
  - `share`: mean attention weight by role of token. The roles partition what the position can see, so one head's shares at one answer add to 1: `correct` (the marked token holding this answer's addend), `prev_mark`, `next_mark`, `other_marks`, `self`, `sep`, `answers` (earlier answer tokens), `recent` (the last k Markov tokens), `markov` (the rest).
  - `top`: how often the head's largest weight is on the correct marked token.
  - `acc_by_index`: answer accuracy per answer, on the same sequences.
- The model computes attention with `F.scaled_dot_product_attention`, which does not return the weights, so `attention.py` repeats the forward pass with the softmax written out and records how far its logits are from the model's own (`max_logit_diff`; 3e-5 or less in the CPU checks).
- To measure again from a saved model: `python attention.py --ckpt checkpoints/<name>.pt`, or `--artifact <entity>/markov-two-graft/model-<name>:latest` to fetch it from W&B first.

CPU check (size s, k = 2, L = 32, four answers, anchor, offsets 1 to 100,000, 5,000 steps, one seed each): the run with a 50% offset share reached accuracy 1.00 in all four offset conditions and the run with 0% reached 1.00 at offset 0 and 0.13 to 0.18 elsewhere. In both, a few heads put 0.4 to 0.5 of their attention on the correct marked token at offset 0. At held-out offsets the 50% model's heads kept doing so and the 0% model's fell to 0.00 to 0.06 (an even spread is 0.03).

## Run

    python train.py --k 5 --arm both --offset-p 0.1
    python sweep.py --dry          # list the default grid (2 k × (4 offset_p + 3 reference arms) × 2 seeds = 28 runs)

## Smoke test (CPU, size s, k = 2, L = 32, four answers, 1500 steps, offset_p 0.1, one seed)

Answer loss sat at log 8 = 2.08 for ~600 steps, then dropped at offset 0 first: final 1.16 (acc 0.51) at offset 0 vs 1.87 / 1.96 / 2.19 at train / held-out / extrapolated offsets. At offset 0 the first answer is ahead of the rest (0.60 vs ~1.35 nats). Far too short to conclude anything; it shows the pipeline runs and the offset-0 reading is picked up first.
