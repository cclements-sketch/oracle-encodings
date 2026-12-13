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

## What a run reports

Per offset condition (`offset_0`, `offset_train`, `offset_heldout`, `offset_extrap`):

- `ans_loss`, `ans_acc`, `ans_loss_by_index` (first vs later answers), `seq_loss`.
- `swap_rate`: share of answers that used another marked symbol, i.e. found the marks and mis-ordered them. With four marks a uniform guess already scores about 0.3 here, so compare against that.
- `ans_loss_shuf_rot`, `ans_loss_shuf_oracle`: answer loss with that graft taken from another sequence.

Reading the result: general = `offset_heldout` and `offset_extrap` match `offset_0`; specific = good at `offset_0` only; a lookup table over seen offsets = good at `offset_train`, bad at the other two.

## Choices made

- Loss = answer loss + `--seq-weight` × Markov-token loss (default 1), each averaged over its own positions. With the Markov loss on, a model below the cliff learns the table itself and the oracle is redundant; at the cliff (k = 5) the oracle is the available route to `c_j`. `--seq-weight 0` trains on the answers only.
- The separator target is not scored (the model has no absolute positions).
- Default offsets: train on 1..16 except 3, 7, 11, 15 (held out); extrapolation 17..24.
- Rotated vector norm 1 (`--rot-scale`); token embeddings start near norm 0.23 at d = 128.
- `L = 64` Markov tokens per sequence, so a step carries a quarter of the Markov tokens of a `markov_graft` step (T = 256); the cliff may sit at a smaller table for the same step count.

## Run

    python train.py --k 5 --arm both --offset-p 0.1
    python sweep.py --dry          # list the default grid (2 k × (4 offset_p + 3 reference arms) × 2 seeds = 28 runs)

## Smoke test (CPU, size s, k = 2, L = 32, four answers, 1500 steps, offset_p 0.1, one seed)

Answer loss sat at log 8 = 2.08 for ~600 steps, then dropped at offset 0 first: final 1.16 (acc 0.51) at offset 0 vs 1.87 / 1.96 / 2.19 at train / held-out / extrapolated offsets. At offset 0 the first answer is ahead of the rest (0.60 vs ~1.35 nats). Far too short to conclude anything; it shows the pipeline runs and the offset-0 reading is picked up first.
