"""Where each attention head looks when the model predicts an answer.

    python attention.py --ckpt checkpoints/<name>.pt                 # writes attention/<name>.json
    python attention.py --artifact <entity>/markov-two-graft/model-<name>:latest     # checkpoint from W&B

train.py --save-ckpt calls save_checkpoint() and measure() itself at the end of a run, so this command line
is only needed to measure again (more sequences, a checkpoint fetched from W&B).

The measurement.  The input position that predicts answer j is the separator for j = 0 and answer j-1 after
that.  For every head and every such position, over fresh sequences of one evaluation condition (the same
offset conditions as train.py's evaluation):

  share   mean attention weight on each ROLE of token; the roles partition the positions the head can see, so
          the shares of one head at one answer sum to 1
  top     how often the head's largest weight is on the correct marked token

Roles, for the position predicting answer j (a token takes the first role that fits):
  correct       the marked token that holds answer j's addend
  prev_mark     the marked token of answer j-1         next_mark   the marked token of answer j+1
  other_marks   the remaining marked tokens
  self          the position itself (the separator for j = 0, the previous answer token after that)
  sep           the separator, seen from a later position
  answers       earlier answer tokens (not the position itself)
  recent        the last k Markov tokens (k = Markov order): what the completion is read from when there is no oracle
  markov        every other Markov token

F.scaled_dot_product_attention does not return its weights, so forward_with_attention() repeats the model's
forward pass with the softmax written out.  measure() checks on its first batch that the logits it gets this
way equal the model's own (`max_logit_diff` in the output).
"""
import argparse, json, math, os

import numpy as np
import torch

ROLES = ("correct", "prev_mark", "next_mark", "other_marks", "self", "sep", "answers", "recent", "markov")


@torch.no_grad()
def forward_with_attention(model, x, oracle=None, oracle_mask=None, steps=None):
    """TwoGraftGPT.forward with the attention weights kept.  -> (logits [B, T, V], [per layer: [B, H, T, T]])"""
    h = model.wte(x)
    if oracle is not None:
        h = h + model.wo(oracle) * oracle_mask[None, :, None]
    if steps is not None:
        h = h + model.rot_vectors(steps).to(h.dtype)
    weights = []
    for blk in model.blocks:
        at = blk.attn
        z = blk.ln1(h)
        B, T, D = z.shape
        q, k, v = at.qkv(z).view(B, T, 3, at.n_head, D // at.n_head).unbind(2)
        q, k, v = (t.transpose(1, 2) for t in (q, k, v))
        pos = torch.arange(T, device=x.device)
        bias = at.rel_bias[:, (pos[:, None] - pos[None, :]).clamp(0, at.max_rel)]            # [H, T, T]
        mask = torch.full((T, T), float("-inf"), device=x.device).triu(1)
        w = ((q @ k.transpose(-1, -2)) / math.sqrt(q.size(-1)) + bias + mask).softmax(-1)     # [B, H, T, T]
        weights.append(w)
        h = h + at.proj((w @ v).transpose(1, 2).reshape(B, T, D))
        h = h + blk.mlp(blk.ln2(h))
    return model.head(model.ln_f(h)), weights


def role_onehot(pos, L, k):
    """pos [B, J] marked positions in answer order -> [B, J, T, R] float: the role of key position t for the
    query that predicts answer j (zero rows for positions after the query, which it cannot see)."""
    B, J = pos.shape
    T, dev = L + J, pos.device
    t = torch.arange(T, device=dev)[None, None, :]                       # key position
    q = (L + torch.arange(J, device=dev))[None, :, None]                 # query position of answer j
    marked = torch.zeros(B, T, dtype=torch.bool, device=dev).scatter_(1, pos, True)[:, None, :]
    at = lambda p: t == p[:, :, None]                                    # [B, J, T]: key is the given position
    never = torch.full_like(pos, -1)
    prev = torch.cat([never[:, :1], pos[:, :-1]], dim=1)
    nxt = torch.cat([pos[:, 1:], never[:, :1]], dim=1)
    conds = [at(pos), at(prev), at(nxt), marked.expand(B, J, T), (t == q).expand(B, J, T),
             (t == L).expand(B, J, T), ((t > L) & (t < q)).expand(B, J, T),
             ((t >= L - k) & (t < L)).expand(B, J, T), (t < L).expand(B, J, T)]
    role = torch.full((B, J, T), -1, dtype=torch.long, device=dev)
    for i in reversed(range(len(conds))):                                # earlier roles win
        role = torch.where(conds[i], torch.full_like(role, i), role)
    role = torch.where(t <= q, role, torch.full_like(role, -1))
    return torch.nn.functional.one_hot(role + 1, len(ROLES) + 1)[..., 1:].float()


@torch.no_grad()
def measure(model, pools, arm, batch, n_batches, dev):
    """pools: {condition: train.Pool}.  -> {"roles", "n_seq", "max_logit_diff", "conds": {condition:
    {"acc_by_index" [J], "share" {role: [layer][head][J]}, "top" [layer][head][J]}}}"""
    was_training = model.training
    model.eval()
    out, worst = {}, 0.0
    for cond, pool in pools.items():
        task = pool.task
        L, J = task.L, task.n_ans
        pool.i = 0
        share = top = None
        acc = torch.zeros(J, device=dev)
        for n in range(n_batches):
            b = pool.next(batch)
            oracle, steps = pool.grafts(b, arm)
            mask = pool.ans_mask if oracle is not None else None
            logits, weights = forward_with_attention(model, b["inp"], oracle, mask, steps)
            if n == 0:
                worst = max(worst, (logits - model(b["inp"], oracle, mask, steps)).abs().max().item())
            acc += (logits[:, L:].argmax(-1) == b["tgt"][:, L:]).float().mean(0)
            roles = role_onehot(b["pos"], L, task.src.k)                                    # [B, J, T, R]
            w = torch.stack([x[:, :, L:, :] for x in weights], dim=1)                      # [B, layer, H, J, T]
            s = torch.einsum("blhjt,bjtr->lhjr", w, roles) / w.size(0)
            hit = (w.argmax(-1) == b["pos"][:, None, None, :]).float().mean(0)              # [layer, H, J]
            share, top = (s, hit) if share is None else (share + s, top + hit)
        share, top = share / n_batches, top / n_batches
        out[cond] = {"acc_by_index": (acc / n_batches).tolist(), "top": top.tolist(),
                     "share": {r: share[..., i].tolist() for i, r in enumerate(ROLES)}}
    model.train(was_training)
    return {"roles": list(ROLES), "n_seq": n_batches * batch, "max_logit_diff": worst, "conds": out}


def save_checkpoint(model, meta, path, wb=None):
    """Weights + the run's settings to `path`; logged to the W&B run `wb` as the artifact model-<name> when there
    is one.  -> {"file", "wandb_artifact" (None when not uploaded), "wandb_error" (only when the upload failed)}"""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    torch.save({"name": meta["name"], "meta": json.dumps(meta),
                "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()}}, path + ".tmp")
    os.replace(path + ".tmp", path)
    info = {"file": path, "bytes": os.path.getsize(path), "wandb_artifact": None}
    if wb is not None:
        try:
            import wandb
            keep = {k: v for k, v in meta.items() if isinstance(v, (int, float, str, bool))}
            art = wandb.Artifact(f"model-{meta['name']}", type="model", metadata=keep)
            art.add_file(path)
            wb.log_artifact(art)
            info["wandb_artifact"] = "/".join(p for p in (wb.entity, wb.project, f"model-{meta['name']}") if p)
        except Exception as e:                      # the checkpoint is still on disk
            info["wandb_error"] = f"{type(e).__name__}: {e}"[:300]
            print("W&B artifact upload failed:", info["wandb_error"], flush=True)
    return info


def write(path, obj):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path + ".tmp", "w") as f:
        json.dump(obj, f)
    os.replace(path + ".tmp", path)


def load_checkpoint(path, dev="cpu"):
    """-> (model in eval mode, task, meta) rebuilt from a checkpoint of save_checkpoint()."""
    from model2 import TwoGraftGPT
    from task import TwoGraftTask, MarkovSource
    from train import SIZES
    ck = torch.load(path, map_location=dev, weights_only=True)
    m = json.loads(ck["meta"])
    ints = lambda s: [int(v) for v in s.split(",") if v]
    src = MarkovSource(m["A"], m["k"], m["m"], m["h"], m["table_seed"])
    task = TwoGraftTask(src, m["L"], m["n_ans"], m["n_planes"], m["lam_min"], m["lam_max"], m["offset_max"],
                        m["offset_holdout_every"], ints(m["offset_holdout"]) or None, ints(m["offset_train"]) or None,
                        m["sep_anchor"])
    n_layer, d, n_head = SIZES[m["size"]]
    rot = m["arm"] in ("rot", "both")
    model = TwoGraftGPT(task.vocab, d, n_layer, n_head, oracle_values=m["A"] if m["arm"] in ("oracle", "both") else 0,
                        rot_theta=task.theta if rot else None, rot_scale=m["rot_scale"], dir_seed=m["seed"]).to(dev)
    model.load_state_dict(ck["state_dict"])
    return model.eval(), task, m


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--ckpt", help="a checkpoint written by train.py --save-ckpt")
    ap.add_argument("--artifact", help="or a W&B artifact to download it from, e.g. me/markov-two-graft/model-<name>:latest")
    ap.add_argument("--out", default=os.path.join(here, "attention"))
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--batches", type=int, default=16, help="batches per evaluation condition")
    a = ap.parse_args()
    if a.artifact:
        import wandb
        folder = wandb.Api().artifact(a.artifact).download()
        a.ckpt = next(os.path.join(folder, f) for f in sorted(os.listdir(folder)) if f.endswith(".pt"))
    if not a.ckpt:
        ap.error("give --ckpt or --artifact")
    from train import Pool
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model, task, meta = load_checkpoint(a.ckpt, dev)
    pools = {c: Pool(task, a.batches * a.batch, np.random.default_rng(2000 + meta["seed"] + i), dev, offs, 1.0)
             for i, (c, offs) in enumerate(task.eval_conditions().items())}
    att = measure(model, pools, meta["arm"], a.batch, a.batches, dev)
    path = os.path.join(a.out, meta["name"] + ".json")
    write(path, {**meta, "checkpoint": {"file": os.path.abspath(a.ckpt), "wandb_artifact": a.artifact}, **att})
    print(f"wrote {path} (recomputed logits differ from the model's by at most {att['max_logit_diff']:.1e})")


if __name__ == "__main__":
    main()
