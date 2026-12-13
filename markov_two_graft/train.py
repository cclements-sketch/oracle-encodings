"""Train one TwoGraftGPT on the two-graft task (task.py); write results/<name>.json.

Arms:  none | oracle | rot | both
Loss = answer loss + seq_weight * Markov-token loss, each a mean over its own positions
(Markov targets with a full k-context; the separator target is never scored: the model has
no absolute positions).  Evaluated per offset condition (task.eval_conditions):
  ans_loss, ans_acc, per-answer-index loss, seq_loss,
  swap_rate   share of wrong-order answers: the prediction is c_j + (another marked symbol),
              counted where that differs from the right answer.  High swap_rate = the model
              found the marked tokens and mis-ordered them.
  *_shuf_rot / *_shuf_oracle   answer loss with that graft shuffled across sequences.
"""
import argparse, json, math, os, time
import numpy as np
import torch
import torch.nn.functional as F
from task import TwoGraftTask, MarkovSource
from model2 import TwoGraftGPT

SIZES = {"xs": (1, 32, 2), "s": (2, 64, 4), "m": (4, 128, 4), "l": (6, 256, 4)}   # layers, d, heads
HERE = os.path.dirname(os.path.abspath(__file__))


def run_name(a):
    m = a.k if a.m is None else a.m
    return (f"A{a.A}_k{a.k}_m{m}_L{a.L}_n{a.n_ans}_{a.size}_{a.arm}_p{a.offset_p:g}_s{a.seed}"
            + (f"_{a.tag}" if a.tag else ""))


class Pool:
    """Sequences pre-generated and kept on the device; batches are built there."""
    def __init__(self, task, n, rng, dev, offsets=None, offset_p=0.0, chunk=32768):
        parts = [task.sample(min(chunk, n - s), rng, offsets, offset_p) for s in range(0, n, chunk)]
        cat = lambda key: torch.from_numpy(np.concatenate([p[key] for p in parts])).to(dev)
        self.tok, self.comp, self.pos, self.add, self.off = (cat(k) for k in ("tokens", "comp", "pos", "add", "off"))
        self.ref = task.reference_losses({k: np.concatenate([p[k] for p in parts[:1]]) for k in ("tokens", "add")})
        self.task, self.n, self.i, self.dev = task, n, 0, dev
        L, J, k = task.L, task.n_ans, task.src.k
        t = torch.arange(task.T, device=dev)
        self.seq_mask = ((t >= k - 1) & (t <= L - 2)).float()
        self.ans_mask = (t >= L).float()
        self.unmarked = task.max_step

    def next(self, batch):
        if self.i + batch > self.n:
            self.i = 0
        sl = slice(self.i, self.i + batch); self.i += batch
        tok = self.tok[sl]
        b = {"inp": tok[:, :-1], "tgt": tok[:, 1:], "comp": self.comp[sl], "add": self.add[sl],
             "pos": self.pos[sl], "off": self.off[sl]}
        return b

    def grafts(self, b, arm, perm_rot=None, perm_oracle=None):
        """-> (oracle [B,T] or None, steps [B,T] or None).  perm_*: row permutation that takes
        that graft from another sequence of the batch."""
        task, B = self.task, b["inp"].size(0)
        oracle = steps = None
        if arm in ("oracle", "both"):
            comp = b["comp"] if perm_oracle is None else b["comp"][perm_oracle]
            oracle = torch.zeros(B, task.T, dtype=torch.long, device=self.dev)
            oracle[:, task.L:] = comp
        if arm in ("rot", "both"):
            pos, off = (b["pos"], b["off"]) if perm_rot is None else (b["pos"][perm_rot], b["off"][perm_rot])
            steps = torch.full((B, task.T), self.unmarked, dtype=torch.long, device=self.dev)
            steps.scatter_(1, pos, off[:, None] + torch.arange(task.n_ans, device=self.dev)[None, :])
        return oracle, steps


def losses(model, pool, b, arm, **perm):
    oracle, steps = pool.grafts(b, arm, **perm)
    logits = model(b["inp"], oracle, pool.ans_mask if oracle is not None else None, steps).float()
    ce = F.cross_entropy(logits.reshape(-1, logits.size(-1)), b["tgt"].reshape(-1), reduction="none").view_as(b["tgt"])
    seq = (ce * pool.seq_mask).sum() / (pool.seq_mask.sum() * ce.size(0))
    ans_ce = ce[:, pool.task.L:]                                           # [B, n_ans]
    return seq, ans_ce, logits[:, pool.task.L:]


@torch.no_grad()
def evaluate(model, pool, arm, batch, n_batches, dev, shuffles=False):
    model.eval(); pool.i = 0
    task = pool.task
    acc = {"seq_loss": 0.0, "ans_loss": 0.0, "ans_acc": 0.0, "swap_num": 0.0, "swap_den": 0.0}
    per_j = torch.zeros(task.n_ans, device=dev)
    shuf = {"ans_loss_shuf_rot": 0.0, "ans_loss_shuf_oracle": 0.0}
    for _ in range(n_batches):
        b = pool.next(batch)
        with torch.autocast(dev, dtype=torch.bfloat16, enabled=(dev == "cuda")):
            seq, ans_ce, ans_logits = losses(model, pool, b, arm)
        pred = ans_logits.argmax(-1)                                       # [B, J]
        tgt = b["tgt"][:, task.L:]
        acc["seq_loss"] += seq.item(); acc["ans_loss"] += ans_ce.mean().item()
        acc["ans_acc"] += (pred == tgt).float().mean().item()
        per_j += ans_ce.mean(0)
        # answers built from the other marked symbols: (c_j + add_i) mod A, i != j
        alt = (b["comp"][:, :, None] + b["add"][:, None, :]) % task.A      # [B, J, J]
        wrong_order = (pred[:, :, None] == alt) & (alt != tgt[:, :, None])
        possible = (alt != tgt[:, :, None]).any(-1)
        acc["swap_num"] += wrong_order.any(-1).float().sum().item(); acc["swap_den"] += possible.float().sum().item()
        if shuffles:
            perm = torch.randperm(b["inp"].size(0), device=dev)
            with torch.autocast(dev, dtype=torch.bfloat16, enabled=(dev == "cuda")):
                if arm in ("rot", "both"):
                    shuf["ans_loss_shuf_rot"] += losses(model, pool, b, arm, perm_rot=perm)[1].mean().item()
                if arm in ("oracle", "both"):
                    shuf["ans_loss_shuf_oracle"] += losses(model, pool, b, arm, perm_oracle=perm)[1].mean().item()
    model.train()
    out = {k: acc[k] / n_batches for k in ("seq_loss", "ans_loss", "ans_acc")}
    out["swap_rate"] = acc["swap_num"] / max(acc["swap_den"], 1.0)
    out["ans_loss_by_index"] = (per_j / n_batches).tolist()
    if shuffles:
        if arm in ("rot", "both"):
            out["ans_loss_shuf_rot"] = shuf["ans_loss_shuf_rot"] / n_batches
        if arm in ("oracle", "both"):
            out["ans_loss_shuf_oracle"] = shuf["ans_loss_shuf_oracle"] / n_batches
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--A", type=int, default=8)
    ap.add_argument("--k", type=int, default=3)
    ap.add_argument("--m", type=int, default=None)
    ap.add_argument("--h", type=float, default=2.0)
    ap.add_argument("--table-seed", type=int, default=0)
    ap.add_argument("--L", type=int, default=64, help="Markov tokens per sequence")
    ap.add_argument("--n-ans", type=int, default=4)
    ap.add_argument("--arm", default="both", choices=["none", "oracle", "rot", "both"])
    ap.add_argument("--offset-p", type=float, default=0.1, help="share of training sequences with a nonzero offset")
    ap.add_argument("--offset-max", type=int, default=16)
    ap.add_argument("--offset-holdout", default="3,7,11,15", help="offsets <= offset-max never trained on ('' for none)")
    ap.add_argument("--offset-train", default="", help="explicit training offsets (default: 1..offset-max minus holdout)")
    ap.add_argument("--n-planes", type=int, default=8)
    ap.add_argument("--lam-min", type=float, default=2.5)
    ap.add_argument("--rot-scale", type=float, default=1.0, help="norm of the injected rotated vector")
    ap.add_argument("--seq-weight", type=float, default=1.0, help="weight of the Markov-token loss (0 = answers only)")
    ap.add_argument("--size", default="m", choices=list(SIZES))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--steps", type=int, default=6000)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--wd", type=float, default=0.1)
    ap.add_argument("--warmup", type=int, default=200)
    ap.add_argument("--eval-every", type=int, default=500)
    ap.add_argument("--eval-batches", type=int, default=8)
    ap.add_argument("--final-eval-batches", type=int, default=32)
    ap.add_argument("--out", default=os.path.join(HERE, "results"))
    ap.add_argument("--wandb", default="markov-two-graft")
    ap.add_argument("--no-wandb", action="store_true")
    ap.add_argument("--no-compile", action="store_true")
    ap.add_argument("--tag", default="")
    a = ap.parse_args()

    name = run_name(a)
    os.makedirs(a.out, exist_ok=True)
    out_path = os.path.join(a.out, name + ".json")
    if os.path.exists(out_path):
        print("exists, skipping", out_path); return
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(a.seed)
    ints = lambda s: [int(v) for v in s.split(",") if v]
    src = MarkovSource(a.A, a.k, a.m, a.h, a.table_seed)
    task = TwoGraftTask(src, a.L, a.n_ans, a.n_planes, a.lam_min, a.offset_max, ints(a.offset_holdout),
                        ints(a.offset_train) or None)
    n_layer, d, n_head = SIZES[a.size]
    model = TwoGraftGPT(task.vocab, d, n_layer, n_head,
                        oracle_values=a.A if a.arm in ("oracle", "both") else 0,
                        rot_table=task.rot_table if a.arm in ("rot", "both") else None,
                        rot_scale=a.rot_scale, dir_seed=a.seed).to(dev)
    fwd = model if (a.no_compile or dev != "cuda") else torch.compile(model, mode="reduce-overhead")

    t_gen = time.time()
    train_pool = Pool(task, a.steps * a.batch, np.random.default_rng(1000 + a.seed), dev, task.train_offsets, a.offset_p)
    conds = task.eval_conditions()
    eval_pools = {c: Pool(task, a.final_eval_batches * a.batch, np.random.default_rng(2000 + a.seed + i), dev, offs, 1.0)
                  for i, (c, offs) in enumerate(conds.items())}
    ref = eval_pools["offset_0"].ref
    print(f"data generated in {time.time()-t_gen:.0f}s", flush=True)
    meta = {"name": name, **{k: v for k, v in vars(a).items() if k not in ("out", "wandb", "no_wandb", "no_compile")},
            "m": src.m, "lags": src.lags.tolist(), "description_bits": src.description_bits,
            "n_layer": n_layer, "d": d, "n_params": model.n_params(), "train_offsets": task.train_offsets,
            "eval_conditions": conds, "lam_max": task.lam_max, "ref": ref}
    print(json.dumps(meta))

    wb = None
    if not a.no_wandb:
        try:
            import wandb
            wb = wandb.init(project=a.wandb, name=name, config=meta, reinit=True)
        except Exception as e:
            print("wandb disabled:", e)

    decay = [p for p in model.parameters() if p.ndim >= 2 and p.requires_grad]
    no_decay = [p for p in model.parameters() if p.ndim < 2 and p.requires_grad]
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": a.wd}, {"params": no_decay, "weight_decay": 0.0}],
                            lr=a.lr, betas=(0.9, 0.95))
    sched = lambda s: min(1.0, (s + 1) / a.warmup) * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * min(1.0, s / a.steps))))

    def eval_all(n_batches, shuffles):
        return {c: evaluate(model, p, a.arm, a.batch, n_batches, dev, shuffles) for c, p in eval_pools.items()}

    curve, t0 = [], time.time()
    for step in range(a.steps):
        for g in opt.param_groups:
            g["lr"] = a.lr * sched(step)
        b = train_pool.next(a.batch)
        with torch.autocast(dev, dtype=torch.bfloat16, enabled=(dev == "cuda")):
            seq, ans_ce, _ = losses(fwd, train_pool, b, a.arm)
            ans = ans_ce.mean()
            loss = ans + a.seq_weight * seq
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if step % 50 == 0 and wb:
            wb.log({"train/ans_loss": ans.item(), "train/seq_loss": seq.item()}, step=step)
        if (step + 1) % a.eval_every == 0 or step + 1 == a.steps:
            ev = eval_all(a.eval_batches, False)
            curve.append({"step": step + 1, **ev})
            print(f"{name} step {step+1} train ans {ans.item():.3f} seq {seq.item():.3f} | "
                  + " ".join(f"{c[7:]} {v['ans_loss']:.3f}/{v['ans_acc']:.2f}" for c, v in ev.items())
                  + f" | seq {ev['offset_0']['seq_loss']:.3f} (bayes {ref['seq_bayes']:.3f}) ({time.time()-t0:.0f}s)", flush=True)
            if wb:
                wb.log({f"{c}/{k}": v for c, e in ev.items() for k, v in e.items() if not isinstance(v, list)}, step=step + 1)

    final = eval_all(a.final_eval_batches, True)
    res = {**meta, "final": final, "curve": curve, "seconds": time.time() - t0}
    with open(out_path, "w") as f:
        json.dump(res, f, indent=1)
    if wb:
        wb.summary.update({f"{c}/{k}": v for c, e in final.items() for k, v in e.items() if not isinstance(v, list)})
        wb.finish()
    print("wrote", out_path)


if __name__ == "__main__":
    main()
