"""Run names and the offset range, with no torch import: train.py and dashboard/server.py both use this,
so the dashboard knows a run's file name before the run exists."""
import math

SIZES = ("xs", "s", "m", "l")
ARMS = ("none", "oracle", "rot", "both")


def resolve_offset_max(steps, batch, offset_p, samples_per_offset, offset_max, holdout_every, explicit_holdout=False):
    """--samples-per-offset: the offset range that gives each trained offset that many samples on average."""
    if samples_per_offset is None or offset_p == 0:
        return offset_max
    n_train = max(1, round(steps * batch * offset_p / samples_per_offset))
    kept = 1.0 if (explicit_holdout or holdout_every <= 1) else 1 - 1 / holdout_every
    return max(holdout_every, math.ceil(n_train / kept))


def run_name(A, k, m, L, n_ans, size, arm, offset_p, seed, offset_max=16, steps=6000, lam_max=56.0, tag="",
             sep_anchor=False):
    m = k if m is None else m
    extra = ((f"_o{offset_max}" if offset_max != 16 else "") + (f"_st{steps}" if steps != 6000 else "")
             + (f"_lam{lam_max:g}" if lam_max != 56 else "") + ("_anc" if sep_anchor else ""))
    return f"A{A}_k{k}_m{m}_L{L}_n{n_ans}_{size}_{arm}_p{offset_p:g}_s{seed}" + extra + (f"_{tag}" if tag else "")
