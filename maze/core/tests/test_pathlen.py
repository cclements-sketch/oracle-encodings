#!/usr/bin/env python3
"""Checks for the solution-length filter of the length-generalisation experiment.

  1. data.path_lengths reads the number of cells on each maze's solution path off a pretok
     token buffer, also after the adjacency list has been blanked (`dummy` variant), and
     refuses a buffer whose mazes do not each have one <PATH_START> / end in <PATH_END>
  2. the filter train.py --path_len_lt L applies (length < L) keeps exactly the short mazes
  3. eval_ckpts.split_rows (--split_len L) puts every maze with a solution shorter than L in
     "short", every longer one in "long", the ones of exactly L in neither, and its per-step
     means are the means over the mazes that have that step

  python maze/core/tests/test_pathlen.py        (a few seconds; needs torch and maze-dataset)
"""

import pathlib as _pl
import sys as _sys

_ROOT = next(p for p in _pl.Path(__file__).resolve().parents if (p / "maze" / "core").is_dir())
_sys.path.insert(0, str(_ROOT))
import maze._pathsetup  # noqa: E402,F401

import random  # noqa: E402
import tempfile  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402

from maze.core.data import PretokDataset, _dummify_flat, path_lengths  # noqa: E402

BOS, ADJ_END, SEMI, PATH_START, PATH_END, COORD0 = 0, 1, 9, 6, 7, 20     # stand-in token ids
N_CELLS = 36


def make_maze(rng: random.Random, k: int) -> list[int]:
    """One maze's tokens with a solution of k cells: <ADJLIST_START> adjacency... <ADJLIST_END>
    origin/target tokens <PATH_START> c_0 .. c_{k-1} <PATH_END>."""
    adj = [COORD0 + rng.randrange(N_CELLS) for _ in range(rng.randrange(5, 40))]
    mid = [COORD0 + rng.randrange(N_CELLS) for _ in range(6)]
    path = [COORD0 + rng.randrange(N_CELLS) for _ in range(k)]
    return [BOS] + adj + [ADJ_END] + mid + [PATH_START] + path + [PATH_END]


def make_buffer(seed: int, n: int):
    rng = random.Random(seed)
    lens = [rng.randrange(1, N_CELLS + 1) for _ in range(n)]
    rows = [make_maze(rng, k) for k in lens]
    tokens = torch.tensor([t for r in rows for t in r], dtype=torch.int16)
    offsets = torch.tensor(np.concatenate([[0], np.cumsum([len(r) for r in rows])]))
    end_pos = torch.tensor([r.index(ADJ_END) for r in rows], dtype=torch.int16)
    return tokens, offsets, end_pos, torch.tensor(lens)


def test_path_lengths():
    tokens, offsets, end_pos, want = make_buffer(0, 400)
    got = path_lengths(tokens, offsets, PATH_START, PATH_END)
    assert got.dtype == torch.long and torch.equal(got, want), (got[:10], want[:10])
    assert torch.equal(path_lengths(tokens, offsets, PATH_START), want)          # the end check is optional

    # the `dummy` variant blanks the adjacency list only: same lengths
    dummy = tokens.clone()
    _dummify_flat(dummy, offsets, end_pos, SEMI)
    assert not torch.equal(dummy, tokens)
    assert torch.equal(path_lengths(dummy, offsets, PATH_START, PATH_END), want)

    # through a pretok file
    with tempfile.TemporaryDirectory() as d:
        f = _pl.Path(d) / "pretok-test.pt"
        torch.save(dict(tokens=tokens, offsets=offsets, conn=torch.zeros(len(want), 72, dtype=torch.bool), end_pos=end_pos), f)
        ds = PretokDataset(f)
        assert torch.equal(ds.path_lengths(PATH_START, PATH_END), want)
        for i in (0, 7, len(want) - 1):       # and it agrees with the rows the trainer reads
            row = ds[i][0].tolist()
            assert len(row) - row.index(PATH_START) - 2 == int(want[i])

    # malformed buffers are refused
    for bad_at, bad_id in ((int(offsets[3]) - 1, COORD0), (int(torch.nonzero(tokens == PATH_START)[5]), COORD0)):
        broken = tokens.clone()
        broken[bad_at] = bad_id
        try:
            path_lengths(broken, offsets, PATH_START, PATH_END)
        except AssertionError:
            continue
        raise SystemExit("path_lengths accepted a malformed buffer")
    print("path_lengths: ok")


def test_train_filter():
    tokens, offsets, _, want = make_buffer(1, 600)
    val_size, L = 100, 12
    n_train = len(want) - val_size
    plen = path_lengths(tokens, offsets, PATH_START, PATH_END)[:n_train]
    keep = torch.nonzero(plen < L).squeeze(1).tolist()          # as in train.py
    assert keep == [i for i in range(n_train) if int(want[i]) < L]
    assert keep and max(int(want[i]) for i in keep) == L - 1 and all(i < n_train for i in keep)
    print(f"train filter: ok ({len(keep)} of {n_train} mazes shorter than {L})")


def test_split_rows():
    curves = _ROOT / "maze" / "paper" / "curves"
    if not (curves / "eval_ckpts.py").exists():
        print("split_rows: skipped (maze/paper/curves/eval_ckpts.py is not here)")
        return
    _sys.path.insert(0, str(curves))
    from eval_ckpts import split_rows

    rng = np.random.default_rng(0)
    n_m, L = 500, 12
    path_len = rng.integers(1, N_CELLS + 1, n_m)
    steps = np.full((n_m, N_CELLS), np.nan)
    for i, k in enumerate(path_len):
        steps[i, :k] = rng.random(k)
    tf = np.stack([np.nanmean(steps, 1), rng.random(n_m) * 0.1], 1)
    ro = dict(solved=rng.integers(0, 2, n_m).astype(float), reached=rng.random(n_m), clean=rng.random(n_m),
              valid_move_frac=rng.random(n_m), len_ratio=np.where(rng.random(n_m) < 0.5, 1.0, np.nan))
    rows = split_rows(-1, L, path_len, tf, steps, ro)
    assert [r["world"] for r in rows] == ["short", "long"]
    for r, part in zip(rows, (path_len < L, path_len > L)):
        assert r["n_mazes"] == int(part.sum()) and r["split_len"] == L and r["iteration"] == -1
        assert abs(r["solved"] - ro["solved"][part].mean()) < 1e-12
        assert abs(r["p_sp"] - tf[part, 0].mean()) < 1e-12
        assert len(r["p_sp_by_step"]) == len(r["n_by_step"]) == int(path_len[part].max())
        for k, (p, n) in enumerate(zip(r["p_sp_by_step"], r["n_by_step"])):
            has = part & (path_len > k)
            assert n == int(has.sum()) and abs(p - steps[has, k].mean()) < 1e-12
    assert rows[0]["n_mazes"] + rows[1]["n_mazes"] + int((path_len == L).sum()) == n_m
    assert len(set(rows[1]["n_by_step"][: L + 1])) == 1           # every long maze has steps 0 .. L
    assert [r["world"] for r in split_rows(0, N_CELLS + 4, path_len, tf, steps, ro)] == ["short"]   # no long maze: no row
    print("split_rows: ok")


if __name__ == "__main__":
    test_path_lengths()
    test_train_filter()
    test_split_rows()
    print("all path-length checks passed")
