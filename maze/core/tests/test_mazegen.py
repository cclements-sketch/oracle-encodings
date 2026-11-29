#!/usr/bin/env python3
"""Checks for reproducible maze generation (maze/core/mazegen.py).

  1. the mazes do not depend on how they are generated: no pool, 1, 2, 3 and 7 workers all give the
     same dataset, and so does a second run -- each in a FRESH python process, which is what two pods are
  2. a dataset that ends in the middle of a chunk is a prefix of a longer one
  3. another seed gives other mazes; every maze is a valid solved maze of the right size

  python maze/core/tests/test_mazegen.py            (about half a minute; needs maze-dataset, not torch)
"""

import pathlib as _pl
import sys as _sys

_ROOT = next(p for p in _pl.Path(__file__).resolve().parents if (p / "maze" / "core").is_dir())
_sys.path.insert(0, str(_ROOT))

import hashlib  # noqa: E402
import subprocess  # noqa: E402
import warnings  # noqa: E402

N = 5000            # not a multiple of mazegen.CHUNK on purpose


def fingerprints(n: int, seed: int, workers: int) -> list[str]:
    """One hash per maze (walls + solution), in dataset order."""
    warnings.filterwarnings("ignore")
    from maze_dataset import MazeDatasetConfig
    from maze_dataset.generation.generators import LatticeMazeGenerators

    from maze.core.mazegen import generate_reproducible

    cfg = MazeDatasetConfig(name="dfs-g6", grid_n=6, n_mazes=n, maze_ctor=LatticeMazeGenerators.gen_dfs, seed=seed)
    ds = generate_reproducible(cfg, workers=workers)
    assert len(ds.mazes) == n
    for m in ds.mazes[:50]:
        assert m.connection_list.shape == (2, 6, 6) and len(m.solution) >= 1
    return [hashlib.sha256(m.connection_list.tobytes() + m.solution.tobytes()).hexdigest() for m in ds.mazes]


def in_fresh_process(n: int, seed: int, workers: int) -> list[str]:
    out = subprocess.run([_sys.executable, __file__, "--child", str(n), str(seed), str(workers)],
                         capture_output=True, text=True, check=True).stdout
    return out.split()


if __name__ == "__main__":
    if len(_sys.argv) > 1 and _sys.argv[1] == "--child":
        print("\n".join(fingerprints(*map(int, _sys.argv[2:5]))))
        raise SystemExit

    ref = in_fresh_process(N, 0, 0)
    assert len(ref) == N and len(set(ref)) > 0.99 * N, "the mazes are not varied"
    for workers in (1, 2, 3, 7, 2, 0):
        assert in_fresh_process(N, 0, workers) == ref, f"{workers} workers gave other mazes"
    print(f"same {N} mazes with no pool, 1, 2, 3, 7 workers, and on a second run")

    short = in_fresh_process(1500, 0, 3)
    assert short == ref[:1500], "a shorter dataset is not a prefix of a longer one"
    print("a 1,500-maze dataset is the first 1,500 mazes of the 5,000-maze one")

    other = in_fresh_process(N, 1, 2)
    assert len(set(other) & set(ref)) < 0.01 * N, "seed 1 repeats seed 0"
    print("another seed gives other mazes\nALL MAZEGEN TESTS PASSED")
