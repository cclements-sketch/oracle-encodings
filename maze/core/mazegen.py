"""Reproducible maze generation: the same config gives the same mazes on every machine.

Why this exists.  `MazeDataset.generate(cfg, gen_parallel=True)` (maze-dataset 0.5.6) is fast but not
reproducible: each pool worker seeds numpy with `seed + its process number`, Python's `random` (which
gen_dfs draws from) is not reseeded at all, and which worker generates which maze is a race.  So the
mazes depend on the number of CPU cores and on scheduling: two runs on one machine already differ,
and two pods never agree.  (`gen_parallel=False` is reproducible, but takes one core: roughly 25
minutes for 2M 6x6 mazes.)

What this does instead.  Maze i belongs to chunk i // CHUNK.  Before a chunk is generated, numpy and
Python's `random` are both seeded from (cfg.seed, chunk number) -- nothing else -- and the chunk's
mazes are generated in order with the library's own generator.  Chunks are spread over a process
pool and collected in order.  The result does not depend on the number of workers, on which worker
gets which chunk, or on whether a pool is used at all (tests/test_mazegen.py).

It still depends on the code that draws the mazes: the maze-dataset version, and numpy's / Python's
generators (both stable across releases for these calls).  Pods set up from the same checkout have
the same versions.  maze/core/data.py pretok_fingerprint() hashes a finished dataset, which is how
the dashboard checks that the pods really trained on the same mazes.

No torch import here, so the module (and its test) loads without a GPU stack.
"""

from __future__ import annotations

import multiprocessing
import random

import numpy as np

CHUNK = 1024      # mazes per reseeded chunk.  Part of the definition of the dataset: changing it changes the mazes.


def chunk_seed(seed: int, chunk: int) -> int:
    """32-bit seed of one chunk, from the dataset seed and the chunk number only."""
    return int(np.random.SeedSequence([int(seed), int(chunk)]).generate_state(1)[0])


def _gen_chunk(task: tuple[int, int, int, int]) -> list:
    """(dataset seed, chunk number, first maze index, one past the last) -> that chunk's SolvedMazes.
    Runs in a pool worker (or in the caller) after _maze_gen_init_worker has stored the config."""
    from maze_dataset.dataset.maze_dataset import _generate_maze_helper

    seed, chunk, lo, hi = task
    s = chunk_seed(seed, chunk)
    np.random.seed(s)       # maze-dataset draws from numpy's global generator ...
    random.seed(s)          # ... and gen_dfs also from Python's
    return [_generate_maze_helper(i) for i in range(lo, hi)]


def generate_reproducible(cfg, workers: int | None = None, verbose: bool = False):
    """-> MazeDataset for `cfg` (a MazeDatasetConfig), identical on every machine.
    workers: pool size; None = one per CPU core, 0 = no pool (generate in this process)."""
    from maze_dataset import MazeDataset, MazeDatasetConfig
    from maze_dataset.dataset.maze_dataset import _maze_gen_init_worker

    cfg_cpy = MazeDatasetConfig.load(cfg.serialize())     # as MazeDataset.generate: do not pickle the caller's config
    n = int(cfg_cpy.n_mazes)
    tasks = [(int(cfg_cpy.seed), k, lo, min(lo + CHUNK, n)) for k, lo in enumerate(range(0, n, CHUNK))]
    mazes: list = []

    def collect(chunks):
        for done, part in enumerate(chunks, 1):
            mazes.extend(part)
            if verbose and (done % 100 == 0 or done == len(tasks)):
                print(f"generating mazes: {len(mazes)}/{n}", flush=True)

    if workers == 0:
        _maze_gen_init_worker(cfg_cpy)
        collect(map(_gen_chunk, tasks))
    else:
        with multiprocessing.Pool(workers, initializer=_maze_gen_init_worker, initargs=(cfg_cpy,)) as pool:
            collect(pool.imap(_gen_chunk, tasks))         # imap keeps the order of `tasks`
    np.random.seed(cfg_cpy.seed)                          # as MazeDataset.generate: leave the global seed as the config's
    random.seed(cfg_cpy.seed)
    assert len(mazes) == n, (len(mazes), n)
    return MazeDataset(cfg=cfg_cpy, mazes=mazes)
