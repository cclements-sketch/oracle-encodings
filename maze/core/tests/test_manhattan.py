#!/usr/bin/env python3
"""Checks for the Manhattan-distance graft code (maze/core/codes_manhattan.py).

Synthetic token streams (no dataset needed), so this runs in seconds:
  1. layout: 2n - 1 features; silent before the goal coordinate token and on
     padding; afterwards exactly one +1, on the true distance, and -1 elsewhere
  2. the true distance is recomputed in plain Python for every position
  3. step == features, token by token, from several prefix lengths (incl. empty)
  4. GraftInjector: unit-length directions, injected norm matched to the edge graft
  5. meta round trip through make_code

  python maze/core/tests/test_manhattan.py
"""

import pathlib as _pl
import sys as _sys

_sys.path.insert(0, str(next(
    p for p in _pl.Path(__file__).resolve().parents
    if (p / "maze" / "core").is_dir()
)))

import random  # noqa: E402

import torch  # noqa: E402

from maze.core.codes_manhattan import ManhattanCode  # noqa: E402
from maze.core.graft import (  # noqa: E402
    ADJLIST_END, ORIGIN_END, ORIGIN_START, PATH_START, TARGET_END, TARGET_START,
    GraftInjector, make_code,
)

N = 6
FILL, PATH_END, PAD, COORD0 = 10, 7, 9, 20           # ids outside the special tokens 1..6
id_to_coord = {COORD0 + r * N + c: (r, c) for r in range(N) for c in range(N)}
tok_of = {rc: i for i, rc in id_to_coord.items()}
rnd = random.Random(0)


def make_row():
    """-> (token list, end_pos, origin, goal, path cells)."""
    cells = [(r, c) for r in range(N) for c in range(N)]
    origin, goal = rnd.choice(cells), rnd.choice(cells)
    path = [origin] + [rnd.choice(cells) for _ in range(rnd.randint(1, 12))]
    adj = [0] + [rnd.choice([FILL, tok_of[rnd.choice(cells)]]) for _ in range(rnd.randint(5, 30))]
    toks = adj + [ADJLIST_END, ORIGIN_START, tok_of[origin], ORIGIN_END,
                  TARGET_START, tok_of[goal], TARGET_END, PATH_START] + [tok_of[p] for p in path] + [PATH_END]
    return toks, len(adj), origin, goal, path


rows = [make_row() for _ in range(64)]
P = max(len(r[0]) for r in rows)
tokens = torch.tensor([r[0] + [PAD] * (P - len(r[0])) for r in rows])
mask = torch.tensor([[1] * len(r[0]) + [0] * (P - len(r[0])) for r in rows])
end_pos = torch.tensor([r[1] for r in rows])
conn = torch.zeros(len(rows), 2 * N * N, dtype=torch.bool)

for start in ("adjlist_end", "origin_end"):
    code = make_code("manhattan", N, start=start, id_to_coord=id_to_coord)
    assert isinstance(code, ManhattanCode) and code.n_features == 2 * N - 1 == 11
    feats = code.features(tokens, mask, conn, end_pos)
    assert feats.shape == (len(rows), P, 11)

    # 1 + 2: reference distance at every position
    for b, (toks, ep, origin, goal, path) in enumerate(rows):
        goal_pos = ep + 5                              # ADJLIST_END, ORIGIN_START, origin, ORIGIN_END, TARGET_START, goal
        assert toks[goal_pos] == tok_of[goal]
        assert feats[b, :goal_pos].abs().sum() == 0, "not silent before the goal token"
        assert feats[b, len(toks):].abs().sum() == 0, "not silent on padding"
        cur = origin
        for p in range(goal_pos, len(toks)):
            if p > goal_pos + 2 and toks[p] in id_to_coord:   # path coordinates start after TARGET_END, PATH_START
                cur = id_to_coord[toks[p]]
            d = abs(cur[0] - goal[0]) + abs(cur[1] - goal[1])
            want = -torch.ones(11)
            want[d] = 1.0
            assert torch.equal(feats[b, p], want), (start, b, p, d, feats[b, p])
    print(f"[{start}] layout + reference distance OK on {len(rows)} rows")

    # 3: step == features
    for b, (toks, ep, *_rest) in enumerate(rows[:16]):
        L = len(toks)
        for k in (0, 3, ep + 1, ep + 4, ep + 6, ep + 9, L - 1):
            k = min(k, L - 1)
            state = code.init_state(tokens[b:b + 1, :k], torch.ones(1, k, dtype=torch.long), conn[b:b + 1], end_pos[b:b + 1])
            for p in range(k, L):
                f, state = code.step(state, tokens[b:b + 1, p])
                assert torch.equal(f[0], feats[b, p]), (start, b, k, p)
    print(f"[{start}] step == features OK")

# 4: injector
code = make_code("manhattan", N, start="origin_end", id_to_coord=id_to_coord)
inj = GraftInjector(code, 256, norm_match=code.expected_sq_norm())
assert inj.W.shape == (11, 256)
assert torch.allclose(inj.W.norm(dim=-1), torch.ones(11), atol=1e-5), "directions are not unit length"
delta = inj.delta(code.features(tokens, mask, conn, end_pos))
active = delta.norm(dim=-1)[delta.norm(dim=-1) > 0]
print(f"injected norm: mean {active.mean():.2f} (edge graft: {(2 * N * N) ** 0.5:.2f}), gain {float(inj.gain):.3f}")
assert abs(float(active.mean()) - (2 * N * N) ** 0.5) < 2.0

# 5: meta round trip
again = make_code("manhattan", N, start="origin_end", **code.meta())
assert torch.equal(again.features(tokens, mask, conn, end_pos), code.features(tokens, mask, conn, end_pos))
print("meta round trip OK\nALL MANHATTAN TESTS PASSED")
