#!/usr/bin/env python3
"""Checks for the best-move graft code (maze/core/codes_compass.py).

Synthetic mazes and token streams (no dataset needed), so this runs in seconds:
  1. layout: 4 features (N, S, E, W); silent before the goal coordinate token
     and on padding; afterwards +1 on the best move and -1 on the other three,
     or all -1 when there is no best move
  2. the best move is recomputed with a plain-Python breadth-first search for
     every position, on random tree mazes (what DFS generates), an open grid
     (ties -> N, S, E, W order) and a grid with every wall up (goal unreachable)
  3. on a true solution path, stepping in the +1 direction lands on the next
     path cell, and the last cell (the goal) is all -1
  4. step == features, token by token, from several prefix lengths (incl. empty)
  5. GraftInjector: 4 unit-length directions, injected norm matched to the edge graft
  6. meta round trip through make_code

  python maze/core/tests/test_compass.py
"""

import pathlib as _pl
import sys as _sys

_sys.path.insert(0, str(next(
    p for p in _pl.Path(__file__).resolve().parents
    if (p / "maze" / "core").is_dir()
)))

import random  # noqa: E402
from collections import deque  # noqa: E402

import torch  # noqa: E402

from maze.core.codes_compass import DIRS, STEPS, CompassCode, best_moves  # noqa: E402
from maze.core.graft import (  # noqa: E402
    ADJLIST_END, ORIGIN_END, ORIGIN_START, PATH_START, TARGET_END, TARGET_START,
    GraftInjector, make_code,
)

N = 6
FILL, PATH_END, PAD, COORD0 = 10, 7, 9, 20           # ids outside the special tokens 1..6
CELLS = [(r, c) for r in range(N) for c in range(N)]
id_to_coord = {COORD0 + r * N + c: (r, c) for r, c in CELLS}
tok_of = {rc: i for i, rc in id_to_coord.items()}
rnd = random.Random(0)
assert DIRS == ("N", "S", "E", "W") and STEPS == ((-1, 0), (1, 0), (0, 1), (0, -1))


# ---- plain-Python mazes -----------------------------------------------------------
def tree_maze():
    """Random spanning tree by depth-first search -> set of open edges {(a, b), (b, a)}."""
    seen, stack, edges = {(0, 0)}, [(0, 0)], set()
    while stack:
        r, c = stack[-1]
        nxt = [(r + dr, c + dc) for dr, dc in STEPS if (r + dr, c + dc) in tok_of and (r + dr, c + dc) not in seen]
        if not nxt:
            stack.pop()
            continue
        b = rnd.choice(nxt)
        edges |= {((r, c), b), (b, (r, c))}
        seen.add(b)
        stack.append(b)
    return edges


def open_maze():
    return {(a, (a[0] + dr, a[1] + dc)) for a in CELLS for dr, dc in STEPS if (a[0] + dr, a[1] + dc) in tok_of}


def conn_of(edges):
    """-> 2n^2 bools: index r*n+c = down connection of (r, c), n^2 + r*n + c = right connection."""
    down = [((r, c), (r + 1, c)) in edges for r, c in CELLS]
    right = [((r, c), (r, c + 1)) in edges for r, c in CELLS]
    return down + right


def bfs(edges, goal):
    """-> {cell: steps to goal} for every cell that can reach it."""
    dist, queue = {goal: 0}, deque([goal])
    while queue:
        a = queue.popleft()
        for dr, dc in STEPS:
            b = (a[0] + dr, a[1] + dc)
            if (a, b) in edges and b not in dist:
                dist[b] = dist[a] + 1
                queue.append(b)
    return dist


def want_row(edges, dist, cell):
    """Reference feature row for standing on `cell`: first direction (N, S, E, W) that
    gets one step closer is +1, the rest -1; all -1 on the goal or if unreachable."""
    row = [-1.0] * 4
    if dist.get(cell, 0) > 0:
        for k, (dr, dc) in enumerate(STEPS):
            b = (cell[0] + dr, cell[1] + dc)
            if (cell, b) in edges and dist.get(b) == dist[cell] - 1:
                row[k] = 1.0
                break
    return torch.tensor(row)


def make_row(edges, solve):
    """-> dict for one token stream. solve=True: the path is the true shortest path
    origin -> goal; otherwise random cells (the frame rule does not need adjacency)."""
    origin, goal = rnd.choice(CELLS), rnd.choice(CELLS)
    dist = bfs(edges, goal)
    if solve and origin in dist:
        path = [origin]
        while path[-1] != goal:
            a = path[-1]
            path.append(next((a[0] + dr, a[1] + dc) for dr, dc in STEPS
                             if (a, (a[0] + dr, a[1] + dc)) in edges and dist.get((a[0] + dr, a[1] + dc)) == dist[a] - 1))
    else:
        solve, path = False, [origin] + [rnd.choice(CELLS) for _ in range(rnd.randint(1, 12))]
    adj = [0] + [rnd.choice([FILL, tok_of[rnd.choice(CELLS)]]) for _ in range(rnd.randint(5, 30))]
    toks = adj + [ADJLIST_END, ORIGIN_START, tok_of[origin], ORIGIN_END,
                  TARGET_START, tok_of[goal], TARGET_END, PATH_START] + [tok_of[p] for p in path] + [PATH_END]
    return dict(toks=toks, ep=len(adj), origin=origin, goal=goal, path=path, edges=edges, dist=dist, solve=solve)


rows = [make_row(tree_maze(), solve=(i % 2 == 0)) for i in range(48)]
rows += [make_row(open_maze(), solve=(i % 2 == 0)) for i in range(8)]      # loops: ties
rows += [make_row(set(), solve=False) for _ in range(8)]                  # every wall up
P = max(len(r["toks"]) for r in rows)
tokens = torch.tensor([r["toks"] + [PAD] * (P - len(r["toks"])) for r in rows])
mask = torch.tensor([[1] * len(r["toks"]) + [0] * (P - len(r["toks"])) for r in rows])
end_pos = torch.tensor([r["ep"] for r in rows])
conn = torch.tensor([conn_of(r["edges"]) for r in rows], dtype=torch.bool)

# best_moves table against the reference, every (goal, cell) pair of a few mazes
table = best_moves(conn, N)
assert table.shape == (len(rows), N * N, N * N)
for b in (0, 1, 48, 56):
    for goal in CELLS:
        dist = bfs(rows[b]["edges"], goal)
        for cell in CELLS:
            want = want_row(rows[b]["edges"], dist, cell)
            k = int(table[b, goal[0] * N + goal[1], cell[0] * N + cell[1]])
            assert (k == -1 and float(want.max()) < 0) or (k >= 0 and float(want[k]) == 1.0), (b, goal, cell, k, want)
print("best_moves table == plain-Python BFS (tree, open and walled mazes)")

for start in ("adjlist_end", "origin_end"):
    code = make_code("compass", N, start=start, id_to_coord=id_to_coord)
    assert isinstance(code, CompassCode) and code.n_features == 4
    feats = code.features(tokens, mask, conn, end_pos)
    assert feats.shape == (len(rows), P, 4)

    n_plus = 0
    for b, r in enumerate(rows):
        toks, ep = r["toks"], r["ep"]
        goal_pos = ep + 5                              # ADJLIST_END, ORIGIN_START, origin, ORIGIN_END, TARGET_START, goal
        assert toks[goal_pos] == tok_of[r["goal"]]
        assert float(feats[b, :goal_pos].abs().sum()) == 0, "not silent before the goal token"
        assert float(feats[b, len(toks):].abs().sum()) == 0, "not silent on padding"
        cur, visited = r["origin"], []
        for p in range(goal_pos, len(toks)):
            if p > goal_pos + 2 and toks[p] in id_to_coord:   # path coordinates start after TARGET_END, PATH_START
                cur = id_to_coord[toks[p]]
                visited.append((p, cur))
            want = want_row(r["edges"], r["dist"], cur)
            assert torch.equal(feats[b, p], want), (start, b, p, cur, feats[b, p], want)
            n_plus += int(float(want.max()) > 0)
        if r["solve"]:                                 # 3: the +1 direction walks the solution
            for (p, a), (_, nxt) in zip(visited, visited[1:]):
                k = int(feats[b, p].argmax())
                assert float(feats[b, p, k]) == 1.0 and (a[0] + STEPS[k][0], a[1] + STEPS[k][1]) == nxt, (start, b, p)
            assert visited[-1][1] == r["goal"] and float(feats[b, visited[-1][0]].max()) == -1.0, "goal cell should be all -1"
    assert n_plus > 500
    print(f"[{start}] layout + reference best move OK on {len(rows)} rows ({n_plus} positions with a best move)")

    # 4: step == features
    for b in list(range(12)) + [48, 49, 56]:
        toks, ep = rows[b]["toks"], rows[b]["ep"]
        L = len(toks)
        for k in (0, 3, ep + 1, ep + 4, ep + 6, ep + 9, L - 1):
            k = min(k, L - 1)
            state = code.init_state(tokens[b:b + 1, :k], torch.ones(1, k, dtype=torch.long), conn[b:b + 1], end_pos[b:b + 1])
            for p in range(k, L):
                f, state = code.step(state, tokens[b:b + 1, p])
                assert torch.equal(f[0], feats[b, p]), (start, b, k, p)
    print(f"[{start}] step == features OK")

# 5: injector
code = make_code("compass", N, start="origin_end", id_to_coord=id_to_coord)
inj = GraftInjector(code, 256, norm_match=code.expected_sq_norm())
assert inj.W.shape == (4, 256)
assert torch.allclose(inj.W.norm(dim=-1), torch.ones(4), atol=1e-5), "directions are not unit length"
delta = inj.delta(code.features(tokens, mask, conn, end_pos))
active = delta.norm(dim=-1)[delta.norm(dim=-1) > 0]
print(f"injected norm: mean {active.mean():.2f} (edge graft: {(2 * N * N) ** 0.5:.2f}), gain {float(inj.gain):.3f}")
assert abs(float(active.mean()) - (2 * N * N) ** 0.5) < 2.0

# 6: meta round trip
again = make_code("compass", N, start="origin_end", **code.meta())
assert torch.equal(again.features(tokens, mask, conn, end_pos), code.features(tokens, mask, conn, end_pos))
print("meta round trip OK\nALL COMPASS TESTS PASSED")
