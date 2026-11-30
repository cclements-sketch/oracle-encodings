#!/usr/bin/env python3
"""Checks for the best-move graft with the adjacency list hidden (maze/core/codes_compassdummy.py).

The code is `compass` on the `dummy` data variant, so this file checks the two
together: synthetic mazes as in test_compass.py, their adjacency list blanked
with the trainer's own transform (maze/core/data.py: dummy_adjacency).
  1. registration: "compassdummy" is a CompassCode with dummy_data = True (the
     flag train.py reads through code_dummy_data; `compass` does not have it)
     and compass's start rules (adjlist_end by default, origin_end)
  2. the dummy transform: tokens 1 .. end_pos - 1 become `;`, nothing else moves
  3. features on the blanked sequence, for both start rules: bit-identical to
     what `compass` writes on the intact sequence (the compass graft never
     touches the adjacency list); silent before the goal token and on padding;
     afterwards equal to a plain-Python reference (+1 on the best move, -1 on
     the other three, all -1 on the goal or when it cannot be reached)
  4. the graft alone gives the route: from the origin, stepping in the +1
     direction walks the true solution and stops (all -1) on the goal
  5. step == features on blanked prompts, token by token
  6. injector: the same directions and gain as compass for the same seed; the
     checkpoint says "compassdummy" and loads back as this code
  7. meta round trip through make_code

  python maze/core/tests/test_compassdummy.py
"""

import pathlib as _pl
import sys as _sys

_sys.path.insert(0, str(next(
    p for p in _pl.Path(__file__).resolve().parents
    if (p / "maze" / "core").is_dir()
)))

import random  # noqa: E402
import tempfile  # noqa: E402
from collections import deque  # noqa: E402

import torch  # noqa: E402

from maze.core.codes_compass import STEPS, CompassCode  # noqa: E402
from maze.core.codes_compassdummy import CompassDummyCode  # noqa: E402
from maze.core.data import dummy_adjacency  # noqa: E402
from maze.core.graft import (  # noqa: E402
    ADJLIST_END, ADJLIST_START, ORIGIN_END, ORIGIN_START, PATH_START, TARGET_END, TARGET_START,
    GraftInjector, code_dummy_data, default_start, load_injector, make_code,
)

N = 6
PATH_END, CONNECTOR, PAD, SEMI, COORD0 = 7, 8, 9, 10, 20   # ids outside the special tokens 1..6
CELLS = [(r, c) for r in range(N) for c in range(N)]
id_to_coord = {COORD0 + r * N + c: (r, c) for r, c in CELLS}
tok_of = {rc: i for i, rc in id_to_coord.items()}
rnd = random.Random(0)


# ---- plain-Python mazes (as in test_compass.py) --------------------------------------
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
    """-> dict for one token stream, with a real adjacency list (every open edge once,
    shuffled, as `a <--> b ;`).  solve=True: the path is the true shortest path
    origin -> goal; otherwise random cells (what a model that has left the solution would emit)."""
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
    adj = [ADJLIST_START]
    undirected = sorted({tuple(sorted(e)) for e in edges})
    for a, b in rnd.sample(undirected, len(undirected)):
        a, b = rnd.sample([a, b], 2)
        adj += [tok_of[a], CONNECTOR, tok_of[b], SEMI]
    toks = adj + [ADJLIST_END, ORIGIN_START, tok_of[origin], ORIGIN_END,
                  TARGET_START, tok_of[goal], TARGET_END, PATH_START] + [tok_of[p] for p in path] + [PATH_END]
    return dict(toks=toks, ep=len(adj), origin=origin, goal=goal, path=path, edges=edges, dist=dist, solve=solve)


# 1: registration
code = make_code("compassdummy", N, id_to_coord=id_to_coord)
ref = make_code("compass", N, id_to_coord=id_to_coord)             # the code this one must agree with
assert type(code) is CompassDummyCode and isinstance(code, CompassCode) and type(ref) is CompassCode
assert code.name == "compassdummy" and code.n_features == 4 and code.dynamic
assert code.dummy_data is True and ref.dummy_data is False
assert code_dummy_data("compassdummy")
for other in ("compass", "solpath", "edge", "ego", "manhattan", "vertex", "axdeg", "onion-checker", "no-such-code"):
    assert not code_dummy_data(other), other
assert code.start == "adjlist_end" == default_start("compassdummy") == default_start("compass")
assert CompassDummyCode.start_rules == CompassCode.start_rules == ("adjlist_end", "origin_end")
try:
    make_code("compassdummy", N, start="adjlist_start", id_to_coord=id_to_coord)
except AssertionError:
    pass
else:
    raise AssertionError("compassdummy accepted start=adjlist_start")
print("registration OK: compass's code and start rules, dummy_data = True")

# 2: the trainer's dummy transform on every row
rows = [make_row(tree_maze(), solve=(i % 2 == 0)) for i in range(48)]
rows += [make_row(open_maze(), solve=(i % 2 == 0)) for i in range(8)]      # loops: ties
rows += [make_row(set(), solve=False) for _ in range(8)]                  # every wall up: empty adjacency list
P = max(len(r["toks"]) for r in rows)
for r in rows:
    blank = dummy_adjacency(torch.tensor(r["toks"]), r["ep"], SEMI).tolist()
    ep = r["ep"]
    assert blank[0] == ADJLIST_START and blank[1:ep] == [SEMI] * (ep - 1) and blank[ep:] == r["toks"][ep:]
    assert not any(t in id_to_coord for t in blank[:ep + 1]), "a coordinate token survived in the adjacency list"
    r["blank"] = blank


def batch(key):
    return torch.tensor([r[key] + [PAD] * (P - len(r[key])) for r in rows])


tokens, blanked = batch("toks"), batch("blank")
assert not torch.equal(tokens, blanked)
mask = torch.tensor([[1] * len(r["toks"]) + [0] * (P - len(r["toks"])) for r in rows])
end_pos = torch.tensor([r["ep"] for r in rows])
conn = torch.tensor([conn_of(r["edges"]) for r in rows], dtype=torch.bool)
print(f"dummy transform OK on {len(rows)} rows (adjacency list -> `;`, the rest untouched)")

for start in ("adjlist_end", "origin_end"):
    code = make_code("compassdummy", N, start=start, id_to_coord=id_to_coord)
    ref = make_code("compass", N, start=start, id_to_coord=id_to_coord)

    # 3: features on the blanked sequence
    feats = code.features(blanked, mask, conn, end_pos)
    assert feats.shape == (len(rows), P, 4)
    assert torch.equal(feats, ref.features(tokens, mask, conn, end_pos)), "differs from compass on the intact sequence"
    assert torch.equal(feats, code.features(tokens, mask, conn, end_pos)), "the code reads the adjacency list"
    n_plus = n_walked = 0
    for b, r in enumerate(rows):
        toks, ep = r["blank"], r["ep"]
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
        # 4: the graft alone gives the route
        if r["solve"]:
            assert visited[0][1] == r["origin"]
            for (p, a), (_, nxt) in zip(visited, visited[1:]):
                k = int(feats[b, p].argmax())
                assert float(feats[b, p, k]) == 1.0 and (a[0] + STEPS[k][0], a[1] + STEPS[k][1]) == nxt, (start, b, p)
            assert visited[-1][1] == r["goal"] and float(feats[b, visited[-1][0]].max()) == -1.0, "goal cell should be all -1"
            n_walked += 1
    assert n_plus > 500 and n_walked >= 24
    print(f"[{start}] features OK: identical to compass on the intact sequence; reference best move on "
          f"{len(rows)} blanked rows ({n_plus} positions with a best move); +1 walks the solution on {n_walked} rows")

    # 5: step == features on blanked prompts
    for b in list(range(12)) + [48, 49, 56]:
        toks, ep = rows[b]["blank"], rows[b]["ep"]
        L = len(toks)
        for k in (0, 3, ep + 1, ep + 4, ep + 6, ep + 8, ep + 9, L - 1):   # ep + 8 = a prompt that ends on <PATH_START>
            k = min(k, L - 1)
            state = code.init_state(blanked[b:b + 1, :k], torch.ones(1, k, dtype=torch.long), conn[b:b + 1], end_pos[b:b + 1])
            for p in range(k, L):
                f, state = code.step(state, blanked[b:b + 1, p])
                assert torch.equal(f[0], feats[b, p]), (start, b, k, p)
    print(f"[{start}] step == features OK on blanked prompts")

# 6: injector and checkpoint
code = make_code("compassdummy", N, id_to_coord=id_to_coord)
ref = make_code("compass", N, id_to_coord=id_to_coord)
feats = code.features(blanked, mask, conn, end_pos)
inj = GraftInjector(code, 256, norm_match=code.expected_sq_norm())
inj_ref = GraftInjector(ref, 256, norm_match=ref.expected_sq_norm())
assert inj.W.shape == (4, 256) and torch.allclose(inj.W.norm(dim=-1), torch.ones(4), atol=1e-5), "directions are not unit length"
assert torch.equal(inj.W, inj_ref.W) and float(inj.gain) == float(inj_ref.gain), "not compass's directions / gain"
delta = inj.delta(feats)
assert torch.equal(delta, inj_ref.delta(ref.features(tokens, mask, conn, end_pos))), "injected vectors differ from compass's"
for b, r in enumerate(rows):
    assert float(delta[b, :r["ep"] + 1].abs().sum()) == 0, "something is injected up to <ADJLIST_END>"
ckpt = inj.state_for_ckpt()
assert ckpt["code"] == "compassdummy" and ckpt["start"] == "adjlist_end"
with tempfile.TemporaryDirectory() as tmp:
    torch.save({**ckpt, "dummy_data": True}, f"{tmp}/injector.final.pt")     # train.py adds dummy_data (ckpt_meta)
    back = load_injector(f"{tmp}/injector.final.pt")
assert type(back.code) is CompassDummyCode and back.code.start == "adjlist_end" and back.code.dummy_data
assert torch.equal(back.code.features(blanked, mask, conn, end_pos), feats) and torch.equal(back.W, inj.W)
print("injector OK: compass's directions and gain; checkpoint round trip keeps the code name")

# 7: meta round trip
again = make_code("compassdummy", N, **code.meta())
assert type(again) is CompassDummyCode and torch.equal(again.features(blanked, mask, conn, end_pos), feats)
print("meta round trip OK\nALL COMPASSDUMMY TESTS PASSED")
