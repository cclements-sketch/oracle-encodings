#!/usr/bin/env python3
"""Checks for the solution-membership graft code (maze/core/codes_solmem.py).

The same checks as test_solpath.py (same synthetic tree mazes and token
streams, no dataset needed), with the rotated step vector left out:
  1. layout: 1 feature; every coordinate token (adjacency list, origin,
     target, path) carries +1 if its cell is on the solution and -1 if not;
     every other token and padding 0.  The solution is recomputed in plain
     Python.  The feature equals solpath's membership feature.
  1b. timing: adjlist_start without being asked for, the other rules rejected,
     and a checkpoint loads with adjlist_start whatever it says
  2. step == features, token by token, from prefixes that contain the origin
     and target; a prefix without them gives a silent graft
  3. edited mazes: an extra connection (several shortest paths) and a cut
     solution (target unreachable)
  4. GraftInjector: one unit direction, added on the path and subtracted off
     it, at the edge graft's size on every coordinate token
  5. meta round trip through make_code

  python maze/core/tests/test_solmem.py
"""

import pathlib as _pl
import sys as _sys

_sys.path.insert(0, str(next(
    p for p in _pl.Path(__file__).resolve().parents
    if (p / "maze" / "core").is_dir()
)))

import random  # noqa: E402
import tempfile  # noqa: E402

import torch  # noqa: E402

from maze.core.codes_solmem import SolMemCode  # noqa: E402
from maze.core.graft import (  # noqa: E402
    ADJLIST_END, ADJLIST_START, ORIGIN_END, ORIGIN_START, PATH_START, TARGET_END, TARGET_START,
    GraftInjector, default_start, load_injector, make_code, start_positions,
)

N = 6
NN = N * N
F = 1
PATH_END, CONNECTOR, PAD, SEMI, COORD0 = 7, 8, 9, 10, 20   # ids outside the special tokens 1..6
id_to_coord = {COORD0 + r * N + c: (r, c) for r in range(N) for c in range(N)}
tok_of = {rc: i for i, rc in id_to_coord.items()}
CELLS = [(r, c) for r in range(N) for c in range(N)]
rnd = random.Random(0)


def random_tree():
    """Depth-first spanning tree of the grid -> set of frozenset({cell, cell}) edges."""
    seen, edges, stack = {(0, 0)}, set(), [(0, 0)]
    while stack:
        r, c = stack[-1]
        nbrs = [(r + dr, c + dc) for dr, dc in ((1, 0), (-1, 0), (0, 1), (0, -1))
                if 0 <= r + dr < N and 0 <= c + dc < N and (r + dr, c + dc) not in seen]
        if not nbrs:
            stack.pop()
            continue
        nxt = rnd.choice(nbrs)
        seen.add(nxt)
        edges.add(frozenset({(r, c), nxt}))
        stack.append(nxt)
    return edges


def conn_of(edges):
    """-> list of 2n^2 bools in the repo's layout (r*n + c = down, n^2 + r*n + c = right)."""
    conn = [False] * (2 * NN)
    for e in edges:
        (r1, c1), (r2, c2) = sorted(e)
        conn[(r1 * N + c1) if c1 == c2 else (NN + r1 * N + c1)] = True
    return conn


def bfs(edges, src):
    """-> {cell: steps from src} for the reachable cells."""
    nbr = {x: [] for x in CELLS}
    for e in edges:
        a, b = tuple(e)
        nbr[a].append(b)
        nbr[b].append(a)
    dist, queue = {src: 0}, [src]
    for x in queue:
        for y in nbr[x]:
            if y not in dist:
                dist[y] = dist[x] + 1
                queue.append(y)
    return dist


def solution_steps(edges, origin, goal):
    """-> {cell: step} for every cell on a shortest origin -> goal path ({} if unreachable)."""
    d_o, d_g = bfs(edges, origin), bfs(edges, goal)
    if goal not in d_o:
        return {}
    return {x: d_o[x] for x in CELLS if x in d_o and x in d_g and d_o[x] + d_g[x] == d_o[goal]}


def make_row(wander: bool):
    """-> dict(toks, end_pos, edges, origin, goal).  wander=True replaces the true
    path by random cells (what a model that has left the solution would emit)."""
    edges = random_tree()
    origin, goal = rnd.choice(CELLS), rnd.choice(CELLS)
    steps = solution_steps(edges, origin, goal)
    path = sorted(steps, key=steps.get)                # a tree: one cell per step
    assert path[0] == origin and path[-1] == goal and len(path) == steps[goal] + 1
    if wander:
        path = [origin] + [rnd.choice(CELLS) for _ in range(rnd.randint(1, 12))]
    adj = [ADJLIST_START]
    for e in rnd.sample(sorted(edges, key=sorted), len(edges)):
        a, b = rnd.sample(sorted(e), 2)
        adj += [tok_of[a], CONNECTOR, tok_of[b], SEMI]
    toks = adj + [ADJLIST_END, ORIGIN_START, tok_of[origin], ORIGIN_END,
                  TARGET_START, tok_of[goal], TARGET_END, PATH_START] + [tok_of[p] for p in path] + [PATH_END]
    return dict(toks=toks, end_pos=len(adj), edges=edges, origin=origin, goal=goal)


def check_rows(code, rows, edges_of, label):
    P = max(len(r["toks"]) for r in rows)
    tokens = torch.tensor([r["toks"] + [PAD] * (P - len(r["toks"])) for r in rows])
    mask = torch.tensor([[1] * len(r["toks"]) + [0] * (P - len(r["toks"])) for r in rows])
    end_pos = torch.tensor([r["end_pos"] for r in rows])
    conn = torch.tensor([conn_of(edges_of(r)) for r in rows])
    feats = code.features(tokens, mask, conn, end_pos)
    assert feats.shape == (len(rows), P, F)
    n_on = n_off = 0
    for b, r in enumerate(rows):
        steps = solution_steps(edges_of(r), r["origin"], r["goal"])
        for p in range(P):
            tok = r["toks"][p] if p < len(r["toks"]) else PAD
            want = 0.0 if tok not in id_to_coord else (1.0 if id_to_coord[tok] in steps else -1.0)
            assert float(feats[b, p, 0]) == want, (label, b, p, tok, float(feats[b, p, 0]), want)
            if tok in id_to_coord:
                n_on, n_off = n_on + (want > 0), n_off + (want < 0)
    print(f"[{label}] reference solution OK on {len(rows)} rows ({n_on} on-path, {n_off} off-path coordinate tokens)")
    return tokens, mask, conn, end_pos, feats


code = make_code("solmem", N, id_to_coord=id_to_coord)
assert isinstance(code, SolMemCode) and code.n_features == F == 1 and code.expected_sq_norm() == 1.0

# 1: layout + reference solution, true paths and wandering paths
rows = [make_row(wander=(i % 4 == 3)) for i in range(64)]
tokens, mask, conn, end_pos, feats = check_rows(code, rows, lambda r: r["edges"], "tree mazes")
for b, r in enumerate(rows):                           # every token of a true path is on the solution
    if b % 4 != 3:
        first = r["end_pos"] + 8                       # ADJLIST_END .. PATH_START is 8 tokens
        assert bool((feats[b, first:len(r["toks"]) - 1, 0] == 1).all()), b
    assert float(feats[b, r["end_pos"] + 2, 0]) == 1 and float(feats[b, r["end_pos"] + 5, 0]) == 1, "origin and target are on the solution"
solpath = make_code("solpath", N, id_to_coord=id_to_coord)   # the same feature as solpath's membership feature
assert torch.equal(solpath.features(tokens, mask, conn, end_pos)[..., -1:], feats)

# 1b: timing -- one start rule, adjlist_start, used without being asked for
assert code.start == "adjlist_start" and SolMemCode.start_rules == ("adjlist_start",)
assert default_start("solmem") == "adjlist_start"
assert make_code("solmem", N, start="adjlist_start", id_to_coord=id_to_coord).start == "adjlist_start"
for bad in ("adjlist_end", "origin_end"):
    try:
        make_code("solmem", N, start=bad, id_to_coord=id_to_coord)
    except AssertionError:
        continue
    raise AssertionError(f"solmem accepted start={bad}")
assert bool((tokens[:, 0] == ADJLIST_START).all())     # the start token is position 0 ...
assert torch.equal(start_positions(tokens, end_pos, "adjlist_start"), torch.zeros_like(end_pos))
for b, r in enumerate(rows):                           # ... so the adjacency list is marked: every coordinate token of it
    coord = torch.tensor([t in id_to_coord for t in r["toks"][:r["end_pos"]]])
    assert bool((feats[b, :r["end_pos"], 0][coord].abs() == 1).all()), "the adjacency list is not marked"
for b in range(8):                                     # an empty prefix has not seen the start token; its first token is it
    state = code.init_state(tokens[b:b + 1, :0], torch.ones(1, 0, dtype=torch.long), conn[b:b + 1], end_pos[b:b + 1])
    assert not bool(state["active"].any()), b
    _, state = code.step(state, tokens[b:b + 1, 0])
    assert bool(state["active"].all()), b
ckpt = GraftInjector(code, 64, norm_match=code.expected_sq_norm()).state_for_ckpt()
assert ckpt["start"] == "adjlist_start" and ckpt["code"] == "solmem"
for saved in ("adjlist_start", "adjlist_end"):         # a single-rule code loads with its rule whatever the file says
    with tempfile.TemporaryDirectory() as tmp:
        torch.save(dict(ckpt, start=saved), f"{tmp}/injector.final.pt")
        back = load_injector(f"{tmp}/injector.final.pt")
    assert isinstance(back.code, SolMemCode) and back.code.start == "adjlist_start", saved
    assert torch.equal(back.code.features(tokens, mask, conn, end_pos), feats), saved
print("timing OK: adjlist_start only")

# 2: step == features from prefixes that contain the origin and target tokens
for b, r in enumerate(rows[:16]):
    L, ep = len(r["toks"]), r["end_pos"]
    for k in (ep + 6, ep + 7, ep + 8, ep + 9, L - 1):   # target token is at ep + 5
        k = min(k, L - 1)
        state = code.init_state(tokens[b:b + 1, :k], torch.ones(1, k, dtype=torch.long), conn[b:b + 1], end_pos[b:b + 1])
        for p in range(k, L):
            f, state = code.step(state, tokens[b:b + 1, p])
            assert f.shape == (1, F) and torch.equal(f[0], feats[b, p]), (b, k, p)
    for k in (0, 3, ep + 1, ep + 5):                    # no target token yet: silent
        state = code.init_state(tokens[b:b + 1, :k], torch.ones(1, k, dtype=torch.long), conn[b:b + 1], end_pos[b:b + 1])
        f, state = code.step(state, tokens[b:b + 1, L - 2])
        assert float(f.abs().sum()) == 0, (b, k)
    part = code.features(tokens[b:b + 1, :ep + 4], mask[b:b + 1, :ep + 4], conn[b:b + 1], end_pos[b:b + 1])
    assert float(part.abs().sum()) == 0, "a row without a target token must be silent"
print("step == features OK (and silent without the origin/target)")

# 3: edited mazes
def with_extra_edge(r):
    """Add one connection that is not in the tree (creates a cycle)."""
    missing = [frozenset({(a, b), (a + dr, b + dc)}) for a, b in CELLS for dr, dc in ((1, 0), (0, 1))
               if a + dr < N and b + dc < N and frozenset({(a, b), (a + dr, b + dc)}) not in r["edges"]]
    return r["edges"] | {missing[len(r["toks"]) % len(missing)]}


def with_cut_solution(r):
    """Remove the first connection of the solution (target unreachable); unchanged if origin == goal."""
    steps = solution_steps(r["edges"], r["origin"], r["goal"])
    path = sorted(steps, key=steps.get)
    return r["edges"] - {frozenset(path[:2])} if len(path) > 1 else r["edges"]


check_rows(code, rows, with_extra_edge, "extra connection")
*_, cut = check_rows(code, rows, with_cut_solution, "cut solution")
for b, r in enumerate(rows):
    if r["origin"] != r["goal"]:
        coord = torch.tensor([t in id_to_coord for t in r["toks"]])
        assert bool((cut[b, :len(r["toks"])][coord][:, 0] == -1).all()), "unreachable target: every cell is off the path"

# 4: injector
inj = GraftInjector(code, 256, norm_match=code.expected_sq_norm())
W = inj.W.detach()
assert W.shape == (F, 256) and abs(float(W[0].norm()) - 1) < 1e-5, "the direction is not a unit vector"
gain = (2 * NN) ** 0.5                                                # sqrt(2 n^2 / expected_sq_norm)
assert abs(float(inj.gain) - gain) < 1e-4
delta = inj.delta(feats)
on, off = feats[..., 0] > 0, feats[..., 0] < 0
assert bool(on.any()) and bool(off.any())
assert torch.allclose(delta[on], (gain * W[0]).expand_as(delta[on]), atol=1e-4), "on the path: + u"
assert torch.allclose(delta[off], (-gain * W[0]).expand_as(delta[off]), atol=1e-4), "off the path: - u"
assert float(delta[~on & ~off].abs().sum()) == 0
norms = delta.norm(dim=-1)
assert torch.allclose(norms[on | off], torch.full_like(norms[on | off], gain), atol=1e-3)   # the edge graft's size
print(f"injected norm: {gain:.2f} on every coordinate token (edge graft), +u on the path, -u off it")

# 5: meta round trip
again = make_code("solmem", N, **code.meta())
assert isinstance(again, SolMemCode) and again.meta() == code.meta()
assert torch.equal(again.features(tokens, mask, conn, end_pos), feats)
print("meta round trip OK\nALL SOLMEM TESTS PASSED")
