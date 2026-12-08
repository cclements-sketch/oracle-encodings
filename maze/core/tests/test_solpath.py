#!/usr/bin/env python3
"""Checks for the solution-path graft code (maze/core/codes_solpath.py).

Synthetic random tree mazes and token streams (no dataset needed), so this runs
in seconds:
  1. layout: 17 features; every coordinate token (adjacency list, origin,
     target, path) carries the rotation features of its step and +1 if its cell
     is on the solution, zeros and -1 if not; every other token and padding 0.
     The solution is recomputed in plain Python.
  1b. timing: the code's start rule is adjlist_start without being asked for,
     the two other rules are rejected (and adjlist_start is rejected by the
     other codes), and a checkpoint loads with adjlist_start whatever it says
  2. step == features, token by token, from prefixes that contain the origin
     and target; a prefix without them gives a silent graft
  3. edited mazes: an extra connection (several shortest paths) and a cut
     solution (target unreachable)
  4. GraftInjector: perpendicular unit directions, injected norms, and the
     rotation property (one fixed rotation R takes step k to step k + 1)
  5. meta round trip through make_code

  python maze/core/tests/test_solpath.py
"""

import pathlib as _pl
import sys as _sys

_sys.path.insert(0, str(next(
    p for p in _pl.Path(__file__).resolve().parents
    if (p / "maze" / "core").is_dir()
)))

import math  # noqa: E402
import random  # noqa: E402
import tempfile  # noqa: E402

import torch  # noqa: E402

from maze.core.codes_solpath import SolPathCode  # noqa: E402
from maze.core.graft import (  # noqa: E402
    ADJLIST_END, ADJLIST_START, ORIGIN_END, ORIGIN_START, PATH_START, TARGET_END, TARGET_START,
    GraftInjector, default_start, load_injector, make_code, start_positions,
)

N = 6
NN = N * N
M = 8                                                  # rotation planes
F = 2 * M + 1
PATH_END, CONNECTOR, PAD, SEMI, COORD0 = 7, 8, 9, 10, 20   # ids outside the special tokens 1..6
id_to_coord = {COORD0 + r * N + c: (r, c) for r in range(N) for c in range(N)}
tok_of = {rc: i for i, rc in id_to_coord.items()}
CELLS = [(r, c) for r in range(N) for c in range(N)]
THETA = [2 * math.pi / 2.5 * 28.8 ** (-j / 7) for j in range(M)]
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


def want_row(steps, cell):
    """Reference feature row of a coordinate token."""
    if cell not in steps:
        return torch.tensor([0.0] * (2 * M) + [-1.0])
    k = steps[cell]
    return torch.tensor([math.cos(k * t) / math.sqrt(M) for t in THETA]
                        + [math.sin(k * t) / math.sqrt(M) for t in THETA] + [1.0])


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
            if tok in id_to_coord:
                cell = id_to_coord[tok]
                assert torch.allclose(feats[b, p], want_row(steps, cell), atol=1e-6), (label, b, p, cell)
                n_on, n_off = n_on + (cell in steps), n_off + (cell not in steps)
            else:
                assert float(feats[b, p].abs().sum()) == 0, (label, b, p, "not silent on a non-coordinate token")
    print(f"[{label}] reference solution OK on {len(rows)} rows ({n_on} on-path, {n_off} off-path coordinate tokens)")
    return tokens, mask, conn, end_pos, feats


code = make_code("solpath", N, id_to_coord=id_to_coord)
assert isinstance(code, SolPathCode) and code.n_features == F == 17
assert all(abs(a - b) < 1e-12 for a, b in zip(code.theta, THETA)), code.theta

# 1: layout + reference solution, true paths and wandering paths
rows = [make_row(wander=(i % 4 == 3)) for i in range(64)]
tokens, mask, conn, end_pos, feats = check_rows(code, rows, lambda r: r["edges"], "tree mazes")
for b, r in enumerate(rows):                           # the k-th path token of a true path is step k
    if b % 4 != 3:
        first = r["end_pos"] + 8                       # ADJLIST_END .. PATH_START is 8 tokens
        for k in range(len(r["toks"]) - 1 - first):
            assert torch.allclose(feats[b, first + k], want_row({0: k}, 0), atol=1e-6), (b, k)

# 1b: timing -- one start rule, adjlist_start, used without being asked for
assert code.start == "adjlist_start" and SolPathCode.start_rules == ("adjlist_start",)
assert default_start("solpath") == "adjlist_start" and default_start("ego") == "adjlist_end"
assert make_code("solpath", N, start="adjlist_start", id_to_coord=id_to_coord).start == "adjlist_start"
for name, bad in (("solpath", "adjlist_end"), ("solpath", "origin_end"),
                  ("ego", "adjlist_start"), ("manhattan", "adjlist_start"), ("compass", "adjlist_start")):
    try:
        make_code(name, N, start=bad, id_to_coord=id_to_coord)
    except AssertionError:
        continue
    raise AssertionError(f"{name} accepted start={bad}")
assert bool((tokens[:, 0] == ADJLIST_START).all())     # the start token is position 0 ...
assert torch.equal(start_positions(tokens, end_pos, "adjlist_start"), torch.zeros_like(end_pos))
for b, r in enumerate(rows):                           # ... so the adjacency list is marked
    assert float(feats[b, 1:r["end_pos"]].abs().sum()) > 0, "the adjacency list is not marked"
for b in range(8):                                     # an empty prefix has not seen the start token; its first token is it
    state = code.init_state(tokens[b:b + 1, :0], torch.ones(1, 0, dtype=torch.long), conn[b:b + 1], end_pos[b:b + 1])
    assert not bool(state["active"].any()), b
    _, state = code.step(state, tokens[b:b + 1, 0])
    assert bool(state["active"].all()), b
ckpt = GraftInjector(code, 64, norm_match=code.expected_sq_norm()).state_for_ckpt()
assert ckpt["start"] == "adjlist_start"
for saved in ("adjlist_start", "adjlist_end", "origin_end"):   # the last two: files from before this code followed `start`
    with tempfile.TemporaryDirectory() as tmp:
        torch.save(dict(ckpt, start=saved), f"{tmp}/injector.final.pt")
        back = load_injector(f"{tmp}/injector.final.pt")
    assert back.code.start == "adjlist_start" and torch.equal(back.code.features(tokens, mask, conn, end_pos), feats), saved
print("timing OK: adjlist_start only")

# 2: step == features from prefixes that contain the origin and target tokens
for b, r in enumerate(rows[:16]):
    L, ep = len(r["toks"]), r["end_pos"]
    for k in (ep + 6, ep + 7, ep + 8, ep + 9, L - 1):   # target token is at ep + 5
        k = min(k, L - 1)
        state = code.init_state(tokens[b:b + 1, :k], torch.ones(1, k, dtype=torch.long), conn[b:b + 1], end_pos[b:b + 1])
        for p in range(k, L):
            f, state = code.step(state, tokens[b:b + 1, p])
            assert torch.equal(f[0], feats[b, p]), (b, k, p)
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
    """Remove the first connection of the solution (target unreachable); None if origin == goal."""
    steps = solution_steps(r["edges"], r["origin"], r["goal"])
    path = sorted(steps, key=steps.get)
    return r["edges"] - {frozenset(path[:2])} if len(path) > 1 else r["edges"]


check_rows(code, rows, with_extra_edge, "extra connection")
*_, cut = check_rows(code, rows, with_cut_solution, "cut solution")
for b, r in enumerate(rows):
    if r["origin"] != r["goal"]:
        coord = torch.tensor([t in id_to_coord for t in r["toks"]])
        assert bool((cut[b, :len(r["toks"])][coord][:, -1] == -1).all()), "unreachable target: every cell is off the path"

# 4: injector
inj = GraftInjector(code, 256, norm_match=code.expected_sq_norm())
W = inj.W.detach()
assert W.shape == (F, 256)
assert torch.allclose(W @ W.t(), torch.eye(F), atol=1e-5), "directions are not perpendicular unit vectors"
delta = inj.delta(feats)
norms = delta.norm(dim=-1)
on, off = feats[..., -1] > 0, feats[..., -1] < 0
assert torch.allclose(norms[on], torch.full_like(norms[on], (2 * NN) ** 0.5), atol=1e-3)
assert torch.allclose(norms[off], torch.full_like(norms[off], NN ** 0.5), atol=1e-3)
assert float(norms[~on & ~off].abs().sum()) == 0
print(f"injected norm: on-path {float(norms[on].mean()):.2f} (edge graft: {(2 * NN) ** 0.5:.2f}), "
      f"off-path {float(norms[off].mean()):.2f}, gain {float(inj.gain):.3f}")
# the vector of step k, without the membership direction
steps_vec = code._rot @ W[:2 * M]                                     # [n^2, 256]
u = W[2 * M]
assert float((steps_vec @ u).abs().max()) < 1e-5, "membership direction overlaps the rotation planes"
assert torch.allclose(steps_vec.norm(dim=-1), torch.ones(NN), atol=1e-5)
# one fixed rotation R (plane j turned by theta_j) takes step k to step k + 1
cos, sin = torch.tensor([math.cos(t) for t in THETA]), torch.tensor([math.sin(t) for t in THETA])
A, B = W[:M], W[M:2 * M]                                              # the two axes of each plane
R = torch.eye(256) + A.t() @ ((cos - 1)[:, None] * A + sin[:, None] * B) + B.t() @ ((cos - 1)[:, None] * B - sin[:, None] * A)
assert torch.allclose(R @ R.t(), torch.eye(256), atol=1e-4), "R is not a rotation"
assert torch.allclose(steps_vec[:-1] @ R, steps_vec[1:], atol=1e-4), "R does not advance the step"
assert torch.allclose(u @ R, u, atol=1e-5), "R moves the membership direction"
gram = steps_vec @ steps_vec.t()
print(f"rotation OK: cos(step k, step k+1) = {float(gram[0, 1]):.3f}, "
      f"largest similarity between two different steps = {float((gram - torch.eye(NN)).max()):.3f}")
assert abs(float(gram[0, 1]) - 0.562) < 0.01 and float((gram - torch.eye(NN)).max()) < 0.6

# 5: meta round trip (default and non-default rotation)
again = make_code("solpath", N, **code.meta())
assert torch.equal(again.features(tokens, mask, conn, end_pos), feats)
odd = make_code("solpath", N, id_to_coord=id_to_coord, n_planes=4, lam_min=3.0, lam_max=40.0)
odd2 = make_code("solpath", N, **odd.meta())
assert odd.n_features == 9 and torch.equal(odd2.features(tokens, mask, conn, end_pos), odd.features(tokens, mask, conn, end_pos))
print("meta round trip OK")

# 6: step offset (evaluation only): every rotated vector turned 3 extra steps, nothing else changed
shifted = make_code("solpath", N, **code.meta())
assert shifted.step_offset == 0 and shifted.supports_step_offset
shifted.step_offset = 3
fs = shifted.features(tokens, mask, conn, end_pos)
assert fs.shape == feats.shape and torch.equal(fs[..., -1], feats[..., -1]), "the offset changed the membership feature"
on_path = feats[..., -1] > 0
assert float(fs[..., :2 * M][~on_path].abs().sum()) == 0, "the offset wrote a step vector off the path"
v0, v3 = feats[..., :2 * M][on_path] @ W[:2 * M], fs[..., :2 * M][on_path] @ W[:2 * M]
assert not torch.allclose(v0, v3, atol=1e-2)
assert torch.allclose(v0 @ R @ R @ R, v3, atol=1e-3), "offset 3 is not three turns of R"
assert "step_offset" not in shifted.meta(), "the offset must not reach a checkpoint"
shifted.step_offset = 0
assert torch.equal(shifted.features(tokens, mask, conn, end_pos), feats), "offset 0 is not the plain code"
assert not make_code("solmem", N, id_to_coord=id_to_coord).supports_step_offset
print("step offset OK\nALL SOLPATH TESTS PASSED")
