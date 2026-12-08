"""Solution-path ("solpath") graft code: which cells are on the solution, and in what order.

Unlike the wall codes this one hands the model the ANSWER.  It marks every
coordinate token of the sequence -- in the adjacency list, the origin, the
target and the path -- with a vector that says whether that token's cell is on
the solution path and, if it is, which step of the path it is.

What is injected at a coordinate token whose cell is c
    c is step k of the solution (k = 0 at the origin)   R^k v  +  u
    c is not on the solution                                   -  u
    every other token (<-->, ;, the special tokens), padding   0
`v` and `u` are two fixed directions in the residual stream; `R` is a fixed
rotation, so R^k v is v rotated k times.  u says "on the path" (+) or "not on
the path" (-); the rotation says "step k".

The rotation (RoPE's scheme, re-tuned for paths of at most n^2 steps)
    R turns m = n_planes mutually perpendicular 2D planes, plane j by the angle
        theta_j = (2 pi / lam_min) * (lam_max / lam_min) ** (-j / (m - 1))
    per step, j = 0 .. m-1.  Plane j comes back to its start every 2 pi / theta_j
    steps (its wavelength), from lam_min (fastest plane) to lam_max (slowest),
    geometrically spaced.  Defaults: m = 8, lam_min = 2.5, lam_max = 2 n^2 (72 at
    n = 6), i.e.  theta_j = (2 pi / 2.5) * 28.8 ** (-j / 7):  wavelengths 2.5, 4.0,
    6.5, 10.6, 17.1, 27.6, 44.6, 72 steps.  (RoPE itself uses 10000 ** (-j / m):
    wavelengths 6.3 .. tens of thousands, nearly static over 36 steps.)
    m = 8 because an attention head of this model is 16-dimensional: its
    query/key comparison can use at most 8 planes.

Feature layout (F = 2m + 1, 17 by default)
    features[j]      = cos(k * theta_j) / sqrt(m)     j = 0 .. m-1   } 0 when the cell
    features[m + j]  = sin(k * theta_j) / sqrt(m)                    } is off the path
    features[2m]     = +1 on the path, -1 off it
GraftInjector normally gives each feature a random unit direction.  For this
code the directions must be exactly perpendicular (otherwise R is not a
rotation), so the code supplies them itself (init_directions): F orthonormal
rows of a random basis.  Rows j and m + j span plane j, row 2m is u, and
v = (rows 0 .. m-1 summed) / sqrt(m) is the step-0 vector.  The injected vector
is therefore   sum_j [cos(k theta_j) W[j] + sin(k theta_j) W[m + j]] / sqrt(m)  +/-  W[2m].

The solution path
    is recomputed from the maze: breadth-first distances from the origin cell
    and from the target cell over `conn`; a cell is on the solution iff
    dist_origin + dist_target == dist_origin(target), and its step is
    dist_origin.  The training mazes are trees (gen_dfs), so this is exactly the
    dataset's path.  Evaluations that edit `conn` get the edited maze's
    solution: if the edit creates several shortest paths, every cell on any of
    them is marked (cells at the same distance share a step); if the target
    becomes unreachable, every coordinate token is marked "off the path".
    Origin = the first coordinate token after <ADJLIST_END> outside
    <TARGET_START> ... <TARGET_END>; target = the coordinate token inside it.

Timing   `start` (graft.py) is always adjlist_start: this code has that one
    rule (`start_rules`), it is the default, so no start argument is needed, and
    make_code rejects adjlist_end and origin_end for it.  The rule is applied
    the way the other codes apply theirs: the graft is silent before the start
    token, <ADJLIST_START> (position 0), and written on every coordinate token
    from it on -- the adjacency list (the other codes are silent there), the
    origin, the target and the path.  The solution needs the origin and target,
    which come AFTER the adjacency list.  So:
      * features() reads the whole row; a row with no origin or no target token
        is silent everywhere;
      * init_state(prefix) fixes the solution from the prefix, and step() looks
        the new token's cell up in it.  step == features therefore holds only
        for prefixes that already contain the origin and target tokens (true
        for every decoder in the repo: prompts run through <PATH_START>).  A
        shorter prefix gives a silent graft.  Such a prefix also contains the
        start token, so the `active` flag of the state can only silence what
        the missing origin/target silences anyway; it is kept so the timing
        reads like the other codes'.
    On the `dummy` data variant the adjacency list holds no coordinate tokens,
    so only the origin, target and path tokens are marked.

Norm   an on-path token has squared feature norm 2 (rotation 1 + membership 1),
    an off-path coordinate token 1.  expected_sq_norm() returns 2, so the
    trainer's norm_match gives an on-path token the edge graft's size
    (sqrt(2 n^2), 8.49 at n = 6): the rotated vector and u each get norm
    sqrt(n^2) = 6.

Step offset (evaluation only)   `code.step_offset = s` (default 0; never saved in a checkpoint)
    turns every rotated vector s extra steps: step k of the solution gets R^(k+s) v instead of
    R^k v.  Membership (u), the tokens, their positions and the maze are untouched, and the vector
    of the next step is still the current one turned once.  So a model that reads the rotation
    (next cell = the one whose vector is one turn further) solves the maze as before, and a model
    that has tied each vector to a step number or a token position does not.
    maze/paper/curves/eval_ckpts.py --shift_offsets runs this test.

NOT decodable: the maze cannot be recovered from this code (like `manhattan`).
"""

from __future__ import annotations

import math

import torch

from maze.core.codes_ego import EgoCode
from maze.core.graft import START_TOKEN, TARGET_END, TARGET_START, register, start_positions


@register
class SolPathCode(EgoCode):
    """Rotated step-of-the-solution vector plus an on/off-path direction (see module docstring)."""

    name = "solpath"
    dynamic = True
    start = "adjlist_start"              # the default ...
    start_rules = ("adjlist_start",)     # ... and the only rule this code has (module docstring, "Timing")
    step_offset = 0                      # evaluation only: extra turns of every rotated vector (module docstring, "Step offset")
    supports_step_offset = True          # this code has a rotation to offset (solmem, a subclass, has none)

    def __init__(self, grid_n: int, id_to_coord, n_planes: int = 8, lam_min: float = 2.5,
                 lam_max: float | None = None):
        """id_to_coord: {token id: (r, c)} for the tokenizer's coordinate tokens, or
        a list of [id, r, c] triples (how meta() stores it).  See EgoCode.
        n_planes, lam_min, lam_max: the rotation (module docstring); lam_max
        defaults to 2 n^2."""
        super().__init__(grid_n, id_to_coord)            # coordinate lookup (cell_of)
        n = self.grid_n
        self.n_planes = m = int(n_planes)
        self.lam_min = float(lam_min)
        self.lam_max = float(2 * n * n if lam_max is None else lam_max)
        assert m >= 1 and 0 < self.lam_min <= self.lam_max
        self.n_features = 2 * m + 1
        ratio = self.lam_max / self.lam_min
        # angle per step of each plane, fastest first
        self.theta = [2 * math.pi / self.lam_min * ratio ** (-(j / (m - 1) if m > 1 else 0.0)) for j in range(m)]
        # _rot[k] = the 2m rotation features of step k, k = 0 .. n^2 - 1 (float64 trig, stored float32)
        self._rot = self._rot_rows(0)                                                             # [n^2, 2m]
        self._rot_cache: dict = {}       # device (offset 0) or (device, offset) -> the table on that device

    def _rot_rows(self, first: int) -> torch.Tensor:
        """[n^2, 2m] float32: the rotation features of steps first .. first + n^2 - 1."""
        n, m = self.grid_n, self.n_planes
        steps = torch.arange(n * n, dtype=torch.float64) + float(first)
        ang = steps[:, None] * torch.tensor(self.theta, dtype=torch.float64)[None, :]
        return (torch.cat([torch.cos(ang), torch.sin(ang)], dim=1) / math.sqrt(m)).float()

    def _rot_table(self, dev) -> torch.Tensor:
        """The table _cell_table looks steps up in, on `dev`: row k = the features of step
        k + step_offset (self._rot itself when the offset is 0)."""
        off = int(self.step_offset)
        key = dev if off == 0 else (dev, off)
        if key not in self._rot_cache:
            self._rot_cache[key] = (self._rot if off == 0 else self._rot_rows(off)).to(dev)
        return self._rot_cache[key]

    def expected_sq_norm(self) -> float:
        """Squared feature norm of an on-path token: rotation part 1 + membership 1."""
        return 2.0

    # ---- the injector's directions -----------------------------------------------
    def init_directions(self, d_model: int, generator: torch.Generator) -> torch.Tensor:
        """-> W [F, d_model] with orthonormal rows (random basis from `generator`).
        Rows j and m + j span rotation plane j; row 2m is the membership direction u."""
        assert d_model >= self.n_features, (d_model, self.n_features)
        q, _ = torch.linalg.qr(torch.randn(d_model, self.n_features, generator=generator))
        return q.t().contiguous()

    # ---- the maze's solution -------------------------------------------------------
    def _adjacency(self, conn: torch.Tensor) -> torch.Tensor:
        """conn [B, 2n^2] bool -> [B, n^2, n^2] bool, symmetric: cells i and j are connected."""
        n = self.grid_n
        nn_ = n * n
        conn = conn.bool()
        adj = torch.zeros(conn.shape[0], nn_, nn_, dtype=torch.bool, device=conn.device)
        cells = torch.arange(nn_, device=conn.device)
        up = cells[cells // n < n - 1]                    # cells with a cell below them
        left = cells[cells % n < n - 1]                   # cells with a cell to their right
        down = conn[:, :nn_][:, up]                       # conn[r*n + c]: (r, c) -- (r+1, c)
        right = conn[:, nn_:][:, left]                    # conn[n^2 + r*n + c]: (r, c) -- (r, c+1)
        adj[:, up, up + n] = down
        adj[:, up + n, up] = down
        adj[:, left, left + 1] = right
        adj[:, left + 1, left] = right
        return adj

    def _distances(self, adj: torch.Tensor, src: torch.Tensor) -> torch.Tensor:
        """Breadth-first search.  adj [B, N, N] bool, src [B] cell index -> [B, N] long:
        steps from src to each cell, N (= n^2) where the cell cannot be reached."""
        b, nn_ = adj.shape[0], adj.shape[1]
        adj_f = adj.float()
        cells = torch.arange(nn_, device=adj.device)[None, :]
        frontier = cells == src[:, None]                                  # [B, N]
        dist = torch.where(frontier, torch.zeros(b, nn_, dtype=torch.long, device=adj.device),
                           torch.full((b, nn_), nn_, dtype=torch.long, device=adj.device))
        for step in range(1, nn_):
            frontier = (torch.einsum("bi,bij->bj", frontier.float(), adj_f) > 0) & (dist == nn_)
            if not bool(frontier.any()):
                break
            dist = torch.where(frontier, torch.full_like(dist, step), dist)
        return dist

    def _endpoints(self, tokens, attention_mask, end_pos):
        """-> (origin [B], target [B]) flat cell index, -1 where the row has no such token."""
        if tokens.shape[1] == 0:
            none = torch.full_like(end_pos, -1)
            return none, none
        pos = torch.arange(tokens.shape[1], device=tokens.device)[None, :]
        cell = self.cell_of(tokens)                                       # [B, P], -1 = not a coordinate
        # inclusive cumsum: the target coordinate sits at depth 1 (same rule as EgoCode._frames)
        depth = (tokens == TARGET_START).long().cumsum(1) - (tokens == TARGET_END).long().cumsum(1)
        tail = (cell >= 0) & (pos > end_pos[:, None]) & attention_mask.bool()

        def first(hit):
            at = hit.long().argmax(1)                                     # first True (0 if none)
            return torch.where(hit.any(1), cell.gather(1, at[:, None]).squeeze(1), torch.full_like(at, -1))

        return first(tail & (depth <= 0)), first(tail & (depth > 0))

    def _cell_table(self, conn, origin, target) -> torch.Tensor:
        """-> [B, n^2, F] float: the feature row of each cell.  All zeros for a row
        whose origin or target is unknown (-1)."""
        dev = conn.device
        nn_ = self.grid_n ** 2
        known = (origin >= 0) & (target >= 0)
        o, t = origin.clamp(min=0), target.clamp(min=0)
        adj = self._adjacency(conn)
        d_o, d_t = self._distances(adj, o), self._distances(adj, t)       # [B, N]
        total = d_o.gather(1, t[:, None])                                 # [B, 1] solution length - 1
        on = (d_o + d_t == total) & (total < nn_)                         # [B, N] on a shortest path
        rot = self._rot_table(dev)[d_o.clamp(max=nn_ - 1)]                # [B, N, 2m]; step d_o (+ step_offset)
        rot = rot * on.unsqueeze(-1).to(rot.dtype)
        member = (on.to(rot.dtype) * 2.0 - 1.0).unsqueeze(-1)             # [B, N, 1]
        return torch.cat([rot, member], dim=-1) * known[:, None, None].to(rot.dtype)

    # ---- vectorised features -----------------------------------------------------
    def features(self, tokens, attention_mask, conn, end_pos) -> torch.Tensor:
        """[B, P, F] float on conn.device; 0 on every non-coordinate token, on
        padding, before the start token (`self.start`), and on rows whose origin
        or target token is missing."""
        dev = conn.device
        tokens = tokens.to(dev).long()
        attention_mask = attention_mask.to(dev)
        end_pos = end_pos.to(dev).long()
        origin, target = self._endpoints(tokens, attention_mask, end_pos)
        table = self._cell_table(conn, origin, target)                    # [B, N, F]
        cell = self.cell_of(tokens)                                       # [B, P]
        idx = cell.clamp(min=0)[:, :, None].expand(-1, -1, self.n_features)
        pos = torch.arange(tokens.shape[1], device=dev)[None, :]
        sp = start_positions(tokens, end_pos, self.start).to(dev)         # timing rule (graft.py): silent before the start token
        write = (cell >= 0) & attention_mask.bool() & (pos >= sp[:, None])
        return table.gather(1, idx) * write[:, :, None].to(table.dtype)

    # ---- KV-cache decoding ---------------------------------------------------------
    def init_state(self, tokens, attention_mask, conn, end_pos) -> dict:
        """State after the prefix `tokens`: the per-cell feature table of the
        solution fixed by the prefix's origin and target (zeros if either is
        missing -- see "Timing" in the module docstring), plus whether the
        start token (`self.start`) is already in the prefix."""
        dev = conn.device
        tokens = tokens.to(dev).long()
        attention_mask = attention_mask.to(dev)
        end_pos = end_pos.to(dev).long()
        lens = attention_mask.long().sum(1)                               # real prefix length
        active = start_positions(tokens, end_pos, self.start).to(dev) < lens
        origin, target = self._endpoints(tokens, attention_mask, end_pos)
        return {"table": self._cell_table(conn, origin, target), "active": active}

    def step(self, state: dict, new_tokens: torch.Tensor):
        """-> (features [B, F] for the position holding `new_tokens`, new state).
        Once the start token has been seen (it may be `new_tokens` itself), a
        coordinate token gets its cell's row of the table; any other token 0."""
        table = state["table"]
        tok = new_tokens.to(table.device).long()
        cell = self.cell_of(tok)                                          # [B]
        active = state["active"] | (tok == START_TOKEN[self.start])
        idx = cell.clamp(min=0)[:, None, None].expand(-1, 1, self.n_features)
        feats = table.gather(1, idx).squeeze(1) * ((cell >= 0) & active)[:, None].to(table.dtype)
        return feats, dict(state, active=active)

    # ---- checkpoint metadata -------------------------------------------------------
    def meta(self) -> dict:
        return {
            "id_to_coord": [[int(i), int(r), int(c)] for i, (r, c) in sorted(self.id_to_coord.items())],
            "n_planes": self.n_planes, "lam_min": self.lam_min, "lam_max": self.lam_max,
        }

    @classmethod
    def from_meta(cls, grid_n: int, meta: dict) -> "SolPathCode":
        return cls(grid_n, meta["id_to_coord"], meta.get("n_planes", 8), meta.get("lam_min", 2.5), meta.get("lam_max"))
