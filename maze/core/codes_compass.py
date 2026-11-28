"""Best-move ("compass") graft code: which way to step next to reach the goal.

Four features, one per compass direction, in this order:

    index  name   step from (r, c)      note
      0    North  (r - 1, c)            up on the plotted maze
      1    South  (r + 1, c)            down
      2    East   (r, c + 1)            right
      3    West   (r, c - 1)            left

Compass convention, checked against the plotting code: coordinates are
(row, col) and row 0 is drawn at the TOP, so North = row - 1.
  * maze_dataset.plotting.plot_maze.MazePlot (submodule commit d513ed7) writes
    maze row `row` into image rows row * unit_length ..., shows the image with
    ax.imshow at matplotlib's default origin ("upper"), and maps a (row, col)
    point to (x, y) = (col, row) in _rowcol_to_coord.
  * maze/paper/fig1_counterfactual_edit/make_fig1.py draws row r at y = -r and
    records "row 0 is the top row" in its JSON.
This also matches `conn`: the "down" connection of (r, c) joins it to
(r + 1, c), which is South.

At each position the code looks at the cell the solver stands on and the goal
cell, and finds the first step of the shortest path through the maze from one
to the other (walls respected -- this is the solution's next move, not the
straight-line direction):

    features[best move] = +1                the best direction is ADDED
    features[k]         = -1  for the rest  the other three are SUBTRACTED

GraftInjector gives each feature one random unit-length direction in the
residual stream (W [4, d_model], rows normalised to 1), so the injected vector
is   + W[best]  - sum over the other three of W[k].

The feature at a path coordinate token is the move to make FROM that cell, i.e.
it points at the cell the model has to output next.

No best move   when the solver is ON the goal, or the goal cannot be reached
    from its cell (only possible in edited, disconnected mazes), nothing is
    added and all four directions are subtracted: the row is (-1, -1, -1, -1).
Ties   DFS mazes are trees, so the best move is unique.  In a maze with loops
    two moves can be equally short; the first in the order N, S, E, W wins, so
    there is always at most one +1.

Current cell ("frame")   same rule as the ego code (EgoCode._frames): the origin
    from the origin token on, then each path coordinate as it appears; the goal
    coordinate never moves the frame.
Goal cell                the coordinate token inside <TARGET_START> ...
    <TARGET_END> (ManhattanCode._goals).
Silent (all-zero) until BOTH are known, i.e. from the goal coordinate token on,
    and on padding.  With `start = origin_end` nothing changes: <ORIGIN_END>
    comes before the goal token.

Norm   every active row has squared norm 4 (all entries are +/-1), so
    expected_sq_norm() returns 4 and the trainer's norm_match rescales the
    injected vector to the edge graft's size (gain = sqrt(2n^2 / 4), about 4.24
    at n = 6).  The directions themselves stay unit length.  To inject without
    that rescaling, make expected_sq_norm() return 2 * n * n.

Depends on `conn` (unlike the manhattan code), so evaluations that edit the
graft's maze change this code too.  NOT decodable: the maze cannot be recovered
from one direction (graft.py's "decodable" contract does not hold).
"""

from __future__ import annotations

import torch

from maze.core.codes_manhattan import ManhattanCode
from maze.core.graft import ORIGIN_END, TARGET_END, TARGET_START, register, start_positions

DIRS = ("N", "S", "E", "W")          # feature order
STEPS = ((-1, 0), (1, 0), (0, 1), (0, -1))   # (dr, dc) of each direction


def best_moves(conn: torch.Tensor, grid_n: int) -> torch.Tensor:
    """conn [B, 2n^2] bool -> table [B, n^2, n^2] long.

    table[b, goal, cell] is the direction index (0..3 = N, S, E, W) of the first
    step on a shortest path from `cell` to `goal` in maze b, or -1 when there is
    none (cell == goal, or goal unreachable).  Cells are flat indices r * n + c.
    `conn` layout (maze/core/injection.py): index r*n+c is the DOWN connection of
    (r, c), n^2 + r*n + c the RIGHT one, True = open.

    A breadth-first search from every goal at once, as at most n^2 - 1 rounds of
    "my distance = 1 + the smallest distance among the neighbours I can step to".
    """
    n = int(grid_n)
    B, G, dev = conn.shape[0], n * n, conn.device
    INF = G                                            # larger than any real distance (<= n^2 - 1)
    c = conn.bool().view(B, 2, n, n)                   # [:, 0] down, [:, 1] right
    # can[b, k, r, c]: from (r, c) you can step in direction k
    can = torch.zeros(B, 4, n, n, dtype=torch.bool, device=dev)
    can[:, 0, 1:, :] = c[:, 0, :-1, :]                 # N: the down-connection of the cell above
    can[:, 1, :-1, :] = c[:, 0, :-1, :]                # S: this cell's down-connection
    can[:, 2, :, :-1] = c[:, 1, :, :-1]                # E: this cell's right-connection
    can[:, 3, :, 1:] = c[:, 1, :, :-1]                 # W: the right-connection of the cell to the left

    def neighbours(d):
        """d [B, G, n, n] -> [B, G, 4, n, n]: distance of the cell one step away in
        each direction, INF where that step is blocked or leaves the grid."""
        nb = torch.full((B, G, 4, n, n), INF, dtype=torch.long, device=dev)
        nb[:, :, 0, 1:, :] = d[:, :, :-1, :]
        nb[:, :, 1, :-1, :] = d[:, :, 1:, :]
        nb[:, :, 2, :, :-1] = d[:, :, :, 1:]
        nb[:, :, 3, :, 1:] = d[:, :, :, :-1]
        return torch.where(can[:, None], nb, torch.full_like(nb, INF))

    # dist[b, goal, r, c]: steps from (r, c) to the goal
    g = torch.arange(G, device=dev)
    is_goal = (g[:, None] == g[None, :]).view(1, G, n, n)
    dist = torch.full((B, G, n, n), INF, dtype=torch.long, device=dev)
    dist = torch.where(is_goal, torch.zeros_like(dist), dist)
    for _ in range(G - 1):
        new = torch.minimum(dist, (neighbours(dist).amin(dim=2) + 1).clamp(max=INF))
        if torch.equal(new, dist):
            break
        dist = new
    # the best move is towards the nearest neighbour; ties go to the lowest direction index
    key = neighbours(dist) * 4 + torch.arange(4, device=dev).view(1, 1, 4, 1, 1)
    move = key.amin(dim=2) % 4
    has_move = (dist > 0) & (dist < INF)
    return torch.where(has_move, move, torch.full_like(move, -1)).view(B, G, G)


@register
class CompassCode(ManhattanCode):
    """+1 on the direction of the best next move towards the goal, -1 on the other three."""

    name = "compass"
    dynamic = True

    def __init__(self, grid_n: int, id_to_coord):
        """id_to_coord: {token id: (r, c)} for the tokenizer's coordinate tokens, or
        a list of [id, r, c] triples (how meta() stores it).  See EgoCode."""
        super().__init__(grid_n, id_to_coord)           # coordinate lookup, frame rule, goal rule
        self.n_features = len(DIRS)

    def expected_sq_norm(self) -> float:
        """Squared norm of an active row: 4 entries, each +/-1."""
        return float(self.n_features)

    # ---- (cell, goal) -> feature row -------------------------------------------
    def _encode(self, frame: torch.Tensor, goal: torch.Tensor, table: torch.Tensor) -> torch.Tensor:
        """frame, goal [B] or [B, P] flat cell index (-1 = unknown); table from
        best_moves() -> [..., 4] float.  All zeros where either cell is unknown."""
        G = self.grid_n ** 2
        B = frame.shape[0]
        known = (frame >= 0) & (goal >= 0)
        pair = goal.clamp(min=0) * G + frame.clamp(min=0)
        move = table.view(B, G * G).gather(1, pair.view(B, -1)).view(*frame.shape)   # -1 = no best move
        best = (move >= 0).to(torch.float32) * 2.0 - 1.0                # +1 if there is one, else -1
        out = -torch.ones(*frame.shape, self.n_features, device=frame.device, dtype=torch.float32)
        out.scatter_(-1, move.clamp(min=0).unsqueeze(-1), best.unsqueeze(-1))
        return out * known.unsqueeze(-1).to(out.dtype)

    # ---- vectorised features ---------------------------------------------------
    def features(self, tokens, attention_mask, conn, end_pos) -> torch.Tensor:
        """[B, P, 4] float on conn.device; 0 until both cells are known and on padding."""
        dev = conn.device
        tokens = tokens.to(dev).long()
        attention_mask = attention_mask.to(dev)
        end_pos = end_pos.to(dev).long()
        frame = self._frames(tokens, attention_mask, end_pos)            # [B, P] solver's cell
        goal = self._goals(tokens, attention_mask, end_pos)              # [B, P] goal cell
        if self.start != "adjlist_end":                                  # timing rule (graft.py)
            pos = torch.arange(tokens.shape[1], device=dev)[None, :]
            sp = start_positions(tokens, end_pos, self.start).to(dev)
            frame = torch.where(pos >= sp[:, None], frame, torch.full_like(frame, -1))
        return self._encode(frame, goal, best_moves(conn, self.grid_n))

    # ---- KV-cache decoding -----------------------------------------------------
    def init_state(self, tokens, attention_mask, conn, end_pos) -> dict:
        """State after the prefix `tokens`: ManhattanCode's state (frame, goal,
        depth, pos, end_pos, active) plus the maze's best-move table."""
        state = super().init_state(tokens, attention_mask, conn, end_pos)
        return dict(state, table=best_moves(conn, self.grid_n))

    def step(self, state: dict, new_tokens: torch.Tensor):
        """-> (features [B, 4] for the position holding `new_tokens`, new state).
        Reproduces features() token by token on any stream."""
        dev = state["frame"].device
        tok = new_tokens.to(dev).long()
        depth = state["depth"] + (tok == TARGET_START).long() - (tok == TARGET_END).long()
        cell = self.cell_of(tok)
        after_adj = state["pos"] > state["end_pos"]
        frame = torch.where((cell >= 0) & after_adj & (depth <= 0), cell, state["frame"])
        goal = torch.where((cell >= 0) & after_adj & (depth > 0), cell, state["goal"])
        active = state["active"] if self.start == "adjlist_end" else (state["active"] | (tok == ORIGIN_END))
        feats = self._encode(torch.where(active, frame, torch.full_like(frame, -1)), goal, state["table"])
        new_state = dict(state, frame=frame, goal=goal, depth=depth, pos=state["pos"] + 1, active=active)
        return feats, new_state
