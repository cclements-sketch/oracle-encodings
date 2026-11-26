"""Manhattan-distance ("manhattan") graft code: how far the solver is from the goal.

Unlike every other graft code this one says nothing about the walls.  At each
position it encodes ONE number: the Manhattan distance between the cell the
solver stands on and the goal cell,

    d = |r - r_goal| + |c - c_goal|          d in 0 .. 2(n-1)   (0..10 at n = 6)

Feature layout (n = grid_n)
    n_features = 2n - 1                      (11 at n = 6): one feature per
                                             possible distance
    features[d_true] = +1                    the true distance is ADDED
    features[d]      = -1  for d != d_true   every other distance is SUBTRACTED
GraftInjector gives each feature one random unit-length direction in the
residual stream (W [n_features, d_model], rows normalised to 1), so the injected
vector is   + W[d_true]  - sum over the other distances of W[d].

Current cell ("frame")   same rule as the ego code (EgoCode._frames): the origin
    from the origin token on, then each path coordinate as it appears; the goal
    coordinate never moves the frame.
Goal cell                the coordinate token inside <TARGET_START> ...
    <TARGET_END> (the token the ego code skips).
Silent (all-zero) until BOTH are known, i.e. from the goal coordinate token on,
    and on padding.  With `start = origin_end` nothing changes: <ORIGIN_END>
    comes before the goal token.

Norm   every active row has squared norm 2n - 1 (all entries are +/-1), so
    expected_sq_norm() returns 2n - 1 and the trainer's norm_match rescales the
    injected vector to the edge graft's size (gain = sqrt(2n^2 / (2n - 1)),
    about 2.56 at n = 6).  The directions themselves stay unit length.  To
    inject without that rescaling, make expected_sq_norm() return 2 * n * n.

NOT decodable: the maze cannot be recovered from this code (graft.py's
"decodable" contract does not hold, like the `degree` control).  Evaluations
that edit the graft's maze (phantom world, standard set, one-swap set) do not
apply; the graft does not depend on `conn` at all.
"""

from __future__ import annotations

import torch

from maze.core.codes_ego import EgoCode
from maze.core.graft import ORIGIN_END, TARGET_END, TARGET_START, register, start_positions


@register
class ManhattanCode(EgoCode):
    """+1 on the true solver-to-goal Manhattan distance, -1 on every other distance."""

    name = "manhattan"
    dynamic = True

    def __init__(self, grid_n: int, id_to_coord):
        """id_to_coord: {token id: (r, c)} for the tokenizer's coordinate tokens, or
        a list of [id, r, c] triples (how meta() stores it).  See EgoCode."""
        super().__init__(grid_n, id_to_coord)           # coordinate lookup + frame rule
        self.n_features = 2 * self.grid_n - 1           # distances 0 .. 2(n-1)

    def expected_sq_norm(self) -> float:
        """Squared norm of an active row: 2n - 1 entries, each +/-1."""
        return float(self.n_features)

    # ---- distance -> feature row ---------------------------------------------
    def _encode(self, frame: torch.Tensor, goal: torch.Tensor) -> torch.Tensor:
        """frame, goal [...] flat cell index (-1 = unknown) -> [..., F] float.
        All zeros where either cell is unknown."""
        n = self.grid_n
        known = (frame >= 0) & (goal >= 0)
        f, g = frame.clamp(min=0), goal.clamp(min=0)
        dist = (f // n - g // n).abs() + (f % n - g % n).abs()          # [...] in 0..2(n-1)
        out = -torch.ones(*dist.shape, self.n_features, device=frame.device, dtype=torch.float32)
        out.scatter_(-1, dist.unsqueeze(-1), 1.0)
        return out * known.unsqueeze(-1).to(out.dtype)

    def _goals(self, tokens, attention_mask, end_pos) -> torch.Tensor:
        """-> [B, P] flat cell index of the goal at each position (-1 until the
        goal coordinate token has appeared, and on padding)."""
        pos = torch.arange(tokens.shape[1], device=tokens.device)[None, :]
        cell = self.cell_of(tokens)                                      # -1 = not a coordinate
        # inclusive cumsum: the goal coordinate sits at depth 1 (EgoCode._frames skips it)
        depth = (tokens == TARGET_START).long().cumsum(1) - (tokens == TARGET_END).long().cumsum(1)
        is_goal = (cell >= 0) & (pos > end_pos[:, None]) & (depth > 0) & attention_mask.bool()
        last = (is_goal.long() * (pos + 1)).cummax(dim=1).values - 1     # -1 until the goal token
        goal = torch.where(last >= 0, cell.gather(1, last.clamp(min=0)), torch.full_like(cell, -1))
        return torch.where(attention_mask.bool(), goal, torch.full_like(goal, -1))

    # ---- vectorised features ---------------------------------------------------
    def features(self, tokens, attention_mask, conn, end_pos) -> torch.Tensor:
        """[B, P, F] float on conn.device; 0 until both cells are known and on padding.
        `conn` is only used for its device: the code does not depend on the walls."""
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
        return self._encode(frame, goal)

    # ---- KV-cache decoding -----------------------------------------------------
    def init_state(self, tokens, attention_mask, conn, end_pos) -> dict:
        """State after the prefix `tokens`: EgoCode's state (frame, depth, pos,
        end_pos, active) plus the goal cell seen so far."""
        state = super().init_state(tokens, attention_mask, conn, end_pos)
        dev = conn.device
        tokens = tokens.to(dev).long()
        attention_mask = attention_mask.to(dev)
        end_pos = end_pos.to(dev).long()
        lens = attention_mask.long().sum(1)
        if tokens.shape[1] == 0:
            return dict(state, goal=torch.full_like(end_pos, -1))
        goals = self._goals(tokens, attention_mask, end_pos)
        last = (lens - 1).clamp(min=0)
        goal = torch.where(lens > 0, goals.gather(1, last[:, None]).squeeze(1), torch.full_like(lens, -1))
        return dict(state, goal=goal)

    def step(self, state: dict, new_tokens: torch.Tensor):
        """-> (features [B, F] for the position holding `new_tokens`, new state).
        Reproduces features() token by token on any stream."""
        dev = state["frame"].device
        tok = new_tokens.to(dev).long()
        depth = state["depth"] + (tok == TARGET_START).long() - (tok == TARGET_END).long()
        cell = self.cell_of(tok)
        after_adj = state["pos"] > state["end_pos"]
        frame = torch.where((cell >= 0) & after_adj & (depth <= 0), cell, state["frame"])
        goal = torch.where((cell >= 0) & after_adj & (depth > 0), cell, state["goal"])
        active = state["active"] if self.start == "adjlist_end" else (state["active"] | (tok == ORIGIN_END))
        feats = self._encode(torch.where(active, frame, torch.full_like(frame, -1)), goal)
        new_state = dict(state, frame=frame, goal=goal, depth=depth, pos=state["pos"] + 1, active=active)
        return feats, new_state

    # ---- checkpoint metadata -----------------------------------------------------
    def meta(self) -> dict:
        return {"id_to_coord": [[int(i), int(r), int(c)] for i, (r, c) in sorted(self.id_to_coord.items())]}

    @classmethod
    def from_meta(cls, grid_n: int, meta: dict) -> "ManhattanCode":
        return cls(grid_n, meta["id_to_coord"])
