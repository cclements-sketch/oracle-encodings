"""Solution-membership ("solmem") graft code: which cells are on the solution, and nothing else.

The `solpath` code (codes_solpath.py) with the rotated step vector left out.
Same tokens marked, same solution, same timing; what is left is solpath's
second direction, the membership direction `u`: it is added at the cells of the
solution and subtracted at the others.  The code says WHETHER a cell is on the
solution, not WHICH step of it the cell is.

What is injected at a coordinate token whose cell is c
    c is on the solution                                    +  u
    c is not on the solution                                -  u
    every other token (<-->, ;, the special tokens), padding   0
`u` is one fixed direction in the residual stream.

Feature layout (F = 1)
    features[0] = +1 on the path, -1 off it
The direction is a random unit vector (SolPathCode.init_directions with F = 1),
so the injected vector is  +/- W[0].

The solution path, the timing (always adjlist_start: the graft is written from
<ADJLIST_START> on, so the adjacency list is marked too; no start argument),
step == features, the `dummy` variant: exactly as in codes_solpath.py -- this
class only empties the per-step table.

Norm   every coordinate token has squared feature norm 1, on the path or off
    it.  expected_sq_norm() returns 1, so the trainer's norm_match gives every
    coordinate token the edge graft's size (sqrt(2 n^2), 8.49 at n = 6).  In
    solpath the same direction u has norm sqrt(n^2) = 6, because an on-path
    token there shares the size with the rotated vector; return 2.0 from
    expected_sq_norm() to get that size here instead.

NOT decodable: the maze cannot be recovered from this code (like `solpath`).
"""

from __future__ import annotations

import torch

from maze.core.codes_ego import EgoCode
from maze.core.codes_solpath import SolPathCode
from maze.core.graft import register


@register
class SolMemCode(SolPathCode):
    """One on/off-path direction: added at the cells of the solution, subtracted at the others (see module docstring)."""

    name = "solmem"
    dynamic = True
    start = "adjlist_start"              # the default ...
    start_rules = ("adjlist_start",)     # ... and the only rule this code has (as solpath)
    supports_step_offset = False         # no rotated vector here, so nothing to offset

    def __init__(self, grid_n: int, id_to_coord):
        """id_to_coord: {token id: (r, c)} for the tokenizer's coordinate tokens, or
        a list of [id, r, c] triples (how meta() stores it).  See EgoCode."""
        EgoCode.__init__(self, grid_n, id_to_coord)       # coordinate lookup (cell_of); not SolPathCode's rotation
        n = self.grid_n
        self.n_features = 1
        # SolPathCode._cell_table looks the step vector of a cell up in self._rot and puts the
        # membership feature after it.  Here the step vector has no entries: [n^2, 0].
        self._rot = torch.zeros(n * n, 0)
        self._rot_cache: dict[torch.device, torch.Tensor] = {}

    def expected_sq_norm(self) -> float:
        """Squared feature norm of a coordinate token (on the path or off it): membership 1."""
        return 1.0

    # ---- checkpoint metadata -------------------------------------------------------
    def meta(self) -> dict:
        return {"id_to_coord": [[int(i), int(r), int(c)] for i, (r, c) in sorted(self.id_to_coord.items())]}

    @classmethod
    def from_meta(cls, grid_n: int, meta: dict) -> "SolMemCode":
        return cls(grid_n, meta["id_to_coord"])
