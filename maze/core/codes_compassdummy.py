"""Best-move graft with the adjacency list hidden ("compassdummy"): the `compass` code trained on the `dummy` data variant.

The graft is `compass`'s, unchanged (codes_compass.py: same four N, S, E, W
features, same +1 / -1 rule, same random unit directions for the same seed, same
norm, same start rules).  The one difference is what the model reads: every
token of the adjacency list (positions 1 .. end_pos - 1) is replaced by the
dummy token `;`, in training and in every evaluation prompt.  That is the repo's
`dummy` data variant (maze/core/data.py: dummy_adjacency / dummify_pretok;
`train.py --dummy_data`), the one used for the blanked-prompt runs of the edge
and onion codes (maze/paper/_archive/onion/REPORT.md).  Naming this code turns
the variant on: the class sets `dummy_data = True`, and train.py then blanks the
adjacency list whether or not --dummy_data was passed.  The checkpoint records
dummy_data, so eval_ckpts.py blanks its prompts too.

What the graft still marks
    Everything `compass` marks.  The compass code never reads or writes inside
    the adjacency list: the current cell and the goal are taken from coordinate
    tokens AFTER <ADJLIST_END> only, and the graft is silent until the goal
    token.  The best move is computed from `conn` (the true maze), not from the
    tokens.  So the feature tensor on the blanked sequence is bit-identical to
    the one `compass` produces on the intact sequence.

What the model is left with
    Tokens: the origin and target cells, and the moves it has made.  Graft: at
    every position from the goal token on, the direction (N, S, E, W) of the
    next step of the solution from the cell it stands on.  The walls themselves
    are nowhere: not in the tokens, and the compass code does not encode the
    maze (not decodable).  The graft is therefore the only source of the route,
    and it is enough to solve the maze: step in the +1 direction until the row
    is all -1 (the goal).  This run measures whether the model learns to follow
    the graft when it has nothing else to go on.

Start rules
    adjlist_end (default) and origin_end, as for `compass`.  Both give the same
    features (the graft is silent until the goal token, which comes after
    <ORIGIN_END>), so the choice does not change the run.

Running it
    dashboard       one row, "compassdummy"
    by hand         python maze/core/train.py --inject fixed --inject_code compassdummy
    paper worker    the same run is  compass:fixed:1:<epochs>  (dummy field = 1)

Everything else (features, init_state/step, best_moves, meta) is inherited.
"""

from __future__ import annotations

from maze.core.codes_compass import CompassCode
from maze.core.graft import register


@register
class CompassDummyCode(CompassCode):
    """The compass graft on the `dummy` data variant: adjacency-list tokens replaced by `;` (see module docstring)."""

    name = "compassdummy"
    dummy_data = True                    # train.py blanks the adjacency list for this code (graft.py: code_dummy_data)
