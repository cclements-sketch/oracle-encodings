"""Keep maze-transformer importable with current wandb releases.

The pinned maze-transformer does, at module level,

    from wandb.sdk.wandb_run import Artifact, Run

(`maze_transformer/training/wandb_logger.py` and
`maze_transformer/utils/get_wandb_models.py`).  wandb 0.23.0 moved the
`Artifact` import in `wandb/sdk/wandb_run.py` under `if TYPE_CHECKING:`, so the
name no longer exists there at runtime and the line above raises

    ImportError: cannot import name 'Artifact' from 'wandb.sdk.wandb_run'

We cannot stay below 0.23: older clients can no longer start a run against
wandb.ai (which is why the dashboard's pod setup installs `wandb>=0.24.2`).
maze-transformer uses the name for type annotations only, so putting it back is
enough.  Import this module BEFORE anything from maze_transformer that pulls in
the two files above:

    import maze.core.wandb_compat  # noqa: F401

It does nothing on a wandb that still has the name.
"""

import wandb
import wandb.sdk.wandb_run as _wandb_run

if not hasattr(_wandb_run, "Artifact"):
    try:
        from wandb.sdk.artifacts.artifact import Artifact as _Artifact
    except ImportError:  # layout changed again: the public name is the same class
        _Artifact = wandb.Artifact
    _wandb_run.Artifact = _Artifact
    del _Artifact
