"""Filesystem locations resolved independently of the working directory.

Every script used to hardcode relative paths such as
``Path("data/simulated/milestone_trajectory.npz")``, so it only worked when
invoked from the repository root. The Phase 2 done-check requires
``pip install -e .`` followed by ``nbody-report`` from *any* directory, which
needs absolute paths resolved from the package itself.

Resolution order:
  1. ``NBODY_ROOT`` environment variable, if set.
  2. The nearest ancestor of this file containing ``pyproject.toml``.
  3. The repository root implied by the ``src`` layout.
"""

from __future__ import annotations

import os
from pathlib import Path


def repo_root() -> Path:
    """Absolute path to the repository root."""
    override = os.environ.get("NBODY_ROOT")
    if override:
        return Path(override).expanduser().resolve()

    here = Path(__file__).resolve()
    for parent in here.parents:
        if (parent / "pyproject.toml").is_file():
            return parent
    # src/nbody_surrogate/paths.py -> <root>
    return here.parents[2]


def data_dir() -> Path:
    return repo_root() / "data"


def simulated_dir() -> Path:
    return data_dir() / "simulated"


def milestone_trajectory() -> Path:
    return simulated_dir() / "milestone_trajectory.npz"


def results_dir() -> Path:
    return repo_root() / "results"


def checkpoints_dir() -> Path:
    return repo_root() / "checkpoints"


def require(path: str | Path, hint: str = "") -> Path:
    """Return `path` if it exists, else raise with an actionable message."""
    path = Path(path)
    if not path.exists():
        suffix = f" -- {hint}" if hint else ""
        raise FileNotFoundError(f"{path} not found{suffix}")
    return path
