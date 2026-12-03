"""Command-line entry points declared in ``pyproject.toml``.

Each command either runs natively (``nbody-sim``) or dispatches to a repository
script (``nbody-train``, ``nbody-evaluate``, ``nbody-report``). The dispatcher
exists because those scripts still live at the repository root rather than
inside the package, so it resolves the root via :mod:`nbody_surrogate.paths` and
puts it on ``sys.path`` before executing. Phase 3 moves that code into the
package and these become thin imports.

The point of the wrapper is directory-independence: ``nbody-report`` must work
from anywhere after ``pip install -e .``, which it cannot do if the paths it
uses are relative to the process's current directory.
"""

from __future__ import annotations

import argparse
import runpy
import sys
from pathlib import Path

from . import paths


def _dispatch(script: str, argv: list[str]) -> None:
    """Execute a repository script as ``__main__`` with its argv set."""
    root = paths.repo_root()
    target = root / script
    if not target.is_file():
        raise SystemExit(
            f"cannot find {script} under {root} -- set NBODY_ROOT to the "
            "repository root if it lives elsewhere"
        )
    sys.path.insert(0, str(root))
    sys.argv = [str(target), *argv]
    runpy.run_path(str(target), run_name="__main__")


def main_sim() -> None:
    """Generate the milestone trajectory (Sun + two planets)."""
    parser = argparse.ArgumentParser(
        prog="nbody-sim", description="Generate the milestone N-body trajectory."
    )
    parser.add_argument("--t-max", type=float, default=20.0, help="years")
    parser.add_argument("--snapshots", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", default=None, help="default: data/simulated/")
    args = parser.parse_args()

    from .sim import run_milestone

    result = run_milestone(
        t_max=args.t_max, n_snapshots=args.snapshots, seed=args.seed
    )
    out = Path(args.out) if args.out else paths.milestone_trajectory()
    out.parent.mkdir(parents=True, exist_ok=True)
    result.save(str(out))
    drift = float(abs(result.relative_energy_error()).max())
    print(f"wrote {out} ({len(result.times)} snapshots, max |dE/E0| = {drift:.2e})")


def main_train() -> None:
    """Train the GNN and the MLP baseline under the Phase 1 protocol."""
    _dispatch("train_gnn.py", sys.argv[1:])
    _dispatch("train_baseline.py", sys.argv[1:])


def main_evaluate() -> None:
    """One-step head-to-head on the held-out tail."""
    _dispatch("evaluate_one_step.py", sys.argv[1:])


def main_report() -> None:
    """Run the full Phase 1 protocol and write the metrics JSON."""
    _dispatch("phase1_report.py", sys.argv[1:])
