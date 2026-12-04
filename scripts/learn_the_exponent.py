#!/usr/bin/env python
"""Can a single learned number beat the prior where a neural network could not?

``scripts/perturbed_regime.py`` showed the GNN losing to a wrong prior at every
perturbation strength from ``delta = 0`` to ``0.20``, and ``BENCHMARK.md``
showed that even an edge layout built to make the perturbed law expressible
(``geometry+pair``) does not produce a single start where the model wins.

That leaves two very different explanations: the model needs more capacity, or
it is the wrong shape of hypothesis entirely. This script tests the second by
trying the *smallest* correction that can express the missing physics at all:
one scalar, the exponent itself, fitted by least squares to the training data.

    python scripts/learn_the_exponent.py --deltas 0.01 0.05 0.10 0.20

If one fitted number reproduces rollouts far better than the prior, then the
surrogate's failure was not about parameter count -- a
forty-thousand-parameter network was outperformed by a one-parameter model
fitted in milliseconds, which says the network is the wrong inductive bias for
a perturbed exact law. If even the fitted exponent loses, then something other
than the hypothesis class is wrong, and the sweep's conclusion is stronger than
"this architecture does not work".

The GNN is not retrained here. Its numbers come from
``scripts/perturbed_regime.py`` at an identical budget and are quoted from
``results/phase12/*.json`` in ``BENCHMARK.md``; this script measures the
one-parameter fit against the same prior, on the same trajectories, with the
same integrator and the same start states.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

from nbody_surrogate.dataset import load_trajectory
from nbody_surrogate.paths import simulated_dir
from nbody_surrogate.power_law import (
    fit_power_law_exponent,
    power_law_accelerations,
    power_law_trajectory,
    rollout_error,
)
from nbody_surrogate.protocol import chronological_split


def summarise(values: list[float]) -> dict[str, float]:
    """Mean, sd and a t-based 95% half-width, matching the other scripts."""
    arr = np.asarray(values, dtype=float)
    n = int(arr.size)
    mean = float(arr.mean())
    sd = float(arr.std(ddof=1)) if n > 1 else 0.0
    ci = float(2.201 * sd / np.sqrt(n)) if n > 1 else 0.0
    return {"mean": mean, "sd": sd, "ci95": ci, "n": n}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--deltas",
        type=float,
        nargs="+",
        default=[0.01, 0.02, 0.05, 0.10, 0.20],
        help="exponent perturbations to test; 0 is pure Newtonian",
    )
    parser.add_argument("--steps", type=int, default=2000, help="truth trajectory length")
    parser.add_argument("--horizon", type=int, default=100, help="rollout length")
    parser.add_argument("--starts", type=int, default=12, help="number of rollout starts")
    parser.add_argument("--json", dest="json_path", default=None)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    seed_path = simulated_dir() / "milestone_trajectory.npz"
    if not seed_path.is_file():
        print(f"missing seed trajectory: {seed_path}", file=sys.stderr)
        return 2
    seed = load_trajectory(seed_path)
    G = float(seed["G"])
    masses = np.asarray(seed["masses"], dtype=float)

    results = {}
    for delta in args.deltas:
        trajectory = power_law_trajectory(seed, delta, args.steps, G)
        positions = trajectory["positions"]
        velocities = trajectory["velocities"]
        dt = float(trajectory["times"][1] - trajectory["times"][0])
        truth_acc = power_law_accelerations(positions, masses, G, delta)
        prior_acc = power_law_accelerations(positions, masses, G, 0.0)

        split = chronological_split(len(positions) - 1)
        fitted = fit_power_law_exponent(
            positions[split.train], masses, truth_acc[split.train], G
        )

        def prior_acc_fn(state, _velocities):
            return power_law_accelerations(state, masses, G, 0.0)

        def fitted_acc_fn(state, _velocities, exponent=fitted):
            return power_law_accelerations(state, masses, G, exponent)

        one_step = {
            "prior": float(np.mean((prior_acc[split.test] - truth_acc[split.test]) ** 2)),
            "fitted": float(
                np.mean(
                    (
                        power_law_accelerations(positions[split.test], masses, G, fitted)
                        - truth_acc[split.test]
                    )
                    ** 2
                )
            ),
        }

        # Rollouts from the held-out tail, exactly as the GNN sweep does it.
        first = int(split.test[0])
        last_possible = len(positions) - args.horizon - 1
        if last_possible <= first:
            print("not enough held-out states for a rollout", file=sys.stderr)
            return 2
        count = min(args.starts, last_possible - first + 1)
        starts = np.linspace(first, last_possible, count).astype(int)

        per_start = {"prior": [], "fitted": []}
        for start in starts:
            centred = positions[start] - positions[start].mean(axis=0)
            scale = float(np.sqrt((centred**2).sum(axis=1).mean()))
            truth = positions[start : start + args.horizon + 1]
            for name, acc_fn in (("prior", prior_acc_fn), ("fitted", fitted_acc_fn)):
                per_start[name].append(
                    rollout_error(
                        acc_fn,
                        positions[start],
                        velocities[start],
                        dt,
                        args.horizon,
                        truth,
                        scale,
                    )
                )

        diffs = np.asarray(per_start["fitted"]) - np.asarray(per_start["prior"])
        results[delta] = {
            "delta_true": delta,
            "delta_fit": fitted,
            "recovery_error": abs(fitted - delta),
            "one_step_mse": one_step,
            "summary": {name: summarise(v) for name, v in per_start.items()},
            "better_in": int(np.sum(diffs < 0)),
            "n": int(len(diffs)),
            "mean_diff": float(diffs.mean()),
        }

        row = results[delta]
        print(
            f"delta={delta:<5g} fitted={fitted:+.6f} (err {row['recovery_error']:.2e})  "
            f"one-step prior {one_step['prior']:.3e} -> fitted {one_step['fitted']:.3e}  "
            f"rollout prior {row['summary']['prior']['mean'] * 100:7.4f}% -> "
            f"fitted {row['summary']['fitted']['mean'] * 100:7.4f}%  "
            f"better in {row['better_in']}/{row['n']}"
        )

    if args.json_path:
        Path(args.json_path).write_text(json.dumps(results, indent=2, default=float))
    return 0


if __name__ == "__main__":
    sys.exit(main())
