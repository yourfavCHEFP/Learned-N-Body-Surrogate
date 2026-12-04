#!/usr/bin/env python
"""Can a network infer the exponent that a one-line fit recovers?

``scripts/learn_the_exponent.py`` showed a single fitted scalar beating the
Newtonian prior in every start at every perturbation strength, while the
generic surrogate lost to that prior at all of them. The difference between the
two models is not size -- it is that one is constrained to the right family of
force laws and the other is not.

This script moves the parameter *inside* the model. ``PowerLawSurrogate`` reads
the state with a graph backbone, pools to one number, and applies the power law
exactly with that number. It therefore has the same constrained hypothesis class
as the Phase 13 fit, but must infer a per-state exponent from a single snapshot
rather than being handed the whole training split at once.

    python scripts/learned_exponent_surrogate.py --deltas 0.01 0.10 0.20

Three methods are rolled out from identical start states under each truth:

    newtonian prior     delta = 0, the closed-form baseline everything loses to
    fitted exponent     delta from ``fit_power_law_exponent`` on the train split
    learned exponent    delta predicted per state by the graph network

The third is the experiment. If it matches the second, constraining the model to
the right family is what mattered, and the inductive-bias reading of
``BENCHMARK.md`` is confirmed. If it tracks the first, then per-state inference
is itself the difficulty and constraining the architecture bought nothing.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

from nbody_surrogate.builders import state_to_graph
from nbody_surrogate.dataset import (
    EDGE_FEATURE_MODES,
    Normalizer,
    edge_feature_dim,
    load_trajectory,
    trajectory_to_graphs,
)
from nbody_surrogate.parameterized import PowerLawSurrogate
from nbody_surrogate.paths import simulated_dir
from nbody_surrogate.power_law import (
    fit_power_law_exponent,
    power_law_accelerations,
    power_law_trajectory,
    rollout_error,
)
from nbody_surrogate.protocol import chronological_split
from nbody_surrogate.training import set_seed, train_gnn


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
        default=[0.01, 0.05, 0.10, 0.20],
        help="exponent perturbations to test; 0 is pure Newtonian",
    )
    parser.add_argument("--steps", type=int, default=2000, help="truth trajectory length")
    parser.add_argument("--horizon", type=int, default=100, help="rollout length")
    parser.add_argument("--starts", type=int, default=12, help="number of rollout starts")
    parser.add_argument("--epochs", type=int, default=40, help="training epochs")
    parser.add_argument("--hidden", type=int, default=64)
    parser.add_argument("--layers", type=int, default=3)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--edge-features",
        choices=EDGE_FEATURE_MODES,
        default="geometry",
        help=(
            "edge-feature layout for the backbone that predicts the exponent. "
            "'geometry' is the original four columns, kept as the default so "
            "this run stays comparable with scripts/perturbed_regime.py"
        ),
    )
    parser.add_argument(
        "--delta-span",
        type=float,
        default=0.25,
        help="half-width of the reachable exponent interval",
    )
    parser.add_argument(
        "--delta-init",
        type=float,
        default=0.0,
        help=(
            "starting exponent; 0 is the Newtonian prior. Nonzero values test "
            "whether the head still finds the truth when it does not start there"
        ),
    )
    parser.add_argument("--json", dest="json_path", default=None)
    return parser


def evaluate_exponent(
    delta: float, seed: dict, G: float, args: argparse.Namespace, device: torch.device
) -> dict:
    """Train the constrained surrogate on one truth and roll all three laws out."""
    print(f"\n=== exponent perturbation delta={delta:g} (prior is Newtonian) ===")
    trajectory = power_law_trajectory(seed, delta, args.steps, G)
    masses = np.asarray(trajectory["masses"], dtype=float)
    positions = trajectory["positions"]
    velocities = trajectory["velocities"]
    dt = float(trajectory["times"][1] - trajectory["times"][0])
    truth_acc = power_law_accelerations(positions, masses, G, delta)

    split = chronological_split(len(positions) - 1)
    normalizer = Normalizer.fit(
        masses,
        positions[split.train],
        velocities[split.train],
        truth_acc[split.train],
    )
    # Same planar-axis floor as scripts/perturbed_regime.py: the milestone
    # system's out-of-plane spread sits near the eps floor, and dividing by
    # it would make floating-point residue the loudest term in the loss.
    for field in ("pos_std", "vel_std", "acc_std"):
        spread = np.asarray(getattr(normalizer, field), dtype=float)
        setattr(normalizer, field, np.maximum(spread, 1e-3 * float(spread.max())))

    # Phase 13's estimator, given the whole training split: the reference
    # for how well this family can be fitted when the split is available.
    fitted_delta = fit_power_law_exponent(
        positions[split.train], masses, truth_acc[split.train], G, initial=0.0
    )

    graphs = trajectory_to_graphs(
        trajectory,
        normalizer,
        accelerations=truth_acc,
        edge_features=args.edge_features,
    )
    # Seed before construction, not just inside train_gnn: the model's initial
    # weights come from the global RNG, so without this a delta's result depends
    # on which deltas were evaluated before it in the same process.
    set_seed(args.seed)
    model = PowerLawSurrogate(
        normalizer,
        G,
        hidden_dim=args.hidden,
        num_mp_layers=args.layers,
        edge_input_dim=edge_feature_dim(args.edge_features),
        delta_init=args.delta_init,
        delta_span=args.delta_span,
    )
    began = time.perf_counter()
    train_gnn(
        model, graphs, split, epochs=args.epochs, device=device, seed=args.seed, label="law"
    )
    print(f"trained {args.epochs} epochs in {time.perf_counter() - began:.1f}s")

    def learned_delta(state: np.ndarray, state_velocities: np.ndarray) -> float:
        """The exponent this model infers from a single snapshot."""
        graph = state_to_graph(
            state,
            state_velocities,
            masses,
            normalizer,
            device,
            G,
            edge_features=args.edge_features,
        )
        with torch.no_grad():
            return float(model.predict_delta(graph)[0])

    # What the trained model actually infers across the held-out tail. This
    # is the number a deployment would read off, and its spread says whether
    # per-state inference happened at all or the head collapsed to a
    # constant.
    sample = np.linspace(
        int(split.test[0]), int(split.test[-1]), min(40, len(split.test))
    ).astype(int)
    predicted = np.asarray(
        [learned_delta(positions[i], velocities[i]) for i in sample]
    )
    print(
        f"  true {delta:.6f}  fitted {fitted_delta:.6f}  "
        f"learned {predicted.mean():.6f} +/- {predicted.std():.6f}"
        f"  (mean |error| {np.mean(np.abs(predicted - delta)):.2e})"
    )

    def prior(state, _state_velocities):
        return power_law_accelerations(state, masses, G, 0.0)

    def fitted(state, _state_velocities):
        return power_law_accelerations(state, masses, G, fitted_delta)

    def learned(state, state_velocities):
        inferred = learned_delta(state, state_velocities)
        return power_law_accelerations(state, masses, G, inferred)

    methods = {
        "newtonian prior": prior,
        "fitted exponent": fitted,
        "learned exponent": learned,
    }

    first = int(split.test[0])
    last_possible = len(positions) - args.horizon - 1
    if last_possible <= first:
        raise SystemExit("not enough held-out states for a rollout")
    count = min(args.starts, last_possible - first + 1)
    starts = np.linspace(first, last_possible, count).astype(int)

    per_start: dict[str, list[float]] = {name: [] for name in methods}
    for start in starts:
        centred = positions[start] - positions[start].mean(axis=0)
        scale = float(np.sqrt((centred**2).sum(axis=1).mean()))
        truth = positions[start : start + args.horizon + 1]
        for name, acc_fn in methods.items():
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

    truth_norm = normalizer.normalize_acc(truth_acc[split.test])
    one_step = {
        "newtonian prior": float(
            np.mean(
                (
                    normalizer.normalize_acc(
                        power_law_accelerations(positions, masses, G, 0.0)[split.test]
                    )
                    - truth_norm
                )
                ** 2
            )
        ),
        "fitted exponent": float(
            np.mean(
                (
                    normalizer.normalize_acc(
                        power_law_accelerations(positions, masses, G, fitted_delta)[
                            split.test
                        ]
                    )
                    - truth_norm
                )
                ** 2
            )
        ),
        "learned exponent": float(
            np.mean(
                (
                    np.stack(
                        [
                            normalizer.normalize_acc(
                                learned(positions[i], velocities[i])
                            )
                            for i in split.test
                        ]
                    )
                    - truth_norm
                )
                ** 2
            )
        ),
    }

    print(f"\nRollout RMS error, percent of system size, over {len(starts)} starts")
    print(f"{'method':20s}{'mean':>10s}{'sd':>10s}{'95% CI':>10s}")
    print("-" * 50)
    summaries = {}
    for name, values in per_start.items():
        summary = summarise(values)
        summaries[name] = summary
        print(
            f"{name:20s}{summary['mean'] * 100:9.4f}%"
            f"{summary['sd'] * 100:9.4f}%{summary['ci95'] * 100:9.4f}%"
        )

    print("\nOne-step MSE against the true perturbed acceleration (normalised)")
    for name, value in one_step.items():
        print(f"  {name:20s}{value:.3e}")

    baseline = np.asarray(per_start["newtonian prior"])
    verdicts = {}
    for name, values in per_start.items():
        if name == "newtonian prior":
            continue
        diffs = np.asarray(values) - baseline
        better = int(np.sum(diffs < 0))
        verdicts[name] = {
            "mean_diff": float(diffs.mean()),
            "better_in": better,
            "n": int(len(diffs)),
        }
        print(f"  {name:20s}{diffs.mean() * 100:+.4f}%  better in {better}/{len(diffs)}")

    return {
        "delta_true": delta,
        "delta_fitted": float(fitted_delta),
        "delta_learned": {
            "mean": float(predicted.mean()),
            "sd": float(predicted.std()),
            "mean_abs_error": float(np.mean(np.abs(predicted - delta))),
            "n": int(predicted.size),
        },
        "summaries": summaries,
        "one_step_mse": one_step,
        "vs_prior": verdicts,
        "epochs": args.epochs,
        "edge_features": args.edge_features,
    }



def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    device = torch.device("cpu")

    seed_path = simulated_dir() / "milestone_trajectory.npz"
    if not seed_path.is_file():
        print(f"missing seed trajectory: {seed_path}", file=sys.stderr)
        return 2
    seed = load_trajectory(seed_path)
    G = float(seed["G"])

    results = {}
    for delta in args.deltas:
        results[f"{delta:g}"] = evaluate_exponent(
            delta, seed, G, args, device
        )

    if args.json_path:
        Path(args.json_path).write_text(json.dumps(results, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
