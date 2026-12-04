#!/usr/bin/env python
"""Does the surrogate earn its place when the prior is wrong?

Every other measurement in this repository compares the model against a prior
that *is* the ground-truth force law: the labels are closed-form Newtonian
accelerations, so the model can only ever approximate a formula we already hold
exactly. On that task a surrogate has nothing to add and everything to break,
which is what ``BENCHMARK.md`` measures.

This script removes the tautology. The ground truth is integrated under a force
law the prior does not contain -- inverse-square raised to exponent ``3 + delta``
-- while the prior used at test time stays plain Newtonian. Now there is a
signal the prior is missing, and the question becomes answerable: can a learned
term added to an approximate prior beat the prior alone?

    python scripts/perturbed_regime.py --delta 0.1 --epochs 40

Delta is the size of the physics the prior is missing. At ``delta = 0`` the task
degenerates back to the tautology and the result should collapse to "the prior
wins", which is checked explicitly.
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
    compute_gravitational_accelerations,
    edge_feature_dim,
    load_trajectory,
    trajectory_to_graphs,
)
from nbody_surrogate.model import GNNSurrogate
from nbody_surrogate.paths import simulated_dir
from nbody_surrogate.protocol import chronological_split
from nbody_surrogate.training import train_gnn


def perturbed_accelerations(
    positions: np.ndarray, masses: np.ndarray, G: float, delta: float
) -> np.ndarray:
    """Point-mass gravity with the radial exponent raised by ``delta``.

    Newtonian gravity is ``a_i = -G * sum_j m_j (r_i - r_j) / |r_i - r_j|^3``.
    Here the denominator exponent becomes ``3 + delta``, so ``delta = 0`` is
    exactly the standard law and any other value is a physics the analytical
    prior cannot express.
    """
    diff = positions[..., :, None, :] - positions[..., None, :, :]
    distances = np.linalg.norm(diff, axis=-1)
    n_bodies = positions.shape[-2]
    diagonal = np.arange(n_bodies)
    # A body does not act on itself: guard the zero distance, then null it out
    # rather than raising it to a negative power.
    safe = np.where(distances > 0.0, distances, 1.0)
    inverse = safe ** -(3.0 + delta)
    inverse[..., diagonal, diagonal] = 0.0
    return -G * np.einsum("...ij,j,...ijk->...ik", inverse, masses, diff)


def integrate(
    acc_fn, positions: np.ndarray, velocities: np.ndarray, dt: float, steps: int
) -> tuple[np.ndarray, np.ndarray]:
    """Kick-drift-kick, returning positions and velocities at every step."""
    positions = positions.copy()
    velocities = velocities.copy()
    positions_hist = [positions.copy()]
    velocities_hist = [velocities.copy()]
    for _ in range(steps):
        p_half = velocities + 0.5 * dt * acc_fn(positions, velocities)
        positions = positions + dt * p_half
        velocities = p_half + 0.5 * dt * acc_fn(positions, p_half)
        positions_hist.append(positions.copy())
        velocities_hist.append(velocities.copy())
    return np.stack(positions_hist), np.stack(velocities_hist)


def generate_perturbed(seed, delta: float, steps: int, G: float) -> dict:
    """Integrate the seed state under the perturbed law to make ground truth."""
    masses = np.asarray(seed["masses"], dtype=float)
    dt = float(seed["times"][1] - seed["times"][0])
    acc = lambda p, v: perturbed_accelerations(p, masses, G, delta)  # noqa: E731
    positions, velocities = integrate(
        acc, seed["positions"][0], seed["velocities"][0], dt, steps
    )
    return {
        "times": np.asarray(seed["times"][0] + dt * np.arange(steps + 1)),
        "positions": positions,
        "velocities": velocities,
        "masses": masses,
        "G": np.array(G),
    }


def rollout_error(
    acc_fn, positions0, velocities0, dt: float, horizon: int, truth, scale: float
) -> float:
    predicted, _ = integrate(acc_fn, positions0, velocities0, dt, horizon)
    return float(np.sqrt(((predicted - truth) ** 2).sum(axis=2).mean())) / scale


def summarise(values: list[float]) -> dict[str, float]:
    """Mean, sd and a t-based 95% half-width, as in scripts/benchmark.py."""
    arr = np.asarray(values, dtype=float)
    n = int(arr.size)
    mean = float(arr.mean())
    sd = float(arr.std(ddof=1)) if n > 1 else 0.0
    ci = float(2.201 * sd / np.sqrt(n)) if n > 1 else 0.0
    return {"mean": mean, "sd": sd, "ci95": ci, "n": n}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--delta", type=float, default=0.1,
                        help="exponent perturbation; 0 is pure Newtonian")
    parser.add_argument("--steps", type=int, default=2000, help="truth trajectory length")
    parser.add_argument("--horizon", type=int, default=100, help="rollout length")
    parser.add_argument("--starts", type=int, default=12, help="number of rollout starts")
    parser.add_argument("--epochs", type=int, default=40, help="training epochs")
    parser.add_argument(
        "--edge-features",
        choices=EDGE_FEATURE_MODES,
        default="geometry",
        help=(
            "edge-feature layout: 'geometry' is the original four columns; "
            "'geometry+pair' adds log radius, source mass and log pair kernel, "
            "which make a modified radial exponent linear in the input"
        ),
    )
    parser.add_argument("--hidden", type=int, default=64)
    parser.add_argument("--layers", type=int, default=3)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--json", dest="json_path", default=None)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    device = torch.device("cpu")
    torch.manual_seed(args.seed)

    seed_path = simulated_dir() / "milestone_trajectory.npz"
    if not seed_path.is_file():
        print(f"missing seed trajectory: {seed_path}", file=sys.stderr)
        return 2
    seed = load_trajectory(seed_path)
    G = float(seed["G"])

    # A delta of exactly zero must reproduce the library's Newtonian law, or the
    # comparison against the prior is not the comparison it claims to be.
    reference = compute_gravitational_accelerations(
        seed["positions"][:1], seed["masses"], G=G
    )[0]
    check = perturbed_accelerations(seed["positions"][0], seed["masses"], G, 0.0)
    agreement = float(np.max(np.abs(check - reference)))
    if agreement > 1e-10:
        print(f"delta=0 disagrees with Newtonian gravity by {agreement:.3e}", file=sys.stderr)
        return 2

    print(f"perturbation delta={args.delta:g}  (prior is plain Newtonian)")
    trajectory = generate_perturbed(seed, args.delta, args.steps, G)
    masses = trajectory["masses"]
    dt = float(trajectory["times"][1] - trajectory["times"][0])
    truth_acc = perturbed_accelerations(trajectory["positions"], masses, G, args.delta)
    prior_acc = perturbed_accelerations(trajectory["positions"], masses, G, 0.0)

    split = chronological_split(len(trajectory["positions"]) - 1)
    normalizer = Normalizer.fit(
        masses,
        trajectory["positions"][split.train],
        trajectory["velocities"][split.train],
        truth_acc[split.train],
    )
    # The milestone system is planar, so the out-of-plane axis has a spread near
    # the eps floor Normalizer.fit uses. Dividing that axis by ~1e-8 turns
    # floating-point residue into the loudest term in the loss, and training
    # plateaus almost immediately. Floor each spread at a small fraction of the
    # widest axis so the quiet axis contributes what it physically should:
    # nothing.
    for field in ("pos_std", "vel_std", "acc_std"):
        spread = np.asarray(getattr(normalizer, field), dtype=float)
        floor = 1e-3 * float(spread.max())
        setattr(normalizer, field, np.maximum(spread, floor))
    graphs = trajectory_to_graphs(
        trajectory,
        normalizer,
        accelerations=truth_acc,
        edge_features=args.edge_features,
    )

    model = GNNSurrogate(
        hidden_dim=args.hidden,
        num_mp_layers=args.layers,
        edge_input_dim=edge_feature_dim(args.edge_features),
    )
    began = time.perf_counter()
    train_gnn(
        model, graphs, split, epochs=args.epochs, device=device, seed=args.seed, label="gnn"
    )
    print(f"trained {args.epochs} epochs in {time.perf_counter() - began:.1f}s")

    def prior(positions, velocities):
        return perturbed_accelerations(positions, masses, G, 0.0)

    def surrogate_normalised(positions, velocities):
        graph = state_to_graph(
            positions,
            velocities,
            masses,
            normalizer,
            device,
            G,
            edge_features=args.edge_features,
        )
        with torch.no_grad():
            return np.asarray(model(graph))

    def surrogate(positions, velocities):
        return np.asarray(normalizer.denormalize_acc(surrogate_normalised(positions, velocities)))

    def hybrid(alpha: float):
        def blended(positions, velocities):
            return prior(positions, velocities) + alpha * (
                surrogate(positions, velocities) - prior(positions, velocities)
            )

        return blended

    methods = {
        "newtonian prior": prior,
        "hybrid a=0.5": hybrid(0.5),
        "surrogate": surrogate,
    }

    # Rollout starts from the held-out tail only.
    first = int(split.test[0])
    last_possible = len(trajectory["positions"]) - args.horizon - 1
    if last_possible <= first:
        print("not enough held-out states for a rollout", file=sys.stderr)
        return 2
    count = min(args.starts, last_possible - first + 1)
    starts = np.linspace(first, last_possible, count).astype(int)

    per_start: dict[str, list[float]] = {name: [] for name in methods}
    for start in starts:
        centred = trajectory["positions"][start] - trajectory["positions"][start].mean(axis=0)
        scale = float(np.sqrt((centred**2).sum(axis=1).mean()))
        truth = trajectory["positions"][start : start + args.horizon + 1]
        for name, acc_fn in methods.items():
            per_start[name].append(
                rollout_error(
                    acc_fn,
                    trajectory["positions"][start],
                    trajectory["velocities"][start],
                    dt,
                    args.horizon,
                    truth,
                    scale,
                )
            )

    # One-step error, in normalised units so it is comparable with the
    # benchmark's one-step figures, plus the physical magnitude alongside.
    truth_norm = normalizer.normalize_acc(truth_acc[split.test])
    prior_norm = normalizer.normalize_acc(prior_acc[split.test])
    surrogate_norm = np.stack(
        [
            surrogate_normalised(trajectory["positions"][i], trajectory["velocities"][i])
            for i in split.test
        ]
    )
    one_step = {
        "newtonian prior": float(np.mean((prior_norm - truth_norm) ** 2)),
        "surrogate": float(np.mean((surrogate_norm - truth_norm) ** 2)),
    }
    one_step_physical = {
        "newtonian prior": float(np.mean((prior_acc[split.test] - truth_acc[split.test]) ** 2)),
        "surrogate": float(
            np.mean(
                (
                    np.stack(
                        [
                            surrogate(trajectory["positions"][i], trajectory["velocities"][i])
                            for i in split.test
                        ]
                    )
                    - truth_acc[split.test]
                )
                ** 2
            )
        ),
    }

    print(f"\nRollout RMS error, percent of system size, over {len(starts)} start states")
    print(f"{'method':22s}{'mean':>10s}{'sd':>10s}{'95% CI':>10s}")
    print("-" * 52)
    summaries = {}
    for name, values in per_start.items():
        summary = summarise(values)
        summaries[name] = summary
        print(
            f"{name:22s}{summary['mean'] * 100:9.4f}%"
            f"{summary['sd'] * 100:9.4f}%{summary['ci95'] * 100:9.4f}%"
        )

    print("\nOne-step MSE against the true perturbed acceleration (normalised units)")
    for name, value in one_step.items():
        print(f"  {name:22s}{value:.3e}   (physical {one_step_physical[name]:.3e})")

    baseline = per_start["newtonian prior"]
    print("\nPer-start comparison against the prior (negative = beats the prior)")
    verdicts = {}
    for name, values in per_start.items():
        if name == "newtonian prior":
            continue
        diffs = np.asarray(values) - np.asarray(baseline)
        better = int(np.sum(diffs < 0))
        verdicts[name] = {"mean_diff": float(diffs.mean()), "better_in": better, "n": int(len(diffs))}
        print(f"  {name:22s}{diffs.mean() * 100:+.4f}%  better in {better}/{len(diffs)}")

    result = {
        "delta": args.delta,
        "steps": args.steps,
        "horizon": args.horizon,
        "epochs": args.epochs,
        "edge_features": args.edge_features,
        "summaries": summaries,
        "one_step_mse": one_step,
        "one_step_mse_physical": one_step_physical,
        "vs_prior": verdicts,
    }
    if args.json_path:
        Path(args.json_path).write_text(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
