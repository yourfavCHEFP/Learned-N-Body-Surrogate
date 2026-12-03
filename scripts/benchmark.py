"""
scripts/benchmark.py

Compare the learned surrogates against a symplectic integrator on identical
states, identical timesteps and identical horizons.

The audit's central charge is that the project never established whether the GNN
beats conventional numerical integration at all, and that its headline ratios
came from comparing against a mis-loaded baseline checkpoint rather than against
any real method. This harness makes the comparison explicit and reproducible.

Three methods are integrated from the same state for the same number of steps:

  velocity-verlet  analytic Newtonian force law inside a kick-drift-kick
                   integrator. This *is* the dynamics that generated the labels,
                   so it is the reference the surrogates are measured against,
                   not a competitor to be beaten.
  gnn              the Phase 1 chronological-split GNN checkpoint
  mlp              the Phase 1 chronological-split MLP checkpoint

Rollouts are repeated from several start states spread across the held-out
region, and every reported figure is the mean over those starts with a 95%
confidence interval. A single rollout is one realisation of a chaotic system,
so quoting it alone overstates what is known; the spread is the result.

Because all methods are integrated from identical states, the comparison is
paired: the interesting quantity is the per-start difference between two methods,
which removes the large variance that comes from some start states simply being
harder than others.

Usage:
    python scripts/benchmark.py
    python scripts/benchmark.py --starts 12 --steps 100 --json
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections.abc import Callable
from pathlib import Path

import numpy as np
import torch
from scipy import stats

from nbody_surrogate.baseline import MLPBaseline
from nbody_surrogate.builders import state_to_graph, state_to_mlp_input
from nbody_surrogate.dataset import (
    Normalizer,
    compute_gravitational_accelerations,
    load_trajectory,
    trajectory_to_graphs,
)
from nbody_surrogate.model import GNNSurrogate
from nbody_surrogate.paths import checkpoints_dir, milestone_trajectory

AccelerationFn = Callable[[np.ndarray, np.ndarray], np.ndarray]

SPLIT_DIR = "phase1_chronological_differenced"


def load_split_dir(explicit: Path | None) -> Path:
    """Directory holding the checkpoints and the split metadata to benchmark."""
    return explicit or checkpoints_dir() / SPLIT_DIR


def test_start_index(split_dir: Path, n_states: int) -> int:
    """First held-out state index, taken from the run's own metadata.

    Falling back to the last 15% keeps the harness usable when a checkpoint
    directory predates the provenance work and has no sidecar -- which is the
    situation for every September artifact (see docs/PROVENANCE.md).
    """
    meta = split_dir / "gnn.meta.json"
    if meta.is_file():
        split = json.loads(meta.read_text())["config"]["split"]
        return int(split["test_first_last"][0])
    return int(n_states * 0.85)


def choose_starts(first: int, last_possible: int, count: int) -> list[int]:
    """Evenly spaced rollout start indices across the held-out region.

    Even spacing rather than random sampling keeps the harness deterministic, so
    a change in the reported numbers means a change in the models, not in the
    draw.
    """
    if count <= 1 or last_possible <= first:
        return [first]
    grid = np.linspace(first, last_possible, count)
    return sorted({int(round(value)) for value in grid})


def make_blend(
    prior: AccelerationFn, surrogate: AccelerationFn, alpha: float
) -> AccelerationFn:
    """Trust-region blend of the analytical prior and a surrogate.

    ``alpha = 0`` reproduces velocity-Verlet exactly and ``alpha = 1`` is the pure
    surrogate, so a sweep over alpha asks a specific question: how much of an
    exact acceleration budget has to be replaced by the model before the rollout
    degrades? On a dataset whose labels *are* the analytical force, any alpha
    above zero can only add error, and the sweep measures how fast.
    """

    def blended(positions: np.ndarray, velocities: np.ndarray) -> np.ndarray:
        prior_acc = prior(positions, velocities)
        model_acc = surrogate(positions, velocities)
        return prior_acc + alpha * (model_acc - prior_acc)

    return blended


def build_gnn(split_dir: Path, device: torch.device) -> tuple[GNNSurrogate, dict]:
    """Load the GNN with the architecture its sidecar records."""
    meta_path = split_dir / "gnn.meta.json"
    meta = json.loads(meta_path.read_text()) if meta_path.is_file() else {}
    config = meta.get("config", {}).get("gnn", {"hidden_dim": 64, "num_mp_layers": 3})
    model = GNNSurrogate(**config)
    model.load_state_dict(torch.load(split_dir / "gnn.pt", map_location="cpu", weights_only=True))
    return model.to(device).eval(), config


def build_mlp(split_dir: Path, device: torch.device, n_bodies: int) -> tuple[MLPBaseline, dict]:
    """Load the MLP baseline with the architecture its sidecar records."""
    meta_path = split_dir / "mlp.meta.json"
    meta = json.loads(meta_path.read_text()) if meta_path.is_file() else {}
    config = meta.get("config", {}).get("mlp", {"hidden_dim": 128, "n_layers": 2})
    model = MLPBaseline(input_dim=n_bodies * 7, output_dim=n_bodies * 3, **config)
    model.load_state_dict(torch.load(split_dir / "mlp.pt", map_location="cpu", weights_only=True))
    return model.to(device).eval(), config


def make_acceleration_fns(
    models: dict, normalizer: Normalizer, masses: np.ndarray, G: float, device: torch.device
) -> dict[str, AccelerationFn]:
    """Wrap each model as a physical-units acceleration function a(positions, velocities)."""

    def analytic(positions: np.ndarray, velocities: np.ndarray) -> np.ndarray:
        return compute_gravitational_accelerations(positions[None], masses, G=G)[0]

    def gnn(positions: np.ndarray, velocities: np.ndarray) -> np.ndarray:
        graph = state_to_graph(positions, velocities, masses, normalizer, device, G)
        with torch.no_grad():
            predicted = models["gnn"](graph).cpu().numpy()
        return np.asarray(normalizer.denormalize_acc(predicted))

    def mlp(positions: np.ndarray, velocities: np.ndarray) -> np.ndarray:
        flat = state_to_mlp_input(positions, velocities, masses, normalizer, device)
        with torch.no_grad():
            predicted = models["mlp"](flat).cpu().numpy()
        return np.asarray(normalizer.denormalize_acc(predicted.reshape(len(masses), 3)))

    return {"velocity-verlet": analytic, "gnn": gnn, "mlp": mlp}


def integrate(
    acc_fn: AccelerationFn, positions: np.ndarray, velocities: np.ndarray, dt: float, steps: int
) -> np.ndarray:
    """Kick-drift-kick integration, returning the positions at every step.

    The first half-kick uses the acceleration at the current state; for the
    learned models that includes the current velocities, which is why the
    acceleration function takes both.
    """
    positions = positions.copy()
    velocities = velocities.copy()
    history = [positions.copy()]
    for _ in range(steps):
        p_half = velocities + 0.5 * dt * acc_fn(positions, velocities)
        positions_next = positions + dt * p_half
        velocities_next = p_half + 0.5 * dt * acc_fn(positions_next, p_half)
        positions, velocities = positions_next, velocities_next
        history.append(positions.copy())
    return np.stack(history)


def summarise(values: list[float]) -> dict[str, float]:
    """Mean, standard deviation and 95% confidence half-width for a sample.

    A t-interval rather than a normal one because the number of rollout starts is
    small (a dozen or so), where the normal approximation understates the width.
    """
    arr = np.asarray(values, dtype=float)
    n = int(arr.size)
    mean = float(arr.mean())
    if n < 2:
        return {"n": n, "mean": mean, "sd": 0.0, "ci95": 0.0, "median": mean,
                "min": mean, "max": mean}
    sd = float(arr.std(ddof=1))
    half_width = float(stats.t.ppf(0.975, n - 1) * sd / np.sqrt(n))
    return {
        "n": n,
        "mean": mean,
        "sd": sd,
        "ci95": half_width,
        "median": float(np.median(arr)),
        "min": float(arr.min()),
        "max": float(arr.max()),
    }


def paired_difference(treatment: list[float], control: list[float]) -> dict[str, float]:
    """Summarise a per-start difference, plus how often it favours the treatment."""
    differences = [a - b for a, b in zip(treatment, control, strict=True)]
    summary = summarise(differences)
    summary["treatment_better_in"] = sum(1 for d in differences if d < 0)
    return summary


def one_step_errors(split_dir: Path, normalizer: Normalizer, limit: int) -> dict[str, float]:
    """Mean squared one-step acceleration error on the held-out tail."""
    trajectory = load_trajectory(milestone_trajectory())
    graphs = trajectory_to_graphs(trajectory, normalizer=normalizer)
    start = test_start_index(split_dir, n_states=len(trajectory["times"]))
    held_out = graphs[start:]
    if limit:
        held_out = held_out[:limit]

    device = torch.device("cpu")
    n_bodies = len(trajectory["masses"])
    gnn_model, _ = build_gnn(split_dir, device)
    mlp_model, _ = build_mlp(split_dir, device, n_bodies)

    errors: dict[str, float] = {"analytic-prior": 0.0, "gnn": 0.0, "mlp": 0.0}
    with torch.no_grad():
        for graph in held_out:
            errors["analytic-prior"] += float(((graph.a_prior - graph.y) ** 2).sum())
            errors["gnn"] += float(((gnn_model(graph) - graph.y) ** 2).sum())
            flat = state_to_mlp_input(
                graph.x[:, 1:4].numpy(),
                graph.x[:, 4:7].numpy(),
                trajectory["masses"],
                normalizer,
                device,
            )
            predicted = mlp_model(flat).reshape(-1, 3)
            errors["mlp"] += float(((predicted - graph.y) ** 2).sum())

    n_elements = sum(graph.y.numel() for graph in held_out)
    return {name: total / n_elements for name, total in errors.items()}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Benchmark surrogates against an integrator, over several start states."
    )
    parser.add_argument("--split-dir", type=Path, help="checkpoint directory to benchmark")
    parser.add_argument("--steps", type=int, default=100, help="rollout horizon in steps")
    parser.add_argument("--starts", type=int, default=12, help="number of start states to sweep")
    parser.add_argument("--limit", type=int, default=0, help="cap the one-step sample count")
    parser.add_argument(
        "--alphas",
        help="comma-separated trust-region weights to sweep, e.g. 0,0.25,0.5,1",
    )
    parser.add_argument("--json", action="store_true", help="print JSON instead of a table")
    args = parser.parse_args(argv)

    split_dir = load_split_dir(args.split_dir)
    trajectory = load_trajectory(milestone_trajectory())
    normalizer = Normalizer.load(split_dir / "normalizer.npz")

    positions = trajectory["positions"]
    velocities = trajectory["velocities"]
    masses = trajectory["masses"]
    G = trajectory["G"]
    times = trajectory["times"]
    dt = float(times[1] - times[0])

    first = test_start_index(split_dir, n_states=len(times))
    horizon = min(args.steps, len(times) - first - 1)
    if horizon < 1:
        print("not enough held-out states for a rollout", file=sys.stderr)
        return 1

    starts = choose_starts(first, len(times) - horizon - 1, args.starts)

    device = torch.device("cpu")
    gnn_model, gnn_config = build_gnn(split_dir, device)
    mlp_model, mlp_config = build_mlp(split_dir, device, len(masses))
    acc_fns = make_acceleration_fns(
        {"gnn": gnn_model, "mlp": mlp_model}, normalizer, masses, G, device
    )
    if args.alphas:
        alphas = [float(value) for value in args.alphas.split(",")]
        prior_fn = acc_fns["velocity-verlet"]
        acc_fns = {
            f"blend a={alpha:g}": make_blend(prior_fn, acc_fns["gnn"], alpha)
            for alpha in alphas
        }

    per_start: dict[str, list[float]] = {name: [] for name in acc_fns}
    per_start_seconds: dict[str, list[float]] = {name: [] for name in acc_fns}
    for start in starts:
        centred = positions[start] - positions[start].mean(axis=0)
        scale = float(np.sqrt((centred**2).sum(axis=1).mean()))
        truth = positions[start : start + horizon + 1]
        for name, acc_fn in acc_fns.items():
            began = time.perf_counter()
            predicted = integrate(acc_fn, positions[start], velocities[start], dt, horizon)
            per_start_seconds[name].append(time.perf_counter() - began)
            error = float(np.sqrt(((predicted - truth) ** 2).sum(axis=2).mean()))
            per_start[name].append(error / scale)

    summaries = {name: summarise(values) for name, values in per_start.items()}
    comparisons: dict[str, dict[str, float]] = {}
    if "velocity-verlet" in per_start:
        for name in per_start:
            if name != "velocity-verlet":
                comparisons[f"{name} vs velocity-verlet"] = paired_difference(
                    per_start[name], per_start["velocity-verlet"]
                )
    if "gnn" in per_start and "mlp" in per_start:
        comparisons["gnn vs mlp"] = paired_difference(per_start["gnn"], per_start["mlp"])

    one_step = one_step_errors(split_dir, normalizer, args.limit)
    for name in summaries:
        if name in one_step:
            summaries[name]["one_step_mse"] = one_step[name]
        summaries[name]["seconds_mean"] = float(np.mean(per_start_seconds[name]))

    payload = {
        "split_dir": split_dir.name,
        "starts": starts,
        "steps": horizon,
        "dt": dt,
        "n_bodies": len(masses),
        "gnn_config": gnn_config,
        "mlp_config": mlp_config,
        "results": summaries,
        "paired": comparisons,
        "per_start_error_fraction": per_start,
    }

    if args.json:
        print(json.dumps(payload, indent=2))
        return 0

    print(f"split {split_dir.name}  starts {len(starts)}  steps {horizon}  dt {dt:.6g}")
    print(f"start indices {starts[0]}..{starts[-1]}\n")
    header = (
        f"{'method':<16}{'mean':>10}{'sd':>10}{'95% CI':>10}"
        f"{'median':>10}{'one-step MSE':>15}"
    )
    print(f"Rollout RMS error, percent of system size, over {len(starts)} start states")
    print(header)
    print("-" * len(header))
    for name, summary in summaries.items():
        one = f"{summary['one_step_mse']:.3e}" if "one_step_mse" in summary else "--"
        print(
            f"{name:<16}{summary['mean'] * 100:>9.4f}%{summary['sd'] * 100:>9.4f}%"
            f"{summary['ci95'] * 100:>9.4f}%{summary['median'] * 100:>9.4f}%{one:>15}"
        )

    if comparisons:
        print("\nPaired differences per start (negative means the first method is better)")
        for label, summary in comparisons.items():
            left, right = label.split(" vs ")
            print(
                f"  {left} - {right}: {summary['mean'] * 100:+.4f}% "
                f"(95% CI {summary['ci95'] * 100:.4f}%), "
                f"{left} better in {summary['treatment_better_in']}/{summary['n']} starts"
            )
    print("\nOne-step MSE is in normalised units; errors are fractions of system size.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
