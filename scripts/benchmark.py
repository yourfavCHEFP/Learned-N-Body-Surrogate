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

Two quantities are reported:

  one-step MSE     mean squared error of the predicted acceleration against the
                   held-out labels, in normalised units, plus the analytical
                   prior's error as a floor.
  rollout error    RMS position error against the recorded REBOUND trajectory
                   over the horizon, scaled by the system's RMS body separation
                   so it reads as a fraction of the system size.

Usage:
    python scripts/benchmark.py
    python scripts/benchmark.py --steps 200 --json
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


def one_step_errors(
    split_dir: Path, normalizer: Normalizer, limit: int
) -> dict[str, float]:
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
    parser = argparse.ArgumentParser(description="Benchmark surrogates against an integrator.")
    parser.add_argument("--split-dir", type=Path, help="checkpoint directory to benchmark")
    parser.add_argument("--steps", type=int, default=100, help="rollout horizon in steps")
    parser.add_argument("--limit", type=int, default=0, help="cap the one-step sample count")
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

    start = test_start_index(split_dir, n_states=len(times))
    horizon = min(args.steps, len(times) - start - 1)
    if horizon < 1:
        print("not enough held-out states for a rollout", file=sys.stderr)
        return 1

    device = torch.device("cpu")
    gnn_model, gnn_config = build_gnn(split_dir, device)
    mlp_model, mlp_config = build_mlp(split_dir, device, len(masses))
    acc_fns = make_acceleration_fns(
        {"gnn": gnn_model, "mlp": mlp_model}, normalizer, masses, G, device
    )

    centred = positions[start] - positions[start].mean(axis=0)
    scale = float(np.sqrt((centred**2).sum(axis=1).mean()))
    truth = positions[start : start + horizon + 1]

    results: dict[str, dict[str, float]] = {}
    for name, acc_fn in acc_fns.items():
        began = time.perf_counter()
        predicted = integrate(acc_fn, positions[start], velocities[start], dt, horizon)
        elapsed = time.perf_counter() - began
        error = float(np.sqrt(((predicted - truth) ** 2).sum(axis=2).mean()))
        results[name] = {
            "rollout_rms_error": error,
            "rollout_error_fraction": error / scale,
            "final_error_fraction": float(
                np.sqrt(((predicted[-1] - truth[-1]) ** 2).sum(axis=1).mean()) / scale
            ),
            "seconds": elapsed,
        }

    one_step = one_step_errors(split_dir, normalizer, args.limit)
    for name in results:
        if name in one_step:
            results[name]["one_step_mse"] = one_step[name]

    payload = {
        "split_dir": split_dir.name,
        "start_index": start,
        "steps": horizon,
        "dt": dt,
        "n_bodies": len(masses),
        "separations_rms": scale,
        "gnn_config": gnn_config,
        "mlp_config": mlp_config,
        "results": results,
    }

    if args.json:
        print(json.dumps(payload, indent=2))
        return 0

    print(f"split {split_dir.name}  start {start}  steps {horizon}  dt {dt:.6g}")
    print(f"RMS body separation at start: {scale:.6g}\n")
    header = (
        f"{'method':<16}{'one-step MSE':>14}{'rollout RMS':>14}{'final err':>12}{'seconds':>10}"
    )
    print(header)
    print("-" * len(header))
    for name, metrics in results.items():
        one = f"{metrics['one_step_mse']:.3e}" if "one_step_mse" in metrics else "--"
        print(
            f"{name:<16}{one:>14}{metrics['rollout_error_fraction'] * 100:>13.4f}%"
            f"{metrics['final_error_fraction'] * 100:>11.4f}%{metrics['seconds']:>10.2f}"
        )
    print("\nOne-step MSE is in normalised units; rollout errors are fractions of system size.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
