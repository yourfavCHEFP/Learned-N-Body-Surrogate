"""Cross-system generalisation on a generated distribution, split by system.

The audit found one thing this repository had never measured properly: every
generalisation number came from a handful of committed trajectories, and the
evaluation that produced them was not on the same protocol as everything else.
`README.md` carried it as limitation 4. This closes that row.

The protocol is the one used everywhere else in the package, with one change
that matters: the split is by **system**, not by timestep. A held-out system is
never seen at all -- not its timesteps, not its mass ratio, not its body count --
which is what makes the number a generalisation measurement rather than an
interpolation one.

Both models are ordinary one-step acceleration regressors trained on the same
training systems. The comparison of interest is not GNN against MLP; it is
either of them against the Newtonian prior, on systems none of them have seen.

Run:

    python scripts/generalisation_systems.py --systems 50 --epochs 8
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from types import SimpleNamespace
from typing import cast

import numpy as np
import torch
from torch import nn

from nbody_surrogate.baseline import MLPBaseline
from nbody_surrogate.builders import state_to_graph
from nbody_surrogate.dataset import Normalizer, Trajectory, trajectory_to_graphs
from nbody_surrogate.model import GNNSurrogate
from nbody_surrogate.power_law import kick_drift_kick, power_law_accelerations
from nbody_surrogate.training import set_seed, train_gnn

# The central-difference labels this package trains on are one-step differences,
# so the simulator's timestep and the dt used in every metric must agree.
DT = 0.01
G = 4.0 * np.pi**2


def build_system(rng: np.random.Generator) -> dict:
    """One system drawn from the family the milestone system belongs to.

    Mass ratio, body count (2-4 planets) and eccentricity all vary, which is
    what the audit asked for. Everything is in AU / Msun / yr, so every system
    shares the units the normaliser and the prior are written for.
    """
    n_bodies = int(rng.integers(2, 5))
    masses = [1.0]
    for _ in range(n_bodies):
        # Log-uniform between a super-Earth and a Jupiter, so the sample spans
        # the ratio the audit cared about rather than clustering near one mass.
        masses.append(float(10.0 ** rng.uniform(-6.0, -3.0)))
    axes = np.sort(rng.uniform(0.4, 5.5, size=n_bodies))
    eccentricities = rng.uniform(0.0, 0.4, size=n_bodies)
    return {
        "masses": masses,
        "axes": axes,
        "eccentricities": eccentricities,
        "phases": rng.uniform(0.0, 2.0 * np.pi, size=n_bodies),
    }


def simulate(system: dict, steps: int) -> dict:
    """Integrate one system and return the trajectory in the package's layout."""
    import rebound

    sim = rebound.Simulation()
    sim.units = ("AU", "Msun", "yr")
    sim.integrator = "whfast"
    sim.dt = DT
    sim.add(m=system["masses"][0])
    for mass, axis, eccentricity, phase in zip(
        system["masses"][1:],
        system["axes"],
        system["eccentricities"],
        system["phases"],
        strict=True,
    ):
        sim.add(m=mass, a=float(axis), e=float(eccentricity), f=float(phase))
    sim.move_to_com()

    times = [0.0]
    positions = [np.array([[p.x, p.y, p.z] for p in sim.particles])]
    velocities = [np.array([[p.vx, p.vy, p.vz] for p in sim.particles])]
    for _ in range(steps):
        sim.integrate(sim.t + DT)
        times.append(sim.t)
        positions.append(np.array([[p.x, p.y, p.z] for p in sim.particles]))
        velocities.append(np.array([[p.vx, p.vy, p.vz] for p in sim.particles]))

    return {
        "times": np.asarray(times),
        "positions": np.stack(positions),
        "velocities": np.stack(velocities),
        "masses": np.array(system["masses"], dtype=float),
        "G": np.array(G),
    }


def accelerations_for(trajectory: dict) -> np.ndarray:
    """Newtonian accelerations at every snapshot -- the labels being learned."""
    return np.stack(
        [
            power_law_accelerations(
                positions, trajectory["masses"], float(trajectory["G"]), 0.0
            )
            for positions in trajectory["positions"]
        ]
    )


def prior_accelerations(trajectory: dict):
    """The analytic prior as a rollout function, so it can be scored identically."""

    def acc(positions: np.ndarray, _velocities: np.ndarray) -> np.ndarray:
        return power_law_accelerations(
            positions, trajectory["masses"], float(trajectory["G"]), 0.0
        )

    return acc


def split_systems(count: int, train_frac: float = 0.6, val_frac: float = 0.15):
    """Indices of training, validation and held-out systems -- by system."""
    train_end = int(round(count * train_frac))
    val_end = train_end + int(round(count * val_frac))
    return (
        np.arange(0, train_end),
        np.arange(train_end, val_end),
        np.arange(val_end, count),
    )


def evaluate_one_step(model, graphs, device) -> float:
    """Mean normalised MSE over a list of graphs, one snapshot at a time."""
    model.eval()
    total = 0.0
    with torch.no_grad():
        for graph in graphs:
            graph = graph.to(device)
            total += float(torch.mean((model(graph) - graph.y) ** 2))
    return total / max(len(graphs), 1)


def rollout_error_for(acc_fn, trajectory: dict, scale: float, horizon: int) -> float:
    """Position error after ``horizon`` steps, in the package's usual metric."""
    positions0 = trajectory["positions"][0]
    velocities0 = trajectory["velocities"][0]
    truth = trajectory["positions"][horizon]
    rolled, _ = kick_drift_kick(acc_fn, positions0, velocities0, DT, horizon)
    # `rolled` holds every intermediate step; the metric is the error at the
    # horizon, not across the whole history. Without the index the array
    # broadcasts against `truth` and mixes in the t=0 displacement, which
    # swamps the actual drift and made every candidate look identical.
    return float(np.sqrt(np.mean((rolled[horizon] - truth) ** 2)) / scale)


def model_rollout_accelerations(model, normalizer, masses, device, G_value):
    """A rollout function backed by the trained model, in physical units.

    The model emits normalised accelerations, so they are denormalised here.
    Skipping that step would integrate a quantity that is not acceleration and
    would make every rollout number meaningless.
    """

    def acc(positions: np.ndarray, velocities: np.ndarray) -> np.ndarray:
        graph = state_to_graph(
            positions, velocities, masses, normalizer, device, G_value
        )
        with torch.no_grad():
            prediction = model(graph)
        return prediction.numpy() * normalizer.acc_std + normalizer.acc_mean

    return acc


class FlatMLP(nn.Module):
    """`MLPBaseline` made graph-compatible, so both models train identically.

    `MLPBaseline` takes a flat feature tensor; the training loop hands every
    model a `Data` object. This adapter reads `data.x` and nothing else, which
    is exactly the point of the comparison: the same node features, no
    message passing.
    """

    def __init__(self, input_dim: int = 7, hidden_dim: int = 64):
        super().__init__()
        self.net = MLPBaseline(
            input_dim=input_dim, hidden_dim=hidden_dim, output_dim=3
        )

    def forward(self, data) -> torch.Tensor:
        return self.net(data.x)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--systems", type=int, default=50)
    parser.add_argument("--steps", type=int, default=600)
    parser.add_argument("--stride", type=int, default=3, help="snapshot subsample")
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--horizon", type=int, default=60)
    parser.add_argument("--hidden", type=int, default=64)
    parser.add_argument("--layers", type=int, default=3)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--json", dest="json_path", default=None)
    args = parser.parse_args()

    set_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    device = torch.device("cpu")

    began = time.perf_counter()
    systems = [build_system(rng) for _ in range(args.systems)]
    trajectories = [simulate(system, args.steps) for system in systems]
    print(f"simulated {args.systems} systems in {time.perf_counter() - began:.1f}s")

    train_idx, val_idx, test_idx = split_systems(args.systems)
    print(
        f"systems: {len(train_idx)} train, {len(val_idx)} validation, "
        f"{len(test_idx)} held out"
    )

    # The normaliser is fitted on training systems only, exactly as the rest of
    # the package does -- a scale taken from held-out systems would leak their
    # geometry into every model.
    # Systems have different body counts, so states are pooled as (N, 3) rows
    # rather than concatenated along the body axis. The normaliser only needs
    # per-coordinate statistics, which is what that pooling gives it.
    def pooled(indices, key):
        return np.concatenate(
            [trajectories[i][key].reshape(-1, 3) for i in indices]
        )

    train_masses = np.concatenate([trajectories[i]["masses"] for i in train_idx])
    train_positions = pooled(train_idx, "positions")
    train_velocities = pooled(train_idx, "velocities")
    train_acc = np.concatenate(
        [accelerations_for(trajectories[i]).reshape(-1, 3) for i in train_idx]
    )
    normalizer = Normalizer.fit(
        train_masses, train_positions, train_velocities, train_acc
    )

    def graphs_for(indices) -> list:
        graphs = []
        for i in indices:
            trajectory = trajectories[int(i)]
            graphs.extend(
                trajectory_to_graphs(
                    cast(Trajectory, trajectory),
                    normalizer,
                    accelerations=accelerations_for(trajectory),
                )[:: args.stride]
            )
        return graphs

    train_graphs = graphs_for(train_idx)
    val_graphs = graphs_for(val_idx)
    test_graphs = graphs_for(test_idx)
    print(
        f"graphs: {len(train_graphs)} train, {len(val_graphs)} val, "
        f"{len(test_graphs)} held out"
    )

    combined = train_graphs + val_graphs
    split = SimpleNamespace(
        train=list(range(len(train_graphs))),
        val=list(range(len(train_graphs), len(combined))),
    )

    results: dict[str, dict] = {}
    models = {
        "gnn": GNNSurrogate(
            node_input_dim=7,
            edge_input_dim=4,
            hidden_dim=args.hidden,
            num_mp_layers=args.layers,
        ).to(device),
        "mlp": FlatMLP(input_dim=7, hidden_dim=args.hidden).to(device),
    }
    for name, model in models.items():
        began = time.perf_counter()
        train_gnn(
            model,
            combined,
            split,
            epochs=args.epochs,
            device=device,
            seed=args.seed,
            label=name,
        )
        train_seconds = time.perf_counter() - began
        one_step = evaluate_one_step(model, test_graphs, device)

        prior_errors, model_errors = [], []
        for i in test_idx:
            trajectory = trajectories[int(i)]
            scale = float(
                np.sqrt(np.mean(np.sum(trajectory["positions"][0] ** 2, axis=1)))
            )
            prior_errors.append(
                rollout_error_for(
                    prior_accelerations(trajectory), trajectory, scale, args.horizon
                )
            )
            model_errors.append(
                rollout_error_for(
                    model_rollout_accelerations(
                        model, normalizer, trajectory["masses"], device, float(trajectory["G"])
                    ),
                    trajectory,
                    scale,
                    args.horizon,
                )
            )

        errors = np.asarray(model_errors)
        priors = np.asarray(prior_errors)
        results[name] = {
            "one_step_mse": one_step,
            "train_seconds": round(train_seconds, 2),
            "rollout_mean": float(errors.mean()),
            "prior_mean": float(priors.mean()),
            "better_than_prior_in": int(np.sum(errors < priors)),
            "n_systems": int(len(test_idx)),
        }
        print(
            f"  {name:3s} one-step {one_step:.3e}  rollout {errors.mean():.3e} "
            f"vs prior {priors.mean():.3e}  better in "
            f"{int(np.sum(errors < priors))}/{len(test_idx)}"
        )

    summary = {
        "systems": args.systems,
        "steps": args.steps,
        "stride": args.stride,
        "epochs": args.epochs,
        "horizon": args.horizon,
        "seed": args.seed,
        "split": {
            "train": int(len(train_idx)),
            "val": int(len(val_idx)),
            "test": int(len(test_idx)),
        },
        "results": results,
    }
    if args.json_path:
        path = Path(args.json_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(summary, indent=2) + "\n")
        print(f"wrote {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
