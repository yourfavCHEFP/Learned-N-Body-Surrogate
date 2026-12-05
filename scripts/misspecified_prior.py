"""Phase 18: a target the analytic prior cannot express.

`README.md` limitation 1 has stood since the beginning: on every dataset in this
repository the Newtonian prior reproduces the label almost exactly, so a residual
model has nothing to learn and any "the model beats the prior" claim is impossible
to make. Phase 17 measured the consequence -- the prior scored `1.71e-03` while both
models scored 50-100x worse -- but it could not say whether that is a fact about the
models or a fact about the dataset.

This script changes the dataset instead of the model. Truth is integrated under the
soft-Yukawa law in `nbody_surrogate.perturbed_law`, whose deviation from Newtonian is
set by `--epsilon`, while the prior the models are given stays plain Newtonian. The
prior is therefore wrong by a known, measurable amount, and the question becomes
answerable: when there is something to learn, does a residual model learn it?

Protocol is Phase 17's, unchanged, so the two tables stay comparable: 50 systems from
the same seeded generator, split by system 30/8/12, normaliser fitted on training
systems only, rollout scored with the shared kick-drift-kick integrator.

Callers: none yet -- this is a study entry point, run directly (see the command at
the bottom of this docstring) and covered by `tests/test_misspecified_prior.py`.
`scripts/perturbed_regime.py` shifts the radial exponent instead, which is a
different family of deviation and does not exercise the residual path.

Run:

    python scripts/misspecified_prior.py --epsilon 0.5 --epochs 60
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from types import SimpleNamespace
from typing import cast

import numpy as np
import torch

from nbody_surrogate.builders import state_to_graph
from nbody_surrogate.dataset import Normalizer, Trajectory, trajectory_to_graphs
from nbody_surrogate.model import GNNSurrogate
from nbody_surrogate.perturbed_law import (
    prior_misspecification,
    soft_yukawa_accelerations,
)
from nbody_surrogate.power_law import kick_drift_kick, power_law_accelerations
from nbody_surrogate.residual_model import ResidualGNNSurrogate
from nbody_surrogate.training import set_seed, train_gnn

# Run as a script (`python scripts/...`) the repo root is not on sys.path, so the
# Phase 17 helpers this study reuses would not import. Reusing them rather than
# copying them keeps the generator and split identical between the two phases.
if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.generalisation_systems import build_system, split_systems  # noqa: E402

# Same step size as every other phase; the truth and the rollout must agree on it
# or the rollout error measures integrator disagreement instead of model error.
DT = 0.01
G = 4.0 * np.pi**2


def simulate_under_perturbation(
    system: dict, steps: int, epsilon: float, lam: float | None
) -> dict:
    """Integrate one system under the perturbed law.

    The initial state comes from the same construction Phase 17 uses, so the only
    difference between the two studies is the force law.
    """
    import rebound

    masses = np.array(system["masses"], dtype=float)
    sim = rebound.Simulation()
    sim.units = ("AU", "Msun", "yr")
    sim.integrator = "whfast"
    sim.dt = DT
    sim.add(m=masses[0])
    for mass, axis, eccentricity, phase in zip(
        masses[1:],
        system["axes"],
        system["eccentricities"],
        system["phases"],
        strict=True,
    ):
        sim.add(m=mass, a=float(axis), e=float(eccentricity), f=float(phase))
    sim.move_to_com()

    positions0 = np.array([[p.x, p.y, p.z] for p in sim.particles])
    velocities0 = np.array([[p.vx, p.vy, p.vz] for p in sim.particles])

    def acceleration(positions: np.ndarray, _velocities: np.ndarray) -> np.ndarray:
        return soft_yukawa_accelerations(positions, masses, G, epsilon, lam)

    positions, velocities = kick_drift_kick(
        acceleration, positions0, velocities0, DT, steps
    )
    return {
        "times": np.arange(steps + 1) * DT,
        "positions": positions,
        "velocities": velocities,
        "masses": masses,
        "G": np.array(G),
    }


def true_accelerations(trajectory: dict, epsilon: float, lam: float | None) -> np.ndarray:
    """Labels: the perturbed law evaluated at every recorded state."""
    return soft_yukawa_accelerations(
        trajectory["positions"],
        trajectory["masses"],
        float(trajectory["G"]),
        epsilon,
        lam,
    )


def prior_rollout_fn(trajectory: dict):
    """The formula the models are given -- plain Newtonian, deliberately wrong."""
    masses = trajectory["masses"]

    def acc(positions: np.ndarray, _velocities: np.ndarray) -> np.ndarray:
        return power_law_accelerations(positions, masses, float(trajectory["G"]), 0.0)

    return acc


def model_rollout_fn(model, normalizer, trajectory: dict, device):
    """Rollout under the model, denormalised back into acceleration units."""
    masses = trajectory["masses"]
    G_value = float(trajectory["G"])

    def acc(positions: np.ndarray, velocities: np.ndarray) -> np.ndarray:
        graph = state_to_graph(positions, velocities, masses, normalizer, device, G_value)
        with torch.no_grad():
            prediction = model(graph)
        return prediction.numpy() * normalizer.acc_std + normalizer.acc_mean

    return acc


def evaluate_one_step(model, graphs, device) -> float:
    model.eval()
    total = 0.0
    with torch.no_grad():
        for graph in graphs:
            graph = graph.to(device)
            total += float(torch.mean((model(graph) - graph.y) ** 2))
    return total / max(len(graphs), 1)


def evaluate_rollout(acc_fn, trajectory: dict, horizon: int) -> float:
    """Position error at the horizon, relative to the system's own scale."""
    positions0 = trajectory["positions"][0]
    velocities0 = trajectory["velocities"][0]
    scale = float(np.sqrt(np.mean(np.sum(positions0**2, axis=1))))
    rolled, _ = kick_drift_kick(acc_fn, positions0, velocities0, DT, horizon)
    return float(
        np.sqrt(np.mean((rolled[horizon] - trajectory["positions"][horizon]) ** 2))
        / scale
    )


def priority_one_step(prior_value: float, model_value: float) -> float | None:
    """Model error expressed in units of the prior's own error."""
    return model_value / prior_value if prior_value else None


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--systems", type=int, default=50)
    parser.add_argument("--steps", type=int, default=600)
    parser.add_argument("--stride", type=int, default=2)
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--horizon", type=int, default=60)
    parser.add_argument("--hidden", type=int, default=64)
    parser.add_argument("--layers", type=int, default=3)
    parser.add_argument("--epsilon", type=float, default=0.5, help="softening length")
    parser.add_argument("--lam", type=float, default=None, help="Yukawa screening")
    parser.add_argument("--residual-scale", type=float, default=1.0)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=18)
    parser.add_argument("--json", dest="json_path", default=None)
    args = parser.parse_args()

    set_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    device = torch.device("cpu")

    began = time.perf_counter()
    systems = [build_system(rng) for _ in range(args.systems)]
    trajectories = [
        simulate_under_perturbation(system, args.steps, args.epsilon, args.lam)
        for system in systems
    ]
    print(
        f"simulated {args.systems} systems under eps={args.epsilon}, lam={args.lam} "
        f"in {time.perf_counter() - began:.1f}s"
    )

    misspecification = float(
        np.mean(
            [
                prior_misspecification(
                    trajectory["positions"],
                    trajectory["masses"],
                    G,
                    args.epsilon,
                    args.lam,
                )
                for trajectory in trajectories
            ]
        )
    )
    print(f"prior misspecification: {misspecification:.3%} of the true force")

    train_idx, val_idx, test_idx = split_systems(args.systems)
    print(
        f"systems: {len(train_idx)} train, {len(val_idx)} validation, "
        f"{len(test_idx)} held out"
    )

    def pooled(indices, key):
        return np.concatenate([trajectories[i][key].reshape(-1, 3) for i in indices])

    labels = [true_accelerations(t, args.epsilon, args.lam) for t in trajectories]
    normalizer = Normalizer.fit(
        np.concatenate([trajectories[i]["masses"] for i in train_idx]),
        pooled(train_idx, "positions"),
        pooled(train_idx, "velocities"),
        np.concatenate([labels[i].reshape(-1, 3) for i in train_idx]),
    )

    def graphs_for(indices) -> list:
        graphs = []
        for i in indices:
            graphs.extend(
                trajectory_to_graphs(
                    cast(Trajectory, trajectories[int(i)]),
                    normalizer,
                    accelerations=labels[int(i)],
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

    # What the formula alone scores. Every model is reported relative to this, so
    # a ratio of 1.0 reads as "no better than the prior it was given".
    prior_one_step = evaluate_one_step(_PriorOnly(), test_graphs, device)
    prior_rollouts = np.asarray(
        [
            evaluate_rollout(
                prior_rollout_fn(trajectories[int(i)]), trajectories[int(i)], args.horizon
            )
            for i in test_idx
        ]
    )
    print(f"  prior    one-step {prior_one_step:.3e}  rollout {prior_rollouts.mean():.3e}")

    results: dict[str, dict] = {
        "prior": {
            "one_step_mse": prior_one_step,
            "one_step_ratio_to_prior": 1.0,
            "rollout_mean": float(prior_rollouts.mean()),
            "beaten_in": 0,
            "n_systems": int(len(test_idx)),
        }
    }

    models = {
        "residual": ResidualGNNSurrogate(
            node_input_dim=7,
            edge_input_dim=4,
            hidden_dim=args.hidden,
            num_mp_layers=args.layers,
            residual_scale=args.residual_scale,
        ).to(device),
        "plain": GNNSurrogate(
            node_input_dim=7,
            edge_input_dim=4,
            hidden_dim=args.hidden,
            num_mp_layers=args.layers,
        ).to(device),
    }

    for name, model in models.items():
        began = time.perf_counter()
        train_gnn(
            model,
            combined,
            split,
            epochs=args.epochs,
            lr=args.lr,
            device=device,
            seed=args.seed,
            label=name,
        )
        seconds = time.perf_counter() - began
        one_step = evaluate_one_step(model, test_graphs, device)

        errors = np.asarray(
            [
                evaluate_rollout(
                    model_rollout_fn(model, normalizer, trajectories[int(i)], device),
                    trajectories[int(i)],
                    args.horizon,
                )
                for i in test_idx
            ]
        )

        # How much of the correction the model actually produces, against how much
        # the true law differs from the prior. This separates "learned the
        # correction" from "ignored the prior" and from "learned nothing".
        model.eval()
        residuals, needed = [], []
        stride = max(len(test_graphs) // 200, 1)
        with torch.no_grad():
            for graph in test_graphs[::stride]:
                graph = graph.to(device)
                predictions = model(graph)
                residuals.append(float(torch.mean((predictions - graph.a_prior) ** 2)))
                needed.append(float(torch.mean((graph.y - graph.a_prior) ** 2)))

        residual_energy = float(np.mean(residuals))
        correction_energy = float(np.mean(needed))
        results[name] = {
            "one_step_mse": one_step,
            "one_step_ratio_to_prior": priority_one_step(prior_one_step, one_step),
            "rollout_mean": float(errors.mean()),
            "beaten_in": int(np.sum(errors < prior_rollouts)),
            "train_seconds": round(seconds, 1),
            "residual_energy": residual_energy,
            "correction_energy": correction_energy,
            "residual_fraction": residual_energy / correction_energy
            if correction_energy
            else None,
            "n_systems": int(len(test_idx)),
        }
        fraction = results[name]["residual_fraction"]
        # A perfectly specified prior scores exactly zero error, so the ratio is
        # undefined there; the control arm (epsilon 0) exercises that path.
        ratio = results[name]["one_step_ratio_to_prior"]
        ratio_text = f"{ratio:.3f}x prior" if ratio is not None else "n/a (prior exact)"
        fraction_text = f"{fraction:.3f}" if fraction is not None else "n/a"
        print(
            f"  {name:8s} one-step {one_step:.3e} "
            f"({ratio_text})  "
            f"rollout {errors.mean():.3e}  "
            f"beaten {int(np.sum(errors < prior_rollouts))}/{len(test_idx)}  "
            f"residual/correction {fraction_text}"
        )

    summary = {
        "systems": args.systems,
        "steps": args.steps,
        "stride": args.stride,
        "epochs": args.epochs,
        "horizon": args.horizon,
        "epsilon": args.epsilon,
        "lam": args.lam,
        "residual_scale": args.residual_scale,
        "lr": args.lr,
        "seed": args.seed,
        "prior_misspecification": misspecification,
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


class _PriorOnly:
    """The analytic prior dressed as a model, so it scores through the same code."""

    def eval(self):
        return self

    def __call__(self, graph):
        return graph.a_prior


if __name__ == "__main__":
    raise SystemExit(main())
