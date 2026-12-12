"""Phase 18 follow-up: is the residual backbone badly tuned, or just wrong?

`docs/BENCHMARK.md` Phase 18 measured the residual GNN against a misspecified
prior at one configuration -- `residual_scale = 1.0`, the learning rate that
suited the plain arm -- and reported that it recovers only 46% of the correction
the law demands. That leaves an obvious objection open: a model forced to start
from a wrong prior probably needs a different schedule.

This sweeps the residual arm over `(learning rate, residual_scale)` at a given
`epsilon` and reports every cell against the same held-out systems, the same
prior, and plain arms trained with the same learning rates. The question is not
"can the residual arm win" but "is there a configuration where it stops being
two orders of magnitude behind a model with no prior at all".

Invoked from the command line only (nothing imports it); `misspecified_prior.py`
runs one configuration and is not a sweep. Reads the same Phase 17 generated
distribution and writes a single JSON summary of the shape produced by
`misspecified_prior.py`, with one entry per sweep cell.

Run with

    python scripts/sweep_misspecified_prior.py --epsilon 0.5 --systems 50
"""

from __future__ import annotations

import argparse
import itertools
import json
import sys
import time
from pathlib import Path
from types import SimpleNamespace
from typing import cast

import numpy as np
import torch

from nbody_surrogate.dataset import Normalizer, Trajectory, trajectory_to_graphs
from nbody_surrogate.model import GNNSurrogate
from nbody_surrogate.perturbed_law import prior_misspecification
from nbody_surrogate.residual_model import ResidualGNNSurrogate
from nbody_surrogate.training import set_seed, train_gnn

sys.path.insert(0, str(Path(__file__).resolve().parent))

from misspecified_prior import (  # noqa: E402
    G,
    _PriorOnly,
    evaluate_one_step,
    evaluate_rollout,
    model_rollout_fn,
    prior_rollout_fn,
    simulate_under_perturbation,
    true_accelerations,
)
from scripts.generalisation_systems import build_system, split_systems  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--systems", type=int, default=50)
    parser.add_argument("--steps", type=int, default=600)
    parser.add_argument("--stride", type=int, default=2)
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--horizon", type=int, default=60)
    parser.add_argument("--epsilon", type=float, default=0.5)
    parser.add_argument("--lam", type=float, default=None)
    parser.add_argument("--lrs", type=str, default="1e-3,2e-3,5e-3")
    parser.add_argument("--scales", type=str, default="1.0,0.1,0.01")
    parser.add_argument("--seed", type=int, default=18)
    parser.add_argument("--json", dest="json_path", default=None)
    args = parser.parse_args()

    lrs = [float(v) for v in args.lrs.split(",")]
    scales = [float(v) for v in args.scales.split(",")]
    device = torch.device("cpu")

    rng = np.random.default_rng(args.seed)
    systems = [build_system(rng) for _ in range(args.systems)]
    trajectories = [
        simulate_under_perturbation(system, args.steps, args.epsilon, args.lam)
        for system in systems
    ]
    misspecification = float(
        np.mean(
            [
                prior_misspecification(
                    t["positions"], t["masses"], G, args.epsilon, args.lam
                )
                for t in trajectories
            ]
        )
    )
    print(f"prior misspecification: {misspecification:.3%}", flush=True)

    train_idx, val_idx, test_idx = split_systems(args.systems)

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
        out = []
        for i in indices:
            out.extend(
                trajectory_to_graphs(
                    cast(Trajectory, trajectories[int(i)]),
                    normalizer,
                    accelerations=labels[int(i)],
                )[:: args.stride]
            )
        return out

    train_graphs, val_graphs = graphs_for(train_idx), graphs_for(val_idx)
    test_graphs = graphs_for(test_idx)
    combined = train_graphs + val_graphs
    split = SimpleNamespace(
        train=list(range(len(train_graphs))),
        val=list(range(len(train_graphs), len(combined))),
    )

    prior_one_step = evaluate_one_step(_PriorOnly(), test_graphs, device)
    prior_rollouts = np.asarray(
        [
            evaluate_rollout(
                prior_rollout_fn(trajectories[int(i)]), trajectories[int(i)], args.horizon
            )
            for i in test_idx
        ]
    )
    print(
        f"prior one-step {prior_one_step:.3e}  rollout {prior_rollouts.mean():.3e}",
        flush=True,
    )

    def score(model) -> dict:
        model.eval()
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
        residuals, needed = [], []
        stride = max(len(test_graphs) // 200, 1)
        with torch.no_grad():
            for graph in test_graphs[::stride]:
                graph = graph.to(device)
                predictions = model(graph)
                residuals.append(float(torch.mean((predictions - graph.a_prior) ** 2)))
                needed.append(float(torch.mean((graph.y - graph.a_prior) ** 2)))
        residual_energy, correction_energy = float(np.mean(residuals)), float(np.mean(needed))
        return {
            "one_step_mse": one_step,
            "one_step_ratio_to_prior": one_step / prior_one_step,
            "rollout_mean": float(errors.mean()),
            "beaten_in": int(np.sum(errors < prior_rollouts)),
            "residual_fraction": residual_energy / correction_energy
            if correction_energy
            else None,
        }

    def fit(model, lr: float, label: str) -> dict:
        began = time.perf_counter()
        set_seed(args.seed)
        train_gnn(
            model,
            combined,
            split,
            epochs=args.epochs,
            lr=lr,
            device=device,
            seed=args.seed,
            label=label,
        )
        out = score(model)
        fraction = out["residual_fraction"]
        print(
            f"  {label:26s} one-step {out['one_step_mse']:.3e} "
            f"rollout {out['rollout_mean']:.3e} beaten {out['beaten_in']}/12 "
            f"frac {'n/a' if fraction is None else f'{fraction:.3f}'}"
            f"  ({time.perf_counter() - began:.0f}s)",
            flush=True,
        )
        return out

    results: dict[str, dict] = {}
    for lr, scale in itertools.product(lrs, scales):
        key = f"residual|lr={lr}|scale={scale}"
        results[key] = fit(
            ResidualGNNSurrogate(
                node_input_dim=7,
                edge_input_dim=4,
                hidden_dim=64,
                num_mp_layers=3,
                residual_scale=scale,
            ).to(device),
            lr,
            key,
        )

    for lr in lrs:
        key = f"plain|lr={lr}"
        results[key] = fit(
            GNNSurrogate(
                node_input_dim=7, edge_input_dim=4, hidden_dim=64, num_mp_layers=3
            ).to(device),
            lr,
            key,
        )

    summary = {
        "epsilon": args.epsilon,
        "lam": args.lam,
        "epochs": args.epochs,
        "systems": args.systems,
        "stride": args.stride,
        "horizon": args.horizon,
        "seed": args.seed,
        "prior_misspecification": misspecification,
        "prior": {
            "one_step_mse": prior_one_step,
            "rollout_mean": float(prior_rollouts.mean()),
        },
        "results": results,
    }
    if args.json_path:
        path = Path(args.json_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(summary, indent=2) + "\n")
        print(f"wrote {path}")
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
