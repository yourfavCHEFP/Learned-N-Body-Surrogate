"""Phase 1 report: one command, honest numbers.

This script is the Phase 1 done-check. Everything it prints is produced under a
protocol that measures what the claims say:

  * chronological split with an embargo (the test block is the trajectory tail)
  * normaliser fitted on the training slice only
  * one-step targets from central differences of the simulated velocities
  * rollout energy reported as max over time of |dE/E_0|, not one endpoint
  * identical integrator and split for the GNN and the MLP baseline
  * provenance (git sha, seed, config, checkpoint and normaliser hashes) written
    next to every result, so a number can be traced to what produced it

Usage:
    python phase1_report.py
    python phase1_report.py --compare-splits      # also report the leaked split
    python phase1_report.py --label-source analytic
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from rollout import compute_energy, rollout_trajectory

from nbody_surrogate.baseline import MLPBaseline
from nbody_surrogate.dataset import load_trajectory, trajectory_to_graphs
from nbody_surrogate.model import GNNSurrogate
from nbody_surrogate.paths import checkpoints_dir, milestone_trajectory, results_dir
from nbody_surrogate.protocol import (
    checkpoint_metadata,
    chronological_split,
    energy_drift_stats,
    fit_normalizer_on_train,
    label_disagreement,
    random_split_indices,
    split_leakage,
    write_metadata,
)
from nbody_surrogate.training import (
    mlp_arrays,
    predict_gnn,
    predict_mlp,
    regression_metrics,
    set_seed,
    train_gnn,
    train_mlp,
)

# Absolute paths resolved from the package, so the report runs from any
# directory rather than only from the repository root (nbody_surrogate.paths).
DATA_PATH = milestone_trajectory()
RESULTS_DIR = results_dir()
CHECKPOINT_DIR = checkpoints_dir()

GNN_CONFIG = dict(hidden_dim=64, num_mp_layers=3)
MLP_CONFIG = dict(hidden_dim=128, n_layers=2)


def _build_models(n_bodies: int, node_dim: int, edge_dim: int, device):
    gnn = GNNSurrogate(
        node_input_dim=node_dim,
        edge_input_dim=edge_dim,
        hidden_dim=GNN_CONFIG["hidden_dim"],
        num_mp_layers=GNN_CONFIG["num_mp_layers"],
    ).to(device)
    mlp = MLPBaseline(
        input_dim=n_bodies * 7,
        hidden_dim=MLP_CONFIG["hidden_dim"],
        output_dim=n_bodies * 3,
        n_layers=MLP_CONFIG["n_layers"],
    ).to(device)
    return gnn, mlp


def _rollout_and_score(
    model,
    is_gnn: bool,
    trajectory,
    normalizer,
    start_index: int,
    n_steps: int,
    dt: float,
    device,
    n_bodies: int,
):
    """Roll forward from `start_index` and score against REBOUND ground truth."""
    positions = trajectory["positions"]
    velocities = trajectory["velocities"]
    masses = trajectory["masses"]
    G = trajectory["G"]

    pred_pos, pred_vel = rollout_trajectory(
        positions[start_index],
        velocities[start_index],
        masses,
        model,
        n_steps,
        dt,
        device,
        normalizer,
        G,
        is_gnn=is_gnn,
    )

    n_avail = min(n_steps + 1, len(positions) - start_index)
    true_pos = positions[start_index : start_index + n_avail]
    true_vel = velocities[start_index : start_index + n_avail]
    pred_pos = pred_pos[:n_avail]
    pred_vel = pred_vel[:n_avail]

    pos_err = np.linalg.norm(pred_pos - true_pos, axis=2).mean(axis=1)

    energies = np.array(
        [compute_energy(p, v, masses, G) for p, v in zip(pred_pos, pred_vel, strict=True)]
    )
    true_energies = np.array(
        [compute_energy(p, v, masses, G) for p, v in zip(true_pos, true_vel, strict=True)]
    )

    return {
        "steps": int(n_avail - 1),
        "final_mean_position_error_au": float(pos_err[-1]),
        "time_avg_mean_position_error_au": float(pos_err.mean()),
        "max_mean_position_error_au": float(pos_err.max()),
        "energy": energy_drift_stats(energies),
        "reference_energy": energy_drift_stats(true_energies),
    }


def run_protocol(
    trajectory,
    split,
    label_source: str,
    epochs: int,
    seed: int,
    device,
    verbose: bool = True,
) -> dict:
    """Full protocol: fit on train, score one-step on test, roll out, drift."""
    n_bodies = len(trajectory["masses"])

    normalizer = fit_normalizer_on_train(trajectory, split, source=label_source)
    graphs = trajectory_to_graphs(
        trajectory, normalizer=normalizer, label_source=label_source
    )
    needed = max(int(split.test.max()), int(split.train.max())) + 1
    if len(graphs) < needed:
        raise RuntimeError(f"only {len(graphs)} graphs, split needs {needed}")

    node_dim = graphs[0].x.shape[1]
    edge_dim = graphs[0].edge_attr.shape[1]
    # Seed BEFORE constructing the models. torch's default RNG is seeded per
    # process, so unseeded construction makes initial weights differ run to run
    # even though the training loop itself is seeded.
    set_seed(seed)
    gnn, mlp = _build_models(n_bodies, node_dim, edge_dim, device)
    x_all, y_all = mlp_arrays(graphs)

    log_every = max(epochs // 5, 1) if verbose else 0
    gnn_hist = train_gnn(
        gnn,
        graphs,
        split,
        epochs=epochs,
        device=device,
        seed=seed,
        log_every=log_every,
        label="gnn",
    )
    mlp_hist = train_mlp(
        mlp,
        x_all,
        y_all,
        split,
        epochs=epochs,
        device=device,
        seed=seed,
        log_every=log_every,
        label="mlp",
    )

    # One-step test scores in normalised space, so both models are compared on
    # exactly the same target and the same feature scaling.
    target = np.stack([graphs[i].y.numpy() for i in split.test])
    gnn_pred = predict_gnn(gnn, graphs, split.test, device)
    mlp_pred = predict_mlp(mlp, x_all, split.test, device, n_bodies)

    one_step = {
        "gnn": regression_metrics(gnn_pred, target),
        "mlp": regression_metrics(mlp_pred, target),
    }

    # Rollout over the held-out tail. The horizon is whatever the trajectory
    # still has left after the training and validation blocks -- never data the
    # models were fitted on, which is the whole point.
    dt = float(np.median(np.diff(trajectory["times"])))
    start = int(split.test[0])
    horizons = int(len(trajectory["positions"]) - start - 1)

    rollouts = {
        "start_index": start,
        "horizon_steps": horizons,
        "dt_years": dt,
        "gnn": _rollout_and_score(
            gnn, True, trajectory, normalizer, start, horizons, dt, device, n_bodies
        ),
        "mlp": _rollout_and_score(
            mlp, False, trajectory, normalizer, start, horizons, dt, device, n_bodies
        ),
    }

    ckpt_dir = CHECKPOINT_DIR / f"phase1_{split.kind}_{label_source}"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    gnn_path = ckpt_dir / "gnn.pt"
    mlp_path = ckpt_dir / "mlp.pt"
    norm_path = ckpt_dir / "normalizer.npz"
    torch.save(gnn.state_dict(), gnn_path)
    torch.save(mlp.state_dict(), mlp_path)
    normalizer.save(norm_path)

    config = {
        "label_source": label_source,
        "split": split.to_dict(),
        "epochs": epochs,
        "gnn": GNN_CONFIG,
        "mlp": MLP_CONFIG,
        "rollout_horizon_steps": horizons,
        "dt_years": dt,
    }
    write_metadata(
        ckpt_dir / "gnn.meta.json",
        checkpoint_metadata(gnn_path, norm_path, seed, config),
    )
    write_metadata(
        ckpt_dir / "mlp.meta.json",
        checkpoint_metadata(mlp_path, norm_path, seed, config),
    )

    return {
        "split": split.to_dict(),
        "label_source": label_source,
        "normalizer_fit_on": "training slice only",
        "n_bodies": n_bodies,
        "one_step_test": one_step,
        "rollout": rollouts,
        "history": {
            "gnn_best_val": gnn_hist.best_val,
            "gnn_best_epoch": gnn_hist.best_epoch,
            "mlp_best_val": mlp_hist.best_val,
            "mlp_best_epoch": mlp_hist.best_epoch,
        },
        "checkpoints": str(ckpt_dir),
    }


def print_report(result: dict, split_note: str) -> None:
    one_step = result["one_step_test"]
    rollout = result["rollout"]

    print("\n" + "=" * 74)
    print("  PHASE 1 - ONE-STEP TEST (normalised space, held-out tail)")
    print("=" * 74)
    print(f"  {split_note}")
    print(
        f"  label source: {result['label_source']}   "
        f"normaliser: {result['normalizer_fit_on']}"
    )
    print("-" * 74)
    print(f"{'Metric':<22} | {'MLP baseline':<16} | {'GNN':<16}")
    print("-" * 74)
    for key, name in [
        ("mse", "MSE"),
        ("mae", "MAE"),
        ("rmse", "RMSE"),
        ("max_abs_err", "max |err|"),
        ("nrmse_pct", "NRMSE (%)"),
        ("r2", "R^2"),
    ]:
        print(
            f"{name:<22} | {one_step['mlp'][key]:<16.6e} | {one_step['gnn'][key]:<16.6e}"
        )

    print("\n" + "=" * 74)
    print(
        f"  ROLLOUT - {rollout['horizon_steps']} steps "
        f"({rollout['horizon_steps'] * rollout['dt_years']:.2f} yr), held-out tail"
    )
    print("=" * 74)
    print(f"{'Metric':<34} | {'MLP':<16} | {'GNN':<16}")
    print("-" * 74)
    for key, name in [
        ("final_mean_position_error_au", "final mean |dx| (AU)"),
        ("time_avg_mean_position_error_au", "time-avg mean |dx| (AU)"),
        ("max_mean_position_error_au", "max mean |dx| (AU)"),
    ]:
        print(f"{name:<34} | {rollout['mlp'][key]:<16.6e} | {rollout['gnn'][key]:<16.6e}")

    print("-" * 74)
    print("  energy drift, max over time of |dE/E0| (%)")
    print(
        f"  {'GNN':<32} | {rollout['gnn']['energy']['max_abs_pct']:<16.4e} |"
        f"   (final {rollout['gnn']['energy']['final_pct']:.4e})"
    )
    print(
        f"  {'MLP':<32} | {rollout['mlp']['energy']['max_abs_pct']:<16.4e} |"
        f"   (final {rollout['mlp']['energy']['final_pct']:.4e})"
    )
    print(
        f"  {'REBOUND (reference)':<32} | "
        f"{rollout['gnn']['reference_energy']['max_abs_pct']:<16.4e} |"
    )
    print("=" * 74)


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 1 honest-protocol report")
    parser.add_argument(
        "--label-source",
        default="differenced",
        choices=["analytic", "differenced"],
        help="where the one-step target comes from (default: differenced)",
    )
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--embargo", type=int, default=10)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--compare-splits",
        action="store_true",
        help="also run the pre-Phase-1 random split, to quantify the leak",
    )
    parser.add_argument("--out", default="results/phase1_metrics.json")
    args = parser.parse_args()

    device = torch.device("cpu")  # CPU keeps the run bit-reproducible
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    trajectory = load_trajectory(DATA_PATH)
    n_samples = len(trajectory["times"]) - 1  # one-step graphs

    print(
        f"Loaded {DATA_PATH}: {len(trajectory['times'])} snapshots, "
        f"{len(trajectory['masses'])} bodies, G={trajectory['G']:.6f}"
    )

    report: dict = {
        "data": str(DATA_PATH),
        "n_snapshots": int(len(trajectory["times"])),
        "n_samples": int(n_samples),
        "G": float(trajectory["G"]),
        "seed": args.seed,
        "epochs": args.epochs,
        "label_disagreement": label_disagreement(trajectory),
    }
    print("\nlabel disagreement (analytic vs central-difference):")
    for k, v in report["label_disagreement"].items():
        print(f"  {k:<38} {v:.6e}")

    split = chronological_split(n_samples, embargo=args.embargo)
    leak = split_leakage(split, trajectory["times"][:n_samples])
    report["chronological_leakage"] = leak
    print(f"\nchronological split {split.sizes}, embargo {split.embargo}")
    print(
        f"  test-to-train gap: median {leak['median_gap_steps']:.0f} steps, "
        f"{leak['frac_test_within_2_steps'] * 100:.1f}% within 2 steps"
    )

    report["primary"] = run_protocol(
        trajectory, split, args.label_source, args.epochs, args.seed, device
    )
    print_report(report["primary"], f"chronological split, embargo {args.embargo}")

    if args.compare_splits:
        legacy = random_split_indices(n_samples, seed=42)
        legacy_leak = split_leakage(legacy, trajectory["times"][:n_samples])
        report["legacy_random_leakage"] = legacy_leak
        print("\n" + "-" * 74)
        print("  LEGACY random split (pre-Phase-1), for contrast only:")
        print(
            f"  test-to-train gap: median {legacy_leak['median_gap_steps']:.0f} steps, "
            f"{legacy_leak['frac_test_within_2_steps'] * 100:.1f}% within 2 steps"
        )
        report["legacy_random_split"] = run_protocol(
            trajectory, legacy, args.label_source, args.epochs, args.seed, device
        )
        print_report(report["legacy_random_split"], "legacy RANDOM split (leaked)")

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2) + "\n")
    print(f"\nWrote {out}")


if __name__ == "__main__":
    main()
