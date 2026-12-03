"""
scripts/measure_residual_correction.py

Measure how large the residual GNN's learned correction actually is.

Open question Q4 in the audit asked whether the near-zero correction reported for
the residual model was *observed* or merely *inferred* from reading
``residual_model.py``. This script settles it by measuring.

``ResidualGNNSurrogate`` predicts ``a_pred = a_prior + residual_scale * GNN(x)``.
The training labels on the milestone dataset are themselves analytical Newtonian
accelerations, so ``a_prior`` already equals the label up to floating point, and a
correctly trained residual should drive the correction towards zero. The point of
measuring is to distinguish *"the correction is small because the prior is
exact"* (the architecture working as documented) from *"the correction is small
because the model did not train"* -- and those two are told apart by whether the
correction nonetheless reduces the error against the labels.

Reported per held-out sample:
  - ``relative_correction``: ||residual|| / ||a_prior||, the size of what the GNN adds
  - ``mse_prior``: error of the analytical prior alone
  - ``mse_residual``: error of prior + learned correction
  - ``mse_gain``: how much of mse_prior the correction removes

Usage:
    python scripts/measure_residual_correction.py
    python scripts/measure_residual_correction.py --json --limit 200
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

from nbody_surrogate.dataset import Normalizer, load_trajectory, trajectory_to_graphs
from nbody_surrogate.paths import checkpoints_dir, milestone_trajectory, repo_root
from nbody_surrogate.residual_model import ResidualGNNSurrogate


def resolve_normalizer(explicit: Path | None) -> Path:
    """Pick the normaliser the residual model was trained against.

    The residual directory is authoritative when it holds one; the plain GNN
    directory is the documented fallback because both were trained on the same
    milestone trajectory.
    """
    if explicit is not None:
        if not explicit.is_file():
            raise FileNotFoundError(f"normalizer not found: {explicit}")
        return explicit
    for candidate in (
        checkpoints_dir() / "residual_gnn" / "normalizer.npz",
        checkpoints_dir() / "gnn" / "normalizer.npz",
    ):
        if candidate.is_file():
            return candidate
    raise FileNotFoundError("no normalizer.npz found under checkpoints/residual_gnn or checkpoints/gnn")


def summarise(values: torch.Tensor) -> dict[str, float]:
    """Median, mean and 95th percentile of a flat tensor."""
    flat = values.flatten().double()
    return {
        "median": float(flat.median()),
        "mean": float(flat.mean()),
        "p95": float(flat.quantile(0.95)),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Measure the residual GNN's learned correction.")
    parser.add_argument("--checkpoint", type=Path, help="residual GNN state_dict")
    parser.add_argument("--normalizer", type=Path, help="normalizer.npz to apply")
    parser.add_argument("--limit", type=int, default=0, help="use only the last N samples")
    parser.add_argument("--json", action="store_true", help="print JSON instead of a report")
    args = parser.parse_args(argv)

    checkpoint = args.checkpoint or checkpoints_dir() / "residual_gnn" / "best_model.pt"
    if not checkpoint.is_file():
        print(f"checkpoint not found: {checkpoint}", file=sys.stderr)
        return 1

    trajectory = load_trajectory(milestone_trajectory())
    normalizer = Normalizer.load(resolve_normalizer(args.normalizer))
    graphs = trajectory_to_graphs(trajectory, normalizer=normalizer)
    if args.limit:
        graphs = graphs[-args.limit :]

    model = ResidualGNNSurrogate()
    model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
    model.eval()

    relative: list[torch.Tensor] = []
    prior_norms: list[torch.Tensor] = []
    correction_norms: list[torch.Tensor] = []
    mse_prior = 0.0
    mse_residual = 0.0
    n_elements = 0

    with torch.no_grad():
        for graph in graphs:
            batch = graph.clone()
            correction = model.residual_scale * model.gnn(batch)
            prediction = batch.a_prior + correction

            prior_norm = batch.a_prior.norm(dim=-1)
            correction_norm = correction.norm(dim=-1)
            relative.append(correction_norm / prior_norm.clamp_min(1e-12))
            prior_norms.append(prior_norm)
            correction_norms.append(correction_norm)
            mse_prior += float(((batch.a_prior - batch.y) ** 2).sum())
            mse_residual += float(((prediction - batch.y) ** 2).sum())
            n_elements += batch.y.numel()

    relative_tensor = torch.cat(relative)
    prior_tensor = torch.cat(prior_norms).double()
    correction_tensor = torch.cat(correction_norms).double()
    typical_prior = float(prior_tensor.median())
    # A per-sample ratio explodes wherever the prior happens to be near zero, so
    # the headline uses a ratio of medians: typical correction over typical prior.
    ratio_of_medians = float(correction_tensor.median()) / max(typical_prior, 1e-12)
    near_zero = float((prior_tensor < 1e-3 * max(typical_prior, 1e-12)).double().mean())
    gain = (mse_prior - mse_residual) / mse_prior if mse_prior > 0 else 0.0

    result = {
        "checkpoint": str(checkpoint.relative_to(repo_root())),
        "samples": len(graphs),
        "residual_scale": model.residual_scale,
        "relative_correction": summarise(relative_tensor),
        "prior_norm_median": typical_prior,
        "correction_norm_median": float(correction_tensor.median()),
        "correction_over_typical_prior": ratio_of_medians,
        "near_zero_prior_fraction": near_zero,
        "mse_prior": mse_prior / n_elements,
        "mse_residual": mse_residual / n_elements,
        "mse_gain": gain,
        "correction_is_negligible": bool(ratio_of_medians < 1e-2),
    }

    if args.json:
        print(json.dumps(result, indent=2))
        return 0

    stats = result["relative_correction"]
    print(f"checkpoint            {result['checkpoint']}")
    print(f"samples               {result['samples']}")
    print(f"residual_scale        {result['residual_scale']}")
    print(
        f"relative correction   median {stats['median']:.3e}  "
        f"mean {stats['mean']:.3e}  p95 {stats['p95']:.3e}"
    )
    print(f"prior norm (median)   {result['prior_norm_median']:.3e}")
    print(f"correction (median)   {result['correction_norm_median']:.3e}")
    print(f"correction / prior    {result['correction_over_typical_prior']:.3e}")
    print(f"near-zero priors      {result['near_zero_prior_fraction'] * 100:.2f}% of samples")
    print(f"mse (prior only)      {result['mse_prior']:.3e}")
    print(f"mse (prior+residual)  {result['mse_residual']:.3e}")
    print(f"mse gain              {gain * 100:.4f}%")
    verdict = (
        "the correction is negligible: the prior already reproduces the labels"
        if result["correction_is_negligible"]
        else "the correction is substantial"
    )
    print(f"\n{verdict}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
