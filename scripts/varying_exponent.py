#!/usr/bin/env python
"""Does the learned exponent track a law that actually moves?

Phase 14 put the exponent inside the model and matched the offline fit -- but
every state it saw had the same exponent, so the one thing that makes a
per-state predictor different from one fitted number was never exercised. This
script supplies the case that separates them: ground truth whose exponent
changes, so that no single scalar can describe the whole trajectory.

    python scripts/varying_exponent.py --mode ramp
    python scripts/varying_exponent.py --mode per-body

``ramp`` makes the exponent drift linearly in time, from ``--delta0`` to
``--delta1``. One scalar per state is still the right hypothesis class -- the
state determines the time along a deterministic trajectory -- so a model that
reads the state should follow it, while a single fitted number can only return
a compromise.

``per-body`` gives each body its own constant exponent. Now the truth is *not*
in the family a pooled scalar can express, and the question becomes whether one
exponent per body is enough. Two models are trained on it: ``delta_mode="graph"``,
which cannot represent the truth, and ``delta_mode="node"``, which can.

Both modes roll out the same methods from the same start states, so the
comparison is the same measurement as every other phase: RMS position error as
a fraction of system size, over twelve starts on the held-out tail.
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
from nbody_surrogate.dataset import Normalizer, load_trajectory, trajectory_to_graphs
from nbody_surrogate.parameterized import PowerLawSurrogate
from nbody_surrogate.paths import simulated_dir
from nbody_surrogate.power_law import (
    fit_power_law_exponent,
    kick_drift_kick,
    power_law_accelerations,
    power_law_accelerations_per_body,
    power_law_scheduled_trajectory,
    rollout_error_timed,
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
    parser.add_argument("--mode", choices=("ramp", "per-body"), default="ramp")
    parser.add_argument(
        "--system",
        choices=("milestone", "synthetic"),
        default="milestone",
        help=(
            "which seed to roll out. 'synthetic' is three equal-mass bodies, "
            "which is the only way a per-body exponent can be identified: in "
            "the milestone system two bodies carry 1e-3 and 3e-6 of the mass, "
            "so their exponents move nothing and cannot be recovered"
        ),
    )
    parser.add_argument("--delta0", type=float, default=0.02, help="starting exponent (ramp)")
    parser.add_argument("--delta1", type=float, default=0.18, help="final exponent (ramp)")
    parser.add_argument(
        "--body-deltas",
        type=float,
        nargs="+",
        default=[0.0, 0.11, 0.22],
        help="one exponent per body (per-body mode); length must match the system",
    )
    parser.add_argument("--steps", type=int, default=2000, help="truth trajectory length")
    parser.add_argument("--horizon", type=int, default=100, help="rollout length")
    parser.add_argument("--starts", type=int, default=12, help="number of rollout starts")
    parser.add_argument("--epochs", type=int, default=40, help="training epochs")
    parser.add_argument("--hidden", type=int, default=64)
    parser.add_argument("--layers", type=int, default=3)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--delta-span", type=float, default=0.25)
    parser.add_argument(
        "--head-skip",
        action="store_true",
        help="feed the exponent head the raw state and the encoder output too "
        "(Phase 16); default is the Phase 13-15 wiring",
    )
    parser.add_argument(
        "--freeze-backbone",
        action="store_true",
        help="train only the exponent head, keeping the backbone at its "
        "initialisation; separates 'no route' from 'the optimiser will not "
        "take the route' without ever showing the model the true exponent",
    )
    parser.add_argument("--json", dest="json_path", default=None)
    return parser


def synthetic_seed(reference: dict) -> dict:
    """Three equal-mass bodies on the figure-eight orbit, in this package's units.

    Masses that differ by orders of magnitude make a per-body exponent
    unidentifiable -- only the heaviest body changes the dynamics -- so testing
    the per-node model needs a system where every body pulls. An equal-mass
    triangle with generic velocities just flies apart, and once the bodies are
    separated every force law agrees, so the comparison goes degenerate. The
    figure-eight orbit (Chenciner & Montgomery) is bound, strongly interacting,
    and symmetric between the three bodies, which is exactly what this needs.

    The published initial conditions are for ``G = m = 1``. With ``G`` fixed in
    astronomical units and unit masses, velocities scale by ``sqrt(G)`` and
    times by ``1 / sqrt(G)``, so the period comes out near one year and the
    reference step size resolves it comfortably. A test pins the orbit's
    boundedness rather than trusting the citation.
    """
    positions = np.array(
        [
            [0.97000436, -0.24308753, 0.0],
            [-0.97000436, 0.24308753, 0.0],
            [0.0, 0.0, 0.0],
        ]
    )
    body_three_velocity = np.array([-0.93240737, -0.86473146, 0.0])
    velocities = np.array(
        [-0.5 * body_three_velocity, -0.5 * body_three_velocity, body_three_velocity]
    )
    scale = float(np.sqrt(reference["G"]))
    dt = float(reference["times"][1] - reference["times"][0])
    return {
        "times": np.asarray([reference["times"][0], reference["times"][0] + dt]),
        "positions": positions[None, ...],
        "velocities": (velocities * scale)[None, ...],
        "masses": np.ones(3),
        "G": np.array(reference["G"]),
    }


def build_truth(seed: dict, args, G: float):
    """The trajectory, its truth accelerations, an oracle law, and the true exponent.

    The oracle is the law the truth actually obeyed, evaluated from the same
    state a model gets. Every fitted or learned method is compared against it
    from below, so the table always says what perfect knowledge would score.
    """
    masses = np.asarray(seed["masses"], dtype=float)
    if args.mode == "ramp":
        duration = args.steps * float(seed["times"][1] - seed["times"][0])

        def delta_at(t: float) -> float:
            fraction = min(max(t / duration, 0.0), 1.0)
            return args.delta0 + (args.delta1 - args.delta0) * fraction

        trajectory = power_law_scheduled_trajectory(seed, delta_at, args.steps, G)
        times = trajectory["times"] - trajectory["times"][0]
        # One call per snapshot rather than a batched exponent: the dense kernel
        # takes a scalar delta, and a per-time array would be ambiguous with a
        # per-body one on any trajectory whose length matches the body count.
        truth_acc = np.stack(
            [
                power_law_accelerations(state, masses, G, delta_at(float(t)))
                for state, t in zip(trajectory["positions"], times, strict=True)
            ]
        )

        def oracle(state, _velocities, t: float):
            return power_law_accelerations(state, masses, G, delta_at(t))

        def describe(t: float):
            return delta_at(t)

        return trajectory, truth_acc, oracle, describe

    deltas = np.asarray(args.body_deltas, dtype=float)
    if deltas.size != masses.size:
        raise SystemExit(
            f"--body-deltas has {deltas.size} entries but the system has {masses.size} bodies"
        )

    def acceleration(state: np.ndarray, _velocities) -> np.ndarray:
        return power_law_accelerations_per_body(state, masses, G, deltas)

    dt = float(seed["times"][1] - seed["times"][0])
    positions, velocities = kick_drift_kick(
        acceleration, seed["positions"][0], seed["velocities"][0], dt, args.steps
    )
    trajectory = {
        "times": np.asarray(seed["times"][0] + dt * np.arange(args.steps + 1)),
        "positions": positions,
        "velocities": velocities,
        "masses": masses,
        "G": np.array(G),
    }
    truth_acc = power_law_accelerations_per_body(positions, masses, G, deltas)

    def oracle(state, _velocities, _t: float):
        return power_law_accelerations_per_body(state, masses, G, deltas)

    def describe(_t: float):
        return deltas

    return trajectory, truth_acc, oracle, describe


def run(args, seed: dict, G: float, device: torch.device) -> dict:
    trajectory, truth_acc, oracle, describe = build_truth(seed, args, G)
    masses = np.asarray(trajectory["masses"], dtype=float)
    positions = trajectory["positions"]
    velocities = trajectory["velocities"]
    dt = float(trajectory["times"][1] - trajectory["times"][0])
    times = trajectory["times"] - trajectory["times"][0]

    split = chronological_split(len(positions) - 1)
    normalizer = Normalizer.fit(
        masses, positions[split.train], velocities[split.train], truth_acc[split.train]
    )
    # Same planar-axis floor as the other experiment scripts.
    for field in ("pos_std", "vel_std", "acc_std"):
        spread = np.asarray(getattr(normalizer, field), dtype=float)
        setattr(normalizer, field, np.maximum(spread, 1e-3 * float(spread.max())))

    # One number for the whole split: the best a single fitted scalar can do
    # when the exponent moves underneath it.
    fitted_delta = fit_power_law_exponent(
        positions[split.train], masses, truth_acc[split.train], G, initial=0.0
    )

    graphs = trajectory_to_graphs(trajectory, normalizer, accelerations=truth_acc)

    # `ramp` needs only one exponent per state; `per-body` is what the node
    # mode exists for, so both modes are trained there and compared.
    modes = ["graph"] if args.mode == "ramp" else ["graph", "node"]
    start_delta = 0.5 * (args.delta0 + args.delta1) if args.mode == "ramp" else 0.0
    models: dict[str, PowerLawSurrogate] = {}
    for mode in modes:
        set_seed(args.seed)
        model = PowerLawSurrogate(
            normalizer,
            G,
            hidden_dim=args.hidden,
            num_mp_layers=args.layers,
            delta_init=start_delta,
            delta_span=args.delta_span,
            delta_mode=mode,
            head_skip=args.head_skip,
        )
        if args.freeze_backbone:
            for name, parameter in model.named_parameters():
                head = name.startswith("delta_head") or name.startswith("delta_out")
                parameter.requires_grad_(head)
        began = time.perf_counter()
        train_gnn(
            model,
            graphs,
            split,
            epochs=args.epochs,
            device=device,
            seed=args.seed,
            label=mode,
        )
        print(f"trained {mode} model in {time.perf_counter() - began:.1f}s")
        models[mode] = model

    def model_exponents(mode: str, state: np.ndarray, state_velocities: np.ndarray):
        """Per-body exponents for one state; length 1 in graph mode."""
        graph = state_to_graph(
            state, state_velocities, masses, normalizer, device, G
        )
        with torch.no_grad():
            if mode == "node":
                return np.asarray(models[mode].predict_delta_per_node(graph))
            return np.asarray(models[mode].predict_delta(graph))

    # Tracking: what the model infers against what the truth was using. This is
    # the measurement Phase 14 could not make, because its exponent never moved.
    #
    # The headline numbers are over the held-out block, because a surrogate that
    # only tracks the states it was fitted on has not generalised. Phase 16 adds
    # the in-sample block alongside them: the two answer different questions, and
    # when only one of them is reported a model that tracks in-sample and
    # extrapolates badly is indistinguishable from one that emits a constant.
    def tracking_block(mode: str, indices: np.ndarray) -> dict[str, float]:
        inferred = np.stack(
            [model_exponents(mode, positions[int(i)], velocities[int(i)]) for i in indices]
        )
        target = np.stack([np.asarray(describe(float(times[int(i)]))) for i in indices])
        return {
            "mean_abs_error": float(np.mean(np.abs(inferred - target))),
            "max_abs_error": float(np.max(np.abs(inferred - target))),
            "predicted_first": float(inferred[0].mean()),
            "predicted_last": float(inferred[-1].mean()),
            "predicted_sd": float(inferred.std()),
            "target_sd": float(target.std()),
        }

    sample = np.linspace(
        int(split.test[0]), int(split.test[-1]), min(40, len(split.test))
    ).astype(int)
    train_sample = np.linspace(
        int(split.train[0]), int(split.train[-1]), min(40, len(split.train))
    ).astype(int)
    tracking = {}
    for mode in modes:
        stats = tracking_block(mode, sample)
        stats["in_sample"] = tracking_block(mode, train_sample)
        tracking[mode] = stats

    def prior(state, _velocities, _t):
        return power_law_accelerations(state, masses, G, 0.0)

    def fitted(state, _velocities, _t):
        return power_law_accelerations(state, masses, G, fitted_delta)

    methods = {"newtonian prior": prior, "fitted scalar": fitted, "oracle": oracle}
    for mode in modes:
        label = f"learned ({mode})"

        def learned(state, state_velocities, _t, _mode=mode):
            values = model_exponents(_mode, state, state_velocities)
            if _mode == "node":
                # One exponent per source body, as the truth's law defines it.
                return power_law_accelerations_per_body(state, masses, G, values)
            return power_law_accelerations(state, masses, G, float(values[0]))

        methods[label] = learned

    first = int(split.test[0])
    last_possible = len(positions) - args.horizon - 1
    if last_possible < first:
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
                rollout_error_timed(
                    acc_fn,
                    positions[start],
                    velocities[start],
                    dt,
                    args.horizon,
                    truth,
                    scale,
                    t0=float(times[start]),
                )
            )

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

    print("\nInferred exponent against the one the truth used (held-out states)")
    for mode, values in tracking.items():
        print(
            f"  {mode:6s}  mean |error| {values['mean_abs_error']:.2e}"
            f"  max {values['max_abs_error']:.2e}"
            f"  first {values['predicted_first']:.4f}"
            f"  last {values['predicted_last']:.4f}"
            f"  sd {values['predicted_sd']:.2e} of {values['target_sd']:.2e}"
        )
        in_sample = values["in_sample"]
        print(
            f"  {'':6s}  in-sample: mean |error| {in_sample['mean_abs_error']:.2e}"
            f"  first {in_sample['predicted_first']:.4f}"
            f"  last {in_sample['predicted_last']:.4f}"
            f"  sd {in_sample['predicted_sd']:.2e} of {in_sample['target_sd']:.2e}"
        )
    print(f"  fitted scalar (one number for the split): {fitted_delta:.4f}")
    if args.mode == "ramp":
        print(f"  truth runs {args.delta0:.4f} -> {args.delta1:.4f}")
    else:
        print(f"  truth per body: {list(args.body_deltas)}")

    result = {
        "mode": args.mode,
        "delta0": args.delta0,
        "delta1": args.delta1,
        "body_deltas": list(args.body_deltas),
        "system": args.system,
        "epochs": args.epochs,
        "delta_fitted": float(fitted_delta),
        "tracking": tracking,
        "summaries": summaries,
        "vs_prior": verdicts,
    }
    if args.json_path:
        Path(args.json_path).write_text(json.dumps(result, indent=2))
    return result


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    seed_path = simulated_dir() / "milestone_trajectory.npz"
    if not seed_path.is_file():
        print(f"missing seed trajectory: {seed_path}", file=sys.stderr)
        return 2
    seed = load_trajectory(seed_path)
    if args.system == "synthetic":
        seed = synthetic_seed(seed)
    G = float(seed["G"])
    run(args, seed, G, torch.device("cpu"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
