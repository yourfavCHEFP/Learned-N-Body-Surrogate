"""
scripts/validate_real_systems.py

Check the stored trajectories for a self-consistent energy budget.

This script previously hardcoded ``G = 4 * pi**2``, ignored any G the file
actually stored, and printed "Trajectory is physically stable and ready for GNN
training!" for every file regardless of the drift it had just measured. A check
that cannot fail is not a check, so the verdict here is a threshold and the exit
status reports it.

``G`` is taken from the file when it was recorded. Trajectories written before
the fix that started storing it do not have one, which is reported as
``G unrecorded``: the drift figure below is then computed against REBOUND's
yr/AU/Msun value, and is only as trustworthy as that assumption.

Usage:
    python scripts/validate_real_systems.py
    python scripts/validate_real_systems.py --threshold 0.5
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

from nbody_surrogate.paths import simulated_dir

# REBOUND's ("yr", "AU", "Msun") value. Used only when a file has no stored G,
# and always reported as an assumption when it is.
REBOUND_G = 4.0 * np.pi**2


def energy(positions: np.ndarray, velocities: np.ndarray, masses: np.ndarray, G: float) -> float:
    """Total kinetic plus potential energy of one snapshot."""
    kinetic = 0.5 * float(np.sum(masses[:, None] * (velocities**2)))
    potential = 0.0
    n_bodies = len(masses)
    for i in range(n_bodies):
        for j in range(i + 1, n_bodies):
            separation = float(np.linalg.norm(positions[i] - positions[j]))
            if separation > 1e-10:
                potential -= G * masses[i] * masses[j] / separation
    return kinetic + potential


def validate_file(path: Path, threshold: float) -> dict:
    """Measure the relative energy drift of one trajectory."""
    with np.load(path, allow_pickle=True) as data:
        positions = data["positions"]
        velocities = data["velocities"]
        masses = data["masses"]
        times = data["times"]
        stored_g = float(data["G"]) if "G" in data.files else None

    G = stored_g if stored_g is not None else REBOUND_G
    n_steps = positions.shape[0]

    initial = energy(positions[0], velocities[0], masses, G)
    final = energy(positions[-1], velocities[-1], masses, G)
    drift = 100.0 * abs(final - initial) / abs(initial) if initial else float("inf")

    if stored_g is None:
        verdict = "UNVERIFIED"
    elif drift <= threshold:
        verdict = "PASS"
    else:
        verdict = "FAIL"

    return {
        "file": path.name,
        "bodies": int(positions.shape[1]),
        "steps": n_steps,
        "duration": float(times[-1] - times[0]),
        "g_recorded": stored_g is not None,
        "g": G,
        "drift_percent": drift,
        "verdict": verdict,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Validate stored trajectories.")
    parser.add_argument(
        "--threshold",
        type=float,
        default=1.0,
        help="energy drift, in percent, above which a trajectory fails",
    )
    args = parser.parse_args(argv)

    files = sorted(simulated_dir().glob("*_trajectory.npz"))
    if not files:
        print(f"no trajectories found in {simulated_dir()}", file=sys.stderr)
        return 1

    results = [validate_file(path, args.threshold) for path in files]

    header = f"{'trajectory':<34}{'bodies':>7}{'steps':>7}{'drift':>10}{'G':>16}{'verdict':>12}"
    print(header)
    print("-" * len(header))
    for result in results:
        g_label = f"{result['g']:.4f}" if result["g_recorded"] else "unrecorded"
        print(
            f"{result['file']:<34}{result['bodies']:>7}{result['steps']:>7}"
            f"{result['drift_percent']:>9.4f}%{g_label:>16}{result['verdict']:>12}"
        )

    unverified = [r for r in results if r["verdict"] == "UNVERIFIED"]
    failed = [r for r in results if r["verdict"] == "FAIL"]
    print(
        f"\n{len(results)} trajectories: "
        f"{len(results) - len(unverified) - len(failed)} verified, "
        f"{len(failed)} failed, {len(unverified)} unverified."
    )
    if unverified:
        print(
            "\nUnverified means the file stores no G, so the drift above assumes\n"
            f"G = {REBOUND_G:.6f}. Regenerate the trajectory with scripts/setup_real_systems.py\n"
            "to record the value that was actually used."
        )

    # Two files can describe the same system under different spellings, which
    # silently doubles that system's weight in any downstream comparison.
    names: dict[str, list[str]] = {}
    for result in results:
        key = result["file"].removesuffix("_trajectory.npz").replace("-", "_")
        names.setdefault(key, []).append(result["file"])
    duplicates = {key: value for key, value in names.items() if len(value) > 1}
    for key, value in duplicates.items():
        print(f"\nDuplicates for '{key}': {', '.join(value)}")

    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
