"""Shared fixtures for the Phase 3 test suite.

Fixtures build small trajectories analytically rather than re-running REBOUND,
so the suite stays fast. Tests that need the real integrator call
``run_milestone`` themselves.
"""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")  # must precede any pyplot import

import numpy as np
import pytest

# REBOUND's constant for ("yr", "AU", "Msun"). Never hardcode a different one.
G = 4.0 * np.pi**2


def circular_trajectory(n_snapshots: int = 80, t_max: float = 0.8) -> dict:
    """Three bodies moving on circular Keplerian orbits about a central star.

    Each planet's angular speed is the Keplerian value for its radius, so the
    differenced acceleration is physically sensible and close to the analytic
    one. Positions and velocities are consistent with each other, which the
    rollout and label tests rely on.
    """
    masses = np.array([1.0, 3.0e-6, 9.5e-4])
    radii = np.array([0.0, 1.0, 5.2])
    total_mass = float(masses.sum())

    times = np.linspace(0.0, t_max, n_snapshots)
    positions = np.zeros((n_snapshots, 3, 3))
    velocities = np.zeros((n_snapshots, 3, 3))

    for body in range(3):
        radius = radii[body]
        if radius == 0.0:
            continue
        omega = np.sqrt(G * total_mass / radius**3)
        phase = omega * times
        positions[:, body, 0] = radius * np.cos(phase)
        positions[:, body, 1] = radius * np.sin(phase)
        velocities[:, body, 0] = -radius * omega * np.sin(phase)
        velocities[:, body, 1] = radius * omega * np.cos(phase)

    return {
        "times": times,
        "positions": positions,
        "velocities": velocities,
        "masses": masses,
        "G": G,
    }


@pytest.fixture
def trajectory() -> dict:
    return circular_trajectory()


@pytest.fixture
def normalizer(trajectory):
    from nbody_surrogate.dataset import Normalizer
    from nbody_surrogate.protocol import accelerations_for

    return Normalizer.fit(
        masses=trajectory["masses"],
        positions=trajectory["positions"],
        velocities=trajectory["velocities"],
        accelerations=accelerations_for(trajectory, "analytic"),
    )


@pytest.fixture
def graphs(trajectory, normalizer):
    from nbody_surrogate.dataset import trajectory_to_graphs

    return trajectory_to_graphs(
        trajectory, normalizer=normalizer, label_source="differenced"
    )


@pytest.fixture
def split(graphs):
    from nbody_surrogate.protocol import chronological_split

    return chronological_split(len(graphs), embargo=5)
