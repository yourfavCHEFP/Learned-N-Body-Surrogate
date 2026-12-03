"""Tests for the autoregressive rollout and its energy bookkeeping.

Rollout correctness is mostly structural — the histories must have the right
length and shape, and every energy they produce must be a real number. The
accuracy comparisons live in the Phase 1 report.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from rollout import (
    compute_energy,
    compute_trajectory_error,
    rollout_trajectory,
    velocity_verlet_step,
)

from nbody_surrogate.baseline import MLPBaseline
from nbody_surrogate.model import GNNSurrogate


def _gnn() -> GNNSurrogate:
    return GNNSurrogate(hidden_dim=8, num_mp_layers=1).eval()


def _mlp(n_bodies: int) -> MLPBaseline:
    return MLPBaseline(
        input_dim=n_bodies * 7, hidden_dim=16, output_dim=n_bodies * 3, n_layers=1
    ).eval()


def test_gnn_rollout_history_shapes(trajectory, normalizer):
    n_bodies = len(trajectory["masses"])
    steps = 4

    positions, velocities = rollout_trajectory(
        trajectory["positions"][0],
        trajectory["velocities"][0],
        trajectory["masses"],
        _gnn(),
        steps,
        dt=0.01,
        device=torch.device("cpu"),
        normalizer=normalizer,
        G=trajectory["G"],
        is_gnn=True,
    )

    assert positions.shape == (steps + 1, n_bodies, 3)
    assert velocities.shape == (steps + 1, n_bodies, 3)
    np.testing.assert_allclose(positions[0], trajectory["positions"][0])
    np.testing.assert_allclose(velocities[0], trajectory["velocities"][0])


def test_mlp_rollout_history_shapes(trajectory, normalizer):
    n_bodies = len(trajectory["masses"])
    steps = 4

    positions, velocities = rollout_trajectory(
        trajectory["positions"][0],
        trajectory["velocities"][0],
        trajectory["masses"],
        _mlp(n_bodies),
        steps,
        dt=0.01,
        device=torch.device("cpu"),
        normalizer=normalizer,
        G=trajectory["G"],
        is_gnn=False,
    )

    assert positions.shape == (steps + 1, n_bodies, 3)
    assert velocities.shape == (steps + 1, n_bodies, 3)


def test_rollout_energies_are_finite(trajectory, normalizer):
    positions, velocities = rollout_trajectory(
        trajectory["positions"][0],
        trajectory["velocities"][0],
        trajectory["masses"],
        _gnn(),
        5,
        dt=0.01,
        device=torch.device("cpu"),
        normalizer=normalizer,
        G=trajectory["G"],
        is_gnn=True,
    )

    energies = np.array(
        [
            compute_energy(p, v, trajectory["masses"], trajectory["G"])
            for p, v in zip(positions, velocities, strict=True)
        ]
    )

    assert energies.shape == (positions.shape[0],)
    assert np.isfinite(energies).all()


def test_velocity_verlet_step_preserves_shapes(trajectory, normalizer):
    masses = trajectory["masses"]
    accelerations = np.zeros_like(trajectory["positions"][0])

    positions, velocities, new_accelerations = velocity_verlet_step(
        trajectory["positions"][0],
        trajectory["velocities"][0],
        accelerations,
        masses,
        _gnn(),
        dt=0.01,
        device=torch.device("cpu"),
        normalizer=normalizer,
        G=trajectory["G"],
        is_gnn=True,
    )

    assert positions.shape == trajectory["positions"][0].shape
    assert velocities.shape == trajectory["velocities"][0].shape
    assert new_accelerations.shape == accelerations.shape
    assert np.isfinite(positions).all()
    assert np.isfinite(velocities).all()


def test_compute_energy_matches_manual_formula():
    masses = np.array([1.0, 1.0])
    positions = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]])
    velocities = np.array([[0.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    G = 1.0

    energy = compute_energy(positions, velocities, masses, G)

    # KE = 0.5 * 1 * 1^2, PE = -G*m1*m2/r
    assert energy == pytest.approx(0.5 - 1.0)


def test_compute_energy_requires_explicit_G():
    with pytest.raises(TypeError):
        compute_energy(np.zeros((2, 3)), np.zeros((2, 3)), np.array([1.0, 1.0]))


def test_compute_trajectory_error_zero_for_identical_arrays():
    positions = np.random.default_rng(0).normal(size=(6, 3, 3))

    error = compute_trajectory_error(positions, positions)

    assert error.shape == (6,)
    np.testing.assert_allclose(error, 0.0)


def test_compute_trajectory_error_grows_with_displacement():
    true_positions = np.zeros((3, 2, 3))
    predicted = true_positions.copy()
    predicted[1, :, 0] = 2.0

    error = compute_trajectory_error(predicted, true_positions)

    np.testing.assert_allclose(error, [0.0, 2.0, 0.0])
