"""Tests for the power-law family and the exponent fit.

These guard the two claims `scripts/learn_the_exponent.py` rests on: that
``delta = 0`` is exactly the Newtonian prior (so a fitted exponent is compared
against the prior and not against something else), and that the fit really
recovers a known exponent from accelerations alone.
"""

from __future__ import annotations

import numpy as np
import pytest

from nbody_surrogate.dataset import compute_gravitational_accelerations
from nbody_surrogate.power_law import (
    fit_power_law_exponent,
    kick_drift_kick,
    power_law_accelerations,
    rollout_error,
)


@pytest.fixture
def small_system():
    """Three separated bodies, so no pair sits near the zero-distance guard."""
    positions = np.array(
        [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.5, 0.0]], dtype=float
    )
    masses = np.array([1.0, 0.5, 2.0], dtype=float)
    return positions, masses, 4.0 * np.pi**2


@pytest.mark.unit
def test_zero_delta_is_exactly_newtonian(small_system):
    positions, masses, G = small_system
    expected = compute_gravitational_accelerations(positions[None, ...], masses, G=G)[0]
    assert np.allclose(power_law_accelerations(positions, masses, G, 0.0), expected)


@pytest.mark.unit
def test_batch_and_single_state_agree(small_system):
    positions, masses, G = small_system
    stacked = np.stack([positions, positions * 2.0])
    batched = power_law_accelerations(stacked, masses, G, 0.1)
    assert batched.shape == (2, 3, 3)
    assert np.allclose(batched[1], power_law_accelerations(stacked[1], masses, G, 0.1))


@pytest.mark.unit
def test_bodies_do_not_act_on_themselves(small_system):
    """A lone body has no acceleration, which is what the diagonal mask is for."""
    positions, masses, G = small_system
    isolated = power_law_accelerations(positions[:1], masses[:1], G, 0.2)
    assert np.allclose(isolated, 0.0)


@pytest.mark.unit
@pytest.mark.parametrize("delta", [0.01, 0.05, 0.2])
def test_fit_recovers_the_exponent(small_system, delta):
    """The fitted scalar must land on the exponent that generated the data."""
    positions, masses, G = small_system
    truth = power_law_accelerations(positions, masses, G, delta)
    fitted = fit_power_law_exponent(positions, masses, truth, G, iterations=200)
    assert abs(fitted - delta) < 1e-4


@pytest.mark.unit
def test_fit_returns_the_prior_when_the_data_is_newtonian(small_system):
    """Starting from the prior on Newtonian data must leave it at the prior."""
    positions, masses, G = small_system
    truth = power_law_accelerations(positions, masses, G, 0.0)
    assert abs(fit_power_law_exponent(positions, masses, truth, G)) < 1e-6


@pytest.mark.unit
def test_rollout_error_is_zero_for_a_perfect_law(small_system):
    """Rolling out the law that generated the truth must reproduce it."""
    positions, masses, G = small_system
    dt = 1e-3

    def acceleration(state, _velocities):
        return power_law_accelerations(state, masses, G, 0.05)

    velocities = np.zeros_like(positions)
    truth, _ = kick_drift_kick(acceleration, positions, velocities, dt, 20)
    error = rollout_error(acceleration, positions, velocities, dt, 20, truth, 1.0)
    assert error < 1e-9
