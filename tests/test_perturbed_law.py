"""Tests for the Phase 18 perturbed law and the `a_prior` contract.

Behaviour under test: `nbody_surrogate.perturbed_law` (the soft-Yukawa law added
for the misspecified-prior study) and the `a_prior` field that
`dataset.trajectory_to_graphs` builds. No existing test file covers the new
module; `tests/test_dataset.py` covers `a_prior` on Newtonian data only, where the
prior and the label coincide and the distinction below cannot be seen.

The law is only useful if it is exactly Newtonian at `epsilon = 0`, and the
residual architecture is only meaningful if `data.a_prior` is the formula rather
than a copy of the label. Both are pinned here; the second is a regression guard
for a bug that made every residual study on a non-Newtonian dataset vacuous.

User's verbatim instruction: "do the research you said it's next" -- Phase 18,
targets the analytic prior cannot express (`README.md` limitation 1).
"""

from __future__ import annotations

import numpy as np
import pytest

from nbody_surrogate.dataset import trajectory_to_graphs
from nbody_surrogate.perturbed_law import (
    prior_misspecification,
    soft_yukawa_accelerations,
)
from nbody_surrogate.power_law import power_law_accelerations


@pytest.fixture
def state():
    rng = np.random.default_rng(0)
    positions = rng.normal(0.0, 2.0, (4, 3))
    masses = np.array([1.0, 1e-3, 1e-4, 1e-3])
    return positions, masses


def test_zero_softening_is_newtonian(state):
    positions, masses = state
    perturbed = soft_yukawa_accelerations(positions, masses, 39.478)
    newtonian = power_law_accelerations(positions, masses, 39.478, 0.0)
    np.testing.assert_allclose(perturbed, newtonian, atol=1e-12)


def test_softening_produces_a_measurable_deviation(state):
    positions, masses = state
    assert prior_misspecification(positions, masses, 39.478, 0.0) < 1e-12
    soft = prior_misspecification(positions, masses, 39.478, 0.5)
    softer = prior_misspecification(positions, masses, 39.478, 1.0)
    assert 0.0 < soft < softer, "a larger softening must deviate more"


def test_batched_states_keep_their_shape(state):
    positions, masses = state
    batch = np.stack([positions, positions * 1.1, positions * 0.9])
    out = soft_yukawa_accelerations(batch, masses, 39.478, 0.5)
    assert out.shape == batch.shape


def test_a_prior_is_the_formula_not_the_label():
    """On a trajectory whose truth is not Newtonian, `a_prior` must not equal `y`.

    `trajectory_to_graphs` used to set `a_prior` from the target array, which is
    harmless on Newtonian data and silently degenerate everywhere else -- the
    residual model would then be asked to correct a prior that already equals
    the answer.
    """
    rng = np.random.default_rng(1)
    steps, n_bodies = 4, 3
    masses = np.array([1.0, 1e-3, 1e-3])
    trajectory = {
        "times": np.arange(steps) * 0.01,
        "positions": rng.normal(0.0, 1.0, (steps, n_bodies, 3)),
        "velocities": rng.normal(0.0, 0.01, (steps, n_bodies, 3)),
        "masses": masses,
        "G": np.array(39.478),
    }
    # A deliberately wrong "truth": the real law scaled by 1.5.
    labels = 1.5 * power_law_accelerations(trajectory["positions"], masses, 39.478, 0.0)
    graphs = trajectory_to_graphs(trajectory, None, accelerations=labels)
    graph = graphs[0]
    assert not np.allclose(graph.a_prior.numpy(), graph.y.numpy())
    np.testing.assert_allclose(graph.a_prior.numpy(), labels[0] / 1.5, rtol=1e-5)
