"""Tests for a power-law exponent that varies -- with time, or per body.

Phase 14 only ever measured a model against a truth whose exponent held still,
which cannot separate "the head infers per state" from "the head found one
number and kept it". These tests pin the machinery that makes the separated
measurement possible: a timed integrator that respects the truth's clock, a
per-body law that reduces to the pooled one, and a model whose node mode really
returns one exponent per body rather than broadcasting a scalar.
"""

from __future__ import annotations

import numpy as np
import pytest
import torch
from torch_geometric.data import Batch

from nbody_surrogate.dataset import Normalizer, trajectory_to_graphs
from nbody_surrogate.parameterized import DELTA_MODES, PowerLawSurrogate
from nbody_surrogate.power_law import (
    kick_drift_kick,
    kick_drift_kick_timed,
    power_law_accelerations,
    power_law_accelerations_per_body,
    power_law_scheduled_trajectory,
    power_law_trajectory,
    rollout_error,
    rollout_error_timed,
)

G = 4.0 * np.pi**2


@pytest.fixture
def small_system():
    """Three separated bodies, so no pair sits near the zero-distance guard."""
    positions = np.array(
        [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.5, 0.0]], dtype=float
    )
    masses = np.array([1.0, 0.5, 2.0], dtype=float)
    velocities = np.array(
        [[0.0, 0.1, 0.0], [0.1, 0.0, 0.0], [0.0, -0.05, 0.0]], dtype=float
    )
    return positions, velocities, masses


@pytest.mark.unit
def test_per_body_law_reduces_to_the_pooled_law(small_system):
    """One exponent per body must agree exactly when every body has the same one.

    This is the property that lets the per-body comparison be trusted: if the
    reducer disagreed with the pooled law at equal exponents, a per-body error
    could not be attributed to the perturbation rather than to the reducer.
    """
    positions, _, masses = small_system
    for delta in (0.0, 0.1, -0.07):
        pooled = power_law_accelerations(positions, masses, G, delta)
        per_body = power_law_accelerations_per_body(
            positions, masses, G, np.full(len(masses), delta)
        )
        assert np.allclose(per_body, pooled, rtol=1e-12, atol=1e-14)


@pytest.mark.unit
def test_per_body_law_gives_each_source_its_own_exponent(small_system):
    """Moving one body's exponent changes only the pull that body exerts."""
    positions, _, masses = small_system
    base = power_law_accelerations_per_body(positions, masses, G, np.zeros(3))
    moved = np.array([0.0, 0.0, 0.2])
    diff = power_law_accelerations_per_body(positions, masses, G, moved) - base

    # Body 2 pulls on 0 and 1; no one pulls on 2 differently, so its own
    # acceleration (row 2) must not move at all.
    assert np.allclose(diff[2], 0.0, atol=1e-12)
    assert not np.allclose(diff[0], 0.0)
    assert not np.allclose(diff[1], 0.0)

    # And the change is exactly body 2's term times (r^-0.2 - 1).
    separation = positions[[0, 1]] - positions[2]
    distance = np.linalg.norm(separation, axis=1, keepdims=True)
    expected = -G * masses[2] * separation / distance**3 * (distance**-0.2 - 1.0)
    assert np.allclose(diff[:2], expected, rtol=1e-10, atol=1e-13)


@pytest.mark.unit
def test_timed_integrator_matches_the_untimed_one_for_a_static_law(small_system):
    """A law that ignores time must integrate identically either way."""
    positions, velocities, masses = small_system

    def acc(p, _v):
        return power_law_accelerations(p, masses, G, 0.1)

    def acc_timed(p, _v, _t):
        return power_law_accelerations(p, masses, G, 0.1)

    p_static, v_static = kick_drift_kick(acc, positions, velocities, dt=0.01, steps=50)
    p_timed, v_timed = kick_drift_kick_timed(
        acc_timed, positions, velocities, dt=0.01, steps=50
    )
    assert np.allclose(p_static, p_timed, rtol=0, atol=1e-12)
    assert np.allclose(v_static, v_timed, rtol=0, atol=1e-12)


@pytest.mark.unit
def test_timed_integrator_passes_the_absolute_time(small_system):
    """``t0`` shifts the clock, so a rollout can start mid-trajectory.

    The times an acceleration sees are what decide a ramped exponent, so a
    silent reset to zero would make every rollout after the first integrate the
    wrong law while still looking plausible.
    """
    positions, velocities, masses = small_system
    seen: list[float] = []

    def acc(p, _v, t):
        seen.append(float(t))
        return power_law_accelerations(p, masses, G, 0.0)

    kick_drift_kick_timed(acc, positions, velocities, dt=0.01, steps=3, t0=2.0)
    # Two calls per step: the kick at the step's start and at its end.
    assert seen == pytest.approx([2.0, 2.01, 2.01, 2.02, 2.02, 2.03], abs=1e-12)


@pytest.mark.unit
def test_scheduled_trajectory_with_a_constant_schedule_is_the_static_one(
    small_system,
):
    """A ramp that never ramps must reproduce the fixed-exponent trajectory."""
    positions, velocities, masses = small_system
    seed = {
        "times": np.array([0.0, 0.01]),
        "positions": positions[None, ...],
        "velocities": velocities[None, ...],
        "masses": masses,
        "G": np.array(G),
    }
    scheduled = power_law_scheduled_trajectory(seed, lambda _t: 0.1, 40, G)
    fixed = power_law_trajectory(seed, 0.1, 40, G)
    assert np.allclose(scheduled["positions"], fixed["positions"], atol=1e-12)
    assert np.allclose(scheduled["velocities"], fixed["velocities"], atol=1e-12)


@pytest.mark.unit
def test_a_ramp_really_ramps(small_system):
    """A moving exponent must produce dynamics no constant exponent can match."""
    positions, velocities, masses = small_system
    seed = {
        "times": np.array([0.0, 0.01]),
        "positions": positions[None, ...],
        "velocities": velocities[None, ...],
        "masses": masses,
        "G": np.array(G),
    }

    def ramp(t: float) -> float:
        return min(t / 0.4, 1.0) * 0.3

    ramped = power_law_scheduled_trajectory(seed, ramp, 40, G)["positions"]
    for delta in (0.0, 0.15, 0.3):
        assert not np.allclose(ramped, power_law_trajectory(seed, delta, 40, G)["positions"])


@pytest.mark.unit
def test_timed_rollout_error_uses_the_same_metric(small_system):
    """The timed and untimed error functions must report the same number."""
    positions, velocities, masses = small_system

    def acc(p, _v):
        return power_law_accelerations(p, masses, G, 0.1)

    def acc_timed(p, _v, _t):
        return power_law_accelerations(p, masses, G, 0.1)

    truth, _ = kick_drift_kick(acc, positions, velocities, dt=0.01, steps=20)
    scale = float(np.sqrt((positions**2).sum(axis=1).mean()))
    plain = rollout_error(acc, positions, velocities, 0.01, 20, truth, scale)
    timed = rollout_error_timed(
        acc_timed, positions, velocities, 0.01, 20, truth, scale, t0=0.0
    )
    assert timed == pytest.approx(plain, rel=1e-12, abs=1e-14)


def _graphs(masses, positions_series, velocities_series, accelerations):
    trajectory = {
        "times": np.arange(len(positions_series)) * 0.01,
        "positions": positions_series,
        "velocities": velocities_series,
        "masses": masses,
        "G": np.array(G),
    }
    normalizer = Normalizer.fit(
        masses, positions_series, velocities_series, accelerations
    )
    return trajectory_to_graphs(
        trajectory, normalizer, accelerations=accelerations
    ), normalizer


@pytest.fixture
def straight_line_dataset(small_system):
    """Twelve snapshots drifting along the initial velocities, one fixed law."""
    positions, velocities, masses = small_system
    positions_series = np.stack([positions + 0.01 * k * velocities for k in range(12)])
    velocities_series = np.stack([velocities for _ in range(12)])
    accelerations = np.stack(
        [power_law_accelerations(positions_series[k], masses, G, 0.1) for k in range(12)]
    )
    graphs, normalizer = _graphs(
        masses, positions_series, velocities_series, accelerations
    )
    return graphs, normalizer, masses


@pytest.mark.unit
def test_delta_modes_are_declared():
    assert set(DELTA_MODES) == {"graph", "node"}


@pytest.mark.unit
def test_node_mode_returns_one_exponent_per_body(straight_line_dataset):
    """A per-body model must expose a vector, not a broadcast scalar."""
    graphs, normalizer, masses = straight_line_dataset
    model = PowerLawSurrogate(
        normalizer, G, hidden_dim=8, num_mp_layers=1, delta_span=0.25, delta_mode="node"
    )
    assert model.delta_mode == "node"
    with torch.no_grad():
        per_node = model.predict_delta_per_node(graphs[3])
        per_batch = model.predict_delta_per_node(Batch.from_data_list(graphs[:4]))
    assert per_node.shape == (len(masses),)
    # Flat over the batch: node index, not (graph, body).
    assert per_batch.shape == (4 * len(masses),)
    assert torch.all(per_node.abs() <= 0.25 + 1e-6)


@pytest.mark.unit
def test_node_mode_can_represent_a_per_body_law_the_graph_mode_cannot(
    small_system,
):
    """Each mode, frozen at a known law, must reproduce exactly that law.

    With ``delta_span=0`` the head cannot move, so each mode's output is the
    kernel at its own exponents. Node mode must produce the per-body law; graph
    mode holds one number and so cannot match it. Both halves matter: the first
    alone would also pass on a model that ignored its per-node values, because a
    uniform law is representable by both.
    """
    positions, velocities, masses = small_system
    deltas = np.array([0.05, -0.05, 0.2])
    positions_series = np.stack([positions + 0.01 * k * velocities for k in range(12)])
    velocities_series = np.stack([velocities for _ in range(12)])
    accelerations = np.stack(
        [
            power_law_accelerations_per_body(positions_series[k], masses, G, deltas)
            for k in range(12)
        ]
    )
    graphs, normalizer = _graphs(
        masses, positions_series, velocities_series, accelerations
    )
    with torch.no_grad():
        target = normalizer.normalize_acc(accelerations[3])
        node = PowerLawSurrogate(
            normalizer, G, hidden_dim=8, num_mp_layers=1,
            delta_init=deltas, delta_span=0.0, delta_mode="node",
        )
        assert np.allclose(node(graphs[3]).numpy(), target, atol=1e-4)

        graph = PowerLawSurrogate(
            normalizer, G, hidden_dim=8, num_mp_layers=1,
            delta_init=0.0, delta_span=0.0, delta_mode="graph",
        )
        assert not np.allclose(graph(graphs[3]).numpy(), target, atol=1e-4)
