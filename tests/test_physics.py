"""Physics invariants that the whole project rests on.

If any of these fail, no model score downstream means anything: the data would
not be dynamical truth, or the integrator would not be the symplectic scheme the
reports claim.
"""

from __future__ import annotations

import numpy as np
import pytest
import torch

from nbody_surrogate.dataset import compute_gravitational_accelerations
from nbody_surrogate.sim import (
    build_simulation,
    compute_total_energy,
    milestone_system,
    run_milestone,
)
from nbody_surrogate.symplectic_integrator import symplectic_rollout, velocity_verlet_step

G = 4.0 * np.pi**2


def total_momentum(velocities: np.ndarray, masses: np.ndarray) -> np.ndarray:
    return np.sum(velocities * masses[None, :, None], axis=1)


def test_data_conserves_total_momentum():
    """The integrator is started at the centre of mass; momentum must stay zero."""
    result = run_milestone(t_max=5.0, n_snapshots=100)

    momentum = total_momentum(result.velocities, result.masses)

    assert np.max(np.abs(momentum)) < 1e-10


def test_compute_total_energy_matches_independent_formula():
    """REBOUND's energy must equal kinetic + Newtonian potential computed here."""
    sim = build_simulation(milestone_system())
    sim.integrate(1.0)

    masses = np.array([p.m for p in sim.particles])
    positions = np.array([[p.x, p.y, p.z] for p in sim.particles])
    velocities = np.array([[p.vx, p.vy, p.vz] for p in sim.particles])

    kinetic = 0.5 * np.sum(masses[:, None] * velocities**2)
    potential = 0.0
    for i in range(len(masses)):
        for j in range(i + 1, len(masses)):
            r_ij = np.linalg.norm(positions[j] - positions[i])
            potential -= sim.G * masses[i] * masses[j] / r_ij

    expected = kinetic + potential
    assert compute_total_energy(sim) == pytest.approx(expected, rel=1e-12)


def _kepler_gradient(q: torch.Tensor, p: torch.Tensor, m: torch.Tensor):
    """Two-body Newtonian dynamics in Hamiltonian form.

    Returns (dq/dt, dp/dt) with dq/dt = p/m and dp/dt = the gravitational force,
    matching the convention `symplectic_integrator` expects.
    """
    delta = q[1] - q[0]
    distance = torch.linalg.norm(delta)
    force = G * m[0] * m[1] * delta / distance**3

    dq_dt = p / m[:, None]
    dp_dt = torch.stack([force, -force])
    return dq_dt, dp_dt


def _kepler_energy(q: torch.Tensor, p: torch.Tensor, m: torch.Tensor) -> float:
    kinetic = 0.5 * torch.sum(p**2 / m[:, None])
    distance = torch.linalg.norm(q[1] - q[0])
    potential = -G * m[0] * m[1] / distance
    return float(kinetic + potential)


def _circular_two_body(mass_ratio: float = 1e-3):
    """A two-body circular orbit at unit separation about a near-unit primary."""
    primary = 1.0
    secondary = primary * mass_ratio
    m = torch.tensor([primary, secondary], dtype=torch.float64)
    total = float(m.sum())

    separation = torch.tensor(1.0, dtype=torch.float64)
    speed = float(torch.sqrt(G * total / separation))

    # split the relative velocity so total momentum is zero
    v_primary = secondary / total * speed
    v_secondary = primary / total * speed

    q0 = torch.tensor([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]], dtype=torch.float64)
    p0 = torch.tensor(
        [[0.0, v_primary, 0.0], [0.0, -v_secondary, 0.0]], dtype=torch.float64
    ) * m[:, None]
    return q0, p0, m


def test_velocity_verlet_keeps_kepler_energy_bounded():
    q, p, m = _circular_two_body()
    energy_0 = _kepler_energy(q, p, m)
    dt = 0.001

    energies = [energy_0]
    for _ in range(2000):
        q, p = velocity_verlet_step(q, p, m, _kepler_gradient, dt)
        energies.append(_kepler_energy(q, p, m))

    relative = (np.array(energies) - energy_0) / abs(energy_0)
    assert np.max(np.abs(relative)) < 1e-4
    # symplectic: the drift oscillates, it does not grow linearly
    assert abs(relative[-1]) < np.max(np.abs(relative))


class _KeplerModel:
    """Minimal object exposing the `.time_derivative` signature the rollout needs."""

    def time_derivative(self, q, p, m):
        return _kepler_gradient(q, p, m)


def test_symplectic_rollout_shapes_and_energy_drift():
    q, p, m = _circular_two_body()
    steps = 500

    qs, ps = symplectic_rollout(_KeplerModel(), q, p, m, steps=steps, dt=0.002)

    assert qs.shape == (steps + 1, 2, 3)
    assert ps.shape == (steps + 1, 2, 3)

    energies = np.array(
        [_kepler_energy(qs[i], ps[i], m) for i in range(steps + 1)]
    )
    drift = np.abs((energies - energies[0]) / energies[0])
    assert np.max(drift) < 1e-3


def test_symplectic_rollout_starts_from_the_initial_state():
    q, p, m = _circular_two_body()
    qs, ps = symplectic_rollout(_KeplerModel(), q, p, m, steps=3, dt=0.001)

    torch.testing.assert_close(qs[0], q)
    torch.testing.assert_close(ps[0], p)


def test_gravitational_acceleration_superposition():
    """With three bodies the total acceleration is the sum of the pair terms."""
    positions = np.array([[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 2.0, 0.0]]])
    masses = np.array([1.0, 1.0, 1.0])

    combined = compute_gravitational_accelerations(positions, masses, G=1.0)

    pair_01 = compute_gravitational_accelerations(positions[:, :2], masses[:2], G=1.0)
    with_body_2_removed = combined[0, 0]

    # body 0's acceleration is its pair term with body 1 plus its pair term with 2
    direct = pair_01[0, 0]
    remainder = with_body_2_removed - direct
    expected_remainder = np.array([0.0, 2.0, 0.0]) / (2.0**3)
    np.testing.assert_allclose(remainder, expected_remainder, atol=1e-9)
