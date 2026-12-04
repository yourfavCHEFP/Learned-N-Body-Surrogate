"""Power-law gravity, and fitting its exponent from data.

The benchmark's central negative result is that a surrogate with tens of
thousands of parameters never beats a correct closed-form prior, and that when
the prior is wrong even a richer edge encoding only stops the model from
blowing up without letting it win. That leaves an obvious gap: every learned
model tried so far is a *generic function approximator* asked to rediscover a
force law from scratch.

This module supplies the opposite extreme -- the smallest hypothesis class that
can express the perturbation at all. ``power_law_accelerations`` is point-mass
gravity with the radial exponent shifted by ``delta``; ``fit_power_law_exponent``
estimates that single scalar from measured accelerations. One parameter, a
smooth one-dimensional objective, no network.

Reference law, for ``delta = 0``:

    a_i = -G * sum_{j != i} m_j (r_i - r_j) / |r_i - r_j|^3

and for a general ``delta`` the denominator exponent becomes ``3 + delta``.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from nbody_surrogate.dataset import _require_torch

if TYPE_CHECKING:  # torch is optional for this package; see dataset._require_torch
    import torch


def power_law_accelerations(
    positions: np.ndarray,
    masses: np.ndarray,
    G: float,
    delta: float = 0.0,
) -> np.ndarray:
    """Point-mass gravity with the radial exponent shifted by ``delta``.

    ``positions`` may be a single state ``(N, 3)`` or a batch ``(T, N, 3)``;
    masses have shape ``(N,)``. ``delta = 0`` is exactly Newtonian gravity.
    """
    positions = np.asarray(positions, dtype=float)
    masses = np.asarray(masses, dtype=float)
    diff = positions[..., :, None, :] - positions[..., None, :, :]
    distances = np.linalg.norm(diff, axis=-1)
    n_bodies = positions.shape[-2]
    diagonal = np.arange(n_bodies)
    # A body does not act on itself: guard the zero distance, then null it out
    # rather than raising it to a negative power.
    safe = np.where(distances > 0.0, distances, 1.0)
    inverse = safe ** -(3.0 + delta)
    inverse[..., diagonal, diagonal] = 0.0
    return -G * np.einsum("...ij,j,...ijk->...ik", inverse, masses, diff)


def fit_power_law_exponent(
    positions: np.ndarray,
    masses: np.ndarray,
    accelerations: np.ndarray,
    G: float,
    initial: float = 0.0,
    iterations: int = 100,
) -> float:
    """Least-squares estimate of ``delta`` from measured accelerations.

    Minimises ``mean((a(delta) - accelerations)**2)`` over a single scalar with
    LBFGS in float64; the objective is smooth in ``delta`` because no distance
    ever changes sign, so this converges to the basin the initial value starts
    in. A sensible ``initial`` is the prior's own exponent (`0.0`, i.e. plain
    Newtonian), which is exactly the situation this measurement exists to
    model: start from the prior, ask how far the data pulls it.

    Returns the fitted ``delta``. Callers that also want the fit's residual
    should evaluate ``power_law_accelerations`` at the returned value rather
    than trust a number reported by this function.
    """
    _require_torch()
    import torch

    positions_t = torch.as_tensor(np.asarray(positions, dtype=float), dtype=torch.float64)
    masses_t = torch.as_tensor(np.asarray(masses, dtype=float), dtype=torch.float64)
    targets = torch.as_tensor(np.asarray(accelerations, dtype=float), dtype=torch.float64)
    n_bodies = positions_t.shape[-2]
    eye_mask = torch.zeros((n_bodies, n_bodies), dtype=torch.bool)
    eye_mask[torch.arange(n_bodies), torch.arange(n_bodies)] = True

    delta = torch.tensor(float(initial), dtype=torch.float64, requires_grad=True)

    def loss_for(value: torch.Tensor) -> torch.Tensor:
        diff = positions_t[..., :, None, :] - positions_t[..., None, :, :]
        distances = torch.linalg.norm(diff, dim=-1)
        safe = torch.where(distances > 0.0, distances, torch.ones_like(distances))
        inverse = safe ** -(3.0 + value)
        inverse = inverse.masked_fill(eye_mask, 0.0)
        predicted = -G * torch.einsum("...ij,j,...ijk->...ik", inverse, masses_t, diff)
        return ((predicted - targets) ** 2).mean()

    optimiser = torch.optim.LBFGS(
        [delta], lr=0.1, max_iter=iterations, tolerance_grad=1e-12, tolerance_change=1e-14
    )

    def closure() -> torch.Tensor:
        optimiser.zero_grad()
        loss = loss_for(delta)
        loss.backward()
        return loss

    optimiser.step(closure)
    return float(delta.detach())


def kick_drift_kick(acc_fn, positions: np.ndarray, velocities: np.ndarray, dt: float, steps: int):
    """Symplectic leapfrog, returning positions and velocities at every step.

    Shared by the experiment scripts so that "rollout error" always means the
    same integrator, with the same step size, applying whatever acceleration
    function it is handed.
    """
    positions = np.asarray(positions, dtype=float).copy()
    velocities = np.asarray(velocities, dtype=float).copy()
    positions_hist = [positions.copy()]
    velocities_hist = [velocities.copy()]
    for _ in range(steps):
        p_half = velocities + 0.5 * dt * acc_fn(positions, velocities)
        positions = positions + dt * p_half
        velocities = p_half + 0.5 * dt * acc_fn(positions, p_half)
        positions_hist.append(positions.copy())
        velocities_hist.append(velocities.copy())
    return np.stack(positions_hist), np.stack(velocities_hist)


def kick_drift_kick_timed(
    acc_fn,
    positions: np.ndarray,
    velocities: np.ndarray,
    dt: float,
    steps: int,
    t0: float = 0.0,
):
    """Kick-drift-kick for an acceleration that also depends on the time.

    Identical to :func:`kick_drift_kick` except that ``acc_fn`` is called as
    ``acc_fn(positions, velocities, t)``, which is what a force law whose
    parameters drift with time needs. Keeping it a separate function rather
    than adding an optional third argument means every existing caller's
    signature stays exactly as it was. ``t0`` is the wall-clock time of the
    initial state, so a rollout that starts mid-trajectory sees the time the
    truth saw rather than resetting the clock to zero.
    """
    positions = np.asarray(positions, dtype=float).copy()
    velocities = np.asarray(velocities, dtype=float).copy()
    positions_hist = [positions.copy()]
    velocities_hist = [velocities.copy()]
    for step in range(steps):
        time_now = t0 + step * dt
        time_next = t0 + (step + 1) * dt
        p_half = velocities + 0.5 * dt * acc_fn(positions, velocities, time_now)
        positions = positions + dt * p_half
        velocities = p_half + 0.5 * dt * acc_fn(positions, p_half, time_next)
        positions_hist.append(positions.copy())
        velocities_hist.append(velocities.copy())
    return np.stack(positions_hist), np.stack(velocities_hist)


def power_law_accelerations_per_body(
    positions: np.ndarray,
    masses: np.ndarray,
    G: float,
    deltas: np.ndarray,
) -> np.ndarray:
    """Power law with one exponent per *source* body.

    ``deltas`` has shape ``(N,)``: source ``j`` pulls with exponent
    ``3 + deltas[j]``. This is the law that a single pooled scalar cannot
    represent, which is exactly why the review of the learned-exponent model
    needs it -- with every delta equal it reduces to
    :func:`power_law_accelerations`, and a test pins that down.
    """
    positions = np.asarray(positions, dtype=float)
    masses = np.asarray(masses, dtype=float)
    deltas = np.asarray(deltas, dtype=float)
    diff = positions[..., :, None, :] - positions[..., None, :, :]
    distances = np.linalg.norm(diff, axis=-1)
    n_bodies = positions.shape[-2]
    diagonal = np.arange(n_bodies)
    safe = np.where(distances > 0.0, distances, 1.0)
    inverse = safe ** -(3.0 + deltas)
    inverse[..., diagonal, diagonal] = 0.0
    return -G * np.einsum("...ij,j,...ijk->...ik", inverse, masses, diff)


def power_law_scheduled_trajectory(
    seed: dict, delta_fn, steps: int, G: float
) -> dict:
    """Integrate ``seed`` under a law whose exponent changes with time.

    ``delta_fn(t)`` returns the exponent at time ``t``. For a constant
    ``delta_fn`` this is bit-identical to :func:`power_law_trajectory`, which a
    test checks, so the two ways of making ground truth cannot silently drift
    apart.
    """
    masses = np.asarray(seed["masses"], dtype=float)
    dt = float(seed["times"][1] - seed["times"][0])

    def acceleration(positions: np.ndarray, _velocities: np.ndarray, t: float) -> np.ndarray:
        return power_law_accelerations(positions, masses, G, float(delta_fn(t)))

    positions, velocities = kick_drift_kick_timed(
        acceleration, seed["positions"][0], seed["velocities"][0], dt, steps
    )
    return {
        "times": np.asarray(seed["times"][0] + dt * np.arange(steps + 1)),
        "positions": positions,
        "velocities": velocities,
        "masses": masses,
        "G": np.array(G),
    }


def rollout_error(
    acc_fn,
    positions0: np.ndarray,
    velocities0: np.ndarray,
    dt: float,
    horizon: int,
    truth: np.ndarray,
    scale: float,
) -> float:
    """RMS position error over ``horizon`` steps, as a fraction of ``scale``.

    The single definition of "rollout error" used by every experiment script,
    so two scripts' percentages mean the same measurement.
    """
    predicted, _ = kick_drift_kick(acc_fn, positions0, velocities0, dt, horizon)
    return float(np.sqrt(((predicted - truth) ** 2).sum(axis=2).mean())) / scale


def rollout_error_timed(
    acc_fn,
    positions0: np.ndarray,
    velocities0: np.ndarray,
    dt: float,
    horizon: int,
    truth: np.ndarray,
    scale: float,
    t0: float = 0.0,
) -> float:
    """:func:`rollout_error` for a force law that also depends on the time.

    Same metric, same integrator, same closure over ``scale`` -- the only
    difference is that ``acc_fn`` is called as ``acc_fn(positions, velocities,
    t)``, so a law whose parameters drift can be rolled out and scored against
    a drifting truth.
    """
    predicted, _ = kick_drift_kick_timed(
        acc_fn, positions0, velocities0, dt, horizon, t0=t0
    )
    return float(np.sqrt(((predicted - truth) ** 2).sum(axis=2).mean())) / scale


def power_law_trajectory(seed: dict, delta: float, steps: int, G: float) -> dict:
    """Integrate ``seed``'s first state under the power law, making ground truth.

    Returns the same dictionary shape ``load_trajectory`` produces, so every
    downstream helper (splitting, graph building, normalisation) accepts it
    unchanged.
    """
    masses = np.asarray(seed["masses"], dtype=float)
    dt = float(seed["times"][1] - seed["times"][0])

    def acceleration(positions: np.ndarray, _velocities: np.ndarray) -> np.ndarray:
        return power_law_accelerations(positions, masses, G, delta)

    positions, velocities = kick_drift_kick(
        acceleration, seed["positions"][0], seed["velocities"][0], dt, steps
    )
    return {
        "times": np.asarray(seed["times"][0] + dt * np.arange(steps + 1)),
        "positions": positions,
        "velocities": velocities,
        "masses": masses,
        "G": np.array(G),
    }


def power_law_accelerations_torch(
    positions,
    masses,
    edge_index,
    G: float | torch.Tensor,
    delta: float | torch.Tensor,
    eps: float = 1e-6,
):
    """Torch twin of :func:`power_law_accelerations`, over a batched edge list.

    ``positions`` and ``masses`` are node tensors in *physical* units, batched
    exactly as ``torch_geometric.data.Batch`` lays them out (one row per body,
    per-graph offsets already applied to ``edge_index``). ``delta`` is a scalar
    tensor so the exponent can carry gradient.

    The numpy version above evaluates the complete graph as a dense
    ``(N, N, 3)`` tensor; this one walks the edge list instead, which is what a
    graph network already holds and what keeps the computation cheap inside a
    ``forward``. Both reduce to ``-G * sum_j m_j (r_i - r_j) / |r_i - r_j|^3``
    at ``delta = 0``.
    """
    _require_torch()
    import torch

    diff = positions[edge_index[1]] - positions[edge_index[0]]
    distance = torch.linalg.norm(diff, dim=-1).clamp_min(eps)
    inverse = distance ** -(3.0 + delta)
    message = -G * masses[edge_index[0]].unsqueeze(-1) * inverse.unsqueeze(-1) * diff
    accelerations = torch.zeros_like(positions)
    return accelerations.index_add_(0, edge_index[1], message)
