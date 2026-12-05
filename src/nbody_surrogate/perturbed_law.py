"""A force law the Newtonian prior cannot express.

Every learned result in this repository so far has been measured against a target
the analytic prior already reproduces exactly, which is why `README.md` limitation 1
says a residual model has nothing to learn: on the milestone dataset the prior and
the label agree to 0.07%. That is a property of the dataset, not of the models, and
it makes every residual experiment vacuous by construction.

This module supplies the missing ingredient: a modified force whose deviation is
explicit, controllable, and outside the span of ``power_law_accelerations``, so the
prior is *wrong by construction* rather than merely noisy.

The law is a soft-Yukawa pair force,

    a_i = -G * sum_{j != i} m_j * (r_ij / |r_ij|) * exp(-|r_ij| / lam)
                           * (1 / (|r_ij|**2 + eps**2))

which reduces to Newtonian gravity exactly as ``lam -> inf`` and ``eps -> 0``. Two
knobs are deliberate: ``eps`` makes the deviation largest at small separations and
``lam`` makes it a long-range suppression, so a study can say which part of the
correction a learned model recovers rather than reporting one scalar.

Called by ``scripts/misspecified_prior.py`` (the Phase 18 study) and
``tests/test_perturbed_law.py``. No existing module provides this: ``power_law.py``
shifts the radial exponent, which is a different family of deviation.
"""

from __future__ import annotations

import numpy as np


def soft_yukawa_accelerations(
    positions: np.ndarray,
    masses: np.ndarray,
    G: float,
    epsilon: float = 0.0,
    lam: float | None = None,
) -> np.ndarray:
    """Accelerations under a softened, exponentially screened pair force.

    Args:
        positions: ``(N, 3)`` single state or ``(T, N, 3)`` batch, as
            ``power_law_accelerations`` accepts.
        masses: ``(N,)``.
        G: gravitational constant in the trajectory's own units.
        epsilon: softening length in position units. ``0.0`` is Newtonian.
            A value comparable to the semi-major axes makes the deviation large
            enough to measure; it is a controlled test, not a physical model.
        lam: screening length. ``None`` is no screening (Newtonian in the
            exponential factor).

    Returns:
        Accelerations with the same shape as ``positions``.
    """
    positions = np.asarray(positions, dtype=float)
    masses = np.asarray(masses, dtype=float)

    diff = positions[..., :, None, :] - positions[..., None, :, :]
    distances = np.linalg.norm(diff, axis=-1)
    n_bodies = positions.shape[-2]
    diagonal = np.arange(n_bodies)

    # A body exerts no force on itself; the same guard `power_law_accelerations`
    # uses, so the two functions stay directly comparable.
    safe = distances.copy()
    safe[..., diagonal, diagonal] = 1.0
    inverse_cube = 1.0 / (safe**3)

    if epsilon > 0.0:
        # (r / (r^2 + eps^2)^{3/2}) rather than (1 / r^2): the kernel stays
        # finite at zero separation and is Newtonian again at large r.
        inverse_cube = 1.0 / (np.sqrt(safe**2 + epsilon**2) ** 3)

    if lam is not None:
        inverse_cube = inverse_cube * np.exp(-safe / float(lam))

    inverse_cube[..., diagonal, diagonal] = 0.0
    # sum over the source axis explicitly rather than through einsum: the
    # ellipsis form does not broadcast a batched (T, N, N) kernel against a
    # shared (N,) mass vector without remapping it first.
    # Same sign convention as `power_law_accelerations`: `diff[i, j]` points
    # from j to i, so the attraction carries the minus.
    weighted = inverse_cube[..., :, :, None] * masses[None, :, None] * diff
    return -G * weighted.sum(axis=-2)


def prior_misspecification(
    positions: np.ndarray,
    masses: np.ndarray,
    G: float,
    epsilon: float,
    lam: float | None = None,
) -> float:
    """How wrong the Newtonian prior is, relative to the true force's magnitude.

    Reported alongside every result so a study says how wrong the prior was, not
    just whether the model beat it. Zero means the prior is exact.
    """
    from nbody_surrogate.power_law import power_law_accelerations

    truth = soft_yukawa_accelerations(positions, masses, G, epsilon, lam)
    prior = power_law_accelerations(positions, masses, G, 0.0)
    denominator = float(np.sqrt(np.mean(truth**2)))
    if denominator == 0.0:
        return 0.0
    return float(np.sqrt(np.mean((truth - prior) ** 2)) / denominator)
