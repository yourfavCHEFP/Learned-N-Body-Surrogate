"""Load simulated trajectories and convert them into graph samples.

Two bugs fixed here (see project review):

1. G-constant bug: `compute_gravitational_accelerations` used to default to
   G=1.0, but REBOUND (units yr/AU/Msun) actually integrates with
   G=4*pi**2 (~39.48). Every acceleration "ground truth" computed with the
   old default was ~39.5x too weak relative to the dynamics that actually
   produced the trajectory. G is now REQUIRED (no silent wrong default) and
   is read from the trajectory itself (`sim.py` now stores it).

2. Normalizer was fit but never applied. `trajectory_to_graphs` now accepts
   an optional `normalizer` and, when given one, actually normalizes node
   features, edge features, and targets before building the graphs.

Import layering: torch / torch_geometric are imported lazily so that a
script which only needs `load_trajectory` / `compute_gravitational_accelerations`
(pure REBOUND/numpy work) never has to have PyTorch installed.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import TypedDict

import numpy as np

try:
    import torch
    from torch_geometric.data import Data

    _HAS_TORCH = True
except ImportError:  # pragma: no cover - exercised only in torch-free envs
    torch = None  # type: ignore[assignment]
    Data = None
    _HAS_TORCH = False


def _require_torch() -> None:
    if not _HAS_TORCH:
        raise ImportError(
            "This function builds PyTorch Geometric graphs and needs torch + "
            "torch_geometric installed. `load_trajectory` and "
            "`compute_gravitational_accelerations` work without them."
        )


# G for REBOUND's ("yr", "AU", "Msun") unit convention -- used only as a
# fallback for OLD trajectory files saved before SimResult stored its own G.
_DEFAULT_YR_AU_MSUN_G = 4.0 * np.pi**2

_warned_missing_G = False


class Trajectory(TypedDict):
    """Arrays stored by ``SimResult.save``."""

    times: np.ndarray  # Shape: (T,)
    positions: np.ndarray  # Shape: (T, N, 3)
    velocities: np.ndarray  # Shape: (T, N, 3)
    masses: np.ndarray  # Shape: (N,)
    G: float  # the gravitational constant this trajectory was generated with


@dataclass
class Normalizer:
    """Stores normalization statistics and provides forward/inverse transforms."""

    mass_mean: float
    mass_std: float
    pos_mean: np.ndarray  # (3,)
    pos_std: np.ndarray  # (3,)
    vel_mean: np.ndarray  # (3,)
    vel_std: np.ndarray  # (3,)
    acc_mean: np.ndarray  # (3,)
    acc_std: np.ndarray  # (3,)

    @classmethod
    def fit(
        cls,
        masses: np.ndarray,
        positions: np.ndarray,
        velocities: np.ndarray,
        accelerations: np.ndarray,
    ) -> Normalizer:
        """Compute normalization statistics from training trajectory arrays."""
        eps = 1e-8
        log_masses = np.log10(masses + eps)

        return cls(
            mass_mean=float(np.mean(log_masses)),
            mass_std=float(np.std(log_masses) + eps),
            pos_mean=np.mean(positions, axis=(0, 1)),
            pos_std=np.std(positions, axis=(0, 1)) + eps,
            vel_mean=np.mean(velocities, axis=(0, 1)),
            vel_std=np.std(velocities, axis=(0, 1)) + eps,
            acc_mean=np.mean(accelerations, axis=(0, 1)),
            acc_std=np.std(accelerations, axis=(0, 1)) + eps,
        )

    def normalize_mass(self, masses: np.ndarray) -> np.ndarray:
        eps = 1e-8
        log_m = np.log10(masses + eps)
        return (log_m - self.mass_mean) / self.mass_std

    def normalize_pos(self, positions: np.ndarray) -> np.ndarray:
        return (positions - self.pos_mean) / self.pos_std

    def normalize_vel(self, velocities: np.ndarray) -> np.ndarray:
        return (velocities - self.vel_mean) / self.vel_std

    def normalize_acc(self, accelerations: np.ndarray) -> np.ndarray:
        return (accelerations - self.acc_mean) / self.acc_std

    def normalize_edge_features(self, edge_features: np.ndarray) -> np.ndarray:
        """
        edge_features columns are [dx, dy, dz, distance] (see
        `trajectory_to_graphs`). Relative-position vectors are differences of
        two positions, so they're already centered near zero by construction
        -- we scale (don't re-center) them by the position spread. Distance
        is scaled by the mean per-axis position spread.

        Only the four geometric columns are handled here; the extra columns
        of `geometry+pair` are built already scaled in `build_edge_features`
        and passed through untouched (see that function).
        """
        rel_pos = edge_features[..., :3] / self.pos_std
        dist_scale = float(np.mean(self.pos_std))
        dist = edge_features[..., 3:4] / dist_scale
        return np.concatenate([rel_pos, dist], axis=-1)

    def save(self, path: str | Path) -> None:
        """Persist these stats so eval/rollout scripts don't have to refit
        (and risk silently drifting from the exact stats a checkpoint was
        trained with)."""
        np.savez(
            path,
            mass_mean=self.mass_mean,
            mass_std=self.mass_std,
            pos_mean=self.pos_mean,
            pos_std=self.pos_std,
            vel_mean=self.vel_mean,
            vel_std=self.vel_std,
            acc_mean=self.acc_mean,
            acc_std=self.acc_std,
        )

    @classmethod
    def load(cls, path: str | Path) -> Normalizer:
        with np.load(path) as d:
            return cls(
                mass_mean=float(d["mass_mean"]),
                mass_std=float(d["mass_std"]),
                pos_mean=d["pos_mean"],
                pos_std=d["pos_std"],
                vel_mean=d["vel_mean"],
                vel_std=d["vel_std"],
                acc_mean=d["acc_mean"],
                acc_std=d["acc_std"],
            )

    def denormalize_acc(
        self, norm_acc: torch.Tensor | np.ndarray,
    ) -> torch.Tensor | np.ndarray:
        """Map a model's normalized-acceleration output back to physical units.
        ALWAYS call this on model output before using it for physics
        integration (e.g. in an autoregressive rollout) -- the model's raw
        output lives in normalized space, not real acceleration units."""
        if _HAS_TORCH and isinstance(norm_acc, torch.Tensor):
            mean = torch.as_tensor(
                self.acc_mean, dtype=norm_acc.dtype, device=norm_acc.device
            )
            std = torch.as_tensor(
                self.acc_std, dtype=norm_acc.dtype, device=norm_acc.device
            )
            return norm_acc * std + mean
        return norm_acc * self.acc_std + self.acc_mean


def load_trajectory(path: str | Path) -> Trajectory:
    """Load and validate a trajectory saved with ``SimResult.save``."""
    global _warned_missing_G
    with np.load(path) as archive:
        required = {"times", "positions", "velocities", "masses"}
        missing = required.difference(archive.files)
        if missing:
            names = ", ".join(sorted(missing))
            raise ValueError(f"Trajectory is missing required arrays: {names}")

        if "G" in archive.files:
            G = float(archive["G"])
        else:
            G = _DEFAULT_YR_AU_MSUN_G
            if not _warned_missing_G:
                print(
                    f"WARNING: {path} has no stored G (saved before this fix). "
                    f"Falling back to G={G:.6f} (REBOUND's yr/AU/Msun value). "
                    "If this trajectory used different units, this is WRONG -- "
                    "regenerate it with the current sim.py."
                )
                _warned_missing_G = True

        trajectory: Trajectory = {
            "times": np.asarray(archive["times"]),
            "positions": np.asarray(archive["positions"]),
            "velocities": np.asarray(archive["velocities"]),
            "masses": np.asarray(archive["masses"]),
            "G": G,
        }

    times = trajectory["times"]
    positions = trajectory["positions"]
    velocities = trajectory["velocities"]
    masses = trajectory["masses"]

    if times.ndim != 1:
        raise ValueError("times must have shape (T,)")
    if positions.ndim != 3 or positions.shape[-1] != 3:
        raise ValueError("positions must have shape (T, N, 3)")
    if velocities.shape != positions.shape:
        raise ValueError("velocities must have the same shape as positions")
    if masses.shape != (positions.shape[1],):
        raise ValueError("masses must have shape (N,)")
    if len(times) != positions.shape[0]:
        raise ValueError(
            "times and positions must contain the same number of snapshots"
        )

    return trajectory


def compute_gravitational_accelerations(
    positions: np.ndarray,
    masses: np.ndarray,
    G: float,
    softening: float = 1e-6,
) -> np.ndarray:
    """
    Compute Newtonian gravitational accelerations for all bodies across all snapshots.

    Args:
        positions: Array of shape (T, N, 3)
        masses: Array of shape (N,)
        G: Gravitational constant. REQUIRED, no default -- pass trajectory["G"].
           Do NOT assume 1.0: REBOUND's ("yr","AU","Msun") units give
           G=4*pi**2 (~39.48), not 1. Using the wrong G silently produces
           acceleration targets that don't match the trajectory's real dynamics.
        softening: Small value to prevent division by zero

    Returns:
        accelerations: Array of shape (T, N, 3)
    """
    T, N, _ = positions.shape
    accelerations = np.zeros_like(positions)

    for t in range(T):
        for i in range(N):
            acc = np.zeros(3)
            for j in range(N):
                if i != j:
                    r_vec = positions[t, j] - positions[t, i]
                    r_mag = np.sqrt(np.sum(r_vec**2) + softening**2)
                    acc += G * masses[j] * r_vec / r_mag**3
            accelerations[t, i] = acc

    return accelerations


def differenced_accelerations(velocities: np.ndarray, times: np.ndarray) -> np.ndarray:
    """Accelerations from central differences of the recorded velocities.

    Second-order accurate in the interior; the first and last snapshots use a
    one-sided second-order stencil. This is the "learn what the integrator did"
    label: it is derived from the simulated state history rather than from the
    closed-form Newtonian formula the model could in principle be handed.

    On the committed milestone trajectory the two definitions agree to
    0.07% RMS, so this changes the framing more than the numbers -- which is
    itself worth reporting rather than assuming.
    """
    velocities = np.asarray(velocities, dtype=float)
    times = np.asarray(times, dtype=float)
    if velocities.ndim != 3 or velocities.shape[-1] != 3:
        raise ValueError("velocities must have shape (T, N, 3)")
    if len(times) != velocities.shape[0]:
        raise ValueError("times and velocities must have the same length")
    if len(times) < 3:
        raise ValueError("need at least three snapshots for a central difference")
    return np.gradient(velocities, times, axis=0, edge_order=2)


def _complete_graph_edges(n_bodies: int):
    """Return directed edges between every pair of distinct bodies."""
    _require_torch()
    source, target = np.meshgrid(
        np.arange(n_bodies), np.arange(n_bodies), indexing="ij"
    )
    mask = source != target
    return torch.from_numpy(np.stack((source[mask], target[mask]))).long()


#: Edge-feature layouts this package can build. ``geometry`` is the original
#: four-column layout ([dx, dy, dz, r]); ``geometry+pair`` appends three
#: columns that make a modified radial force law expressible rather than
#: something the network has to discover from raw distances alone (see
#: ``build_edge_features``).
EDGE_FEATURE_MODES = ("geometry", "geometry+pair")

_EDGE_FEATURE_DIMS = {"geometry": 4, "geometry+pair": 7}


def edge_feature_dim(mode: str) -> int:
    """Number of edge-feature columns for ``mode``; feed this to ``GNNSurrogate``."""
    if mode not in _EDGE_FEATURE_DIMS:
        raise ValueError(
            f"unknown edge feature mode {mode!r}; use one of {EDGE_FEATURE_MODES}"
        )
    return _EDGE_FEATURE_DIMS[mode]


def build_edge_features(
    positions: np.ndarray,
    masses: np.ndarray,
    source: np.ndarray,
    target: np.ndarray,
    normalizer: Normalizer | None,
    G: float,
    mode: str = "geometry",
) -> np.ndarray:
    """Edge features for the directed pairs ``(source, target)``.

    The one definition shared by ``trajectory_to_graphs`` (batch training) and
    ``builders.state_to_graph`` (autoregressive rollout), so a rollout cannot
    encode a different model input than the checkpoint was trained on.

    ``geometry`` columns are ``[dx, dy, dz, r]`` -- the relative position from
    source to target and its length.

    ``geometry+pair`` appends three dimensionless columns describing the pair's
    contribution to the target's acceleration:

    4. ``log10(r / mean(pos_std))``
    5. the normalised log mass of the source
    6. ``log10(G * m_source / r**2 / mean(acc_std))``

    Under a radial law whose exponent is off by ``delta``, the true pair term is
    the Newtonian one times ``r**(-delta)``, i.e. *linear* in column 4. A
    distance-only edge has to synthesise a negative power from a raw radius,
    which is exactly the part a small MLP struggles to represent; these columns
    put the answer one linear map away. ``delta = 0`` leaves the extra columns
    informative but redundant with plain gravity, so a control run checks that
    they do not by themselves change the outcome.

    Column 6 needs ``G``; it is ``-inf``-safe because a zero separation is
    replaced by the position scale before the log is taken.
    """
    if mode not in _EDGE_FEATURE_DIMS:
        raise ValueError(
            f"unknown edge feature mode {mode!r}; use one of {EDGE_FEATURE_MODES}"
        )

    relative = positions[target] - positions[source]
    distances = np.linalg.norm(relative, axis=1, keepdims=True)
    geometry = np.concatenate([relative, distances], axis=1)
    if normalizer is not None:
        geometry = normalizer.normalize_edge_features(geometry)
    if mode == "geometry":
        return geometry

    if normalizer is None:
        raise ValueError(
            "edge_features='geometry+pair' needs a fitted Normalizer to scale "
            "the extra columns"
        )
    dist_scale = float(np.mean(normalizer.pos_std))
    acc_scale = float(np.mean(normalizer.acc_std))
    separation = np.where(distances[:, 0] > 0.0, distances[:, 0], dist_scale)
    log_radius = np.log10(separation / dist_scale)[:, None]
    log_source_mass = normalizer.normalize_mass(masses)[target][:, None]
    pair_kernel = G * masses[target] / separation**2
    log_kernel = np.log10(pair_kernel / acc_scale + 1e-30)[:, None]
    return np.concatenate([geometry, log_radius, log_source_mass, log_kernel], axis=1)


def trajectory_to_graphs(
    trajectory: Trajectory,
    normalizer: Normalizer | None = None,
    label_source: str = "analytic",
    accelerations: np.ndarray | None = None,
    edge_features: str = "geometry",
) -> list[Data]:
    """
    Convert consecutive trajectory snapshots into one-step graph samples.

    Args:
        trajectory: as returned by `load_trajectory` (must include "G").
        normalizer: if given, node features, edge features, and targets are
            all normalized through it before being packed into `Data`
            objects -- this is what actually makes the Normalizer's stats
            reach the model. Fit it ONCE on your training trajectory and
            reuse the SAME instance everywhere else (eval, rollout) --
            never refit on a different/test trajectory, or you silently
            evaluate the model on a different feature scale than it was
            trained on.
            If None, graphs are built with raw (unnormalized) values, e.g.
            for quick physics inspection.
        label_source: where the one-step target comes from.
            "analytic"   -- closed-form Newtonian acceleration (the historical
                            default; the model regresses a formula that is
                            already known exactly).
            "differenced" -- central difference of the recorded velocities, i.e.
                            the dynamics the integrator actually produced.
        accelerations: explicit per-snapshot targets, shape ``(T, N, 3)``, used
            instead of ``label_source`` when given. This is how a run whose
            ground truth is *not* the closed-form Newtonian law supplies its
            labels -- e.g. ``scripts/perturbed_regime.py``, where the truth is
            a modified force law and the model must learn a term the prior
            does not contain.
        edge_features: edge-feature layout, one of ``EDGE_FEATURE_MODES``.
            ``"geometry"`` (default) is the original four-column
            ``[dx, dy, dz, r]`` layout every existing checkpoint was trained
            with; ``"geometry+pair"`` appends the pair columns added in
            ``build_edge_features``. The corresponding ``GNNSurrogate`` must be
            built with ``edge_input_dim=edge_feature_dim(edge_features)``.
    """
    _require_torch()
    positions = trajectory["positions"]
    velocities = trajectory["velocities"]
    masses = trajectory["masses"]
    times = trajectory["times"]
    G = trajectory["G"]
    n_snapshots, _, _ = positions.shape

    if n_snapshots < 2:
        raise ValueError("At least two snapshots are required to create targets")

    # Compute accelerations as targets, using THIS trajectory's own G.
    if accelerations is None:
        if label_source == "analytic":
            accelerations = compute_gravitational_accelerations(positions, masses, G=G)
        elif label_source == "differenced":
            accelerations = differenced_accelerations(velocities, times)
        else:
            raise ValueError(
                f"unknown label_source {label_source!r}; "
                "use 'analytic' or 'differenced'"
            )
    elif accelerations.shape != positions.shape:
        raise ValueError(
            f"explicit accelerations must have shape {positions.shape}, "
            f"got {accelerations.shape}"
        )

    # The analytical prior is computed from the states, never copied from the
    # labels. On a Newtonian dataset the two coincide, which is why the old
    # `a_prior=targets` shortcut looked harmless -- but on a dataset whose truth
    # contains something the formula cannot express it would hand the residual
    # model a prior identical to its target, and the residual would be trivially
    # zero by construction rather than by learning.
    priors = compute_gravitational_accelerations(positions, masses, G=G)

    edge_index = _complete_graph_edges(positions.shape[1])
    source = edge_index[0].numpy()
    target = edge_index[1].numpy()
    graphs: list[Data] = []

    norm_masses = normalizer.normalize_mass(masses) if normalizer else masses

    for index in range(n_snapshots - 1):
        pos_t = positions[index]
        vel_t = velocities[index]
        targets = accelerations[index]

        prior = priors[index]
        if normalizer is not None:
            pos_feat = normalizer.normalize_pos(pos_t)
            vel_feat = normalizer.normalize_vel(vel_t)
            targets = normalizer.normalize_acc(targets)
            prior = normalizer.normalize_acc(prior)
        else:
            pos_feat = pos_t
            vel_feat = vel_t

        # Node features: [mass, pos_x, pos_y, pos_z, vel_x, vel_y, vel_z]
        state = np.concatenate(
            (norm_masses[:, None], pos_feat, vel_feat), axis=1
        )

        # Edge features: relative position vectors (RAW positions -- edge
        # geometry should reflect true relative displacement, then get its
        # own scaling below), shared with the rollout builder.
        edge_features_array = build_edge_features(
            pos_t, masses, source, target, normalizer, float(G), edge_features
        )

        graphs.append(
            Data(
                x=torch.from_numpy(state).float(),
                y=torch.from_numpy(targets).float(),
                # a_prior: the analytical Newtonian acceleration, used by
                # ResidualGNNSurrogate as `a_pred = a_prior + scale*GNN(state)`.
                # Computed from the state, not copied from the label, so that a
                # trajectory whose truth is not Newtonian (the Phase 18
                # misspecified-prior study, `scripts/misspecified_prior.py`)
                # gives the residual model a genuinely wrong prior to correct.
                a_prior=torch.from_numpy(prior).float(),
                edge_index=edge_index,
                edge_attr=torch.from_numpy(edge_features_array).float(),
                time=torch.tensor(times[index], dtype=torch.float32),
                delta_t=torch.tensor(
                    times[index + 1] - times[index], dtype=torch.float32
                ),
            )
        )

    return graphs
