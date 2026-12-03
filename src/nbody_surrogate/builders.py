"""Single-state builders for models that are rolled out autoregressively.

``dataset.trajectory_to_graphs`` turns a recorded trajectory into training
samples by pairing consecutive snapshots. An autoregressive rollout needs the
same feature construction applied to one state at a time -- each state the model
produced itself, which is not in any trajectory. These builders provide that.

They previously lived as private functions in the top-level ``rollout.py``
script, so any second consumer (the benchmark harness) would have had to copy
them, and a copy that drifted would silently evaluate a different model input
than the one the checkpoint was trained on. Keeping one definition here is the
point.

Both builders apply the same normalisation as ``trajectory_to_graphs``: node
features are ordered mass, position, velocity; edge features are the raw
relative geometry of the complete graph; the analytical prior is attached as
``a_prior`` in normalised acceleration units.
"""

from __future__ import annotations

import numpy as np
import torch
from torch_geometric.data import Data

from nbody_surrogate.dataset import Normalizer, compute_gravitational_accelerations


def state_to_graph(
    positions: np.ndarray,
    velocities: np.ndarray,
    masses: np.ndarray,
    normalizer: Normalizer,
    device: torch.device,
    G: float,
) -> Data:
    """Encode one state as a normalised graph.

    ``a_prior`` is attached unconditionally so the same builder feeds both
    ``GNNSurrogate`` (which ignores the field) and ``ResidualGNNSurrogate``
    (which reads it).
    """
    n_bodies = len(masses)

    node_features = np.concatenate(
        [
            normalizer.normalize_mass(masses)[:, None],
            normalizer.normalize_pos(positions),
            normalizer.normalize_vel(velocities),
        ],
        axis=1,
    )

    edge_index = []
    edge_attr = []
    for i in range(n_bodies):
        for j in range(n_bodies):
            if i != j:
                edge_index.append([i, j])
                rel_pos = positions[j] - positions[i]
                edge_attr.append(np.concatenate([rel_pos, [np.linalg.norm(rel_pos)]]))
    edge_attr_array = normalizer.normalize_edge_features(np.array(edge_attr))

    a_prior = compute_gravitational_accelerations(positions[None, ...], masses, G=G)[0]
    a_prior = normalizer.normalize_acc(a_prior)

    return Data(
        x=torch.tensor(node_features, dtype=torch.float32),
        edge_index=torch.tensor(edge_index, dtype=torch.long).t().contiguous(),
        edge_attr=torch.tensor(edge_attr_array, dtype=torch.float32),
        a_prior=torch.tensor(a_prior, dtype=torch.float32),
    ).to(device)


def state_to_mlp_input(
    positions: np.ndarray,
    velocities: np.ndarray,
    masses: np.ndarray,
    normalizer: Normalizer,
    device: torch.device,
) -> torch.Tensor:
    """Encode one state as the flat ``(1, N * 7)`` vector the MLP baseline expects."""
    flat_input = np.concatenate(
        [
            normalizer.normalize_mass(masses)[:, None],
            normalizer.normalize_pos(positions),
            normalizer.normalize_vel(velocities),
        ],
        axis=1,
    ).flatten()
    return torch.tensor(flat_input, dtype=torch.float32).unsqueeze(0).to(device)
