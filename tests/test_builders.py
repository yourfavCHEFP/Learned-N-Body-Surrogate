"""Tests for the single-state builders.

The risk these guard against is drift: if ``state_to_graph`` stops matching
``trajectory_to_graphs``, every autoregressive rollout silently feeds the model
an input it was never trained on, and the numbers still look plausible. The
comparison test below pins the two constructions together.
"""

from __future__ import annotations

import numpy as np
import pytest
import torch

from nbody_surrogate.builders import state_to_graph, state_to_mlp_input
from nbody_surrogate.dataset import (
    Normalizer,
    compute_gravitational_accelerations,
    trajectory_to_graphs,
)


@pytest.fixture
def small_trajectory() -> dict:
    """Three bodies over three snapshots, in AU / yr / Msun-like units."""
    rng = np.random.default_rng(7)
    n_bodies, n_states = 3, 3
    positions = rng.normal(scale=1.0, size=(n_states, n_bodies, 3))
    velocities = rng.normal(scale=0.01, size=(n_states, n_bodies, 3))
    masses = np.array([1.0, 0.5, 0.3])
    return {
        "times": np.arange(n_states, dtype=float) * 0.01,
        "positions": positions,
        "velocities": velocities,
        "masses": masses,
        "G": 4.0 * np.pi**2,
    }


@pytest.fixture
def normalizer(small_trajectory: dict) -> Normalizer:
    accelerations = compute_gravitational_accelerations(
        small_trajectory["positions"],
        small_trajectory["masses"],
        G=small_trajectory["G"],
    )
    return Normalizer.fit(
        small_trajectory["masses"],
        small_trajectory["positions"],
        small_trajectory["velocities"],
        accelerations,
    )


@pytest.mark.unit
def test_state_to_graph_matches_trajectory_to_graphs(small_trajectory, normalizer):
    """One state encoded directly must equal the same state encoded in a batch."""
    graphs = trajectory_to_graphs(small_trajectory, normalizer=normalizer)
    graph = state_to_graph(
        small_trajectory["positions"][0],
        small_trajectory["velocities"][0],
        small_trajectory["masses"],
        normalizer,
        torch.device("cpu"),
        small_trajectory["G"],
    )

    assert graph.x.shape == (3, 7)
    assert torch.allclose(graph.x, graphs[0].x, atol=1e-6)
    assert torch.equal(graph.edge_index, graphs[0].edge_index)
    assert torch.allclose(graph.edge_attr, graphs[0].edge_attr, atol=1e-6)
    assert torch.allclose(graph.a_prior, graphs[0].a_prior, atol=1e-6)


@pytest.mark.unit
def test_state_to_graph_carries_analytical_prior(small_trajectory, normalizer):
    """`a_prior` must be the normalised analytical acceleration for that state."""
    positions = small_trajectory["positions"][1]
    graph = state_to_graph(
        positions,
        small_trajectory["velocities"][1],
        small_trajectory["masses"],
        normalizer,
        torch.device("cpu"),
        small_trajectory["G"],
    )

    raw = compute_gravitational_accelerations(
        positions[None], small_trajectory["masses"], G=small_trajectory["G"]
    )[0]
    expected = normalizer.normalize_acc(raw)
    assert torch.allclose(graph.a_prior, torch.tensor(expected, dtype=torch.float32), atol=1e-6)


@pytest.mark.unit
def test_state_to_mlp_input_is_the_flattened_node_features(small_trajectory, normalizer):
    """The MLP must receive the same normalised state the GNN sees, only flat."""
    positions = small_trajectory["positions"][0]
    velocities = small_trajectory["velocities"][0]
    graph = state_to_graph(
        positions,
        velocities,
        small_trajectory["masses"],
        normalizer,
        torch.device("cpu"),
        small_trajectory["G"],
    )
    flat = state_to_mlp_input(
        positions, velocities, small_trajectory["masses"], normalizer, torch.device("cpu")
    )

    assert flat.shape == (1, 3 * 7)
    assert torch.allclose(flat[0], graph.x.flatten(), atol=1e-6)


@pytest.mark.unit
def test_extended_edge_features_match_between_builder_and_dataset(
    small_trajectory, normalizer
):
    """The rollout builder must reproduce the training layout exactly.

    Same drift guard as the geometry case, for `geometry+pair`: a rollout that
    built six or eight columns, or ordered them differently, would feed the
    checkpoint a different model input without any error being raised.
    """
    graphs = trajectory_to_graphs(
        small_trajectory, normalizer=normalizer, edge_features="geometry+pair"
    )
    graph = state_to_graph(
        small_trajectory["positions"][0],
        small_trajectory["velocities"][0],
        small_trajectory["masses"],
        normalizer,
        torch.device("cpu"),
        small_trajectory["G"],
        edge_features="geometry+pair",
    )

    assert graph.edge_attr.shape == (6, 7)
    assert torch.equal(graph.edge_index, graphs[0].edge_index)
    assert torch.allclose(graph.edge_attr, graphs[0].edge_attr, atol=1e-6)
