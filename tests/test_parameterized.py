"""Tests for the exponent-parameterised surrogate.

The model's whole claim is that its output is *exactly* the power law evaluated
at the exponent its backbone inferred -- not an approximation of it. These tests
pin that down three ways: the kernel agrees with the numpy reference, a model
whose exponent cannot move reproduces the prior (or a known perturbed law) to
roundoff, and the head's gradient actually reaches the loss, because a model
whose only output is unconstrained-by-inference would still look fine on the
first two.
"""

from __future__ import annotations

import numpy as np
import pytest
import torch
from torch_geometric.data import Batch

from nbody_surrogate.dataset import (
    Normalizer,
    compute_gravitational_accelerations,
    trajectory_to_graphs,
)
from nbody_surrogate.parameterized import PowerLawSurrogate
from nbody_surrogate.power_law import (
    power_law_accelerations,
    power_law_accelerations_torch,
    power_law_trajectory,
)

G = 4.0 * np.pi**2


@pytest.fixture
def small_system():
    """Three separated bodies, so no pair sits near the zero-distance guard."""
    positions = np.array(
        [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.5, 0.0]], dtype=float
    )
    masses = np.array([1.0, 0.5, 2.0], dtype=float)
    return positions, masses


@pytest.fixture
def dataset_small(small_system):
    """A short perturbed trajectory split into graphs, with its normaliser."""
    positions, masses = small_system
    seed = {
        "times": np.arange(21) * 0.01,
        "positions": positions[None, ...],
        "velocities": np.zeros_like(positions)[None, ...],
        "masses": masses,
        "G": np.array(G),
    }
    trajectory = power_law_trajectory(seed, 0.1, 20, G)
    accelerations = power_law_accelerations(trajectory["positions"], masses, G, 0.1)
    normalizer = Normalizer.fit(
        masses,
        trajectory["positions"],
        trajectory["velocities"],
        accelerations,
    )
    graphs = trajectory_to_graphs(
        trajectory, normalizer, accelerations=accelerations
    )
    return graphs, normalizer, trajectory, accelerations


@pytest.mark.unit
def test_torch_kernel_matches_the_numpy_reference(small_system):
    """One kernel definition, two backends: they must agree at any exponent."""
    positions, masses = small_system
    n = len(masses)
    edge_index = torch.tensor(
        [[i, j] for i in range(n) for j in range(n) if i != j], dtype=torch.long
    ).t()
    for delta in (0.0, 0.1, -0.05):
        expected = power_law_accelerations(positions, masses, G, delta)
        got = power_law_accelerations_torch(
            torch.as_tensor(positions, dtype=torch.float32),
            torch.as_tensor(masses, dtype=torch.float32),
            edge_index,
            float(G),
            torch.tensor(delta, dtype=torch.float32),
        )
        assert torch.allclose(got, torch.as_tensor(expected, dtype=torch.float32), rtol=1e-4)


@pytest.mark.unit
def test_frozen_exponent_reproduces_the_prior(dataset_small):
    """With the head unable to move, the model *is* the Newtonian prior."""
    graphs, normalizer, trajectory, _ = dataset_small
    model = PowerLawSurrogate(normalizer, G, hidden_dim=8, num_mp_layers=1, delta_span=0.0)
    prior = compute_gravitational_accelerations(
        trajectory["positions"], trajectory["masses"], G=G
    )
    normalised = normalizer.normalize_acc(prior)
    with torch.no_grad():
        for index in (0, 5, 10):
            got = model(graphs[index]).numpy()
            assert np.allclose(got, normalised[index], atol=1e-4)


@pytest.mark.unit
def test_frozen_exponent_at_truth_reproduces_the_labels(dataset_small):
    """Held at the true perturbed exponent, the model reproduces the truth."""
    graphs, normalizer, _, accelerations = dataset_small
    model = PowerLawSurrogate(
        normalizer, G, hidden_dim=8, num_mp_layers=1, delta_init=0.1, delta_span=0.0
    )
    with torch.no_grad():
        got = model(graphs[3]).numpy()
    assert np.allclose(got, normalizer.normalize_acc(accelerations[3]), atol=1e-4)


@pytest.mark.unit
def test_predicted_exponent_is_one_bounded_scalar_per_graph(dataset_small):
    graphs, normalizer, _, _ = dataset_small
    model = PowerLawSurrogate(
        normalizer, G, hidden_dim=8, num_mp_layers=1, delta_init=0.0, delta_span=0.25
    )
    batch = Batch.from_data_list(graphs[:4])
    with torch.no_grad():
        delta = model.predict_delta(batch)
    assert delta.shape == (4,)
    assert torch.all(delta.abs() <= 0.25 + 1e-6)


@pytest.mark.unit
def test_gradient_reaches_the_exponent_head(dataset_small):
    """The loss must depend on the predicted exponent, not just the kernel."""
    graphs, normalizer, _, _ = dataset_small
    model = PowerLawSurrogate(normalizer, G, hidden_dim=8, num_mp_layers=1)
    batch = Batch.from_data_list(graphs[:4])
    loss = torch.mean((model(batch) - batch.y) ** 2)
    loss.backward()
    gradient = model.delta_head[-1].weight.grad
    assert gradient is not None
    assert float(gradient.abs().sum()) > 0.0


@pytest.mark.integration
def test_training_moves_the_exponent_toward_the_truth(dataset_small):
    """A few steps of descent should push the inferred exponent from 0 to 0.1."""
    graphs, normalizer, _, _ = dataset_small
    model = PowerLawSurrogate(normalizer, G, hidden_dim=16, num_mp_layers=2)
    batch = Batch.from_data_list(graphs)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-2)
    before = float(model.predict_delta(batch)[0])
    for _ in range(60):
        optimizer.zero_grad()
        loss = torch.mean((model(batch) - batch.y) ** 2)
        loss.backward()
        optimizer.step()
    after = float(model.predict_delta(batch)[0])
    assert abs(after - 0.1) < abs(before - 0.1)
