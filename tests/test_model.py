"""Tests for the learned models' structure and symmetries.

These assert properties the architecture is supposed to have — node-permutation
equivariance for the graph models, an exact residual when the correction scale
is zero, and the parameter counts the README publishes — rather than accuracy,
which the report measures separately.
"""

from __future__ import annotations

import numpy as np
import pytest
import torch
from torch_geometric.data import Data

from nbody_surrogate.attention_model import AttentionGNNSurrogate
from nbody_surrogate.attention_viz import plot_attention_matrix
from nbody_surrogate.baseline import MLPBaseline
from nbody_surrogate.hamiltonian_model import HamiltonianNN
from nbody_surrogate.model import GNNSurrogate, build_mlp
from nbody_surrogate.residual_model import ResidualGNNSurrogate


def make_graph(n_bodies: int = 3, seed: int = 0) -> Data:
    generator = torch.Generator().manual_seed(seed)
    x = torch.randn(n_bodies, 7, generator=generator)

    source, target = [], []
    for i in range(n_bodies):
        for j in range(n_bodies):
            if i != j:
                source.append(i)
                target.append(j)

    edge_index = torch.tensor([source, target], dtype=torch.long)
    edge_attr = torch.rand(len(source), 4, generator=generator) + 0.5
    y = torch.randn(n_bodies, 3, generator=generator)
    return Data(
        x=x,
        y=y,
        a_prior=y.clone(),
        edge_index=edge_index,
        edge_attr=edge_attr,
    )


def count_parameters(model: torch.nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


def test_build_mlp_layer_count_and_shapes():
    mlp = build_mlp(input_dim=5, hidden_dim=8, output_dim=2, num_layers=2)

    out = mlp(torch.zeros(4, 5))

    assert out.shape == (4, 2)


def test_gnn_forward_shape():
    model = GNNSurrogate()
    data = make_graph(4)

    out = model(data)

    assert out.shape == (4, 3)
    assert torch.isfinite(out).all()


def test_gnn_parameter_count_matches_documented_architecture():
    # README: "GNN surrogate — 137,731 parameters"
    assert count_parameters(GNNSurrogate()) == 137_731


def test_mlp_parameter_count_matches_documented_architecture():
    # README: "MLP baseline — 20,489 parameters"
    model = MLPBaseline(input_dim=21, hidden_dim=128, output_dim=9, n_layers=2)
    assert count_parameters(model) == 20_489


def test_mlp_forward_shape():
    model = MLPBaseline(input_dim=21, hidden_dim=128, output_dim=9, n_layers=2)
    out = model(torch.zeros(7, 21))
    assert out.shape == (7, 9)


def test_gnn_is_permutation_equivariant():
    """Relabelling the bodies relabels the output, and nothing else."""
    model = GNNSurrogate(hidden_dim=16, num_mp_layers=2).eval()
    data = make_graph(4)

    permutation = torch.tensor([2, 0, 3, 1])
    inverse = torch.argsort(permutation)

    permuted = Data(
        x=data.x[permutation],
        edge_index=inverse[data.edge_index],
        edge_attr=data.edge_attr,
    )

    with torch.no_grad():
        out = model(data)
        out_permuted = model(permuted)

    torch.testing.assert_close(out_permuted, out[permutation])


def test_gnn_reads_the_mass_feature():
    """The mass column must reach the prediction, not be dropped on the way.

    This asserts the *gradient* is non-zero rather than that a doubled column
    moves the output by more than `allclose`'s tolerance. On an untrained
    network those are not the same claim: random initialisation can leave the
    mass column's effect around 1e-7 (a CI run on py3.12 produced outputs that
    agreed to four decimals), so the output-difference form failed for reasons
    that say nothing about whether the feature is wired in. A non-zero gradient
    is the architectural fact this test is meant to protect -- a dropped or
    mis-sliced column gives exactly zero.
    """
    torch.manual_seed(0)
    model = GNNSurrogate(hidden_dim=16, num_mp_layers=2).eval()
    data = make_graph(3)

    x = data.x.clone().requires_grad_(True)
    out = model(Data(x=x, edge_index=data.edge_index, edge_attr=data.edge_attr))
    mass_gradient = torch.autograd.grad(out.sum(), x)[0][:, 0]

    assert torch.isfinite(out).all()
    assert mass_gradient.abs().max() > 0.0

    scaled = Data(
        x=torch.cat([data.x[:, :1] * 2.0, data.x[:, 1:]], dim=1),
        edge_index=data.edge_index,
        edge_attr=data.edge_attr,
    )
    with torch.no_grad():
        doubled = model(scaled)
    assert torch.isfinite(doubled).all()


def test_residual_requires_a_prior():
    model = ResidualGNNSurrogate(hidden_dim=16, num_mp_layers=1)
    data = make_graph(3)
    del data.a_prior

    with pytest.raises(AttributeError, match="a_prior"):
        model(data)


def test_residual_with_zero_scale_returns_the_prior():
    model = ResidualGNNSurrogate(hidden_dim=16, num_mp_layers=1, residual_scale=0.0)
    data = make_graph(3)

    out = model(data)

    torch.testing.assert_close(out, data.a_prior)


def test_residual_adds_scaled_correction():
    model = ResidualGNNSurrogate(hidden_dim=16, num_mp_layers=1, residual_scale=0.5)
    data = make_graph(3)

    with torch.no_grad():
        correction = model.gnn(data)
        out = model(data)

    torch.testing.assert_close(out, data.a_prior + 0.5 * correction)


def test_hamiltonian_forward_and_time_derivative():
    model = HamiltonianNN(n_bodies=3, hidden_dim=16)
    q = torch.randn(2, 3, 3)
    p = torch.randn(2, 3, 3)
    m = torch.rand(2, 3) + 0.5

    energy = model(q, p, m)
    dq_dt, dp_dt = model.time_derivative(q, p, m)

    assert energy.shape == (2, 1)
    assert dq_dt.shape == q.shape
    assert dp_dt.shape == p.shape


def test_attention_forward_shape():
    model = AttentionGNNSurrogate().eval()
    data = make_graph(4)

    with torch.no_grad():
        out = model(data)

    assert out.shape == (4, 3)


def test_attention_weights_normalise_per_target_node():
    model = AttentionGNNSurrogate().eval()
    data = make_graph(4)

    weights = model.get_attention_weights(data)

    assert weights.shape == (data.edge_index.shape[1],)
    target = data.edge_index[1]
    for node in range(4):
        assert weights[target == node].sum().item() == pytest.approx(1.0, abs=1e-5)


def test_attention_matrix_plot_writes_a_file(tmp_path):
    data = make_graph(3)
    weights = torch.rand(data.edge_index.shape[1])
    weights = weights / weights.sum()
    out = tmp_path / "attention.png"

    plot_attention_matrix(
        weights,
        data.edge_index,
        ["star", "planet_1", "planet_2"],
        save_path=out,
    )

    assert out.is_file()
    assert out.stat().st_size > 0


def test_attention_matrix_rejects_mismatched_weight_count():
    # The plot indexes one weight per edge; a short vector should not silently
    # produce a wrapped or truncated matrix.
    data = make_graph(3)
    with pytest.raises(IndexError):
        plot_attention_matrix(
            torch.zeros(2), data.edge_index, ["a", "b", "c"], save_path="/tmp/x.png"
        )


def test_model_output_scales_with_input_magnitude():
    """A sanity check that the decoder is not collapsing inputs to a constant."""
    model = GNNSurrogate(hidden_dim=32, num_mp_layers=2).eval()
    small = make_graph(3, seed=1)
    large = Data(
        x=small.x * 5.0,
        edge_index=small.edge_index,
        edge_attr=small.edge_attr,
    )

    with torch.no_grad():
        out_small = model(small)
        out_large = model(large)

    assert not np.allclose(out_small.numpy(), out_large.numpy())
