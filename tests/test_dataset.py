"""Tests for dataset construction, normalisation and trajectory loading.

The behaviour under test is what every experiment downstream depends on: the
features a graph carries, the scale it is expressed in, and the constant G the
trajectory was generated with.
"""

from __future__ import annotations

import numpy as np
import pytest
import torch

from nbody_surrogate.dataset import (
    Normalizer,
    _complete_graph_edges,
    compute_gravitational_accelerations,
    differenced_accelerations,
    load_trajectory,
    trajectory_to_graphs,
)
from nbody_surrogate.protocol import accelerations_for


def test_normalizer_acc_round_trip(normalizer):
    rng = np.random.default_rng(0)
    accelerations = rng.normal(size=(5, 3, 3)) * 10.0

    restored = normalizer.denormalize_acc(normalizer.normalize_acc(accelerations))

    np.testing.assert_allclose(restored, accelerations, rtol=1e-10, atol=1e-12)


def test_normalizer_pos_and_vel_round_trip(normalizer, trajectory):
    positions = trajectory["positions"]
    velocities = trajectory["velocities"]

    np.testing.assert_allclose(
        normalizer.normalize_pos(positions) * normalizer.pos_std + normalizer.pos_mean,
        positions,
        rtol=1e-10,
        atol=1e-12,
    )
    np.testing.assert_allclose(
        normalizer.normalize_vel(velocities) * normalizer.vel_std + normalizer.vel_mean,
        velocities,
        rtol=1e-10,
        atol=1e-12,
    )


def test_normalizer_denormalize_accepts_torch(normalizer):
    normalised = torch.zeros(4, 3)
    out = normalizer.denormalize_acc(normalised)

    assert isinstance(out, torch.Tensor)
    torch.testing.assert_close(out, torch.as_tensor(normalizer.acc_mean, dtype=out.dtype).expand(4, 3))


def test_normalizer_save_load_round_trip(normalizer, tmp_path):
    path = tmp_path / "normalizer.npz"
    normalizer.save(path)

    loaded = Normalizer.load(path)

    assert loaded.mass_mean == pytest.approx(normalizer.mass_mean)
    np.testing.assert_allclose(loaded.acc_mean, normalizer.acc_mean)
    np.testing.assert_allclose(loaded.acc_std, normalizer.acc_std)


def test_graph_count_matches_snapshots(trajectory, graphs):
    assert len(graphs) == len(trajectory["times"]) - 1


def test_graph_feature_shapes(trajectory, graphs):
    n_bodies = len(trajectory["masses"])
    n_edges = n_bodies * (n_bodies - 1)

    graph = graphs[0]
    assert graph.x.shape == (n_bodies, 7)
    assert graph.y.shape == (n_bodies, 3)
    assert graph.edge_index.shape == (2, n_edges)
    assert graph.edge_attr.shape == (n_edges, 4)
    assert graph.a_prior.shape == (n_bodies, 3)


def test_graph_edges_exclude_self_loops(graphs):
    edge_index = graphs[0].edge_index
    assert not bool((edge_index[0] == edge_index[1]).any())
    assert sorted(edge_index[0].tolist()) == [0, 0, 1, 1, 2, 2]


def test_complete_graph_edges_non_oriented_pairs():
    edges = _complete_graph_edges(4)
    assert edges.shape == (2, 12)
    # every ordered pair of distinct bodies, exactly once
    pairs = set(zip(edges[0].tolist(), edges[1].tolist(), strict=True))
    assert len(pairs) == 12


def test_a_prior_is_the_analytic_label(trajectory, normalizer):
    graphs = trajectory_to_graphs(
        trajectory, normalizer=normalizer, label_source="analytic"
    )
    graph = graphs[0]
    torch.testing.assert_close(graph.a_prior, graph.y)


def test_node_features_are_normalised_with_the_fitted_statistics(
    graphs, normalizer, trajectory
):
    """The graph must carry exactly the transform the normaliser defines."""
    graph = graphs[0]

    expected_mass = normalizer.normalize_mass(trajectory["masses"])
    expected_pos = (
        trajectory["positions"][0] - normalizer.pos_mean
    ) / normalizer.pos_std
    expected_vel = (
        trajectory["velocities"][0] - normalizer.vel_mean
    ) / normalizer.vel_std

    np.testing.assert_allclose(graph.x[:, 0].numpy(), expected_mass, atol=1e-5)
    np.testing.assert_allclose(graph.x[:, 1:4].numpy(), expected_pos, atol=1e-5)
    np.testing.assert_allclose(graph.x[:, 4:7].numpy(), expected_vel, atol=1e-5)


def test_targets_are_normalised_with_the_fitted_acceleration_statistics(
    graphs, normalizer, trajectory
):
    graph = graphs[0]
    expected = normalizer.normalize_acc(
        accelerations_for(trajectory, "differenced")[0]
    )

    np.testing.assert_allclose(graph.y.numpy(), expected, rtol=1e-5, atol=1e-6)


def test_raw_graphs_carry_physical_units(trajectory):
    graphs = trajectory_to_graphs(trajectory, label_source="analytic")
    graph = graphs[0]
    # raw positions go straight into the node features, not scaled
    np.testing.assert_allclose(
        graph.x[:, 1:4].numpy(), trajectory["positions"][0], atol=1e-6
    )


def test_unknown_label_source_rejected(trajectory):
    with pytest.raises(ValueError, match="unknown label_source"):
        trajectory_to_graphs(trajectory, label_source="nonsense")


def test_differenced_matches_numpy_gradient(trajectory):
    expected = np.gradient(
        trajectory["velocities"], trajectory["times"], axis=0, edge_order=2
    )
    np.testing.assert_allclose(
        differenced_accelerations(trajectory["velocities"], trajectory["times"]),
        expected,
    )


def test_differenced_needs_three_snapshots():
    with pytest.raises(ValueError, match="at least three"):
        differenced_accelerations(np.zeros((2, 3, 3)), np.array([0.0, 1.0]))


def test_differenced_rejects_wrong_shape():
    with pytest.raises(ValueError, match="shape"):
        differenced_accelerations(np.zeros((5, 3)), np.arange(5.0))


def test_accelerations_match_brute_force():
    """Independent loop implementation must reproduce the vectorised one."""
    rng = np.random.default_rng(1)
    positions = rng.normal(size=(4, 5, 3))
    masses = np.array([1.0, 2.0, 0.5, 3.0, 1.5], dtype=float)
    G = 4.0 * np.pi**2
    softening = 1e-6

    got = compute_gravitational_accelerations(positions, masses, G=G)
    expected = np.zeros_like(positions)
    for t in range(positions.shape[0]):
        for i in range(len(masses)):
            for j in range(len(masses)):
                if i == j:
                    continue
                delta = positions[t, j] - positions[t, i]
                distance = np.sqrt(np.sum(delta**2) + softening**2)
                expected[t, i] += G * masses[j] * delta / distance**3

    np.testing.assert_allclose(got, expected, rtol=1e-12, atol=1e-15)


def test_two_body_acceleration_points_at_the_other_body():
    positions = np.array([[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]]])
    masses = np.array([1.0, 2.0])
    G = 1.0

    accelerations = compute_gravitational_accelerations(positions, masses, G=G)

    # body 0 is pulled toward +x with magnitude G*m1/r^2
    assert accelerations[0, 0, 0] > 0
    assert accelerations[0, 0, 1] == pytest.approx(0.0)
    # and the pair is equal and opposite in mass-weighted terms
    np.testing.assert_allclose(
        masses[0] * accelerations[0, 0] + masses[1] * accelerations[0, 1],
        np.zeros(3),
        atol=1e-9,
    )


def test_load_trajectory_round_trip(tmp_path, trajectory):
    path = tmp_path / "trajectory.npz"
    np.savez(
        path,
        times=trajectory["times"],
        positions=trajectory["positions"],
        velocities=trajectory["velocities"],
        masses=trajectory["masses"],
        G=np.array(trajectory["G"]),
    )

    loaded = load_trajectory(path)

    assert loaded["G"] == pytest.approx(trajectory["G"])
    np.testing.assert_allclose(loaded["positions"], trajectory["positions"])


def test_load_trajectory_falls_back_when_G_absent(tmp_path, trajectory):
    path = tmp_path / "no_g.npz"
    np.savez(
        path,
        times=trajectory["times"],
        positions=trajectory["positions"],
        velocities=trajectory["velocities"],
        masses=trajectory["masses"],
    )

    loaded = load_trajectory(path)

    assert loaded["G"] == pytest.approx(4.0 * np.pi**2)


def test_load_trajectory_rejects_missing_arrays(tmp_path):
    path = tmp_path / "broken.npz"
    np.savez(path, times=np.arange(5.0))

    with pytest.raises(ValueError, match="missing required arrays"):
        load_trajectory(path)


def test_load_trajectory_rejects_bad_shapes(tmp_path, trajectory):
    path = tmp_path / "bad_shape.npz"
    np.savez(
        path,
        times=trajectory["times"],
        positions=trajectory["positions"][:, :, :2],
        velocities=trajectory["velocities"],
        masses=trajectory["masses"],
        G=np.array(trajectory["G"]),
    )

    with pytest.raises(ValueError, match="positions must have shape"):
        load_trajectory(path)


def test_accelerations_for_integrator_falls_back_to_differenced(trajectory):
    differenced = accelerations_for(trajectory, "differenced")
    integrator = accelerations_for(trajectory, "integrator")

    np.testing.assert_allclose(integrator, differenced)


def test_accelerations_for_uses_stored_integrator_values(trajectory):
    stored = np.full_like(trajectory["positions"], 0.25)
    trajectory_with_acc = dict(trajectory, accelerations=stored)

    np.testing.assert_allclose(accelerations_for(trajectory_with_acc, "integrator"), stored)


def test_accelerations_for_rejects_unknown_source(trajectory):
    with pytest.raises(ValueError, match="unknown label source"):
        accelerations_for(trajectory, "mystery")


@pytest.mark.unit
def test_pair_edge_features_carry_the_exponent_signal():
    """`geometry+pair` must expose what a changed radial exponent changes.

    The extended columns exist for one reason: under a law whose radial
    exponent is off by delta, the pair term is the Newtonian one times
    r**(-delta), i.e. linear in log radius. This checks the layout, that the
    log-radius column really is the log of the normalised separation, and that
    the kernel column recovers G*m_source/r^2 up to its scale -- the three
    claims the experiment in `scripts/perturbed_regime.py` relies on.
    """
    from nbody_surrogate.dataset import build_edge_features, edge_feature_dim

    positions = np.array([[0.0, 0.0, 0.0], [3.0, 4.0, 0.0]])
    masses = np.array([1.0, 2.0])
    source = np.array([0, 1])
    target = np.array([1, 0])
    G = 4.0 * np.pi**2

    spread = np.array([1.0, 1.0, 1.0])
    normalizer = Normalizer(
        mass_mean=0.0,
        mass_std=1.0,
        pos_mean=np.zeros(3),
        pos_std=spread,
        vel_mean=np.zeros(3),
        vel_std=spread,
        acc_mean=np.zeros(3),
        acc_std=spread,
    )

    geometry = build_edge_features(positions, masses, source, target, normalizer, G)
    extended = build_edge_features(
        positions, masses, source, target, normalizer, G, "geometry+pair"
    )

    assert edge_feature_dim("geometry") == 4
    assert edge_feature_dim("geometry+pair") == 7
    assert extended.shape == (2, 7)
    # The first four columns are untouched by the extra ones.
    assert np.allclose(extended[:, :4], geometry)

    # Separation is 5 in both directions, so log radius is the same for both
    # edges: log10(5 / 1).
    assert np.allclose(extended[:, 4], np.log10(5.0))

    # Kernel column: log10(G * m_source / r**2) with a unit acceleration scale.
    expected = np.log10(np.array([G * 2.0 / 25.0, G * 1.0 / 25.0]))
    assert np.allclose(extended[:, 6], expected, rtol=1e-6)


@pytest.mark.unit
def test_unknown_edge_feature_mode_is_rejected():
    from nbody_surrogate.dataset import build_edge_features, edge_feature_dim

    with pytest.raises(ValueError, match="unknown edge feature mode"):
        edge_feature_dim("geometry+velocity")
    with pytest.raises(ValueError, match="unknown edge feature mode"):
        build_edge_features(
            np.zeros((2, 3)),
            np.ones(2),
            np.array([0]),
            np.array([1]),
            None,
            1.0,
            "geometry+velocity",
        )
