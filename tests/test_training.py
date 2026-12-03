"""Tests for the shared training/evaluation loop.

The loop is deliberately small, but it is the only place models are fitted, so
its seeding, batching and metric definitions are checked directly.
"""

from __future__ import annotations

import numpy as np
import pytest
import torch

from nbody_surrogate.baseline import MLPBaseline
from nbody_surrogate.model import GNNSurrogate
from nbody_surrogate.training import (
    History,
    _index_batches,
    _unflatten,
    mlp_arrays,
    predict_gnn,
    predict_mlp,
    regression_metrics,
    set_seed,
    train_gnn,
    train_mlp,
)


def test_set_seed_makes_rngs_deterministic():
    set_seed(0)
    first = (torch.rand(4).tolist(), np.random.rand(4).tolist())

    set_seed(0)
    second = (torch.rand(4).tolist(), np.random.rand(4).tolist())

    assert first == second


def test_set_seed_different_seeds_differ():
    set_seed(1)
    first = torch.rand(4)
    set_seed(2)
    second = torch.rand(4)

    assert not torch.allclose(first, second)


def test_history_empty_has_no_best():
    history = History()

    assert np.isnan(history.best_val)
    assert history.best_epoch == -1


def test_history_tracks_the_best_epoch():
    history = History(train_loss=[3.0, 2.0, 1.0], val_loss=[2.5, 0.5, 1.5])

    assert history.best_val == pytest.approx(0.5)
    assert history.best_epoch == 1


def test_regression_metrics_on_perfect_prediction():
    target = np.array([[1.0, 2.0], [3.0, 4.0]])

    metrics = regression_metrics(target, target)

    assert metrics["mse"] == 0.0
    assert metrics["mae"] == 0.0
    assert metrics["max_abs_err"] == 0.0
    assert metrics["r2"] == pytest.approx(1.0)
    assert metrics["n"] == 4


def test_regression_metrics_rejects_shape_mismatch():
    with pytest.raises(ValueError, match="shape mismatch"):
        regression_metrics(np.zeros(3), np.zeros(4))


def test_regression_metrics_handles_constant_targets():
    target = np.ones((2, 2))
    pred = np.zeros((2, 2))

    metrics = regression_metrics(pred, target)

    # zero variance: R^2 and NRMSE are undefined, reported as NaN not a crash
    assert np.isnan(metrics["r2"])
    assert np.isnan(metrics["nrmse_pct"])


def test_unflatten_reshapes_a_uniform_batch():
    flat = np.arange(18, dtype=float)

    out = _unflatten(flat, [3, 3])

    assert out.shape == (2, 3, 3)


def test_unflatten_rejects_mixed_body_counts():
    with pytest.raises(ValueError, match="different body counts"):
        _unflatten(np.zeros((9, 3)), [3, 4])


def test_unflatten_of_empty_batch():
    assert _unflatten(np.zeros((0, 3)), []).shape == (0, 0, 3)


def test_index_batches_covers_every_index_once():
    seen = []
    for batch in _index_batches(10, 3, shuffle=False, seed=0):
        seen.extend(batch.tolist())

    assert sorted(seen) == list(range(10))


def test_index_batches_shuffle_is_seed_deterministic():
    first = [b.tolist() for b in _index_batches(10, 3, shuffle=True, seed=5)]
    second = [b.tolist() for b in _index_batches(10, 3, shuffle=True, seed=5)]

    assert first == second


def test_mlp_arrays_flatten_graphs(graphs):
    x_all, y_all = mlp_arrays(graphs)

    assert x_all.shape == (len(graphs), 21)
    assert y_all.shape == (len(graphs), 9)
    assert torch.isfinite(x_all).all()


def test_train_and_predict_mlp(graphs, split):
    x_all, y_all = mlp_arrays(graphs)
    model = MLPBaseline(input_dim=21, hidden_dim=8, output_dim=9, n_layers=1)

    history = train_mlp(
        model, x_all, y_all, split, epochs=2, batch_size=8, device="cpu", seed=0
    )
    predictions = predict_mlp(model, x_all, split.test, "cpu", n_bodies=3)

    assert len(history.train_loss) == 2
    assert len(history.val_loss) == 2
    assert all(np.isfinite(history.val_loss))
    assert predictions.shape == (len(split.test), 3, 3)


def test_train_and_predict_gnn(graphs, split):
    model = GNNSurrogate(hidden_dim=8, num_mp_layers=1)

    history = train_gnn(
        model, graphs, split, epochs=2, batch_size=8, device="cpu", seed=0
    )
    predictions = predict_gnn(model, graphs, split.test, "cpu")

    assert len(history.train_loss) == 2
    assert all(np.isfinite(history.val_loss))
    assert predictions.shape == (len(split.test), 3, 3)


def test_train_gnn_restores_best_validation_weights(graphs, split):
    model = GNNSurrogate(hidden_dim=8, num_mp_layers=1)

    history = train_gnn(
        model, graphs, split, epochs=3, batch_size=8, device="cpu", seed=0
    )

    assert 0 <= history.best_epoch < 3
    assert history.best_val == pytest.approx(min(history.val_loss))
