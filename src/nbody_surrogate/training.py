"""Shared one-step training and evaluation loops for the Phase 1 protocol.

The pre-Phase-1 pipeline duplicated this logic across ``train_gnn.py``,
``train_baseline.py`` and ``evaluate_one_step.py``. That duplication is how the
three scripts drifted into different split, normalisation and seeding
behaviour -- one of which produced the invalid GNN-vs-MLP comparison the audit
found. There is one implementation here and every experiment uses it.

Deliberately narrow: this module trains a one-step acceleration regressor and
scores it. Rollouts live in ``rollout.py``, splits in ``protocol.py``.
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field

import numpy as np
import torch
from torch import nn
from torch_geometric.data import Batch


def set_seed(seed: int, deterministic: bool = True) -> None:
    """Seed every RNG the training loop touches, and pin torch's algorithms.

    Without this two runs of the same command differ and no result is
    reproducible from its recorded metadata. Note this must be called *before*
    models are constructed as well as before training: torch's default RNG is
    seeded per process, so unseeded model init differs run to run even when the
    training loop itself is seeded.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if deterministic:
        # warn_only: a few ops lack deterministic kernels; a warning is
        # preferable to refusing to run on an otherwise reproducible pipeline.
        torch.use_deterministic_algorithms(True, warn_only=True)


@dataclass
class History:
    """Per-epoch losses, plus which epoch the restored weights came from."""

    train_loss: list[float] = field(default_factory=list)
    val_loss: list[float] = field(default_factory=list)

    @property
    def best_val(self) -> float:
        return float(min(self.val_loss)) if self.val_loss else float("nan")

    @property
    def best_epoch(self) -> int:
        return int(np.argmin(self.val_loss)) if self.val_loss else -1


def _index_batches(n: int, batch_size: int, shuffle: bool, seed: int):
    order = np.arange(n)
    if shuffle:
        np.random.default_rng(seed).shuffle(order)
    for start in range(0, n, batch_size):
        yield order[start : start + batch_size]


# --------------------------------------------------------------------------
# Graph (GNN) path
# --------------------------------------------------------------------------


def _epoch_gnn(model, graphs, indices, batch_size, device, loss_fn, optimizer, seed):
    total, seen = 0.0, 0
    for batch_idx in _index_batches(
        len(indices), batch_size, optimizer is not None, seed
    ):
        batch = Batch.from_data_list([graphs[indices[i]] for i in batch_idx]).to(device)
        pred = model(batch)
        loss = loss_fn(pred, batch.y)

        if optimizer is not None:
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

        total += loss.item() * len(batch_idx)
        seen += len(batch_idx)
    return total / max(seen, 1)


def train_gnn(
    model,
    graphs,
    split,
    epochs: int = 100,
    lr: float = 1e-3,
    batch_size: int = 32,
    device: torch.device | str = "cpu",
    seed: int = 0,
    weight_decay: float = 0.0,
    log_every: int = 0,
    label: str = "gnn",
) -> History:
    """Fit a one-step GNN regressor; restore the best-validation weights."""
    set_seed(seed)
    device = torch.device(device)
    model.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    loss_fn = nn.MSELoss()
    history = History()
    best_state, best_val = None, float("inf")

    for epoch in range(1, epochs + 1):
        model.train()
        train_loss = _epoch_gnn(
            model, graphs, split.train, batch_size, device, loss_fn, optimizer, seed + epoch
        )
        model.eval()
        val_loss = _epoch_gnn(
            model, graphs, split.val, batch_size, device, loss_fn, None, seed
        )

        history.train_loss.append(train_loss)
        history.val_loss.append(val_loss)
        if val_loss < best_val:
            best_val = val_loss
            best_state = {
                k: v.detach().cpu().clone() for k, v in model.state_dict().items()
            }
        if log_every and epoch % log_every == 0:
            print(
                f"[{label}] epoch {epoch:3d}  train {train_loss:.3e}  val {val_loss:.3e}"
            )

    if best_state is not None:
        model.load_state_dict(best_state)
    return history


@torch.no_grad()
def predict_gnn(model, graphs, indices, device, batch_size: int = 64) -> np.ndarray:
    """Predictions in *normalised* space, shape (len(indices), N, 3)."""
    device = torch.device(device)
    model.eval()
    out = []
    for batch_idx in _index_batches(len(indices), batch_size, False, 0):
        batch = Batch.from_data_list([graphs[indices[i]] for i in batch_idx]).to(device)
        out.append(model(batch).cpu().numpy())
    per_sample = [graphs[i].x.shape[0] for i in indices]
    flat = np.concatenate(out) if out else np.zeros((0, 3))
    return _unflatten(flat, per_sample)


# --------------------------------------------------------------------------
# MLP baseline path
# --------------------------------------------------------------------------


def mlp_arrays(graphs) -> tuple[torch.Tensor, torch.Tensor]:
    """Flatten every graph to the MLP's (N*7,) input and (N*3,) target form."""
    x = np.stack([g.x.numpy().reshape(-1) for g in graphs]).astype(np.float32)
    y = np.stack([g.y.numpy().reshape(-1) for g in graphs]).astype(np.float32)
    return torch.from_numpy(x), torch.from_numpy(y)


def train_mlp(
    model,
    x_all: torch.Tensor,
    y_all: torch.Tensor,
    split,
    epochs: int = 100,
    lr: float = 1e-3,
    batch_size: int = 32,
    device: torch.device | str = "cpu",
    seed: int = 0,
    weight_decay: float = 0.0,
    log_every: int = 0,
    label: str = "mlp",
) -> History:
    """Fit the MLP baseline under exactly the same protocol as the GNN."""
    set_seed(seed)
    device = torch.device(device)
    model.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    loss_fn = nn.MSELoss()
    history = History()
    best_state, best_val = None, float("inf")

    x_tr = x_all[split.train].to(device)
    y_tr = y_all[split.train].to(device)
    x_va = x_all[split.val].to(device)
    y_va = y_all[split.val].to(device)

    for epoch in range(1, epochs + 1):
        model.train()
        n = len(x_tr)
        for batch_idx in _index_batches(n, batch_size, True, seed + epoch):
            loss = loss_fn(model(x_tr[batch_idx]), y_tr[batch_idx])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

        model.eval()
        with torch.no_grad():
            train_loss = loss_fn(model(x_tr), y_tr).item()
            val_loss = loss_fn(model(x_va), y_va).item()

        history.train_loss.append(train_loss)
        history.val_loss.append(val_loss)
        if val_loss < best_val:
            best_val = val_loss
            best_state = {
                k: v.detach().cpu().clone() for k, v in model.state_dict().items()
            }
        if log_every and epoch % log_every == 0:
            print(
                f"[{label}] epoch {epoch:3d}  train {train_loss:.3e}  val {val_loss:.3e}"
            )

    if best_state is not None:
        model.load_state_dict(best_state)
    return history


@torch.no_grad()
def predict_mlp(model, x_all: torch.Tensor, indices, device, n_bodies: int) -> np.ndarray:
    """Predictions in *normalised* space, shape (len(indices), N, 3)."""
    device = torch.device(device)
    model.eval()
    out = model(x_all[indices].to(device)).cpu().numpy()
    return out.reshape(len(indices), n_bodies, 3)


# --------------------------------------------------------------------------
# Scoring
# --------------------------------------------------------------------------


def _unflatten(flat: np.ndarray, per_sample: list[int]) -> np.ndarray:
    """Reshape a concatenated (total_nodes, 3) prediction back to (S, N, 3)."""
    if not per_sample:
        return np.zeros((0, 0, 3))
    if len(set(per_sample)) != 1:
        raise ValueError(
            "batch mixes samples with different body counts; "
            f"got {sorted(set(per_sample))}"
        )
    return flat.reshape(len(per_sample), per_sample[0], 3)


def regression_metrics(pred: np.ndarray, target: np.ndarray) -> dict:
    """Standard regression scores over every element.

    ``nrmse_pct`` is RMSE divided by the target's standard deviation, which
    stays finite where a per-element relative error does not (the acceleration
    passes through zero twice per orbit, so |pred-target|/|target| explodes for
    perfectly good predictions).
    """
    pred = np.asarray(pred, dtype=float).ravel()
    target = np.asarray(target, dtype=float).ravel()
    if pred.shape != target.shape:
        raise ValueError(f"shape mismatch: pred {pred.shape} vs target {target.shape}")

    residual = pred - target
    ss_res = float(np.sum(residual**2))
    ss_tot = float(np.sum((target - target.mean()) ** 2))
    rmse = float(np.sqrt(np.mean(residual**2)))
    target_std = float(target.std())

    return {
        "mse": float(np.mean(residual**2)),
        "mae": float(np.mean(np.abs(residual))),
        "max_abs_err": float(np.max(np.abs(residual))),
        "rmse": rmse,
        "nrmse_pct": 100.0 * rmse / target_std if target_std else float("nan"),
        "r2": 1.0 - ss_res / ss_tot if ss_tot else float("nan"),
        "n": int(pred.size),
    }
