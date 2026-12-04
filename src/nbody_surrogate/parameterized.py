"""A surrogate whose only free physics is the power-law exponent.

Phase 13 fitted one scalar -- the radial exponent -- to measured accelerations
and beat the Newtonian prior in every start at every perturbation strength,
while the graph network had lost to that same prior at all of them. That is a
statement about hypothesis classes, and it leaves exactly one question worth
asking: a network asked to emit accelerations must *rediscover* a force law,
but a network asked to emit one number only has to infer that number, and the
law is then applied exactly.

``PowerLawSurrogate`` is that model. A graph backbone reads the state, pools to
one scalar per state, and that scalar parameterises
:func:`nbody_surrogate.power_law.power_law_accelerations_torch`, which produces
the accelerations analytically. The architecture cannot express any physics
outside the one-parameter family ``|a| ~ r^-(3+delta)``, and inside that family
it cannot get the shape of the law wrong -- only the number.

Why this is a different experiment from every model in ``BENCHMARK.md``: a
``GNNSurrogate`` is a generic function approximator with tens of thousands of
parameters and no constraint that its output be a force law at all. If this
model wins where that one lost, the deficit was inductive bias. If it still
loses, then inferring the parameter per state is itself the hard part, and the
negative result is correspondingly sharper rather than weaker.

The scalar is predicted per state rather than fitted once, which is the only
sense in which this generalises Phase 13's fit: the fit was handed the whole
training split, this has to produce an exponent from a single snapshot.
"""

from __future__ import annotations

import torch
import torch.nn as nn
from torch_geometric.data import Data
from torch_geometric.nn import global_mean_pool

from nbody_surrogate.dataset import Normalizer
from nbody_surrogate.model import InteractionLayer, build_mlp
from nbody_surrogate.power_law import power_law_accelerations_torch

__all__ = ["PowerLawSurrogate"]


class PowerLawSurrogate(nn.Module):
    """Graph-encoded exponent prediction plus an exact power-law kernel.

    Node features are the package's standard layout (log mass, position,
    velocity; all normalised), so this consumes exactly the ``Data`` objects
    ``trajectory_to_graphs`` and ``builders.state_to_graph`` already produce.
    The normaliser is held as buffers so the kernel can denormalise positions
    and renormalise accelerations inside ``forward``: the kernel always works
    in physical units while the labels stay in normalised units, as with every
    other model here.

    Args:
        normalizer: statistics the graphs were built with; its position,
            mass and acceleration stats drive the denormalise/renormalise
            around the kernel.
        G: gravitational constant, in the trajectory's own units.
        node_input_dim: raw node feature width (7 for the standard layout).
        edge_input_dim: raw edge feature width. Edges only feed the backbone
            that predicts the exponent; the kernel never reads them.
        hidden_dim: backbone width.
        num_mp_layers: message passing rounds in the backbone.
        delta_init: starting exponent, in the exponent's own units; 0 is the
            Newtonian prior.
        delta_span: half-width of the reachable exponent interval. The head
            emits ``delta_init + delta_span * tanh(.)``, so an untrained model
            starts at the prior and the search is bounded -- which matters
            because the exponent is unbounded and a stray value would make the
            kernel blow up rather than make the loss grow.
    """

    # Registered as buffers in __init__, so they exist only through
    # ``nn.Module.__getattr__``. Annotating them here is what keeps type
    # checkers from resolving every use to ``Tensor | Module``.
    G: torch.Tensor
    pos_mean: torch.Tensor
    pos_std: torch.Tensor
    acc_mean: torch.Tensor
    acc_std: torch.Tensor
    mass_mean: torch.Tensor
    mass_std: torch.Tensor

    def __init__(
        self,
        normalizer: Normalizer,
        G: float,
        node_input_dim: int = 7,
        edge_input_dim: int = 4,
        hidden_dim: int = 64,
        num_mp_layers: int = 3,
        delta_init: float = 0.0,
        delta_span: float = 0.25,
    ):
        super().__init__()
        self.node_encoder = build_mlp(
            input_dim=node_input_dim,
            hidden_dim=hidden_dim,
            output_dim=hidden_dim,
            num_layers=2,
        )
        self.edge_encoder = build_mlp(
            input_dim=edge_input_dim,
            hidden_dim=hidden_dim,
            output_dim=hidden_dim,
            num_layers=2,
        )
        self.mp_layers = nn.ModuleList(
            [
                InteractionLayer(
                    node_dim=hidden_dim, edge_dim=hidden_dim, hidden_dim=hidden_dim
                )
                for _ in range(num_mp_layers)
            ]
        )
        self.delta_head = nn.Sequential(
            build_mlp(hidden_dim, hidden_dim, hidden_dim, num_layers=2),
            nn.Linear(hidden_dim, 1),
        )

        self.delta_init = float(delta_init)
        self.delta_span = float(delta_span)
        self.register_buffer("G", torch.tensor(float(G)))
        for name in ("pos", "acc"):
            self.register_buffer(
                f"{name}_mean",
                torch.as_tensor(getattr(normalizer, f"{name}_mean"), dtype=torch.float32),
            )
            self.register_buffer(
                f"{name}_std",
                torch.as_tensor(getattr(normalizer, f"{name}_std"), dtype=torch.float32),
            )
        self.register_buffer(
            "mass_mean", torch.as_tensor(normalizer.mass_mean, dtype=torch.float32)
        )
        self.register_buffer(
            "mass_std", torch.as_tensor(normalizer.mass_std, dtype=torch.float32)
        )

        # Last exponent produced, one per graph; for inspection only. Never
        # read back in, because ``forward`` must return accelerations alone --
        # that is the contract the shared training loop expects.
        self.last_delta: torch.Tensor | None = None

    def predict_delta(self, data: Data) -> torch.Tensor:
        """The exponent inferred from ``data``, one scalar per graph."""
        x = self.node_encoder(data.x)
        edge_attr = self.edge_encoder(data.edge_attr)
        for mp_layer in self.mp_layers:
            x = mp_layer(x, data.edge_index, edge_attr)

        pooled = global_mean_pool(x, self._batch_vector(data))
        raw = self.delta_head(pooled).squeeze(-1)
        return self.delta_init + self.delta_span * torch.tanh(raw)

    def forward(self, data: Data) -> torch.Tensor:
        """Accelerations in normalised units, produced by the inferred law."""
        delta_per_graph = self.predict_delta(data)
        self.last_delta = delta_per_graph.detach()
        batch = self._batch_vector(data)

        # One exponent per graph becomes one per *edge*. Both endpoints of an
        # edge live in the same graph, so the target node's graph identifies it.
        delta_per_edge = delta_per_graph[batch[data.edge_index[1]]]

        positions = data.x[:, 1:4] * self.pos_std + self.pos_mean
        masses = 10.0 ** (data.x[:, 0] * self.mass_std + self.mass_mean) - 1e-8
        physical = power_law_accelerations_torch(
            positions, masses, data.edge_index, self.G, delta_per_edge
        )
        return (physical - self.acc_mean) / self.acc_std

    @staticmethod
    def _batch_vector(data: Data) -> torch.Tensor:
        batch = getattr(data, "batch", None)
        if batch is None:
            return torch.zeros(data.x.shape[0], dtype=torch.long, device=data.x.device)
        return batch
