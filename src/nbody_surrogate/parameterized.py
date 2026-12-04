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

__all__ = ["DELTA_MODES", "PowerLawSurrogate"]

DELTA_MODES: tuple[str, ...] = ("graph", "node")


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
        delta_mode: granularity of the exponent. ``"graph"`` pools every node
            into one scalar per state -- the model Phases 13 and 14 measured --
            and ``"node"`` keeps one exponent per body, which is what a law
            with a spatially varying exponent needs. The two are compared in
            ``scripts/varying_exponent.py``.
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
        delta_init: float | torch.Tensor = 0.0,
        delta_span: float = 0.25,
        delta_mode: str = "graph",
        head_skip: bool = False,
    ):
        super().__init__()
        if delta_mode not in DELTA_MODES:
            raise ValueError(f"delta_mode must be one of {DELTA_MODES}, got {delta_mode!r}")
        self.delta_mode = delta_mode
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
        # The output projection is held separately, not only inside the
        # ``Sequential``: indexing a ``Sequential`` type-checks as
        # ``Tensor | Module``, so ``delta_head[-1].bias`` is not visible to a
        # type checker as a tensor and zeroing it through the container fails
        # ``mypy`` on the CI pin (1.13–1.19) even though the code is correct.
        self.delta_out = nn.Linear(hidden_dim, 1)
        # With ``head_skip`` the head reads the raw node features, the encoder's
        # output and the message-passed one, instead of the last alone. Phase 15
        # measured that message passing compresses the state away -- across a
        # whole trajectory the pooled embedding moved by 1.09e-04 against a row
        # norm of 0.577 -- so a head wired to it alone emits a constant.
        #
        # It is off by default because Phase 16 measured what it buys: the ramp
        # is tracked in-sample (sd 2.2e-02 against a 3.3e-02 target) but not on
        # held-out states, and the held-out rollout is slightly worse, so turning
        # it on by default would be a regression for anyone who just wants the
        # Phase 14 model. ``BENCHMARK.md`` records both arms.
        self.head_skip = bool(head_skip)
        self.node_input_dim = int(node_input_dim)
        self.hidden_dim = int(hidden_dim)
        self.delta_head = nn.Sequential(
            build_mlp(self.head_input_dim(), hidden_dim, hidden_dim, num_layers=2),
            self.delta_out,
        )
        # A head that starts at exactly zero raw output starts at ``delta_init``
        # exactly, which is what makes ``delta_span=0`` a usable "this model is
        # the law" test. The default bias init is not zero. Narrowing rather
        # than asserting keeps this checkable on every ``mypy`` version.
        out_bias = self.delta_out.bias
        if out_bias is not None:
            nn.init.zeros_(out_bias)

        # A distribution is accepted so ``delta_span=0`` + this is an exact
        # start at any per-body law, which is what the unit test that proves
        # node mode can represent one needs; a plain float keeps the old
        # behaviour exactly and stays 0-dimensional for every checkpoint.
        init = torch.as_tensor(delta_init, dtype=torch.float32)
        self.delta_init: torch.Tensor
        self.register_buffer("delta_init", init)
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

        # Last exponent produced, one per *node*; for inspection only. Never
        # read back in, because ``forward`` must return accelerations alone --
        # that is the contract the shared training loop expects.
        self.last_delta: torch.Tensor | None = None

    def predict_delta(self, data: Data) -> torch.Tensor:
        """The exponent inferred from ``data``, one scalar per *graph*.

        In ``"node"`` mode this is the mean of the per-body exponents, which is
        the honest summary of the field the model predicts but is not what
        ``forward`` uses -- see :meth:`predict_delta_per_node`.
        """
        x = self._node_embeddings(data)
        if self.delta_mode == "node":
            return self._bounded(self.delta_head(x).squeeze(-1)).mean()
        pooled = global_mean_pool(x, self._batch_vector(data))
        return self._bounded(self.delta_head(pooled).squeeze(-1))

    def predict_delta_per_node(self, data: Data) -> torch.Tensor:
        """The exponent inferred for each body, shape ``(N,)``.

        In ``"graph"`` mode every body of a graph gets that graph's scalar, so
        this is the single place the two modes converge before the kernel.
        """
        x = self._node_embeddings(data)
        if self.delta_mode == "node":
            return self._bounded(self.delta_head(x).squeeze(-1))
        return self.predict_delta(data)[self._batch_vector(data)]

    def forward(self, data: Data) -> torch.Tensor:
        """Accelerations in normalised units, produced by the inferred law."""
        delta_per_node = self.predict_delta_per_node(data)
        self.last_delta = delta_per_node.detach()

        # The exponent that shapes an edge is the *source* body's, matching
        # ``power_law_accelerations_per_body``; in graph mode every body of a
        # graph shares one value so the choice of endpoint cannot matter.
        delta_per_edge = delta_per_node[data.edge_index[0]]

        positions = data.x[:, 1:4] * self.pos_std + self.pos_mean
        masses = 10.0 ** (data.x[:, 0] * self.mass_std + self.mass_mean) - 1e-8
        physical = power_law_accelerations_torch(
            positions, masses, data.edge_index, self.G, delta_per_edge
        )
        return (physical - self.acc_mean) / self.acc_std

    def head_input_dim(self) -> int:
        """Width the exponent head expects, given ``head_skip``."""
        if self.head_skip:
            return self.node_input_dim + self.hidden_dim + self.hidden_dim
        return self.hidden_dim

    def _node_embeddings(self, data: Data) -> torch.Tensor:
        """Per-node features for the exponent head.

        Plain wiring returns the message-passed embedding alone, which is the
        Phase 13-15 model. With ``head_skip`` the raw input and the encoder's
        output are prepended, so the exponent gets a route to the state that does
        not depend on message passing having preserved it.
        """
        encoded = self.node_encoder(data.x)
        x = encoded
        edge_attr = self.edge_encoder(data.edge_attr)
        for mp_layer in self.mp_layers:
            x = mp_layer(x, data.edge_index, edge_attr)
        if self.head_skip:
            return torch.cat([data.x, encoded, x], dim=-1)
        return x

    def _bounded(self, raw: torch.Tensor) -> torch.Tensor:
        """Map the head's unbounded output into the reachable exponent interval."""
        return self.delta_init + self.delta_span * torch.tanh(raw)

    @staticmethod
    def _batch_vector(data: Data) -> torch.Tensor:
        batch = getattr(data, "batch", None)
        if batch is None:
            return torch.zeros(data.x.shape[0], dtype=torch.long, device=data.x.device)
        return batch
