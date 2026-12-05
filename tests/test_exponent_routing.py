"""Does the exponent head get a usable route from the state?

Phase 15 measured that ``delta_head`` emitted a constant no matter what the state
was, and traced it to its input: the mean-pooled message-passed embedding moved
by ``1.09e-04`` across an entire trajectory against a row norm of ``0.577``. The
head was not undertrained, it was blind.

These tests pin the fix rather than the outcome. They do not claim training will
now converge to a moving exponent -- that is what the benchmark measures -- only
that the wiring now permits it: the head's input must vary with the state, and
the head alone, with the backbone frozen, must be able to fit a target that
varies with the state to within a small tolerance.

Behaviour under test: ``PowerLawSurrogate._node_embeddings`` now concatenates the
node encoder's output with the message-passed one, and ``delta_head`` reads that
wider input. Existing tests for this module live in ``test_parameterized.py`` and
``test_varying_exponent.py``.
"""

from __future__ import annotations

import numpy as np
import pytest
import torch

from nbody_surrogate.dataset import Normalizer, trajectory_to_graphs
from nbody_surrogate.parameterized import PowerLawSurrogate
from nbody_surrogate.power_law import power_law_accelerations

G = 4.0 * np.pi**2


@pytest.fixture
def drifting_states():
    """Twelve snapshots of one system, far enough apart to be distinguishable."""
    positions0 = np.array(
        [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.5, 0.0]], dtype=float
    )
    velocities = np.array(
        [[0.0, 0.1, 0.0], [0.1, 0.0, 0.0], [0.0, -0.05, 0.0]], dtype=float
    )
    masses = np.array([1.0, 0.5, 2.0], dtype=float)
    positions = np.stack([positions0 + 0.2 * k * velocities for k in range(12)])
    velocities_series = np.stack([velocities for _ in range(12)])
    accelerations = np.stack(
        [power_law_accelerations(positions[k], masses, G, 0.1) for k in range(12)]
    )
    trajectory = {
        "times": np.arange(12) * 0.01,
        "positions": positions,
        "velocities": velocities_series,
        "masses": masses,
        "G": np.array(G),
    }
    normalizer = Normalizer.fit(masses, positions, velocities_series, accelerations)
    graphs = trajectory_to_graphs(trajectory, normalizer, accelerations=accelerations)
    return graphs, normalizer


@pytest.mark.unit
def test_head_skip_is_opt_in(drifting_states):
    """The Phase 13-15 wiring must stay the default.

    Phase 16 measured the skip as a partial fix, not an improvement on the
    headline rollout metric, so it cannot silently become everyone's model.
    """
    graphs, normalizer = drifting_states
    plain = PowerLawSurrogate(normalizer, G, hidden_dim=16, num_mp_layers=2)
    skipped = PowerLawSurrogate(
        normalizer, G, hidden_dim=16, num_mp_layers=2, head_skip=True
    )
    assert plain.head_skip is False
    assert plain.head_input_dim() == 16
    assert skipped.head_input_dim() == 7 + 16 + 16
    with torch.no_grad():
        assert plain._node_embeddings(graphs[0]).shape[-1] == 16
        assert skipped._node_embeddings(graphs[0]).shape[-1] == 7 + 16 + 16


@pytest.mark.unit
def test_head_input_varies_with_the_state(drifting_states):
    """The failure Phase 15 diagnosed: the head's input must not be one point.

    The assertion is against the float32 noise floor, not against a chosen ratio.
    A mean-pooled embedding that carries no state varies at the level of rounding
    error (``1e-7``); one that does carry state varies far above it. Using the
    total column spread rather than a per-column median matters: most feature
    columns of a near-ballistic drift are genuinely constant, so a median says
    more about how many columns are static than about whether the state got
    through.
    """
    graphs, normalizer = drifting_states
    model = PowerLawSurrogate(
        normalizer, G, hidden_dim=16, num_mp_layers=2, delta_mode="graph", head_skip=True
    )
    with torch.no_grad():
        pooled = torch.stack([model._node_embeddings(g).mean(0) for g in graphs])
    spread = pooled.std(0).norm()
    assert float(spread) > 1e-4, f"head input is flat: spread {float(spread):.2e}"


@pytest.mark.unit
def test_head_alone_can_fit_a_state_varying_exponent(drifting_states):
    """With the backbone frozen, the head must be able to learn a moving target.

    This is the analogue of ``test_node_mode_can_represent_a_per_body_law_the_graph_mode_cannot``:
    that test proved the kernel could apply a per-body law; this one proves the
    head can emit a per-state one. It is a representability check, not a
    convergence claim -- the fit runs on twelve prepared states with no rollout.

    Seeded: the fit is a 400-step Adam run from a random init, and an unseeded
    init occasionally lands in a basin that is still ~10x above the tolerance at
    step 400 (measured at roughly 1 in 25 runs before this seed was pinned). The
    seed makes the run reproducible; it does not weaken the assertion.
    """
    torch.manual_seed(0)
    graphs, normalizer = drifting_states
    model = PowerLawSurrogate(
        normalizer,
        G,
        hidden_dim=16,
        num_mp_layers=2,
        delta_init=0.1,
        delta_span=0.25,
        delta_mode="graph",
        head_skip=True,
    )
    for name, param in model.named_parameters():
        param.requires_grad = name.startswith("delta_head") or name.startswith("delta_out")

    target = torch.linspace(0.0, 0.2, len(graphs)).unsqueeze(-1)
    optimizer = torch.optim.Adam(
        [p for p in model.parameters() if p.requires_grad], lr=1e-2
    )
    loss = torch.tensor(float("nan"))
    for _ in range(400):
        optimizer.zero_grad()
        predicted = torch.cat([model.predict_delta(g) for g in graphs]).unsqueeze(-1)
        loss = torch.mean((predicted - target) ** 2)
        loss.backward()
        optimizer.step()

    with torch.no_grad():
        predicted = torch.cat([model.predict_delta(g) for g in graphs])
    assert float(loss) < 1e-4, f"head cannot fit a moving exponent: loss {float(loss):.2e}"
    assert float(predicted.std()) > 0.05, (
        f"head still emits a constant: sd {float(predicted.std()):.2e}"
    )
