# Learned N-Body Surrogate

A Graph Neural Network surrogate that predicts gravitational accelerations for a small
planetary system, together with the REBOUND simulation pipeline that generates its data
and the rollout machinery used to evaluate it.

> **Status: research-in-progress, not a validated result.**
> This README was corrected on 2026-12-03 against a full source-level audit
> ([AUDIT_REPORT.md](AUDIT_REPORT.md)). Every number below is either reproduced by a
> command in this repository or explicitly marked as unverified. The headline claim that
> previously appeared here — that the GNN achieves "28× better energy conservation than
> the MLP baseline" — **is false as measured**; see [Results](#results).

![Python](https://img.shields.io/badge/Python-3.11%20%7C%203.12%20%7C%203.13-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-Deep%20Learning-orange)
![PyG](https://img.shields.io/badge/PyTorch%20Geometric-GNN-purple)
![REBOUND](https://img.shields.io/badge/REBOUND-N--Body%20Simulation-green)
![Tests](https://img.shields.io/badge/tests-109%20passing-brightgreen)
![Status](https://img.shields.io/badge/status-research--in--progress-yellow)

---

## What this project is — and is not

**Is:** a worked example of the full pipeline for learned N-body dynamics — a symplectic
REBOUND integrator, a graph dataset built from its output, an MLP baseline, a GNN, and
autoregressive rollout evaluation with energy tracking.

**Is not:** evidence that a GNN beats a conventional baseline, or that it learns physics
that numerical integration does not already provide. Two facts constrain every result
below:

1. **The training targets are analytical Newtonian accelerations**, computed in closed
   form by [`compute_gravitational_accelerations`](src/nbody_surrogate/dataset.py)
   (`G·m·r/r³`). REBOUND supplies positions and velocities; it does not supply the
   labels. So the task is *regression of a known algebraic function*, not imitation of a
   numerical integrator.
2. **The train/test split is a random shuffle of consecutive timesteps.** With 1999
   snapshots sampled every 0.01 yr, 100% of test samples sit within two timesteps
   (≤ 0.02 yr) of a training sample. Reported "test MSE" therefore measures interpolation
   between neighbouring states, not generalisation.

Both are documented as limitations, not hidden. Fixing them is Phase 1 of
[AUDIT_REPORT.md](AUDIT_REPORT.md).

---

## Results

All figures below are **Phase 1** numbers, measured 2026-12-03 under a protocol that
measures what it claims: chronological split with an embargo, normaliser fitted on the
training slice only, one-step targets by central difference, and the rollout scored over
data the models never trained on. Full detail, limitations and reproduction steps are in
[PHASE1_RESULTS.md](PHASE1_RESULTS.md); regenerate everything with:

```bash
make reproduce
```

### One-step acceleration prediction (held-out tail, normalised)

| Model | Parameters | Test MSE | R² |
|---|---|---|---|
| MLP baseline | 20,489 | **8.687e-06** | **0.9999869** |
| GNN surrogate | 137,731 | 4.152e-05 | 0.9999373 |

**The MLP baseline wins on every one-step metric**, by a factor of 4.8 on MSE. The
GNN's previously advertised 37% advantage was an artefact of three compounding defects: a
baseline checkpoint that predated the normalisation fix, that checkpoint being loaded with
the *GNN's* normaliser, and a random split that placed every "test" sample within one
timestep of a training sample. Neither the 37% figure nor the intermediate 22.6% survives
a fair protocol.

### Autoregressive rollout over the held-out tail (281 steps, 2.81 yr)

| Model | Final mean position error | Max abs(ΔE/E₀) |
|---|---|---|
| MLP baseline | **0.0839 AU** | **58.83%** |
| GNN surrogate | 0.3962 AU | 547.34% |
| REBOUND (ground truth) | 0.00 AU | **4.887e-09%** |

**The GNN does not conserve energy better than the baseline** — it is 9.3× worse at this
horizon, and predicts the trajectory 4.7× worse. Both learned models are far from the
symplectic reference, whose own drift is machine precision (4.9e-09% max over 2.81 yr).
Any claim that graph structure preserves physical constraints remains unsupported by this
evaluation.

The horizon is 2.81 yr rather than the previously reported 5 yr because it now starts at
the first held-out sample. The earlier 500-step figures rolled out entirely inside the
training set.

### Cross-system generalisation (Phase 12)

| System | MSE (normalised) | vs 3-body baseline |
|---|---|---|
| Baseline (3-body milestone) | 1.007e-05 | 1× |
| 4-body system | 6.699e-01 | 66,498× |
| M-dwarf star (0.3 M☉) | 5.749e+02 | 57,068,318× |
| High eccentricity (e > 0.3) | 2.594e-01 | 25,750× |

Ratios are of *normalised* MSE, not physical acceleration error. **Conclusion: poor
out-of-distribution generalisation.** This is the one quantitative claim from the original
README that survives re-measurement, and it is reproduced faithfully.

### Benchmark vs numerical integration

`python scripts/benchmark.py --starts 12 --steps 100` rolls velocity-Verlet, the GNN and
the MLP out from identical held-out states. Across twelve start states neither learned
model beats the integrator in any of them — 1.92% and 1.66% RMS position error against
0.13% — and the two learned models are statistically indistinguishable from each other.
Full table, confidence intervals and caveats: [docs/BENCHMARK.md](docs/BENCHMARK.md).

### A wrong force law, and what a learned exponent buys (Phases 13–16)

Everything above measures models against a Newtonian target. Phases 13–16 ask the
different question: if the truth were *not* Newtonian, could a model recover the
modified law? The family is a power law, `|a| ~ r^-(3+delta)`, with `delta = 0`
exactly Newtonian:

| Phase | Result | Number |
|---|---|---|
| 13 | One exponent fitted offline from measured accelerations | prior `1.1%` rollout error → fitted `3.7e-05%` at `delta = 0.10` |
| 14 | Same exponent predicted per state by a graph backbone, law applied exactly | beats the prior in 12/12 starts at every tested `delta`; matches the offline fit, does not beat it |
| 15 | Does it track a `delta` that actually *moves* (ramped in time, or one per body)? | **No.** Emits a constant `0.0725` (spread `2.3e-07`) against a ramp `0.02 → 0.18` |
| 16 | Give the head a route that carries state, then re-measure | **Half.** The exponent now moves (spread `2.2e-02` against a `3.3e-02` target) but is not correct: rollout `0.57%` → `0.81%` |

The 15–16 pair is the interesting one, and it is reported as a negative result. Phase 15
showed the head was blind — its input, a mean-pooled embedding, moved by `1.09e-04`
against a norm of `0.577` over a whole trajectory — and Phase 16 showed that fixing the
blindness is necessary but not sufficient. The head can now express a moving exponent
and the training still selects a field that does not follow the ramp. That is a
conditioning problem in the objective, not an architecture limit, and it is where the
work stops. Full tables, per-body cases and the diagnosis:
[docs/BENCHMARK.md](docs/BENCHMARK.md#does-the-exponent-actually-track-phase-15).

### Code health

| Check | Result |
|---|---|
| `pytest -q` | **112 passed** |
| `ruff check .` | **0 findings** |
| `mypy src` | **0 errors** |
| Coverage of `src/nbody_surrogate` | **94%** (CI gate: 70%) |
| `pre-commit` hooks | ruff + mypy, in `.pre-commit-config.yaml` |

---

## Install

Requires Python 3.11–3.13.

```bash
git clone https://github.com/yourfavCHEFP/Learned-N-Body-Surrogate.git
cd Learned-N-Body-Surrogate
python -m venv .venv
source .venv/bin/activate          # Windows PowerShell: .venv\Scripts\Activate.ps1
pip install -e ".[dev]"
```

`pyproject.toml` is the single source of dependency truth; there is no separate
requirements file.

---

## Quickstart

Generate the training trajectory. This is deterministic: re-running it in the same
environment reproduces the committed `.npz` bit-for-bit, and across a different
numpy/REBOUND build the agreement is to ~3.5e-12 AU in position (relative ~6.5e-13):

```bash
python -c "
from nbody_surrogate.sim import run_milestone
result = run_milestone(t_max=20.0, n_snapshots=2000)
result.save('data/simulated/milestone_trajectory.npz')
"
```

Train, then evaluate:

```bash
python train_baseline.py                 # MLP -> checkpoints/baseline/
python train_gnn.py                      # GNN -> checkpoints/gnn/
python evaluate_one_step.py              # one-step MSE / MAE / R² per body
python rollout.py                        # 500-step rollout: position error + energy drift
python evaluate_energy_conservation.py   # REBOUND vs GNN vs HNN drift
```

Training scripts are **not seeded** and will not reproduce the committed checkpoints; see
[Known limitations](#known-limitations).

Interactive app (optional):

```bash
streamlit run app.py
```

---

## Reproduce the results

Every number in [Results](#results) comes from one command:

```bash
make reproduce
```

It runs the report twice, compares the two JSON outputs byte for byte, and only
then writes `results/phase1_metrics.json`. A mismatch fails the target, so a run
that is not deterministic cannot silently overwrite the published numbers. The
split-leak comparison in [PHASE1_RESULTS.md](PHASE1_RESULTS.md) needs the extra
`--compare-splits` flag and is not part of this target.

At the full 200 epochs this takes a few minutes on CPU. `make reproduce EPOCHS=2`
exercises the same path in seconds when you only want to confirm the pipeline
works; it produces smaller-epoch numbers that must not be published.

---

## Project status

| Phase | Scope | Evidence | Status |
|---|---|---|---|
| 0 | Documentation, results and CI corrected against a source-level audit | [AUDIT_REPORT.md](AUDIT_REPORT.md) | merged |
| 1 | Scientific validity: split, normaliser, labels, integrator, fair comparison | `make reproduce` | merged |
| 2 | Reproducibility: entry points, Makefile, seeding, directory independence | `make test` | merged |
| 3 | Code quality: dead modules removed, tests, lint and types gating | `make test`, `make lint`, `make typecheck` | in review |
| 4 | Documentation and packaging | this page | this change |

---

## Repository layout

```text
Learned-N-Body-Surrogate/
├── src/nbody_surrogate/
│   ├── sim.py                     # REBOUND simulation (WHFast), saves G with the data
│   ├── dataset.py                 # trajectory -> PyG graphs; analytic or differenced labels
│   ├── protocol.py                # chronological split, train-only normaliser, energy stats
│   ├── training.py                # shared fit / predict / metrics loop
│   ├── paths.py                   # directory-independent repository paths
│   ├── cli.py                     # nbody-sim / -train / -evaluate / -report
│   ├── baseline.py                # MLP baseline
│   ├── model.py                   # GNN surrogate (3 message-passing layers)
│   ├── residual_model.py          # residual GNN (a_prior + scale * GNN)
│   ├── hamiltonian_model.py       # Hamiltonian NN, H(q,p) via autograd
│   ├── attention_model.py         # attention-weighted GNN
│   ├── attention_viz.py           # attention-weight heatmap
│   └── symplectic_integrator.py   # velocity-Verlet / symplectic rollout
├── tests/
│   ├── test_sim.py                # integrator and trajectory sanity
│   ├── test_dataset.py            # normaliser, graph features, label sources
│   ├── test_physics.py            # momentum, energy, symplectic drift
│   ├── test_model.py              # shapes, permutation equivariance, residuals
│   ├── test_rollout.py            # rollout history shape and energy bookkeeping
│   ├── test_protocol.py           # splits, leakage, normaliser scope
│   ├── test_training.py           # seeding, batching, metrics
│   └── test_paths_cli.py          # directory independence and dispatch
├── data/simulated/
│   └── milestone_trajectory.npz   # 2000 snapshots, 3 bodies, 20 yr
├── checkpoints/gnn/               # best_model.pt + normalizer.npz (only these are committed)
├── app.py                         # Streamlit explorer
├── docs/                          # GitHub Pages site
└── AUDIT_REPORT.md                # full audit, 2026-12-03
```

Training and evaluation scripts live at the repository root. `Makefile` is the task
runner: `make test`, `make lint`, `make typecheck`, `make reproduce`.

---

## Model architecture

**GNN surrogate** — 137,731 parameters

- 3 message-passing layers, hidden dimension 64, sum aggregation
- Edge model: `18 → 64 → 64 → 64` (`2·node_dim + edge_dim = 7 + 7 + 4 = 18`)
- Node update: `71 → 64 → 64 → 7` (`node_dim + hidden_dim = 7 + 64 = 71`)
- Node features `[mass, x, y, z, vx, vy, vz]`; edge features `[dx, dy, dz, distance]`
- Decoder to `(N, 3)` accelerations

**MLP baseline** — 20,489 parameters

- All node features flattened to 21 dimensions (3 bodies × 7)
- `21 → 128 → 128 → 9` — three linear layers, ReLU between
- Purpose: a non-graph control that receives exactly the same information

**Training** (both models): Adam, `lr = 1e-3`, no weight decay, MSE on normalised
accelerations, batch size 32, 100 epochs, keeping the best validation checkpoint. There is
**no early stopping** — all 100 epochs run.

---

## Simulation configuration

| Parameter | Value |
|---|---|
| Bodies | star 1.0 M☉; planet₁ 3×10⁻⁶ M☉, a = 1.0 AU, e = 0.02; planet₂ 9.5×10⁻⁴ M☉, a = 5.2 AU, e = 0.05 |
| Integrator | WHFast (symplectic kick-drift-kick) |
| Integration timestep | 0.005 yr |
| Snapshot interval | 0.01 yr |
| Duration | 20 yr, 2000 snapshots |
| Units | AU / yr / M☉, so G = 4π² ≈ 39.4789 (read from `sim.G`, never hardcoded) |
| Split | 70 / 15 / 15 via `random_split` over consecutive timesteps ⚠ |

The simulation is initialised at the centre of mass and is bit-for-bit reproducible.

---

## Evaluation

**One-step** — compares predicted accelerations against the analytical ground truth:
MSE, MAE, max error, mean relative error, R², and a per-body breakdown.

**Long-horizon** — 500-step autoregressive rollout with velocity-Verlet integration,
tracking position error, velocity error, and total energy drift.

```text
x_{n+1} = x_n + v_n·dt + ½·a_n·dt²
a_{n+1} = model(x_{n+1}, v_n)
v_{n+1} = v_n + ½·(a_n + a_{n+1})·dt
```

Note that `a_{n+1}` is evaluated with the **old** velocity `v_n`, so the scheme is only
strictly symplectic when `a = a(x)`; the learned model also takes velocity as input. Part
of the observed energy drift is integrator error rather than model error.

**Energy drift** is reported as `|E_final − E_0| / |E_0|` at the end of the rollout — a
single-endpoint statistic. A `max_t |ΔE/E_0|` curve is the more informative measure and is
planned (AUDIT_REPORT F15).

---

## Advanced phases (8–12)

> ⚠ **These results have not been re-verified.** The checkpoints for the residual,
> rollout-trained, Hamiltonian, and attention models are not committed to the repository
> (`.gitignore` excludes `*.pt` and `checkpoints/`), and their training scripts are
> unseeded. The figures previously published in this section are therefore withdrawn.
> Only the Hamiltonian NN and the Phase 12 table were re-measured; those appear above.

- **Phase 8 — long-horizon stability.** A residual GNN (`a_pred = a_prior + ε·GNN`) and a
  rollout-trained GNN exist. Note that on this dataset `a_prior` **equals the target
  exactly** (see [`residual_model.py`](src/nbody_surrogate/residual_model.py)), so a
  correctly-trained residual model converges to `GNN ≈ 0` and the residual branch has
  nothing to learn. The residual experiment is not informative without a target that the
  analytical prior cannot express.
- **Phase 9 — Hamiltonian NN.** Measured drift **10.68%**, versus 1,218,937% for the GNN
  on the same rollout. That figure predates Phase 1: the HNN rollout now uses
  kick-drift-kick and `train_hnn.py` uses central-difference `dp/dt`, so it must be
  re-derived before being quoted again.
- **Phase 10 — attention and interpretability.** `attention_model.py` and
  `analyze_attention_patterns.py` exist; results unverified.
- **Phase 11 — real exoplanet systems.** `scripts/setup_real_systems.py` and
  `scripts/validate_real_systems.py` build and check NASA Exoplanet Archive trajectories.
  The pipeline is now exercised end to end: TRAPPIST-1 and Kepler-11 regenerate with a
  recorded `G` and pass an energy-drift threshold. No trained model is evaluated on them,
  so this is an integration check, not a Phase 11 result. See
  [docs/PROVENANCE.md](docs/PROVENANCE.md) for what the earlier output was missing.
- **Phase 12 — cross-system generalisation.** Re-measured above; the conclusion holds.
- **Phase 13 — one-parameter exponent recovery.** `nbody_surrogate.power_law` holds the
  perturbed law (exact Newtonian at `delta = 0`), a single-scalar fit, and a shared
  kick-drift-kick integrator with a rollout metric. `scripts/learn_the_exponent.py`
  refits the exponent from accelerations alone over twelve starts.
- **Phase 14 — the exponent inside the model.** `PowerLawSurrogate` predicts it per
  state from a graph backbone and applies the law exactly, so its only free physics is
  one number. `scripts/learned_exponent_surrogate.py` runs the three-way comparison.
- **Phase 15 — a moving exponent.** Time-ramped and per-body laws, a `t0`-aware
  integrator, and `delta_mode="node"`; `scripts/varying_exponent.py`. Negative result:
  the head emits a constant. Diagnosis in [docs/BENCHMARK.md](docs/BENCHMARK.md).
- **Phase 16 — routing, and what it does not fix.** `head_skip=True` gives the head the
  raw state, and `--freeze-backbone` separates "no route" from "the optimiser will not
  take it". The head now varies with the state but still does not track the ramp, which
  narrows the negative result rather than removing it. Off by default.

---

## Known limitations

1. **A residual backbone hurts when the prior is the wrong law.** On this dataset
   `a_prior` matches the differenced label to 0.07%, so the residual model has nothing to
   learn — that is intrinsic to a Newtonian truth. `scripts/misspecified_prior.py` supplies
   a truth the prior cannot express: a soft-Yukawa law integrated over the same 50 systems,
   with 23% and 63% prior misspecification, plus a sweep over learning rate and residual
   scale (`scripts/sweep_misspecified_prior.py`). The best residual configuration found
   beats the prior on 10 of 12 held-out systems but is still 37× behind an equally-trained
   GNN *with no prior at all*. A near-miss prior is worse than none here; the architecture
   meant to capture REBOUNDx and GR corrections is what prevents it. See
   `docs/BENCHMARK.md` Phase 18 — and note the run-to-run variance found there: a rerun of
   the identical command moved the residual arm's error by 5.4×, so every residual figure
   in that section is one draw, not a protocol result. Untested: multi-seed error bars,
   and a law that varies across the system rather than one global softening.
2. **One system, one seed.** One 3-body trajectory and seed 0. No held-out system in the
   training pipeline and no error bars; a multi-seed and multi-system sweep is the
   cheapest next improvement.
3. **HNN figure is pre-Phase-1.** The 10.68% drift quoted in Phase 9 was measured with an
   explicit-Euler rollout. Rollout and training now use kick-drift-kick and
   central-difference `dp/dt`, but the HNN has not been re-measured.
4. **Cross-system generalisation is poor, now measured on a generated distribution.**
   Phase 17 generates 50 systems from a seeded family and splits **by system**
   (30/8/12). Neither the GNN nor the MLP beats the Newtonian prior on any of the 12
   held-out systems: rollout error at 0.6 yr is `1.4e-01` (GNN) and `7.8e-02` (MLP)
   against the prior's `1.7e-03`. The GNN's deficit is overfitting across systems — it
   reaches `1.1e-03` on its training systems, below the prior's own floor, against
   `1.7e-02` held out. See `docs/BENCHMARK.md`, Phase 17.
5. **Long-horizon divergence.** Both learned models depart sharply from the reference
   within ~250 steps. This is expected for chaotic systems but is not quantified here.
6. **Formatting is not enforced.** `ruff format --check` would still change 45 files; only
   lint, types and tests gate CI.
7. **Residual coverage gap.** Coverage is 94%, the largest gap being `cli.py`'s dispatch
   branches, which need a subprocess-level test.
8. **The learned exponent does not track a moving law.** Phases 15–16 establish that a
   model given a route to the state still does not select the true, moving exponent
   field; see the table above. Every exponent result is a single system, twelve starts
   and one seed.

---

## Reproducibility status

| Property | Status |
|---|---|
| Package installs and imports | ✅ verified on Python 3.13.13 |
| Simulation dataset reproducible from `sim.py` | ✅ deterministic — `max\|Δpos\| = 0.0` in the same env; 3.5e-12 AU across numpy builds |
| Physics tests | ✅ 109 passing, `src/` at 94% coverage |
| Training reproducible from a seed | ✅ `set_seed` + deterministic algorithms; `make reproduce` is byte-identical |
| One-command end-to-end reproduction | ✅ `make reproduce`, `nbody-report` |
| Lint and type checks | ✅ `ruff check .` and `mypy src` clean, gating CI and pre-commit |
| CI runs the real test suite | ✅ `.github/workflows/cml.yaml` |
| Checkpoints for all published models committed | ⚠️ weights are not; the normaliser and `*.meta.json` provenance for the Phase 1 checkpoints are |

The full audit — 38 findings, severity-tagged, with the exact command and output behind
each number on this page — is in [AUDIT_REPORT.md](AUDIT_REPORT.md), along with a phased
remediation plan. Phase 1 of that plan will change the results above; that is expected and
is the point.

---

## References

- Rein, H. & Liu, S.-F. (2012). *REBOUND: An open-source multi-purpose N-body code for
  collisional dynamics.* Astronomy & Astrophysics, 537, A128.
- Fey, M. & Lenssen, J. E. (2019). *Fast Graph Representation Learning with PyTorch
  Geometric.* ICLR Workshop on Representation Learning on Graphs and Manifolds.
- Battaglia et al. (2018). *Relational inductive biases, deep learning, and graph
  networks.* arXiv:1806.01261
- Sanchez-Gonzalez et al. (2020). *Learning to Simulate Complex Physics with Graph
  Networks.* ICML 2020.
- Greydanus et al. (2019). *Hamiltonian Neural Networks.* NeurIPS 2019.
- Cranmer et al. (2020). *Lagrangian Neural Networks.* ICLR Workshop.
- Lemos et al. (2022). *Rediscovering Orbital Mechanics with Machine Learning.* NeurIPS
  ML4PS.
- [NASA Exoplanet Archive](https://exoplanetarchive.ipac.caltech.edu/) ·
  [JPL Horizons](https://ssd.jpl.nasa.gov/horizons/) ·
  [Horizons API](https://ssd-api.jpl.nasa.gov/doc/horizons.html)

---

## License

MIT — see [LICENSE](LICENSE).

## Citation

```bibtex
@software{learned_nbody_surrogate,
  author  = {Oladosu, Olumide},
  title   = {Learned N-Body Surrogate: Graph Neural Networks for Gravitational Dynamics},
  year    = {2026},
  url     = {https://github.com/yourfavCHEFP/Learned-N-Body-Surrogate}
}
```

## Acknowledgements

The REBOUND and PyTorch Geometric teams, and NASA JPL / the NASA Exoplanet Archive for
the parameter and ephemeris tooling this project builds toward.
