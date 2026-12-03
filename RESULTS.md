# Learned N-Body Surrogate: Results

> **Corrected 2026-12-03.** This file previously reported figures that could not be
> reproduced from the code at commit `99081dd` — including "37% better accuracy", "28×
> better energy conservation", "193%" and "5395%" energy drift, and "17.4%" drift for the
> REBOUND ground truth. Those figures are withdrawn. Everything below is either measured
> by a command in this repository or explicitly marked unverified. Full analysis:
> [AUDIT_REPORT.md](AUDIT_REPORT.md).

All values measured on 2026-12-03, commit `99081dd`, CPU.

---

## Summary

Six architectures are implemented. Of these, **two have committed checkpoints and were
re-measured** (the MLP baseline and the standard GNN); the Hamiltonian NN was re-measured
for energy drift only. The residual, rollout-trained, attention models and the real-system
pipeline have **no committed weights** and their previously published numbers are
withdrawn rather than repeated.

The central finding is negative: **the GNN does not beat the MLP baseline over
long-horizon rollouts**, does not improve energy conservation, and neither learned model
approaches the symplectic reference. Out-of-distribution generalisation is poor, which is
the one quantitative claim that survives re-measurement.

---

## One-step acceleration prediction

| Model | Params | Test MSE | R² | Status |
|---|---|---|---|---|
| Standard GNN | 137,731 | 1.064e-05 | 0.999984 | measured |
| MLP baseline, retrained | 20,489 | 1.374e-05 | 0.999979 | measured |
| MLP baseline, as committed | 20,489 | 4.906e-01 | 0.258980 | measured (stale artefact) |

Against an honestly retrained baseline the GNN's advantage is **22.6%**. The committed
MLP checkpoint predates the normalisation fix, has no companion `normalizer.npz`, and is
evaluated using the GNN's normaliser; its R² of 0.259 is an artefact of that mismatch, not
a property of the architecture.

Targets are **analytical Newtonian accelerations** (`G·m·r/r³`), not REBOUND-derived
quantities, so this is regression of a closed-form function. The split is a random shuffle
of consecutive timesteps, and every test sample has a training neighbour within 1–2
timesteps (median gap: 1). These MSEs measure interpolation between neighbouring states.

---

## 500-step autoregressive rollout (5 years)

| Model | Final mean position error | Mean position error | Final energy drift |
|---|---|---|---|
| Standard GNN | 29.74 AU | 9.63 AU | 1,218,937% |
| MLP baseline, retrained | **6.67 AU** | **2.04 AU** | **1,199,564%** |
| MLP baseline, as committed | 9.18 AU | 4.35 AU | 256,932% |
| Hamiltonian NN | — | — | 10.68% |
| REBOUND (ground truth) | 0.00 AU | 0.00 AU | **0.0000%** |

- The GNN's energy drift is **1.6% higher** than the retrained MLP's. There is no energy
  advantage.
- The MLP predicts the trajectory **4.5× better** over this horizon.
- The stored reference trajectory drifts by **6.98e-11** relative energy over 20 yr, i.e.
  machine precision — as expected for a symplectic integrator.
- The HNN's 10.68% is measured with a **different integrator** (explicit Euler) than the
  GNN's velocity-Verlet, so the two columns are not directly comparable.

Energy drift is defined as `|E_final − E_0| / |E_0|` at the end of the rollout — a
single-endpoint statistic, sensitive to the final step. See AUDIT_REPORT F15.

---

## Cross-system generalisation (Phase 12)

| System | MSE (normalised) | vs 3-body baseline |
|---|---|---|
| Baseline (3-body milestone) | 1.007e-05 | 1× |
| 4-body system | 6.699e-01 | 66,498× |
| M-dwarf star (0.3 M☉) | 5.749e+02 | 57,068,318× |
| High eccentricity (e > 0.3) | 2.594e-01 | 25,750× |

Ratios are of *normalised* MSE, not physical acceleration error. Conclusion: models
trained on a single system do **not** generalise. Note that
`generate_varied_systems.py` writes these trajectories without storing `G`, so evaluation
falls back to an assumed `G = 39.478`.

---

## Model status

| Model | Claimed params | Checkpoint committed | Result status |
|---|---|---|---|
| MLP baseline | 20,489 | ✅ (stale) | measured |
| Standard GNN | 137,731 | ✅ | measured |
| Hamiltonian NN | 145K | ❌ | energy drift measured; one-step unverified |
| Residual GNN | 137K | ❌ | withdrawn — prior equals target exactly, so the residual has nothing to learn |
| Rollout-trained GNN | 137K | ❌ | withdrawn — no checkpoint |
| Attention GNN | 152K | ❌ | withdrawn — no checkpoint; interpretability claims unverified |
| Real-system (Phase 11) | — | ❌ | withdrawn — no real-system trajectory committed |

Param counts are counted from code for the first two and taken from the prior README for
the rest.

---

## Failure modes and status

| Failure mode | Cause | Status |
|---|---|---|
| Long-horizon divergence | Error accumulation | open — both models diverge within ~250 steps |
| Energy drift | No conservation constraint | open — no model is close to the reference |
| Temporal leakage | Random split over consecutive timesteps | open — Phase 1 fix |
| Analytical labels | Targets are a closed-form function | open — Phase 1 decision |
| Different N bodies | Fixed architecture (PyG supports variable graphs) | open — Phase 12 shows failure |
| Extreme mass ratios | Single training system | open |
| High eccentricity | Low-e training distribution | open |
| Unseeded training | No global RNG seeding | open — Phase 2 |

---

## Code health

| Check | Result |
|---|---|
| `pytest -q` | 5 passed (`tests/test_sim.py` only) |
| `ruff check .` | 44 findings |
| `mypy src` | 12 errors |
| Test coverage of learned models | none (`tests/test_model.py` is empty) |

---

## Computational cost

Not re-measured in this audit. The prior claim ("~2 hours total on an M2 MacBook Air")
has been removed because no timing harness exists in the repository to verify it.

`train_baseline.py` (100 epochs, 1999 samples, CPU) completes in under a minute and is the
only timing observed here.

---

## Next steps

1. Fix the label source and the split protocol, then re-measure (AUDIT_REPORT Phase 1).
   Expect the headline numbers to get worse; that is the point.
2. Commit the checkpoints and normalisers for every model whose results are published.
3. Train on a diverse system set and split by system, so generalisation is measurable
   in-distribution.
4. Add physics-invariant tests for the learned models (AUDIT_REPORT Phase 3).
