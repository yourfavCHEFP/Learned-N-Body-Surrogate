# Phase 1 — Scientific validity

**Status: complete for the single-system protocol.**
Measured 2026-12-03 against `main` after Phase 0 merged (PR #1, `978e1d3`).
Reproduce the whole of §2 with one command:

```bash
python phase1_report.py --epochs 200 --compare-splits
```

Everything below comes from `results/phase1_metrics.json`, written by that run.

---

## 1. What Phase 1 changed

Phase 0 made the documentation match the code. Phase 1 makes the **evaluation
measure what it claims**. Nine changes, all in `src/nbody_surrogate/protocol.py`
unless noted:

| # | Change | Old behaviour |
|---|---|---|
| 1 | One-step targets from central differences of the simulated velocities (`dataset.py:trajectory_to_graphs(label_source=...)`) | Targets were the closed-form Newtonian formula, i.e. a regression on a formula already known exactly |
| 2 | `chronological_split` with a 10-step embargo (`protocol.py`) | `random_split` over consecutive timesteps |
| 3 | Normaliser fitted on the **training slice only** (`protocol.py:fit_normalizer_on_train`) | Fitted on the full trajectory before splitting |
| 4 | `energy_drift_stats` reports `max_t abs(dE/E0)` and the full curve | Single-endpoint ratio |
| 5 | Velocity-Verlet evaluates force at the **end-of-step** velocity (`rollout.py:velocity_verlet_step`) | Evaluated at the stale start-of-step velocity — not symplectic |
| 6 | HNN rolled with kick-drift-kick (`rollout.py:rollout_hnn` via `symplectic_integrator.py`) and trained on central-difference `dp/dt` (`train_hnn.py`) | Explicit Euler; forward-difference targets |
| 7 | One normaliser persisted per checkpoint dir, with `{git_sha, seed, config, sha256}` metadata | No metadata; a stale baseline paired with the GNN's normaliser |
| 8 | Shared training/evaluation loop (`src/nbody_surrogate/training.py`) | Three copies that had drifted apart |
| 9 | Residual model left unclaimed rather than re-derived | See §5 |

Residual model (item 9 of the original plan) is **not** re-derived here: `a_prior == y`
exactly for this dataset, so a residual branch has nothing to learn. Supplying a target
the analytic prior cannot express (REBOUNDx, a GR correction) is deferred to Phase 2.

Two defects were found and fixed while doing this, in addition to the audit's list:

- `train_hnn.py` passed **momenta** to a parameter named `velocities` and returned them as
  the `dq/dt` target. Off by a factor of the body's mass — exact only for the 1 M☉ star,
  3e-6 and 9.5e-4 wrong for the two planets.
- `rollout.py`'s velocity-Verlet evaluated the force at `(x_{n+1}, v_n)`, mixing two
  different times.

---

## 2. Headline numbers

Protocol: chronological split (train 1399 / val 299 / test 281, embargo 10 steps),
normaliser fitted on train, targets by central difference, 200 epochs, seed 0, CPU.

### 2.1 One-step acceleration prediction (normalised)

| Metric | MLP baseline | GNN |
|---|---|---|
| MSE | **8.703e-06** | 1.200e-05 |
| MAE | **2.264e-03** | 2.341e-03 |
| RMSE | **2.950e-03** | 3.464e-03 |
| max abs err | **1.378e-02** | 1.560e-02 |
| NRMSE (%) | **0.362** | 0.426 |
| R² | **0.9999869** | 0.9999819 |

**The MLP is better on every one-step metric.** The GNN's MSE is 37.9% higher. There is
no graph-structure advantage on this task once both models share a split, a normaliser
and a target.

### 2.2 Rollout over the held-out tail — 281 steps (2.81 yr)

| Metric | MLP | GNN |
|---|---|---|
| final mean abs dx (AU) | **0.0959** | 0.1185 |
| time-avg mean abs dx (AU) | **0.0334** | 0.0440 |
| max mean abs dx (AU) | **0.0959** | 0.1185 |
| max_t abs(dE/E0) (%) | **55.45** | 69.05 |
| final abs(dE/E0) (%) | 55.43 | 69.05 |
| REBOUND reference, max_t abs(dE/E0) (%) | 4.887e-09 | — |

The rollout horizon is 281 steps rather than 500 because it begins at the first held-out
sample and the trajectory has 280 snapshots left. Shorter, but it is a horizon the models
never trained on — the previous 500-step rollout ran entirely inside the training set.

**The GNN conserves energy worse than the MLP** (69.05% vs 55.45% max drift) and tracks
the trajectory worse. The measured REBOUND drift is 4.9e-09%, so both learned models are
about nine orders of magnitude off the symplectic reference.

### 2.3 What the leak was worth

Same protocol, but with the pre-Phase-1 random split (median test-to-train gap **1
timestep**, 98.3% of test samples within 2 steps):

| | chronological (median gap 460) | random (median gap 1) |
|---|---|---|
| MLP one-step MSE | 8.703e-06 | 9.311e-06 |
| GNN one-step MSE | 1.200e-05 | 1.168e-05 |

The one-step score barely moves. That is the finding, not a relief: a "test" score taken
between neighbouring timesteps was never measuring generalisation, and this smoothly
sampled single system is easy enough that interpolation and short-horizon extrapolation
land in the same place. The earlier headline numbers were not inflated *by the leak* —
they were answering a question nobody should have asked.

### 2.4 How much the label definition matters

| Quantity | Value |
|---|---|
| max abs(a_analytic - a_differenced) | 6.085e-02 AU/yr² |
| RMS abs(a_analytic - a_differenced) | 8.793e-03 AU/yr² |
| RMS abs(a_analytic) | 13.176 AU/yr² |
| relative RMS disagreement | 6.673e-04 (0.067%) |

The two label definitions agree to 0.07%. The audit's concern that the analytic targets
were "wrong" is therefore **overstated**: they describe the same dynamics to within a
tenth of a percent. Phase 1 keeps the differenced label because it makes the task honest
in framing — learn what the integrator did, not a formula you could have been handed —
not because the numbers change.

---

## 3. Verdict

The GNN surrogate, as evaluated honestly, **does not outperform a 20k-parameter MLP** on a
single three-body system. The previously reported advantages (37%, 46,000×, 28× energy)
were artefacts of three compounding defects: a stale baseline checkpoint, a normaliser
taken from the wrong model, and a split that measured interpolation.

What the GNN does have is a permutation-symmetric inductive bias that a 3-body system
cannot reward. Testing that bias needs more bodies and held-out *systems* — Phase 2 work,
not something this evaluation can rescue.

---

## 4. Limitations of this result

- **One system, one seed.** All numbers are for the milestone Sun/Earth/Jupiter-like
  system at seed 0. No error bars; a second seed is the cheapest improvement.
- **Rollout horizon is 2.81 yr**, shorter than the previously reported 5 yr, because it is
  constrained to held-out data.
- **CPU only**, for reproducibility. Wall-clock is not characterised.
- **HNN not re-measured here.** `rollout_hnn` now uses kick-drift-kick and `train_hnn.py`
  uses central differences, but neither was re-run for this table. The `10.68%` HNN figure
  in the README therefore remains a pre-Phase-1 number and should be re-derived before
  being quoted again.
- **No multi-system generalisation.** `evaluate_generalization.py` and
  `generate_varied_systems.py` still operate on the old protocol.

---

## 5. Files

| Path | Role |
|---|---|
| `src/nbody_surrogate/protocol.py` | splits, leakage, labels, normaliser scope, energy stats, provenance |
| `src/nbody_surrogate/training.py` | shared fit/predict/metrics loop |
| `phase1_report.py` | the one command that regenerates §2 |
| `results/phase1_metrics.json` | full machine-readable results |
| `checkpoints/phase1_chronological_differenced/` | GNN, MLP, normaliser, `*.meta.json` |
