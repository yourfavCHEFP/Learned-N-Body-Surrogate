# Model card — learned N-body surrogate

What this checkpoint is, what it was measured to do, and what it must not be used for.

## Overview

| | |
| --- | --- |
| Model | `GNNSurrogate` — message-passing graph network over a complete interaction graph |
| Parameters | 137,731 |
| Checkpoint | `checkpoints/phase1_chronological_differenced/gnn.pt` |
| Provenance | recorded in [`checkpoint_manifest.md`](checkpoint_manifest.md) — git revision, normaliser sha256 and seed |
| Input | one state: mass, position, velocity per body, plus pairwise relative geometry |
| Output | acceleration per body, in normalised units |
| Baseline | `MLPBaseline`, 20,489 parameters, same inputs flattened |

A residual variant (`ResidualGNNSurrogate`) and an attention variant also exist in the
repository; neither is recommended for use. The residual checkpoint is measured in
[`PROVENANCE.md`](PROVENANCE.md) to make predictions *worse* than the analytical prior it
is built on.

## Training data

A single synthetic system, integrated with REBOUND: `data/simulated/milestone_trajectory.npz`,
1,999 consecutive samples, split chronologically with an embargo between train and test so
that adjacent snapshots cannot leak across the boundary.

**The labels are analytical Newtonian accelerations**, computed directly from the state
rather than taken from the integrator. This is the single most important fact about the
model: there is no learned physics here beyond fitting a closed-form force law that is
already known exactly.

## Measured performance

From [`BENCHMARK.md`](BENCHMARK.md), 12 start states, 100-step rollouts:

| quantity | value |
| --- | --- |
| one-step acceleration MSE | 4.2e-05 (normalised units) |
| rollout RMS error, mean | 1.918% of system size (sd 0.938%, 95% CI 0.596%) |
| velocity-Verlet reference, same harness | 0.126% (sd 0.005%) |
| better than velocity-Verlet | **0 of 12 starts** |
| difference from MLP baseline | +0.259% (95% CI ±0.498%), statistically indistinguishable |

The GNN's one-step accuracy is roughly 5000× better than the MLP's, but over a horizon it
is not meaningfully better, because accumulated autoregressive drift dominates. Blending
it into a symplectic integrator at any weight above zero loses most of the integrator's
accuracy immediately.

## Intended use

Research and teaching: a worked example of building a surrogate for a system whose exact
force law is known, and of measuring honestly whether it beats the classical method.

## Not intended for

- Any inference about real planetary systems. No published model result here involves
  real exoplanet data; the real-system scripts are an integration check only.
- Replacing a numerical integrator in any accuracy-sensitive setting. On every measured
  horizon the classical integrator is both more accurate and roughly two orders of
  magnitude cheaper.
- Extrapolation beyond the single synthetic system, orbit phase, or body count it was
  trained on.

## Limitations

- One system, one architecture, one seed per checkpoint. No claim about N-body surrogates
  in general is supported by these numbers.
- The ground-truth labels are analytic, so the task is a regression against a known
  closed form — a much weaker test than learning dynamics from simulated trajectories.
- Rollout error is dominated by drift, and no drift-control mechanism has been shown to
  help (see the trust-region sweep in `BENCHMARK.md`).

## Licence and citation

MIT. See [`CITATION.cff`](../CITATION.cff).
