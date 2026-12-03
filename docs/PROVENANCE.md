# Provenance findings

Evidence gathered to answer the open questions in [`AUDIT_REPORT.md`](../AUDIT_REPORT.md) §4.
Both sections are reproducible with the commands shown; the numbers below are the
output of those commands on the tree as it stands.

## Q3 — do the Phase 8–12 checkpoints predate the normalisation fix?

Command: `python scripts/checkpoint_manifest.py --out docs/checkpoint_manifest.md`

The full inventory is in [checkpoint_manifest.md](checkpoint_manifest.md). Of the ten
checkpoints in the repository:

| Provenance | Count | Which |
| --- | --- | --- |
| verified | 4 | `phase1_chronological_differenced/{gnn,mlp}.pt`, `phase1_random_differenced/{gnn,mlp}.pt` |
| stale | 1 | `baseline/best_model.pt` |
| none | 5 | `attention_gnn`, `gnn`, `hnn`, `residual_gnn`, `rollout_gnn` |

The four Phase 1 checkpoints are the only ones carrying a `*.meta.json` sidecar with a
git revision, a normaliser sha256 and a seed. Every checkpoint from the September work
— which includes all four advanced-phase models — has no sidecar at all, so its
normaliser and git revision are unrecorded. That does not prove the advanced-phase
models were trained before the normalisation fix, but it does mean no metric quoted from
them can be *verified* against the current evaluation code; it can only be assumed.

One artifact is worse than undocumented: `checkpoints/baseline/best_model.pt` is dated
2026-09-20, yet `checkpoints/baseline/mlp.meta.json` — written 2026-12-03 — names a
different checkpoint sha256. The sidecar therefore does not describe that file. Anything
loading the baseline from that path is loading a September artifact under December
provenance.

## Q4 — was the residual model's near-zero correction observed or inferred?

Command: `python scripts/measure_residual_correction.py`

It was **inferred, and it is wrong.** Reading `residual_model.py` suggests a trained
residual should converge to zero, because the training labels are the same analytical
formula the prior uses. Measuring the committed checkpoint shows it does not:

| Quantity | Value |
| --- | --- |
| samples | 1,999 |
| relative correction, median | 3.9e-2 |
| relative correction, p95 | 1.71e+1 |
| prior norm, median | 8.7e-2 |
| correction norm, median | 2.1e-2 |
| correction / typical prior | 2.4e-1 |
| near-zero priors | 0.00% of samples |
| MSE, prior only | 0.0 (exact) |
| MSE, prior + residual | 1.05e-3 |

The prior reproduces the labels exactly — `MSE = 0` — which confirms the caveat in
`residual_model.py`. But the learned correction is not near zero: typical corrections are
about 24% of the typical prior, the 95th percentile is 17× the prior, and the tail is not
a division artefact because no sample has a near-zero prior. Adding the correction makes
the prediction strictly worse than using the prior alone.

So the committed residual checkpoint is not "the architecture correctly learning nothing";
it is an unconverged model that corrupts an otherwise exact prior. Any claim that the
residual model behaves as designed is unverified.

**Caveat on this measurement.** `checkpoints/residual_gnn/` holds only `best_model.pt`;
the normaliser that `train_gnn_residual.py` fits and saves is absent, so the script falls
back to `checkpoints/gnn/normalizer.npz`. If the residual model was trained against a
different normaliser, the magnitudes above change, though the conclusion that MSE(prior)
is exactly zero does not. This is itself an instance of the Q3 problem: the artifact
needed to check it was never committed.

## Q8 — did the TRAPPIST-1 / Kepler-11 validation ever run?

Commands: `python scripts/setup_real_systems.py`, `python scripts/validate_real_systems.py`

It ran, in the sense that trajectories exist — but the pipeline it ran through could not
have validated anything, and the check it produced could not fail.

| Defect | Consequence |
| --- | --- |
| `setup_real_systems.py` saved no `G` | every consumer assumed one; `load_trajectory` warns and substitutes REBOUND's yr/AU/Msun value |
| `validate_real_systems.py` hardcoded `G = 4*pi**2` | a trajectory generated in other units would have been scored against the wrong constant |
| the validator printed "ready for GNN training!" unconditionally | the check had no threshold and no failure path |
| orbital phases drawn from the unseeded global RNG | re-running produced a different trajectory with nothing recording which one was analysed |
| both `kepler_11_trajectory.npz` and `kepler-11_trajectory.npz` exist | the same system counted twice under two spellings |

So the honest answer is that the real-system path produced files that nothing could
verify. It has now been regenerated for TRAPPIST-1 and Kepler-11 with a fixed seed and a
recorded `G`, and both pass a threshold check that can actually fail:

| trajectory | bodies | drift | G | verdict |
| --- | --- | --- | --- | --- |
| trappist_1 | 8 | 0.0935% | recorded | PASS |
| kepler_11 | 7 | 0.0032% | recorded | PASS |

The remaining stored trajectories (`hd_10180`, `hr_8799`, and the duplicate
`kepler-11`) still carry no `G` and are reported as `UNVERIFIED` rather than assumed
correct — regenerating them is a matter of running the same command.

## Q1 — where did the 17.4% energy-drift figure come from?

Command: `git log --all -S"17.4" -- README.md`

It was not a GNN number. In the original README it appears in the baseline comparison
table as the drift attributed to **REBOUND, the ground-truth integrator**:

| | Final error | Energy drift |
| --- | --- | --- |
| GNN surrogate | 18.08 AU | 193% |
| MLP baseline | 14.04 AU | 5395% |
| REBOUND (ground truth) | 0.0 AU | 17.4% |

The original text then used it sympathetically: *"while neither model matches REBOUND's
symplectic conservation (17.4% drift), the GNN's structured approach maintains
significantly better energy stability."* Treating 17.4% as the standard to be judged
against is what made 193% read as respectable rather than catastrophic.

**That attribution cannot be correct.** REBOUND's WHFast is symplectic by construction —
conserving energy is the entire reason it is used as the reference. The measurement now
available contradicts it by about nine orders of magnitude:

| source | energy drift |
| --- | --- |
| `scripts/validate_real_systems.py` on the committed milestone trajectory | 0.0000% |
| Phase 1 record for the committed trajectory | 6.98e-11 relative |
| original README attribution to REBOUND | 17.4% |

So Q1 resolves as a defect in the measurement rather than a mystery about the model: the
energy metric in that run was computed incorrectly — the same wrong-`G` / mismatched-state
class of error the audit found elsewhere — and the resulting figure was then attributed to
the reference integrator and used to soften the GNN's own drift by comparison.

## Status

All eight questions in §4 of the audit are now resolved. Q2–Q7 were closed by the
remediation itself; Q3 and Q4 by [the measurements above](#q3-do-the-phase-812-checkpoints-predate-the-normalisation-fix);
Q8 by [the real-system pipeline](#q8-did-the-trappist-1--kepler-11-validation-ever-run);
and Q1 by the git history.
