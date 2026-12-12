# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and the project uses
[semantic versioning](https://semver.org/spec/v2.0.0.html).

Because this is a research repository, a version bump marks a change in what the
published measurements mean, not a change in an API contract.

## [Unreleased]

### Added

- Phase 18 — residual learning against a prior that is the wrong law. A soft-Yukawa pair
  law (`src/nbody_surrogate/perturbed_law.py`, Newtonian as `ε → 0`) is integrated over
  the same 50-system distribution as Phase 17, and
  `scripts/misspecified_prior.py` scores the Newtonian prior, a `ResidualGNNSurrogate` and
  an equally-trained plain GNN at 23% (`ε = 0.5`) and 63% (`ε = 1.0`) prior
  misspecification.

  Result: the residual model beats the prior on 10 of 12 held-out systems, but the plain
  GNN reaches `3.36e-04` one-step error against the residual arm's `5.94e-02` — a
  near-miss prior is worse than no prior. A follow-up sweep
  (`scripts/sweep_misspecified_prior.py`, `results/phase18/sweep-eps050.json`) over
  `lr` × `residual_scale` finds a residual configuration 5.4× better than the one first
  reported (`1.10e-02`), still 37× behind the plain arm. The same sweep exposed a
  reproducibility gap: re-running the identical command with the identical seed moved the
  residual arm's error by 5.4× and its recovered correction from 46% to 113%, so every
  residual figure here is a single draw. The ordering survives that; the magnitudes do not. This closes audit
  limitation 1 with a measured negative: the residual-on-analytic-prior design is, on this
  evidence, the obstacle to capturing unmodelled physics rather than the route to it.
  The `ε = 0` control confirms the harness: the prior is exact to `9e-17` there, the
  residual arm preserves it to `6e-12`, and no model beats it on any system.
  Numbers and caveats in `docs/BENCHMARK.md` Phase 18.

- `trajectory_to_graphs` now recomputes `a_prior` from the states instead of copying the
  target. The old behaviour was harmless on Newtonian labels and degenerate on any other
  truth (a residual model cannot correct a prior that already equals the answer); it is
  pinned by `tests/test_perturbed_law.py`.

- Phase 17 — a 50-system generated distribution and the first held-out-*system*
  generalisation measurement on the Phase 1 protocol. `scripts/generalisation_systems.py`
  draws 2–4 planet systems (masses log-uniform in `1e-6`–`1e-3` Msun, axes 0.4–5.5 AU,
  `e` ≤ 0.4) from a seeded generator, splits **by system** into 30 / 8 / 12, fits the
  normaliser on training systems only, and scores the GNN, an equally-trained MLP and the
  Newtonian prior with the same rollout integrator.

  Result: neither model beats the prior on any of the 12 held-out systems — rollout error
  at 0.6 yr is `1.39e-01` (GNN, 150 epochs) and `7.81e-02` (MLP) against `1.71e-03` for
  the prior. The GNN's larger deficit is overfitting across systems, not architecture: at
  40 epochs it scores `1.07e-03` on its training systems — below the prior's own floor —
  against `1.73e-02` held out, and at `lr = 2e-3` it reaches `4.13e-03` held out,
  outperforming the MLP on one-step error while still losing the rollout at `1.01e-01`.
  An earlier draft of this entry claimed the plain MLP beat the GNN outright; that was a
  single-learning-rate artefact and is withdrawn.
  This closes audit limitation 4 with a measured negative rather than a caveat. Numbers,
  the metric bug found while producing them, and the caveats are in `docs/BENCHMARK.md`
  Phase 17; `README.md` limitation 4 and the audit's remediation note are updated to
  match.

  The harness's first rollout metric broadcast the truth state against the whole rolled
  history, letting the `t = 0` displacement dominate; under that bug the prior appeared to
  score `2.62e-01` and the models looked equal to it. The fix is indexed at the horizon
  and pinned by `tests/test_generalisation_systems.py`.

- Phase 16 — a state-dependent route for the exponent, and what it does and does not
  fix. `PowerLawSurrogate(head_skip=True)` prepends the raw node features and the
  node encoder's output to the message-passed embedding that `delta_head` reads;
  `scripts/varying_exponent.py` gains `--head-skip` and `--freeze-backbone`, and now
  reports the inferred exponent separately over held-out and training states instead
  of over the held-out block alone.

  Measured on the same ramp, seed and epoch count as Phase 15: the head stops emitting
  a constant (in-sample spread `2.2e-02` against a `3.3e-02` target, from `2.2e-06`),
  but does not become correct — in-sample tracking error is `3.28e-02` against
  `2.88e-02` without the skip, held-out error `1.32e-01` against `9.56e-02`, and the
  rollout metric this repository publishes worsens from `0.57%` to `0.81%`. Freezing
  the backbone raises the spread further without lowering the error. Per-body node
  mode goes from a spread of `1.8e-05` to `2.6e-03` against a `2.45e-02` target and
  still does not track.

  So the Phase 15 conclusion is narrowed rather than overturned: the route was
  missing, and supplying it makes the head vary, but training still does not select
  the true exponent field. `head_skip` is therefore off by default — it is a
  diagnostic arm, not an improvement on the published metric.

- Audit remediation closed, row by row. `AUDIT_REPORT.md`'s status note is now
  checked against the tree rather than restated: it names the two rows of §3 that
  were never done instead of counting them as complete. The lockfile row is now
  closed by a committed `uv.lock`, resolved from `pyproject.toml` alone, so the
  project has one dependency definition and a reproducible environment. The
  dataset-scope row (≥50 varied systems, split by system) remains open and is
  carried as `README.md` limitation 4; generating it would move the Phase 1
  headline numbers and is a phase of its own.

- Phase 15 — varying exponents, and an honest answer about tracking. New laws in
  `nbody_surrogate.power_law`: `power_law_accelerations_per_body` (one exponent
  per source body), `power_law_scheduled_trajectory` and a `t0`-aware
  `kick_drift_kick_timed` (an exponent that drifts with time), and
  `rollout_error_timed`. `PowerLawSurrogate` gains `delta_mode="node"`, which
  produces one exponent per body instead of one per graph. New script
  `scripts/varying_exponent.py`.

  The measurements are negative, and `BENCHMARK.md` records them that way: given
  an exponent ramping from `0.02` to `0.18`, the learned head outputs a constant
  `0.0725` (spread `2.3e-07`) and does not track it, at 60 epochs or 200. On the
  equal-mass figure-eight system, node mode is identical to graph mode to four
  decimal places rather than recovering a per-body law. On the milestone system
  per-body exponents are unidentifiable outright, because two of the three
  bodies are effectively test particles.

### Diagnosed

- Why the Phase 15 head collapses to a constant, located rather than speculated.
  The per-snapshot fit recovers the true exponent exactly and the true per-state
  law scores zero training loss against `3.17e-06` for the best constant, so
  neither the data nor the objective is at fault. Fitting `delta_head` alone to
  the oracle exponents plateaus at `2.13e-03` and emits a constant. Its input,
  the mean-pooled embedding, varies by `1.09e-04` against a row norm of `0.577`
  (`R² = -1167` for recovering trajectory index from it), and at the constant
  solution the head's input weights receive gradients five orders of magnitude
  below its bias. The exponent has no state-dependent route into the model.

### Fixed

- `delta_head`'s output bias is now initialised to zero, so `delta_span=0` starts
  at exactly `delta_init` instead of at a slightly perturbed law.

- `scripts/varying_exponent.py` rejected a rollout when the test block happened
  to be exactly `horizon + 1` long — an off-by-one that only bit on short
  trajectories.
- `PowerLawSurrogate.delta_init` is now a buffer rather than a plain float, so a
  per-body starting point survives `state_dict` and `delta_span=0` can hold an
  exact starting law. Passing a float behaves exactly as before.

- Phase 14 — `PowerLawSurrogate`: a graph backbone that predicts the power-law
  exponent per state and applies the law exactly, so the model's only free
  physics is the one number Phase 13 fitted offline. In `BENCHMARK.md` it beats
  the Newtonian prior in 12/12 starts at every perturbation strength tested,
  where the unconstrained surrogate lost at all of them.
  `scripts/learned_exponent_surrogate.py` runs the three-way comparison
  (prior / fitted exponent / learned exponent).

- Phase 13 — one-parameter exponent recovery. `nbody_surrogate.power_law` holds
  `power_law_accelerations` (exact Newtonian at `delta = 0`), a single-scalar
  `fit_power_law_exponent`, and a shared kick-drift-kick integrator plus rollout
  error metric. `scripts/learn_the_exponent.py` refits the `3 + delta` exponent
  of the perturbed law from accelerations alone and compares the fitted law with
  the Newtonian prior over twelve starts. `scripts/perturbed_regime.py` now
  imports those helpers instead of defining them; its Phase 12 numbers are
  bit-identical.

- Phase 12 — `geometry+pair` edge features. `dataset.build_edge_features` now
  builds either the original four-column `[dx, dy, dz, r]` layout or an extended
  one that appends `log10(r/scale)`, the source body's normalised log mass, and
  the log pair kernel, so a modified radial force law is linear in the input
  rather than a power the network must discover. `builders.state_to_graph` and
  `trajectory_to_graphs` share that one definition; `edge_feature_dim` gives the
  width to pass as `GNNSurrogate(edge_input_dim=...)`. Default unchanged.

### Fixed

- `nbody_surrogate.__version__` now matches `pyproject.toml`.

- Phase 4 — documentation and packaging. README restructured around reproducing
  the published numbers, `docs/index.html` rewritten from the measured results,
  and `CITATION.cff`, `CONTRIBUTING.md` and `CHANGELOG.md` added. The package
  ships `py.typed`.

## [0.2.0] — 2026-12-04

### Added

- Phase 5 — provenance evidence: a checkpoint manifest (`scripts/checkpoint_manifest.py`)
  and a direct measurement of the residual model's correction
  (`scripts/measure_residual_correction.py`), which showed the documented
  "near-zero correction" was inferred rather than observed.

- Phase 6 — benchmark harness against velocity-Verlet
  (`scripts/benchmark.py`, `docs/BENCHMARK.md`).

- Phase 7 — multi-start statistics with t-based confidence intervals and paired
  per-start comparisons.

- Phase 9 — hybrid trust-region sweep over the blend weight `alpha`.

- Phase 11 — perturbed-force-law regime (`scripts/perturbed_regime.py`),
  measuring whether a learned term beats an approximate prior when the prior is
  genuinely wrong.

- `docs/MODEL_CARD.md`, `docs/PROVENANCE.md`, and a `publish` workflow.

### Changed

- Phase 8 — real-system pipeline: stored `G` is carried through validation
  instead of a hardcoded `4*pi**2`, phases are seeded, the unconditional "ready"
  message was replaced with a real check, and the duplicate `kepler_11` /
  `kepler-11` files were consolidated.

- Phase 10 — version 0.2.0; wheel and sdist verified to carry `py.typed`.

## [0.1.0] — 2026-12-03

### Added

- Phase 3 — test suite covering dataset construction, physics invariants,
  model structure, rollout, the evaluation protocol, training and CLI paths.
  Coverage of `src/` at 94%, gated in CI at 70%; ruff and mypy clean and
  gating; pre-commit hooks.

- Phase 2 — `nbody-sim`, `nbody-train`, `nbody-evaluate` and `nbody-report`
  console entry points; `Makefile` replacing `run_all_phases.sh`; seeded,
  deterministic training; directory-independent paths; real CI matrix on
  Python 3.11–3.13.

- Phase 1 — chronological split with an embargo, normaliser fitted on the
  training slice, central-difference labels, `max_t |ΔE/E₀|` energy reporting,
  velocity-Verlet evaluated at the end-of-step velocity, kick-drift-kick HNN
  rollout, and provenance metadata next to every checkpoint.

- Phase 0 — documentation, results and CI corrected against a source-level
  audit.

### Removed

- Six modules that could not execute: `train.py`, `rollout.py` (in `src/`),
  `stability.py`, `viz.py`, `rollout_trainer.py`, `noise_augmentation.py`.
- `requirements.txt` and `run_all_phases.sh`, both superseded by
  `pyproject.toml` and the `Makefile`.

### Fixed

- The GNN-vs-MLP comparison was invalidated by a stale baseline checkpoint, a
  normaliser taken from the wrong model, and a random split over consecutive
  timesteps. Under a fair protocol the MLP baseline outperforms the GNN, and
  the previously published advantages are withdrawn.

[Unreleased]: https://github.com/yourfavCHEFP/Learned-N-Body-Surrogate/compare/v0.1.0...HEAD
[0.1.0]: https://github.com/yourfavCHEFP/Learned-N-Body-Surrogate/releases/tag/v0.1.0
