# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and the project uses
[semantic versioning](https://semver.org/spec/v2.0.0.html).

Because this is a research repository, a version bump marks a change in what the
published measurements mean, not a change in an API contract.

## [Unreleased]

### Changed

- Phase 4 — documentation and packaging. README restructured around reproducing
  the published numbers, `docs/index.html` rewritten from the measured results,
  and `CITATION.cff`, `CONTRIBUTING.md` and `CHANGELOG.md` added. The package
  ships `py.typed`.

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
