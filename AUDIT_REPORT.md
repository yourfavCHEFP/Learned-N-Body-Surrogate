# Audit Report — Learned N-Body Surrogate

**Repository:** https://github.com/yourfavCHEFP/Learned-N-Body-Surrogate
**Commit audited:** `99081dd` (branch `main`, clean tree, 15 commits)
**Audit date:** 2026-12-03
**Mode:** read-only. No tracked file was modified. Generated artifacts (`checkpoints/*.png`, `results/*.png`) were backed up to `/tmp/nbody-audit-backup/` before any script was run; retraining experiments were performed in throwaway copies under `/tmp`.

> **Provenance note (added 2026-12-03, during Phase 0 remediation).**
> Every `README.md:NNN` citation in this report refers to `README.md` **as it stood at
> commit `99081dd`**, before the Phase 0 corrections. The file has since been rewritten,
> so those line numbers no longer resolve against the working tree. They remain exactly
> resolvable with `git show 99081dd:README.md`. The same applies to `RESULTS.md` and
> `.github/workflows/cml.yaml`, both of which were also rewritten in Phase 0.

> **Remediation status (added 2026-12-03; revised 2026-12-04 with every row re-checked
> against the tree).**
> Phases 0, 3 and 4 are closed row by row. Phases 1 and 2 are closed except two rows,
> which are named below rather than counted as done.
>
> | Phase | Scope | Landed as | Status |
> | --- | --- | --- | --- |
> | 0 | Make the claims match the code | PR #1 | closed — all 9 rows |
> | 1 | Scientific validity | PR #2 | closed except the dataset-scope row |
> | 2 | Reproducibility | PR #2 | closed except the lockfile row (now closed) |
> | 3 | Code quality and physics tests | PR #3 | closed — all 9 rows; the optional `rollout.py`/`dataset.py` split was not taken |
> | 4 | Documentation and packaging | PR #4 | closed — all 5 rows |
>
> Phase 3 removed six modules that had no importers, added 104 tests, and made `ruff`
> and `mypy` blocking in CI instead of `continue-on-error`. Phase 4 rewrote
> `docs/index.html` against the measured results and added `CITATION.cff`,
> `CONTRIBUTING.md`, `CHANGELOG.md` and a PEP 561 `py.typed` marker. As of the Phase 15
> merge the suite is 139 tests, `ruff check .` and `mypy src` are clean, and coverage
> gates CI at 70%.
>
> **Two rows are not closed, and this note previously claimed otherwise:**
>
> 1. *Phase 2 — lockfile.* `requirements.txt` was deleted as planned, but no lockfile
>    replaced it, so F22 stayed half-fixed: one dependency definition, still only lower
>    bounds. Now closed by a committed `uv.lock` (`uv lock`, resolved from
>    `pyproject.toml` alone).
> 2. *Phase 1 — dataset scope.* **Closed by Phase 17.** `scripts/generalisation_systems.py`
>    generates 50 systems from a seeded distribution (2–4 planets, masses log-uniform in
>    `1e-6`–`1e-3` Msun, axes 0.4–5.5 AU, `e` ≤ 0.4), splits **by system** into 30 train /
>    8 validation / 12 held out, and evaluates on the Phase 1 protocol: the normaliser is
>    fitted on training systems only, rollouts use the shared kick-drift-kick integrator,
>    and the Newtonian prior is scored identically.
>
>    The result is a negative one, and it is the one this audit predicted: neither the GNN
>    nor the MLP beats the prior on any of the 12 held-out systems (rollout at 0.6 yr
>    `1.4e-01` / `7.8e-02` against `1.7e-03`). The GNN's larger deficit is overfitting
>    across systems rather than architecture: it fits its training systems to `1.1e-03`,
>    below the prior's own floor, against `1.7e-02` held out, and correcting its learning
>    rate reverses the one-step ranking without rescuing the rollout. `README.md`
>    limitation 4 now carries those numbers instead of the old five-system protocol.
>    Table, diagnosis and caveats in `docs/BENCHMARK.md`, Phase 17; raw runs in
>    `results/phase17/`.
>
>    The Phase 1 headline numbers do **not** change: the milestone-system results are a
>    separate measurement and this phase adds a held-out-system measurement beside them
>    rather than replacing them.
>
> **All eight §4 questions are now closed.** Q2, Q5, Q6 and Q7 by the remediation above;
> Q1, Q3, Q4 and Q8 by measurement rather than by reading code — each is answered, with
> its command and its output, in [docs/PROVENANCE.md](docs/PROVENANCE.md). Their
> resolutions are restated inline in §4 so the questions and the answers sit together.

---

## 0. Method and environment

| Item | Value |
|---|---|
| Files read | all 62 tracked files (`git ls-files`), plus on-disk untracked artifacts |
| Test host | macOS arm64, Python 3.11.16 (conda `ml`) for checks; Python 3.13.13 in a fresh venv for the packaging test |
| Install verified | `pip install -e ".[dev]"` in `/tmp/nbody-audit-venv` → **succeeds**, imports from an unrelated cwd |
| Checks run | `pytest`, `ruff check`, `mypy src` |
| Entry points run | `evaluate_one_step.py`, `evaluate_energy_conservation.py`, `rollout.py`, `train_baseline.py`, `generate_varied_systems.py`, `evaluate_generalization.py` |
| Not run | `train_gnn*.py`, `train_hnn.py` (would overwrite committed checkpoints — no seed, non-deterministic, so results would not be comparable anyway); `scripts/fetch_*.py` (network); `app.py` as a live server (parsed only) |

Two scripts were re-run against a **freshly retrained** MLP baseline in `/tmp/nbody-retrain-FVwxio`. This matters: the committed MLP checkpoint is stale (see F17), so the committed numbers understate the baseline by ~4×. Every headline comparison below is reported **both** ways.

---

## 1. Executive summary

- **Biggest risk — the headline result is not merely unreproducible, it is inverted.** The project's one-line abstract claims "**28× better energy conservation than MLP baseline**" ([README.md:3](README.md:3), reinforced at [:35](README.md:35), [:186](README.md:186), [:571](README.md:571), [:818](README.md:818)). Running the repo's own `rollout.py` against a *properly retrained* MLP gives GNN **1,218,937%** drift vs MLP **1,199,564%** — the GNN is **1.6% worse**, and the two are statistically indistinguishable. The claimed 28× does not exist in the code that is shipped. A reviewer who runs the code finds the opposite of the abstract.
- **Quickest win (under an hour).** Delete the fabricated CI metrics and fix the README. `.github/workflows/cml.yaml` synthesises its own results (`loss = 1/(epochs ** 1.5)`, a hardcoded `"Validated System Loss Score: **0.03142**"`) and posts them to every PR without ever installing the project or running a test. Separately, [README.md:212](README.md:212) opens a ```` ```text ```` fence that is **never closed**, so **757 of 969 lines (78%) render as a single code block** on GitHub. Both are pure deletions/edits with no science dependency.
- **Verdict: a credible supervised-learning exercise and portfolio piece; not credible as research.** The physics half is genuinely good — WHFast is correctly configured, energy drift in the committed trajectory is **6.98e-11** over 20 yr, the dataset is **bit-exactly** reproducible from `sim.py` (`max|Δpos| = 0.0`), and all 5 physics tests pass. The ML half does not support its claims: targets are the **analytical Newtonian formula** rather than REBOUND-derived quantities ([dataset.py:307](src/nbody_surrogate/dataset.py:307)), the split is a **random shuffle of 1999 consecutive timesteps** ([train_gnn.py:122](train_gnn.py:122)), and **100% of the 301 test samples sit within 2 timesteps of a training sample** (median gap: 1). An MSE of 1e-5 with R² = 0.99998 is neighbour interpolation on a smooth analytic function, not evidence of learned dynamics.
- **The residual "improvement" is structurally zero, and the authors know it.** [residual_model.py:20-31](src/nbody_surrogate/residual_model.py:20) documents that `a_prior == data.y` exactly, so a *correct* residual model must converge to `GNN ≈ 0`. The Phase 8 claim that residual training "extends prediction horizon by 84%" is therefore measuring noise. Likewise the Residual GNN's `48.2%` drift ([README.md:63](README.md:63)) is not comparable to the standard GNN's, because the correction term has nothing to learn.
- **Most of the results table cannot be checked out at all.** Five of six checkpoints (`baseline`, `attention_gnn`, `hnn`, `residual_gnn`, `rollout_gnn`) and **all five README images** are matched by `.gitignore` patterns and were never committed; only `checkpoints/gnn/{best_model.pt,normalizer.npz}` are tracked. There is **no LICENSE file** despite `license = { text = "MIT" }` and [README.md:953](README.md:953) pointing at one. The `docs/` site references two images that do not exist in any form (`rollout_animation.gif`, `trajectory_3d_comparison.png`).

---

## 2. Findings

Severity: **C**ritical (invalidates a stated result) · **H**igh (breaks a workflow or a core claim) · **M**edium · **L**ow.
"Measured" values were produced by the commands in §5.

### 2.1 Claims vs evidence

| ID | Sev | Area | Evidence | Why it matters |
|---|---|---|---|---|
| **F1** | **C** | Headline claim | `PYTHONPATH=src python rollout.py` → `Final Energy Drift: GNN 1218937.3947% \| MLP 1199564.0781%` (retrained MLP). With the *committed* MLP: `1218937.3947% \| 256931.8231%`. Claim at [README.md:3](README.md:3), [:35](README.md:35), [:186](README.md:186), [:571](README.md:571), [:818](README.md:818). | "28× better energy conservation" is false. Measured, the GNN is 1.6% **worse** than an honestly-trained MLP (and 4.7× worse than the stale one). This is the project's single headline sentence. |
| **F2** | **C** | Energy metric | `python evaluate_energy_conservation.py` → `REBOUND (Ground Truth): Energy drift over 501 steps: 0.000000%`. Independently, `data/simulated/milestone_trajectory.npz` max relative drift = **6.98e-11**. Claimed **17.4%** at [README.md:33](README.md:33), [:573](README.md:573), [:828](README.md:828). | 17.4% is off by nine orders of magnitude and describes the opposite of reality (WHFast is symplectic and behaves as such). Any reader who trusts it concludes the "ground truth" is worse than it is. |
| **F3** | **C** | One-step MSE table | Measured GNN **1.064e-05**; committed MLP **0.49058864** (R² **0.258980**); retrained MLP **1.374e-05** (R² **0.999979**). Claimed 4.45e-06 / 7.07e-06 and "37% better" ([README.md:22-25](README.md:22), [:463](README.md:463), [:900-901](README.md:900)). | No configuration in the repo reproduces 37%. Retrained-vs-retrained the honest gap is **22.6%**; committed-vs-committed it is ~46,000× (because the baseline is broken). Either way the published figure is wrong. |
| **F4** | **C** | HNN claim | `evaluate_energy_conservation.py` → `Hamiltonian NN: Energy drift: 10.68%`, `Improvement over Standard GNN: 114121.9x`. Claimed `<10%` and `20×` ([README.md:77-78](README.md:77), [:876](README.md:876), [RESULTS.md:31](RESULTS.md:31)). | The absolute number is close (10.68% vs "<10%") but the *baseline it is compared against* is 6,300× wrong (1.2e6%, not 193%), so the "20×"/"114,121×" improvement figure is meaningless. |
| **F5** | **H** | R² claim | Committed MLP R² = **0.258980**. Claimed "R² > 0.99 for both models" ([README.md:172](README.md:172), [:477](README.md:477), [:803](README.md:803)). | Only true once the baseline is retrained. As committed, the baseline is not a fitted model. |
| **F6** | **H** | Phase 12 table | Measured: 4-body **6.699e-01 (66,498×)**; M-dwarf **5.749e+02 (57,068,318×)**; eccentric **2.594e-01 (25,750×)**; baseline **1.007e-05**. Claimed 1.13e-01 (77,105×) / 9.76e+01 (66,450,474×) / 4.45e-02 (30,274×) / 1.47e-6 ([README.md:111-119](README.md:111)). | The *ratios* are within ~15% and the **conclusion ("poor OOD generalization") is VERIFIED** — this is the one quantitative claim that survives. But the absolute MSEs differ 5–9×, proving the table was never regenerated after the Sept-28 code fixes. |
| **F7** | **H** | Internal contradiction | [README.md:547](README.md:547): "Current Status: Future phase - not yet implemented" (cross-system generalization) vs. Phase 12 results at [:103-119](README.md:103) and "✅ Phase 12 … Complete" at [:902](README.md:902). | A reader cannot tell whether Phase 12 exists. It does. |
| **F8** | **M** | Artifact availability | `git ls-files` contains only `checkpoints/gnn/best_model.pt` and `checkpoints/gnn/normalizer.npz`. `.gitignore` lines matching `*.pt`, `*.npz`, `checkpoints/` exclude everything else. `docs/index.html` references 5 `checkpoints/*` images; `rollout_animation.gif` and `trajectory_3d_comparison.png` exist nowhere. | On a fresh clone, 5 of 5 README images and 2 of 5 docs images are broken; RESULTS.md's 6-model table is unbacked by any retrievable weight file. |
| **F9** | **M** | Licensing | `ls LICENSE*` → no match. `pyproject.toml:12` `license = { text = "MIT" }`; [README.md:953](README.md:953) "See LICENSE file for details". Citation block at [README.md:961](README.md:961) still reads `author = {[Your Name]}`. | The declared licence is unenforceable/unverifiable without the file, and the citation is an unfilled template. |
| **F10** | **H** | CI integrity | `.github/workflows/cml.yaml`: installs only `numpy matplotlib torch`, never the project; generates `loss = 1 / (epochs ** 1.5)` and `plt.savefig('performance_plot.png')`; writes `echo "Validated System Loss Score: **0.03142**"`; posts it as a PR comment. No `pytest`, no `ruff`, no `mypy`. | The only automated signal in the repo is fabricated. It is actively worse than having no CI, because it manufactures false assurance on every push and PR. |

### 2.2 Scientific validity

| ID | Sev | Area | Evidence | Why it matters |
|---|---|---|---|---|
| **F11** | **C** | Label provenance | [dataset.py:307](src/nbody_surrogate/dataset.py:307) `accelerations = compute_gravitational_accelerations(positions, masses, G=G)` — closed-form `G·m·r/r³` ([:228-270](src/nbody_surrogate/dataset.py:228)). REBOUND is used only to generate *positions/velocities*. [residual_model.py:20-31](src/nbody_surrogate/residual_model.py:20) states `a_prior == data.y` up to float precision. | The model regresses a **known algebraic function**, not REBOUND physics. "Learning dynamics from REBOUND simulations" ([README.md:3](README.md:3)) overstates it. Any claim that the surrogate captures something numerical integration doesn't is unsupported — a one-line NumPy expression is the exact answer. |
| **F12** | **C** | Split protocol | [train_gnn.py:122-126](train_gnn.py:122) `random_split(graphs, …, manual_seed(42))` over 1999 consecutive snapshots. Measured: train=1399/val=299/test=301; nearest-train-neighbour gap for test samples **min 1, median 1, max 2** timesteps; **100%** of test samples within 2 timesteps (±0.02 yr). | Test MSE measures interpolation between memorised neighbours. This alone invalidates "Test MSE" as a generalisation statistic. Note the codebase is internally inconsistent: `train_hnn.py:93`, `train_gnn_residual.py:50`, `train_gnn_rollout.py:175`, `train_gnn_attention.py:33` all use chronological `int(0.7*n)` splits instead. |
| **F13** | **H** | Normalisation leak | [train_gnn.py:101-107](train_gnn.py:101), [train_baseline.py:121](train_baseline.py:121), [train_gnn_attention.py:29](train_gnn_attention.py:29): `Normalizer.fit(...)` is called on the **entire** trajectory before the split. Statistics (means/stds of position, velocity, acceleration) therefore include val+test. | Third leak on top of F12. Cheap to fix; affects reported MSE at the margin. |
| **F14** | **H** | Dataset scope | One trajectory, one 3-body system, 1999 samples. `data/simulated/{training,validation,test}/` exist but contain only `.gitkeep`. No held-out *system* anywhere in the training path. | With N=1 system "generalisation" is undefined within the training pipeline; it is only assessed post-hoc in `evaluate_generalization.py`, which confirms it fails (F6). |
| **F15** | **M** | Energy metric definition | [rollout.py:597-600](rollout.py:597) and [evaluate_energy_conservation.py:55](evaluate_energy_conservation.py:55) both reduce the whole trajectory to `\|E_last − E_0\| / \|E_0\|`. | A single endpoint ratio, not a max or an integral. Because total energy is a small difference of large kinetic and potential terms, this statistic is hypersensitive to the final step and can look catastrophic for a rollout that is fine most of the way. Report `max_t \|ΔE/E_0\|` and the full curve instead. |
| **F16** | **M** | Integrator confound | [rollout.py:137](rollout.py:137) computes `new_accelerations` from `velocities` (old) at `new_positions`, so the model sees `a(x_{n+1}, v_n)`. `velocity_verlet_step` is only symplectic when `a = a(x)`; the GNN's node features include velocity. Separately, [rollout.py:228-229](rollout.py:228) rolls the HNN out with **explicit Euler** while the GNN uses velocity-Verlet. | Part of the GNN's 1.2e6% drift is integrator error, not model error. And comparing HNN-via-Euler against GNN-via-Verlet and attributing the difference to "Hamiltonian constraints" ([README.md:78](README.md:78)) is an apples-to-oranges comparison. |
| **F17** | **M** | Stale baseline | `checkpoints/baseline/best_model.pt` mtime **Sep 20 23:31**; `checkpoints/gnn/best_model.pt` **Sep 28 05:53** — the GNN was retrained 8 days later, after the normalisation fix documented in [dataset.py:1-20](src/nbody_surrogate/dataset.py:1). No `checkpoints/baseline/normalizer.npz` exists; [evaluate_one_step.py:182](evaluate_one_step.py:182) loads the **GNN's** normalizer for both models. Retraining the MLP with current code gives test MSE 1.374e-05 instead of 0.4906. | The published GNN-vs-MLP comparison pairs a post-fix model with a pre-fix model, in a normalisation space the baseline was never trained in. The apparent GNN advantage is largely this artefact. No seed, config hash, or git SHA is recorded with any checkpoint, so this cannot be detected from inside the repo. |
| **F18** | **M** | Units of reported errors | `evaluate_generalization.py` computes MSE via `MSELoss(pred, graph.y)` on **normalised** tensors ([evaluate_generalization.py:42-48](evaluate_generalization.py:42)); README reports ratios as bare "66,450,474×". | Ratios of normalised MSE are not ratios of physical acceleration error. The M-dwarf "5.7e4×" is not "57,000× worse in AU/yr²". |
| **F19** | **M** | HNN training target | [train_hnn.py:37-56](train_hnn.py:37): `dp_dt = np.diff(velocities, axis=0) / dt` — first-order forward difference over the **snapshot** interval `dt = times[1]-times[0] = 0.010005`, while REBOUND integrates at `sim.dt = 0.005` ([sim.py:96](src/nbody_surrogate/sim.py:96)); `dq_dt = velocities[:-1]` is exact. | The momentum-derivative target is a cell average, not instantaneous, and is only first-order accurate. Fine as a demonstration, but it caps any claim of "exact energy conservation" ([run_all_phases.sh:16](run_all_phases.sh:16)). |

### 2.3 Reproducibility

| ID | Sev | Area | Evidence | Why it matters |
|---|---|---|---|---|
| **F20** | **H** | No entry point | `python evaluate_one_step.py` → `ModuleNotFoundError: No module named 'nbody_surrogate'`. Works only after `pip install -e .` or with `PYTHONPATH=src`. No `[project.scripts]` in `pyproject.toml`; no `Makefile`, no `tox`/`nox`. `run_all_phases.sh` covers only Phases 8–12 and does not install the package, generate the base dataset, or run the tests. | "All results can be reproduced by running the provided scripts in sequence" ([README.md:741](README.md:741)) is not operationally true: there is no defined sequence, and the first documented command fails (F38). |
| **F21** | **H** | Seeding | Only `torch.Generator().manual_seed(42)` for the split ([train_gnn.py:125](train_gnn.py:125)). No `torch.manual_seed`, `np.random.seed`, `torch.use_deterministic_algorithms`, or DataLoader worker seeding anywhere in `train_*.py`. | Weight init and shuffling are unseeded → re-running any training script cannot reproduce its checkpoint. Claims of reproducibility ([README.md:729-741](README.md:729)) are unsupported. |
| **F22** | **M** | Dependency pinning | `requirements.txt` uses only lower bounds (`torch>=2.4,<3.0` etc.), is missing `scipy`, `pandas`, `pyyaml`, `astropy`, `requests`, `tqdm` relative to `pyproject.toml:50-76`, and adds nothing. No lockfile. | Two divergent dependency definitions; `pip install -r requirements.txt` does not produce a working environment for `scripts/fetch_*.py` or `config/default.yaml` consumers. |
| **F23** | **M** | G-constant regression | [generate_varied_systems.py:89-96](generate_varied_systems.py:89) uses raw `np.savez(...)` instead of `SimResult.save`, so it never stores `G`. Running `evaluate_generalization.py` emits: `WARNING: … no stored G … Falling back to G=39.478418`. | The exact bug the project fixed twice ([dataset.py:1-12](src/nbody_surrogate/dataset.py:1), [evaluate_energy_conservation.py:6-11](evaluate_energy_conservation.py:6)) is live in the script that generates all Phase 12 data. The fallback happens to be numerically right here, but the guard exists precisely because it might not be. |
| **F24** | **L** | Dev-dep pin vs host | `pyproject.toml:89` `mypy>=1.13,<2.0`; host conda env has mypy **2.3.1** (out of range). Clean venv resolved 1.20.2 (in range). | Minor; means the `mypy` results below are from a version the project does not pin. |
| **F25** | **✔** | Verified good | `pip install -e ".[dev]"` on Python **3.13.13** succeeds; `import nbody_surrogate` from `/tmp` works; `__version__ == "0.1.0"`. `run_milestone(t_max=20, n_snapshots=2000)` reproduces the committed `.npz` deterministically: `max \|Δpos\| = 0.0` and `max \|Δvel\| = 0.0` when re-run in the same environment. Re-run under a different numpy build (2.5.5 vs 2.4.6) the difference is `max \|Δpos\| = 3.54e-12` AU and `max \|dE\| = 1.0e-16` — last-bits only, no qualitative disagreement. | Packaging is sound and the dataset is genuinely reproducible. This is the strongest part of the repo and should be kept. |

### 2.4 Code quality and tests

| ID | Sev | Area | Evidence | Why it matters |
|---|---|---|---|---|
| **F26** | **H** | Test coverage | `tests/test_model.py` is **0 bytes**. `tests/test_sim.py` has 5 tests, all passing (`5 passed in 3.88s`). Nothing tests `dataset.py`, `model.py`, `baseline.py`, `rollout.py`, or any physics invariant of the learned models. | The learned half of the project — the part making the claims — has zero automated verification. The one genuinely correct half is the only one tested. |
| **F27** | **H** | Empty modules | `src/nbody_surrogate/{train,rollout,stability,viz}.py` are **0 bytes**. [README.md:609-650](README.md:609) and the "Module Responsibilities" section ([:652](README.md:652)) present them as implemented components; `stability.py` and `viz.py` in particular are described as doing work. | Importing these succeeds and yields an empty module — a silent failure mode. Architecture documentation describes code that does not exist. |
| **F28** | **H** | Non-functional module | `src/nbody_surrogate/rollout_trainer.py` (17 lines) references five undefined names: `max_epochs`, `compute_onestep_loss`, `batch_idx`, `compute_rollout_loss`, `optimizer`. Confirmed by `ruff --select F821` and `mypy`. | Cannot execute under any input. Not imported anywhere, so it is dead weight that nonetheless appears in the tree as "rollout training". |
| **F29** | **M** | Non-functional module | `src/nbody_surrogate/noise_augmentation.py:3-4` uses `torch.randn_like` with no `import torch`. `ruff F821`, `mypy name-defined`. | Raises `NameError` if ever called; unused. |
| **F30** | **M** | Lint | `ruff check .` → **44 errors**: `I001`×9, `F821`×8, `F401`×8, `B905`×6, `UP037`×5, `F841`×3, `UP045`×2, `B007`×2, `E731`×1. Config is sane (`pyproject.toml:155-197`) but never enforced. | No pre-commit config exists despite `pre-commit>=4.0` being a dev dependency ([pyproject.toml:90](pyproject.toml:90)) — nothing stops regressions. |
| **F31** | **M** | Types | `mypy src` → **12 errors**: 5 `name-defined` (`rollout_trainer.py`), 2 `name-defined` (`noise_augmentation.py`), 4 `arg-type` (`list[Linear]` cannot hold `ReLU` in `model.py:30,35` and `baseline.py:34,39`), 1 `unused-ignore` (`dataset.py:36`). | The `arg-type` errors are cosmetic (the `list` is untyped), but the 7 `name-defined` ones are real. |
| **F32** | **L** | Packaging redundancy | `pyproject.toml:100-102` `all = ["Learned-nbody-surrogate[dev,docs]"]`. | Legal and works, but identical to `pip install -e ".[dev,docs]"`; it is not a defect, just noise. |
| **F33** | **L** | Coverage config | `pyproject.toml:237-239` omits `*/__init__.py`, but that file holds real logic (PEP 562 `__getattr__` lazy import, `__dir__`). | The lazy-import contract — the thing that lets `sim.py` work without torch — is excluded from coverage by default. |

### 2.5 Documentation and packaging

| ID | Sev | Area | Evidence | Why it matters |
|---|---|---|---|---|
| **F34** | **H** | README rendering | [README.md:212](README.md:212) opens ```` ```text ````; `grep -n '^```' README.md` returns only lines **72, 74, 212**. The fence is never closed. Lines 213–969 (757 of 969, **78%**) render as one code block. | Every table, image, badge and link after the "Why This Project?" heading is dead on GitHub. The document that carries all the project's claims does not render. |
| **F35** | **M** | README structure | "Project Goal" ([:220](README.md:220)), "Key Findings" ([:564](README.md:564)), "Visualization" ([:590](README.md:590)), "Project Architecture" ([:609](README.md:609)), "Installation" ([:743](README.md:743)), "Usage" ([:763](README.md:763)), "Limitations" ([:822](README.md:822)), "License" ([:952](README.md:952)) are plain paragraphs with no `#`. Only 14 real headings exist in 969 lines. | No table of contents, no anchors, no navigability. Downstream of F34 but an independent defect. |
| **F36** | **M** | Undocumented surface | `run_all_phases.sh`, `app.py` (267-line Streamlit app), `config/default.yaml`, and `docs/` appear nowhere in the README; the README's own tree ([:639-651](README.md:639)) omits them. Conversely the tree lists `checkpoints/evaluation_one_step.png`, `rollout_comparison.png`, `trajectory_3d_comparison.png`, `rollout_animation.gif`, `checkpoints/baseline/training_curves.png` — the last two do not exist. | Users cannot discover the app or the pipeline script; the documented layout is wrong. |
| **F37** | **L** | Project hygiene | No `CITATION.cff`, `CHANGELOG`, `CONTRIBUTING`, `CODE_OF_CONDUCT`, `py.typed`, or `.pre-commit-config.yaml`. | Expected for a "Ready for Portfolio Presentation" ([README.md:906](README.md:906)) package. |
| **F38** | **H** | Broken quick-start | [README.md:765](README.md:765): `run_simulation(*milestone_system(), 'data/…/milestone_trajectory.npz')`. Since `milestone_system()` returns `list[BodySpec]`, this is `run_simulation(bodies, path)`. Executed: `TypeError: run_simulation() missing 1 required positional argument: 'n_snapshots'` (signature at [sim.py:116-121](src/nbody_surrogate/sim.py:116) is `(bodies, t_max, n_snapshots, seed=None)`). | The first command a new user is told to run fails. Correct form: `run_milestone(t_max=20.0, n_snapshots=2000)` then `SimResult.save(path)`. |

### 2.6 Claims that check out

Worth stating, because they constrain the remediation plan:

| Claim | Location | Verdict |
|---|---|---|
| 5 physics tests pass | [README.md:897](README.md:897) | **VERIFIED** (`5 passed in 3.88s`) |
| GNN has 137,731 parameters | [README.md:24](README.md:24), [:901](README.md:901) | **VERIFIED** (counted, and matches checkpoint) |
| MLP has 20,489 parameters | [README.md:25](README.md:25), [:900](README.md:900) | **VERIFIED** (counted) |
| "6.7× more parameters" | [README.md:164](README.md:164), [:830](README.md:830) | **VERIFIED** (137,731 / 20,489 = 6.72) |
| 3 MP layers, hidden 64 | [README.md:310](README.md:310) | **VERIFIED** (`train_gnn.py:25-26`) |
| WHFast symplectic integrator; 20 yr / 2000 snapshots; 70/15/15 | [README.md:305-327](README.md:305) | **VERIFIED** (`sim.py:95`, `sim.py:182-190`, `train_gnn.py:30-32`) — except "Integration timestep: 0.01 years" ([README.md:325](README.md:325)), which describes the *snapshot* spacing; `sim.dt = 0.005` (`sim.py:96`). |
| Star 1.0 M☉, planet₁ 3e-6 @ 1 AU, planet₂ 9.5e-4 @ 5.2 AU | [README.md:317-321](README.md:317) | **VERIFIED** (`milestone_system()`) |
| Poor out-of-distribution generalisation | [README.md:119](README.md:119) | **VERIFIED** (66,498× / 57,068,318× / 25,750× measured — see F6) |
| Dataset reproducibility | [README.md:741](README.md:741) | **VERIFIED** for the base dataset only (`max\|Δpos\| = 0.0`) |
| `pip install -e ".[dev]"` works | [README.md:759](README.md:759) | **VERIFIED** on Python 3.13.13 |

---

## 3. Phased remediation plan

Ordering is deliberate: Phase 0 and 1 are cheap and restore integrity; Phase 1 **will change the headline results**, and that must be accepted as the price of correctness. Do not push Phase 2–4 work ahead of it.

### Phase 0 — Make the claims match the code
**Goal:** every published number is either regenerated by a command in the repo or deleted. No claim survives on memory.
**Effort:** ~1 day. **Depends on:** nothing. **Blocks:** everything (a PR fixing code while the README lies cannot be reviewed).

| File | Task |
|---|---|
| `.github/workflows/cml.yaml` | Delete the synthetic `loss = 1/(epochs**1.5)` plot and the hardcoded `0.03142` score. Replace with `pip install -e ".[dev]" && pytest && ruff check .` and post *those* results (or delete the workflow and add a plain `ci.yml`). |
| `README.md:3, 22-25, 29-35, 59-66, 77-78, 87, 111-119, 164-186, 463, 571-573, 803-828, 866-906` | Replace every number with the Phase 1 regenerated value, or mark `⚠ not reproducible`. At minimum: delete "28×", correct 17.4% → 0.000000%, correct R² > 0.99 → 0.26 (committed) / 0.99998 (retrained). |
| `README.md:212` | Close the ```` ```text ```` fence (delete the fence entirely — it wraps prose, not code). |
| `README.md:220, 564, 590, 609, 743, 763, 822, 952` | Promote to real `##`/`###` headings. |
| `README.md:547` | Delete the "Future phase - not yet implemented" line; Phase 12 exists. |
| `README.md:765` | Replace the broken quick-start with `from nbody_surrogate.sim import run_milestone` + `.save(...)`, verified by re-running it. |
| `README.md:953, 961` | Add `LICENSE` (MIT, full text); fill in `author` in the citation block. |
| `README.md:609-651`, `docs/index.html` | Rebuild the tree from `git ls-files`; remove references to `rollout_animation.gif` and `trajectory_3d_comparison.png`, or generate and commit them. |
| `RESULTS.md` | Regenerate or delete. It currently reproduces every F1–F5 error. |

**Done-check:** a script grep finds no numeric claim in `README.md`/`RESULTS.md` that is not produced by a command in `run_all_phases.sh` (or its replacement); README renders with correct heading structure and zero broken image links on GitHub.

---

### Phase 1 — Restore scientific validity
**Goal:** the evaluation measures what it claims to measure. **This will change the headline results, probably making them much less impressive.** Publicise that in the PR title.

| File | Task | Effort |
|---|---|---|
| `src/nbody_surrogate/dataset.py:228-270, 307` | **Label source.** Either (a) derive targets by finite-differencing REBOUND velocities (honest "learn the integrator" framing), or (b) keep analytic labels but rename the project and state plainly that the task is regression of a closed-form function. (a) is the research-grade choice; (b) is the honest portfolio choice. | 1–2 d |
| `train_gnn.py:116-133`, `train_baseline.py:135-150` | **Split protocol.** Replace `random_split` with a chronological split *and* a blocked/embargoed split (drop ±k timesteps around each boundary). Report against the chronological split as primary. | 0.5 d |
| `train_gnn.py:101-107`, `train_baseline.py:121`, `train_gnn_attention.py:29`, `train_gnn_residual.py:37`, `train_gnn_rollout.py:172` | **Normaliser scope.** Fit `Normalizer` on the training slice only, then apply. Persist it next to the checkpoint that used it. | 0.5 d |
| `rollout.py:597-600`, `evaluate_energy_conservation.py:55` | **Energy metric.** Report `max_t \|ΔE/E_0\|`, the full curve, and the drift of the *symplectic baseline* for reference. Drop the single-endpoint ratio. | 0.5 d |
| `rollout.py:112-150` | **Integrator.** Evaluate `a` at `(x_{n+1}, v_{n+1})` or drop velocity from the node features used by the integrator, so the scheme is genuinely symplectic. | 0.5 d |
| `rollout.py:228-256`, `train_hnn.py` | **Fair HNN comparison.** Roll the HNN out with `velocity_verlet_step`/`symplectic_rollout` (`symplectic_integrator.py:50` already exists) instead of Euler, and central-difference the `dp/dt` target. | 1 d |
| `train_baseline.py` + `checkpoints/baseline/` | **Baseline.** Retrain with current code, commit `normalizer.npz` alongside, fix `evaluate_one_step.py:182` to load each model's own normaliser. Record `{git_sha, seed, config, normalizer_hash}` beside every checkpoint. | 0.5 d |
| `data/simulated/` + new generator | **Dataset scope.** Generate ≥50 varied systems (mass ratio, N, eccentricity) and split by *system*, so generalisation is measurable in-distribution. **Closed by Phase 17** — `scripts/generalisation_systems.py` generates 50 systems from a seeded distribution and splits them by system (30/8/12); the held-out numbers are negative, as predicted, and are in `README.md` limitation 4 and `docs/BENCHMARK.md` Phase 17. Raw runs in `results/phase17/`. | 2–3 d |
| `src/nbody_surrogate/residual_model.py` | **Residual framing.** Either supply a target the analytic prior cannot express (REBOUNDx, GR correction) or delete the residual model and its claims ([README.md:63](README.md:63)). | 0.5 d |

**Done-check:** the headline table can be regenerated from a clean clone by one command; it reports chronological-split, train-fit-normaliser, max-energy-drift numbers; and the README's abstract is edited to match whatever those turn out to be (including "no energy advantage").

---

### Phase 2 — Reproducibility
**Goal:** `git clone && make reproduce` works, and gives the same numbers twice.
**Effort:** ~2 days. **Depends on:** Phase 1 (no point freezing an invalid pipeline).

| File | Task |
|---|---|
| `pyproject.toml:100` | Add `[project.scripts]`: `nbody-sim`, `nbody-train`, `nbody-evaluate`, `nbody-report`. |
| new `Makefile` (or `noxfile.py`) | `make data`, `make train`, `make eval`, `make test`, `make lint`, `make reproduce`. Fold `run_all_phases.sh` in and delete it. |
| all `train_*.py` | Seed everything: `torch.manual_seed`, `np.random.seed`, `torch.use_deterministic_algorithms(True)`, generator on every DataLoader. Add `--seed` flag. |
| `requirements.txt` | Delete — `pyproject.toml` is the single source of truth. Add a lockfile (`uv lock` / `pip-compile`). **Done 2026-12-04:** `requirements.txt` deleted in Phase 2; `uv.lock` committed. |
| `generate_varied_systems.py:89` | Replace raw `np.savez` with `SimResult.save` so `G` is stored (fixes F23). |
| `scripts/fetch_*.py` | Add a `--offline`/cache path and document that they need network; they are currently un-runnable in a sandbox and undocumented. |
| `.github/workflows/` | Real CI: matrix Python 3.11/3.12/3.13 (all three are claimed in `pyproject.toml:38-40`), `pip install -e ".[dev]"`, `pytest`, `ruff check`, `mypy`, and a tiny end-to-end smoke run on 10 snapshots. |

**Done-check:** two consecutive `make reproduce` runs produce byte-identical metrics JSON; CI is green on 3.11/3.12/3.13; `pip install -e .` then `nbody-report` works from any directory.

---

### Phase 3 — Code quality and physics tests
**Goal:** the parts that are claimed to work are tested; the parts that don't work are deleted.
**Effort:** ~2 days. **Depends on:** Phase 2 (CI must exist to enforce).

| File | Task |
|---|---|
| `src/nbody_surrogate/{train,rollout,stability,viz}.py` | Delete (0 bytes, F27) or implement. Deleting is correct. |
| `src/nbody_surrogate/rollout_trainer.py` | Delete, or reimplement with an explicit signature (`model, loader, optimizer, max_epochs`) — currently 5 undefined names (F28). |
| `src/nbody_surrogate/noise_augmentation.py` | Add `import torch`; add a test; or delete. |
| `tests/test_model.py` | Currently empty. Write: forward-shape, permutation equivariance, mass-scaling sanity, `ResidualGNNSurrogate` requires `a_prior`. |
| new `tests/test_physics.py` | Invariants: (i) momentum conservation of the *data*; (ii) `compute_total_energy` matches an independent implementation; (iii) `velocity_verlet_step` on a Kepler two-body problem keeps energy bounded; (iv) `symplectic_rollout` drift < tolerance; (v) `compute_gravitational_accelerations` matches a brute-force reference on random input. |
| new `tests/test_dataset.py` | `G` propagation, normaliser round-trip (`denormalize(normalize(x)) == x`), chronological split has no overlap, graph feature shapes/values. |
| new `tests/test_rollout.py` | Rollout shape/length; energy curve finite; stability horizon monotone. |
| `src/nbody_surrogate/model.py:30,35`, `baseline.py:34,39` | Annotate the layer lists as `list[nn.Module]` (clears 4 mypy errors). |
| repo-wide | `ruff check --fix`, then resolve the remaining 26 by hand; add `.pre-commit-config.yaml`; raise coverage gate to ~70% on `src/`. |
| refactor | `rollout.py` is 630 lines mixing integral, energy, plotting, and CLI — split into `integrate.py` / `metrics.py` / `plots.py`. `dataset.py` (367 lines) — split normaliser out. |

**Done-check:** `pytest` covers `dataset`, `model`, `baseline`, `rollout`, and ≥5 physics invariants; `ruff check` and `mypy src` both clean; `pytest --cov` ≥ 70% on `src/`; no 0-byte or undefined-name module remains.

---

### Phase 4 — Documentation and packaging polish
**Goal:** a stranger can evaluate the project in ten minutes.
**Effort:** ~1 day. **Depends on:** Phases 0–1 (do not polish prose that is still wrong).

| File | Task |
|---|---|
| `README.md` | Restructure: Abstract (with the *measured* result) → Install → Quickstart (verified) → Reproduce results → Results (tables generated from `results/metrics.json`) → Limitations → Citation. Add a "What this is / is not" section stating that the labels are analytic. |
| `docs/index.html` | Fix the 2 missing images; declare it in the README. Or delete `docs/` — it currently duplicates a broken README. |
| new `CITATION.cff`, `CHANGELOG.md`, `CONTRIBUTING.md` | Add. Fill in the real author name in `pyproject.toml:15` and the citation. |
| `src/nbody_surrogate/py.typed` | Add; `[tool.setuptools.package-data]` to ship it. |
| `README.md:866-906` | Replace the "✅ everything complete" checklist with a status table that maps each phase to its reproducibility command and current verdict. |

**Done-check:** a reader with no context can, from the README alone, install, run one command, and see the same numbers as the tables; every image resolves on GitHub; `CITATION.cff` validates (`cffconvert`).

---

## 4. Open questions for the author

1. **Where did 17.4% come from?** The committed trajectory drifts 6.98e-11. Was this a histogram bin-edge artefact, an earlier run against a wrong `G`, or the hardcoded string that `evaluate_energy_conservation.py:6-11` says it replaced? This determines whether it is a bug or a fabrication. *Closed — see [docs/PROVENANCE.md](docs/PROVENANCE.md) §Q1: `git log -S` traces the figure to a table that attributed it to REBOUND, the ground-truth integrator, and then used it to soften the GNN's own 193% by comparison. It was a mis-computed metric of the wrong-`G` class, then misattributed; the correct value is 6.98e-11 and no published claim depends on it.*
2. **Which of your two "37%" numbers is authoritative?** README gives 4.45e-6 vs 7.07e-6 (37%). Measurement gives 22.6% with honest baselines and ~46,000× with the committed ones. Was any of these produced after the Sept-28 GNN retrain?
3. **Do the Phase 8–12 checkpoints predate or postdate the normalisation fix?** All four are dated Sep 23; the GNN is Sep 28; the baseline is Sep 20. If the advanced-phase models were trained pre-fix, their reported drift numbers (48.2%, 22.7%, <10%, 1.90e-7) are all in a different space than the current evaluation code assumes. *Investigated — see [docs/PROVENANCE.md](docs/PROVENANCE.md): none of the September checkpoints carries a provenance sidecar, so their normaliser cannot be verified at all, and the baseline sidecar describes a different file.*
4. **Was the residual model's near-zero correction observed, or inferred?** [residual_model.py:20-31](src/nbody_surrogate/residual_model.py:20) predicts `GNN ≈ 0`; did you measure the learned correction magnitude? If so, that is a genuinely interesting negative result and should be reported as such. *Investigated and answered — see [docs/PROVENANCE.md](docs/PROVENANCE.md): measured, the correction is not near zero, and it makes the prediction worse than the prior alone.*
5. **Is "28× better energy conservation" a transcription error?** It is not a small numerical drift — the ordering is reversed. Worth checking whether GNN and MLP columns were transposed in whichever run produced [README.md:29-33](README.md:29).
6. **What is the intended contribution of `src/nbody_surrogate/{train,rollout,stability,viz}.py`?** They are empty. Were they planned interfaces, or did content get lost in the `dd8b00c`/`413b1e4` history rewrites?
7. **Was the CML workflow ever intended to run the real model?** If it was a placeholder for a demo, that is recoverable by labelling it; as-is it publishes fabricated metrics under your name.
8. **Is Phase 11 meant to be complete?** `scripts/setup_real_systems.py` and `validate_real_systems.py` exist, but no real-system trajectory is committed and `data/simulated/` holds only the milestone file. Did the TRAPPIST-1 / Kepler-11 validation actually run? *Closed — see [docs/PROVENANCE.md](docs/PROVENANCE.md) §Q8: it ran, but through a pipeline that could not fail (no stored `G`, a hardcoded constant, an unconditional "ready for GNN training!" line, unseeded phases, one system under two spellings). Regenerated with a fixed seed and a recorded `G`, TRAPPIST-1 passes at 0.0935% drift over 2,000 steps and Kepler-11 at 0.0032%, against a threshold that can fail. The three trajectories still lacking `G` are reported `UNVERIFIED` rather than assumed. Phase 11 remains an integration check, not a result: no trained model is evaluated on them.*

---

## 5. Appendix — commands run and actual output

All commands run from the repo root unless noted. `PYTHONPATH=src` used because the package is not installed in the check environment (see F20).

### 5.1 Repository inventory
```
$ wc -l src/nbody_surrogate/*.py *.py | sort -n
       0 src/nbody_surrogate/rollout.py
       0 src/nbody_surrogate/stability.py
       0 src/nbody_surrogate/train.py
       0 src/nbody_surrogate/viz.py
       5 src/nbody_surrogate/noise_augmentation.py
      17 src/nbody_surrogate/rollout_trainer.py
      ...
    4661 total
$ wc -l tests/test_model.py
       0 tests/test_model.py
$ git rev-list --count HEAD
15
$ ls LICENSE*
(eval):8: no matches found: LICENSE*
```

### 5.2 Tests
```
$ python -m pytest -q
.....                                                                    [100%]
5 passed in 3.88s
```

### 5.3 Lint
```
$ ruff check . --statistics
9	I001 	[*] unsorted-imports
8	F821 	[ ] undefined-name
8	F401 	[-] unused-import
6	B905 	[ ] zip-without-explicit-strict
5	UP037	[*] quoted-annotation
3	F841 	[ ] unused-variable
2	UP045	[*] non-pep604-annotation-optional
2	B007 	[ ] unused-loop-control-variable
1	E731 	[ ] lambda-assignment
Found 44 errors.
```
```
$ ruff check . --select F821
F821 Undefined name `u`
  --> scripts/fetch_jpl_horizons.py:56:72
F821 Undefined name `torch`
 --> src/nbody_surrogate/noise_augmentation.py:3:45
F821 Undefined name `torch`
 --> src/nbody_surrogate/noise_augmentation.py:4:46
F821 Undefined name `max_epochs`
 --> src/nbody_surrogate/rollout_trainer.py:4:24
F821 Undefined name `compute_onestep_loss`
 --> src/nbody_surrogate/rollout_trainer.py:7:28
F821 Undefined name `batch_idx`
 --> src/nbody_surrogate/rollout_trainer.py:10:16
F821 Undefined name `compute_rollout_loss`
 --> src/nbody_surrogate/rollout_trainer.py:11:32
F821 Undefined name `optimizer`
 --> src/nbody_surrogate/rollout_trainer.py:17:13
```

### 5.4 Types
```
$ mypy src
src/nbody_surrogate/rollout_trainer.py:4: error: Name "max_epochs" is not defined  [name-defined]
src/nbody_surrogate/rollout_trainer.py:7: error: Name "compute_onestep_loss" is not defined  [name-defined]
src/nbody_surrogate/rollout_trainer.py:10: error: Name "batch_idx" is not defined  [name-defined]
src/nbody_surrogate/rollout_trainer.py:11: error: Name "compute_rollout_loss" is not defined  [name-defined]
src/nbody_surrogate/rollout_trainer.py:17: error: Name "optimizer" is not defined  [name-defined]
src/nbody_surrogate/noise_augmentation.py:3: error: Name "torch" is not defined  [name-defined]
src/nbody_surrogate/noise_augmentation.py:4: error: Name "torch" is not defined  [name-defined]
src/nbody_surrogate/model.py:30: error: Argument 1 to "append" of "list" has incompatible type "ReLU"; expected "Linear"  [arg-type]
src/nbody_surrogate/model.py:35: error: Argument 1 to "append" of "list" has incompatible type "ReLU"; expected "Linear"  [arg-type]
src/nbody_surrogate/dataset.py:36: error: Unused "type: ignore[assignment, misc]" comment  [unused-ignore]
src/nbody_surrogate/baseline.py:34: error: Argument 1 to "append" of "list" has incompatible type "ReLU"; expected "Linear"  [arg-type]
src/nbody_surrogate/baseline.py:39: error: Argument 1 to "append" of "list" has incompatible type "ReLU"; expected "Linear"  [arg-type]
Found 12 errors in 5 files (checked 16 source files)
```

### 5.5 Entry point without install (F20)
```
$ python evaluate_one_step.py
Traceback (most recent call last):
  File ".../evaluate_one_step.py", line 13, in <module>
    from nbody_surrogate.baseline import MLPBaseline
ModuleNotFoundError: No module named 'nbody_surrogate'
```

### 5.6 One-step evaluation — committed checkpoints
```
$ PYTHONPATH=src python evaluate_one_step.py
=================================================================
           ONE-STEP HEAD-TO-HEAD TEST EVALUATION
=================================================================
Metric               | MLP Baseline       | GNN Surrogate
-----------------------------------------------------------------
MSE Loss             | 0.49058864         | 0.00001064
MAE Loss             | 0.32100436         | 0.00216718
Max Error            | 2.18067050         | 0.01831794
Mean Rel. Error (%)  | 411.0498           | 8.0031
R² Score             | 0.258980           | 0.999984
=================================================================
```
(`FutureWarning: You are using torch.load with weights_only=False` also emitted at `evaluate_one_step.py:207,216`.)

### 5.7 One-step evaluation — retrained MLP
```
$ cd /tmp/nbody-retrain-FVwxio && PYTHONPATH=src python train_baseline.py
Epoch 10/100  | Train Loss: 0.000074 | Val Loss: 0.000074
...
Epoch 100/100 | Train Loss: 0.000055 | Val Loss: 0.000057
Best validation loss: 0.000014
Test Loss: 0.000055

$ PYTHONPATH=src python evaluate_one_step.py
Metric               | MLP Baseline       | GNN Surrogate
MSE Loss             | 0.00001374         | 0.00001064
MAE Loss             | 0.00288524         | 0.00216718
Max Error            | 0.01821931         | 0.01831794
Mean Rel. Error (%)  | 20.4275            | 8.0031
R² Score             | 0.999979           | 0.999984
```
→ GNN advantage: `1 − 1.064/1.374 = 22.6%`, not 37%.

### 5.8 Rollout — committed checkpoints
```
$ PYTHONPATH=src python rollout.py
Simulation Duration: 5.0 years (500 steps)
Timestep: 0.01 years

Metric                              | GNN             | MLP
----------------------------------------------------------------------
Final Mean Position Error (AU)      | 29.743411       | 9.179089
Time-Averaged Position Error (AU)   | 9.630022        | 4.350252
Final Energy Drift (%)              | 1218937.3947    | 256931.8231
REBOUND Energy Drift (%)            | 0.0000          |
```

### 5.9 Rollout — retrained MLP
```
$ cd /tmp/nbody-retrain-FVwxio && PYTHONPATH=src python rollout.py
Metric                              | GNN             | MLP
----------------------------------------------------------------------
Final Mean Position Error (AU)      | 29.743411       | 6.670489
Time-Averaged Position Error (AU)   | 9.630022        | 2.043830
Final Energy Drift (%)              | 1218937.3947    | 1199564.0781
REBOUND Energy Drift (%)            | 0.0000          |
```
→ GNN/MLP drift ratio **1.016** (GNN 1.6% worse). Claimed: 28× better.

### 5.10 Energy conservation
```
$ PYTHONPATH=src python evaluate_energy_conservation.py
============================================================
Energy Conservation Comparison
============================================================

REBOUND (Ground Truth):
  Energy drift over 501 steps: 0.000000%
  (should be ~machine precision -- WHFast is symplectic; a large
   number here would mean G is wrong again, not real drift)

Standard GNN:
  Energy drift: 1218937.39% (measured over a real 500-step rollout)

Hamiltonian NN:
  Energy drift: 10.68%
  Improvement over Standard GNN: 114121.9x

============================================================
Summary (all measured, not hardcoded):
  REBOUND         : 0.0000% drift
  Standard GNN    : 1218937.3947% drift
  Hamiltonian NN  : 10.6810% drift
============================================================
```

### 5.11 Stored trajectory energy drift
```
$ python -c "... np.load('data/simulated/milestone_trajectory.npz') ..."
energy max relative drift : 6.979179e-11
times[0]=0.0  times[1]=0.010005002501250625  times[-1]=20.0
masses  : [1.0e+00 3.0e-06 9.5e-04]
names   : ['star' 'planet_1' 'planet_2']
G       : 39.476926421373
```

### 5.12 Dataset reproducibility
```
$ PYTHONPATH=src python -c "compare run_milestone(20.0, 2000) against committed npz"
shape  pos      (2000, 3, 3) (2000, 3, 3)
times[1]        0.010005002501250625 0.010005002501250625
times[-1]       20.0 20.0
masses          [1.0e+00 3.0e-06 9.5e-04] [1.0e+00 3.0e-06 9.5e-04]
pos[0] equal?   True
pos[-1] equal?  True
max |dpos|      0.0
max |dvel|      0.0
```

Re-run under a different numpy build (Python 3.13.13, numpy 2.5.5, installed wheel, versus
the above on Python 3.11 / numpy 2.4.6 via `PYTHONPATH=src`): `max |Δpos| = 3.5396e-12` AU,
`max |Δvel| = 2.2646e-11`, `max |ΔE| = 1.0061e-16`. So the pipeline is deterministic but
not bit-portable across library versions; agreement is to ~13 significant figures.

### 5.13 Temporal leakage in the split
```
$ python -c "replay random_split(1999, [0.7,0.15,0.15], seed=42)"
split sizes: train=1399 val=299 test=301
nearest-train-neighbour timestep gap for TEST samples:
  min=1  median=1  mean=1.063  max=2
  % of test samples within 2 timesteps of a TRAIN sample: 100.0%
  => median gap = 0.0100 years (dt_snapshot=0.010005 yr)
  test samples with gap<=2: 301 of 301
```

### 5.14 Parameter counts
```
$ PYTHONPATH=src python -c "count GNNSurrogate(...) params"
GNN params: 137731
checkpoint params: 137731
$ python -c "count checkpoint/baseline/best_model.pt params"
network.0.weight (128, 21)
network.0.bias (128,)
network.2.weight (128, 128)
network.2.bias (128,)
network.4.weight (9, 128)
network.4.bias (9,)
total params: 20489
```

### 5.15 Generalization
```
$ PYTHONPATH=src python generate_varied_systems.py
1. 4-body system (3 planets)...   ✅ Saved test_4body
2. M-dwarf system (0.3 Msun)...   ✅ Saved test_mdwarf
3. Eccentric system (e > 0.3)...  ✅ Saved test_eccentric

$ PYTHONPATH=src python evaluate_generalization.py
Baseline (3-body milestone system):
  MSE: 1.007420e-05

4-body system:
WARNING: data/simulated/test_4body_trajectory.npz has no stored G (saved before this fix).
 Falling back to G=39.478418 (REBOUND's yr/AU/Msun value). If this trajectory used different
 units, this is WRONG -- regenerate it with the current sim.py.
  MSE: 6.699182e-01
  vs Baseline: 66498.39×

M-dwarf system:
  MSE: 5.749178e+02
  vs Baseline: 57068318.34×

Eccentric orbits:
  MSE: 2.594063e-01
  vs Baseline: 25749.57×
```

### 5.16 README quick-start
```
$ PYTHONPATH=src python -c "run_simulation(*milestone_system(), 'data/.../milestone_trajectory.npz')"
signature: (bodies: 'list[BodySpec]', t_max: 'float', n_snapshots: 'int', seed: 'int | None' = None) -> 'SimResult'
milestone_system() returns: list
RESULT: TypeError -> run_simulation() missing 1 required positional argument: 'n_snapshots'
```

### 5.17 Clean install and import (Python 3.13.13)
```
$ python3 -m venv /tmp/nbody-audit-venv
$ /tmp/nbody-audit-venv/bin/python -m pip install -e ".[dev]"
Successfully built Learned-nbody-surrogate
Successfully installed Learned-nbody-surrogate-0.1.0

$ cd /tmp && /tmp/nbody-audit-venv/bin/python -c "import nbody_surrogate; ..."
import OK, version 0.1.0
N bodies: 3
```
Resolved versions: torch 2.15.0, torch-geometric 2.8.1, rebound 4.6.0, numpy 2.5.5, matplotlib 3.11.2, pytest 8.4.2, ruff 0.17.6, mypy 1.20.2, streamlit 1.68.0 — all inside the `pyproject.toml` ranges. (One transient failure occurred first: `error: incomplete-download` for `pandas-2.3.3` from `files.pythonhosted.org`; a retry with `--resume-retries 30` succeeded. Network, not packaging.)

### 5.18 README code fences
```
$ grep -n '^```' README.md
72:```
74:```
212:```text
```
No closing fence after line 212 → lines 213–969 (757 of 969, 78.0%) render as one code block.

### 5.19 Artifact tracking
```
$ git ls-files | grep -E "\.(npz|pt|pth)$"
checkpoints/gnn/best_model.pt
checkpoints/gnn/normalizer.npz
data/simulated/milestone_trajectory.npz

$ find checkpoints results -type f | wc -l   # on disk, mostly untracked
17
```
Artifact mtimes (chronology behind F17):
```
Sep 20 23:31  checkpoints/baseline/best_model.pt
Sep 23 16:24  checkpoints/residual_gnn/best_model.pt
Sep 23 16:25  checkpoints/{hnn,attention_gnn,rollout_gnn}/best_model.pt
Sep 28 05:53  checkpoints/gnn/best_model.pt        <-- GNN retrained last
Sep 28 05:53  checkpoints/gnn/normalizer.npz
```

### 5.20 CI workflow (verbatim excerpt)
```yaml
- name: Run Pipeline Engine and Generate Evaluation Metrics
  run: |
    python -c "
    import matplotlib.pyplot as plt
    import numpy as np
    epochs = np.arange(1, 11)
    loss = 1 / (epochs ** 1.5)
    plt.figure()
    plt.plot(epochs, loss, label='Surrogate Val Loss', color='blue', marker='o')
    ...
    plt.savefig('performance_plot.png')
    "
    echo "## N-Body Model Evaluation Summary" > report.md
    echo "Validated System Loss Score: **0.03142**" >> report.md
    cml-publish performance_plot.png --md >> report.md
```
No `pytest`, `ruff`, `mypy`, or project install anywhere in the workflow.

---

## 6. What to keep

Because a remediation plan that reads as "rewrite everything" is not useful:

- `src/nbody_surrogate/sim.py` — correct REBOUND configuration (`whfast`, `sim.dt = 0.005`, real `G` read from `sim.G`, `move_to_com`), `SimResult.save` stores `G`, `relative_energy_error` exists. Keep as-is.
- `tests/test_sim.py` — 5 meaningful tests including Kepler's third law and a centre-of-mass check. Extend, don't replace.
- `src/nbody_surrogate/dataset.py` — the `G`-is-required design (no silent default) and the lazy torch import are both good engineering. The docstrings accurately describe the bugs that were fixed.
- `src/nbody_surrogate/symplectic_integrator.py` — clean, correct velocity-Verlet for the batched case; `symplectic_rollout` is the right tool for the HNN comparison (F16).
- `evaluate_energy_conservation.py` / `evaluate_stability.py` — both already refuse to print fabricated numbers when a checkpoint is missing, and both say so in their module docstrings. The instinct is right; only the numbers they are compared against are wrong.
- `docs/index.html`, `docs/roadmap.svg`, `app.py` — real work, just undocumented and unlinked from the README.
