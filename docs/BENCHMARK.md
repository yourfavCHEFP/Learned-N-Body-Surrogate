# Benchmark: surrogates versus numerical integration

Reproduce with:

```
python scripts/benchmark.py --starts 12 --steps 100
```

Velocity-Verlet integrates the same Newtonian force law that generated the labels, so
it is the reference the learned models are measured against, not a competitor. All
methods start from identical held-out states, with identical `dt` and identical
horizon; the errors are RMS position error over the rollout, as a fraction of the
system size at the start state.

## Rollout RMS error over 12 start states, 100 steps

| method | mean | sd | 95% CI | median | one-step MSE |
| --- | --- | --- | --- | --- | --- |
| velocity-verlet | 0.126% | 0.005% | 0.003% | 0.126% | -- |
| gnn | 1.918% | 0.938% | 0.596% | 1.715% | 4.2e-05 |
| mlp | 1.659% | 0.217% | 0.138% | 1.660% | 2.1e-01 |

Paired per-start differences:

| comparison | mean difference | 95% CI | better in |
| --- | --- | --- | --- |
| gnn − mlp | +0.259% | ±0.498% | 4 / 12 starts |
| gnn − velocity-verlet | +1.792% | ±0.593% | 0 / 12 starts |
| mlp − velocity-verlet | +1.533% | ±0.135% | 0 / 12 starts |

## What this changes

A single rollout from the first held-out state puts the GNN at 0.83% against the MLP's
1.47%, which reads as the GNN being roughly twice as good. Over twelve start states that
ordering does not survive: the paired difference is **+0.26% with a confidence interval
of ±0.50%**, which spans zero, and the GNN is better in only 4 of 12 starts. The GNN's
spread is also four times the MLP's (sd 0.94% against 0.22%), so its accuracy depends
heavily on where in the orbit it starts.

The honest summary is that **the two learned models are statistically indistinguishable
on this benchmark, with the GNN the more erratic of the two** — not that the GNN is
better. The single-start figure in the Phase 6 notes was one draw.

Against the integrator there is no ambiguity in either direction: **neither learned
model is better in any of the twelve starts**, and the integrator is two orders of
magnitude cheaper per rollout.

## Hybrid: how much of the prior can the surrogate replace?

Command: `python scripts/benchmark.py --alphas 0,0.25,0.5,0.75,1 --starts 12`

The integrator and the surrogate are blended inside one velocity-Verlet loop,
`a = a_prior + alpha * (a_model - a_prior)`, so `alpha = 0` is exactly velocity-Verlet and
`alpha = 1` is the pure surrogate. This asks whether there is a trust-region weight where
the combination beats both endpoints.

| alpha | mean rollout RMS | sd | 95% CI |
| --- | --- | --- | --- |
| 0 | 0.126% | 0.005% | 0.003% |
| 0.25 | 1.170% | 0.346% | 0.220% |
| 0.50 | 1.658% | 0.645% | 0.410% |
| 0.75 | 1.831% | 0.844% | 0.536% |
| 1 | 1.918% | 0.938% | 0.596% |

There is no sweet spot. The error rises monotonically with alpha, and **most of the damage
happens in the first quarter**: going from `alpha = 0` to `alpha = 0.25` multiplies the
error by roughly nine, while the remaining three quarters of the way to a pure surrogate
adds only about 64% more. The surrogate's error is not confined to a small, separable
correction that could be dialled down — replacing even a quarter of an exact acceleration
budget with the model gives up most of the integrator's accuracy.

This is the expected outcome when the analytical prior is already the label: there is
nothing for the model to improve and everything for it to break. The sweep makes the size
of that effect explicit rather than leaving it as an assertion, and it is the measurement
that should gate any future attempt to put this model inside an integrator on data where
the prior is only approximate.

## When the prior is wrong: does the surrogate earn its place?

Every comparison above is circular. The labels are closed-form Newtonian
accelerations, so the "surrogate" is fitting a formula we already hold exactly — it
can only ever approximate the prior and can never surpass it. That is why the model
loses everywhere, and it is not evidence about surrogates in general.

`scripts/perturbed_regime.py` breaks the circularity. The ground truth is integrated
under a force law the prior does not contain: inverse-square raised to exponent
`3 + delta`. The prior stays plain Newtonian, so it now has a real, measurable
deficit. Delta sets how much physics the prior is missing.

Command: `python scripts/perturbed_regime.py --delta <d> --epochs 200 --steps 2000`
(2000-step truth, 100-step rollouts, 12 held-out starts, fresh GNN trained per run).

| delta | prior one-step MSE | surrogate one-step MSE | prior rollout | surrogate rollout | hybrid a=0.5 | surrogate better than prior |
| --- | --- | --- | --- | --- | --- | --- |
| 0 | 0 | 1.6e-05 | 0.0000% | 2.07% | 1.14% | 0/12 |
| 0.01 | 2.1e-07 | 7.0e-05 | 0.108% | 1.11% | 1.20% | 0/12 |
| 0.05 | 4.4e-06 | 1.6e-03 | 0.489% | 13.4% | 4.89% | 0/12 |
| 0.10 | 2.2e-05 | 1.4e-01 | 1.100% | 76.4% | 39.0% | 0/12 |

One-step MSE is in normalised units, rollout error in percent of system size.

**The surrogate loses at every perturbation strength, and the two reasons are
different:**

- **Small delta is blocked by the model's own floor.** At `delta = 0.01` the prior is
  wrong by `2.1e-07` — less than the model's error on the *exact* law (`1.6e-05`,
  itself comparable to the benchmark's `4.2e-05`). The model cannot represent gravity
  more precisely than its own approximation error, so as long as the missing physics
  sits below that floor, adding the model only adds error. The hybrid roughly
  reproduces the surrogate's error rather than the prior's, which is what an additive
  error term looks like.
- **Large delta is blocked by a failure to learn.** The model's own error grows
  faster than the prior's deficit: `7.0e-05` → `1.6e-03` → `1.4e-01` as delta goes
  `0.01` → `0.05` → `0.10`. It never catches up, so there is no window where it
  helps. The `delta = 0` control is what makes this readable: the same architecture,
  hyperparameters and data volume fit the Newtonian law to `1.6e-05`, so the failure
  above is a failure to learn *this* law rather than a broken training run.

The crossover the hybrid idea depends on — model error below prior error — does not
occur anywhere in this sweep. A learned term would have to be accurate to roughly
`1e-05` normalised against a law it has never seen, which this architecture does not
achieve.

**Caveats.** One force-law family (exponent only), one system, one seed per run, no
hyperparameter search beyond 200 epochs. The planar-axis degeneracy noted below had to
be floored inside this script, because dividing a near-zero axis by the eps the
normaliser uses turns floating-point residue into the dominant loss term; that floor is
local to this experiment and does not affect the checkpoint the benchmark uses. A
negative result here constrains this model family, not surrogates as a field.

## Was that failure representational or learned?

The perturbed sweep above leaves one question open. A four-column edge is
`[dx, dy, dz, r]`, and the missing term is proportional to `r**(-delta)`. Extracting a
negative power from a raw coordinate is not something a small MLP does easily, so the
`delta = 0.10` collapse might be a limit of the *input encoding* rather than of the
model or the training budget.

`dataset.build_edge_features` now supports a second layout, `geometry+pair`, which
appends three dimensionless columns per edge: `log10(r / scale)`, the normalised log
mass of the source body, and `log10(G m_source / r**2 / acc_scale)`. Under any radial
power law the true pair term is the Newtonian one times `r**(-delta)`, so it is
*linear* in the log-radius column — one linear map away instead of a power to be
discovered. Default stays `geometry`, so every existing checkpoint is unaffected.

Command: `python scripts/perturbed_regime.py --delta <d> --epochs 200 --steps 2000
--edge-features {geometry,geometry+pair}` — identical budget on both sides, fresh GNN
per run, same 12 held-out starts. Raw numbers in `results/phase12/*.json`.

| delta | edges | prior one-step MSE | surrogate one-step MSE | prior rollout | surrogate rollout | hybrid a=0.5 | surrogate better |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | geometry | 0 | 1.6e-05 | 0.0000% | 2.07% | 1.14% | 0/12 |
| 0 | geometry+pair | 0 | 1.1e-05 | 0.0000% | 3.86% | 2.80% | 0/12 |
| 0.01 | geometry | 2.1e-07 | 7.0e-05 | 0.108% | 1.11% | 1.20% | 0/12 |
| 0.01 | geometry+pair | 2.1e-07 | 5.8e-05 | 0.108% | 3.67% | 2.56% | 0/12 |
| 0.02 | geometry | 7.6e-07 | 2.6e-04 | 0.199% | 3.64% | 1.80% | 0/12 |
| 0.02 | geometry+pair | 7.6e-07 | 2.8e-04 | 0.199% | 3.02% | 2.46% | 0/12 |
| 0.03 | geometry | 1.6e-06 | 5.1e-04 | 0.285% | 2.24% | 1.79% | 0/12 |
| 0.03 | geometry+pair | 1.6e-06 | 6.5e-04 | 0.285% | 3.95% | 3.15% | 0/12 |
| 0.05 | geometry | 4.4e-06 | 1.6e-03 | 0.489% | 13.4% | 4.89% | 0/12 |
| 0.05 | geometry+pair | 4.4e-06 | 1.9e-03 | 0.489% | 2.32% | 1.50% | 0/12 |
| 0.07 | geometry | 1.1e-05 | 2.1e-03 | 0.834% | 5.00% | 4.03% | 0/12 |
| 0.07 | geometry+pair | 1.1e-05 | 2.7e-03 | 0.834% | 4.75% | 3.18% | 0/12 |
| 0.10 | geometry | 2.2e-05 | 1.4e-01 | 1.100% | 76.4% | 39.0% | 0/12 |
| 0.10 | geometry+pair | 2.2e-05 | 2.1e-04 | 1.100% | 4.34% | 3.37% | 0/12 |
| 0.15 | geometry | 7.1e-06 | 1.2e-01 | 0.257% | 20.9% | 16.2% | 0/12 |
| 0.15 | geometry+pair | 7.1e-06 | 3.5e-03 | 0.257% | 4.63% | 2.99% | 0/12 |
| 0.20 | geometry | 7.3e-06 | 3.5e-01 | 0.145% | 24.1% | 12.4% | 0/12 |
| 0.20 | geometry+pair | 7.3e-06 | 3.8e-03 | 0.145% | 5.08% | 2.85% | 0/12 |

**The catastrophic case was representational, and that is all that is settled.**

- At `delta = 0.10` the richer edges cut rollout error from `76.4%` to `4.34%` (17.6×)
  and one-step MSE from `1.4e-01` to `2.1e-04` (660×). A layout that makes the missing
  term linear removes the blow-up entirely, which locates the original failure in the
  encoding, not in the optimizer. The same holds at `0.15` and `0.20`, where the
  original layout stays at `21%`/`24%` and the richer one at `4.6%`/`5.1%`.
- It is still not enough to beat the prior. The prior wins in `12/12` starts at all
  eight deltas in both layouts. Nowhere in `0 <= delta <= 0.20` does the crossover the
  hybrid depends on appear: the surrogate's one-step MSE is 10× to 500× the prior's
  deficit throughout, so there is no perturbation strength at which adding a learned
  term helps.
- The richer edges are not free: at `delta = 0` they make the rollout *worse*
  (`2.07%` → `3.86%`) while slightly improving one-step accuracy. Extra columns change
  what compounds over 100 steps, and a wider input is not a uniform upgrade.
- The prior's own deficit is not monotonic in delta (`2.2e-05` at `0.10` but `7.1e-06`
  at `0.15`), because the perturbed law changes the trajectory's size and speed, and
  the normaliser is refit per run. Cross-delta comparisons of the percentages are
  therefore not apples-to-apples; the within-delta, prior-versus-model comparison is.

So the honest summary is narrower than "richer features help": they fix the regime
where the model had no way to represent the answer at all, and they leave the regime
where it must *out-fit a correct prior* exactly where it was.

## One scalar beats the network

Every measurement above compares two *fixed* force laws: the Newtonian prior and a
learned surrogate. The prior wins everywhere, and Phase 12 showed the remaining gap is
a model-form gap, not a representational one — a layout that made the missing term
linear removed the blow-up and still did not cross over.

That suggests a control. Instead of asking a network to discover the law, fit the one
number that parameterises it. `scripts/learn_the_exponent.py` takes the perturbed
system's accelerations, optimises a single scalar `delta` by LBFGS in float64 so that
`|a| ∝ r^-(3+delta)` reproduces them, and then rolls the fitted law out exactly as the
prior is rolled out. Nothing else changes: same starts, same integrator, same metric.

| delta | exponent error | prior rollout | fitted rollout | prior 1-step MSE | fitted 1-step MSE | fitted wins |
|---|---|---|---|---|---|---|
| 0.01 | 2.63e-07 | 0.107782% | 2.81e-06% | 5.418e-05 | 3.70e-14 | 12/12 |
| 0.02 | 5.45e-07 | 0.199160% | 5.33e-06% | 1.964e-04 | 1.41e-13 | 12/12 |
| 0.05 | 1.52e-06 | 0.488833% | 1.43e-05% | 1.144e-03 | 9.77e-13 | 12/12 |
| 0.10 | 3.65e-06 | 1.100280% | 3.70e-05% | 5.606e-03 | 6.40e-12 | 12/12 |
| 0.20 | 9.29e-06 | 0.144773% | 6.99e-06% | 1.889e-03 | 3.74e-12 | 12/12 |

One scalar, recovered to ~1e-7 relative accuracy in ~5 seconds total, beats the prior
in `12/12` starts at every perturbation strength tested — the first positive result in
this repository.

**What this does and does not show.** It is not a correction you can deploy, and it is
not evidence that a scalar beats a network in general. The fit is handed the correct
functional family: the truth *is* a one-parameter perturbation of Newtonian gravity, so
the fit's job is to find a label that was generated by exactly that parameter. Success
here is a statement about the hypothesis class, not about learning.

What it does establish is diagnostic. The prior's deficit at `delta = 0.10` is
`1.1%`; a single fitted number takes it to `3.7e-05%`. The information needed to beat
the prior is present in the data, is tiny, and is not a capacity problem — so the GNN's
failure (and the MLP's, and the residual model's) is an inductive-bias failure. These
architectures are given every opportunity and do not converge on a law that one
LBFGS step recovers. That is consistent with the Phase 12 finding that the missing
term had to be made *linear in the input* before the model could represent it at all,
and it argues that further scaling of the same models is the wrong direction.

The GNN's numbers in this section are quoted from `results/phase12/`; nothing here
retrains it. The comparison is between two closed-form laws that happen to be evaluated
by the same rollout harness.

## Putting the exponent inside the model

The Phase 13 fit is handed the whole training split; a surrogate has to produce
an exponent from one snapshot. `PowerLawSurrogate` does the second thing: a
graph backbone reads the state, pools to a single scalar, and the power law is
then applied exactly at that scalar. Its hypothesis class is the constrained one
of Phase 13, but the parameter is inferred per state rather than fitted offline.

| delta | fitted | learned | learned sd | prior rollout | fitted rollout | learned rollout | learned wins |
|---|---|---|---|---|---|---|---|
| 0.01 | 0.010000 | 0.010000 | 4.7e-07 | 0.1078% | 2.81e-06% | 4.87e-06% | 12/12 |
| 0.05 | 0.049998 | 0.050001 | 2.8e-07 | 0.4888% | 1.43e-05% | 8.15e-06% | 12/12 |
| 0.10 | 0.099996 | 0.099999 | 2.8e-07 | 1.1003% | 3.70e-05% | 1.24e-05% | 12/12 |
| 0.20 | 0.199991 | 0.200011 | 2.5e-06 | 0.1448% | 6.99e-06% | 7.48e-06% | 12/12 |

Forty epochs, ten seconds per perturbation strength. The head also recovers the
exponent when it does not start near it: initialised at `-0.10` for a truth of
`0.10` it lands on `0.099982` (12/12 over the prior), and initialised at `0.25`
it lands on `0.100001` (12/12).

**The reading.** A generic graph network with the same backbone and the same
data loses to the prior at every one of these strengths; the same network,
constrained to emit one number instead of three accelerations per body, wins at
every one. The difference is not capacity or data — it is that the second model
cannot express a force law of the wrong shape. That is the inductive-bias
conclusion Phase 12 pointed at and Phase 13 supported, now demonstrated with the
network still in the loop.

**What it does not show.** Three things, and they bound the claim:

- The hypothesis class is correct by construction, and both `delta_init = 0` and
  the reachable interval `|delta| <= 0.25` encode prior knowledge that the truth
  is a small perturbation of Newtonian gravity. This is a diagnostic of what the
  architecture *can* learn, not a method for unknown physics.
- The learned exponent is essentially constant across held-out states (sd ~2e-7),
  which is correct here — the truth is constant — but means nothing in this table
  tests *per-state* inference. Whether the head tracks a state-dependent law is
  untested.
- It matches the Phase 13 fit rather than beating it on rollout
  (`1.24e-05%` against `3.70e-05%` at `delta = 0.10`, both at roundoff against
  the prior's `1.1%`). Nothing here suggests the network adds accuracy over the
  offline estimator; it shows it can reach the same answer from a single state.

## Does the exponent actually track? (Phase 15)

Phase 14 measured its model only against a truth whose exponent held still, so
its "one number, inferred per state" claim was untested — any constant fits a
constant. Three experiments here put a *moving* exponent underneath the model.
`scripts/varying_exponent.py` runs all three; the JSON for each is in
`results/phase15/`.

### A ramp: the head collapses to a constant

The truth's exponent rises linearly from `0.02` to `0.18` over the trajectory.
Everything else is as in Phase 14 (milestone system, 100-step rollouts, 12
starts).

| method | rollout RMS |
|---|---|
| Newtonian prior | 1.0736% |
| fitted scalar (one number for the whole split) | 0.6082% |
| learned (graph) | 0.5695% |
| oracle (the true time-varying law) | 0.0000% |

The model beats both the prior and the one-scalar fit in 12/12 starts — but it
does so with a *constant*. Its inferred exponent is `0.0725` at the first test
state and `0.0725` at the last, with a spread of `2.3e-07`; the truth was moving
through a range of `0.16`. Mean absolute tracking error is `9.6e-02`, comparable
to the size of the ramp itself. Training for 200 epochs instead of 60 changes
nothing: the metrics are byte-identical.

So the head converged to something very close to the *offline fitted scalar*
(`0.0666`) — the value that is optimal when you must pick one number and the
law moves underneath you. It found the average, not the trajectory.

### Per-body exponents on the milestone system: unidentifiable

One exponent per source body, `[0.22, 0.11, 0.0]`, with node mode trained
alongside graph mode.

| method | rollout RMS |
|---|---|
| Newtonian prior | 0.1385% |
| fitted scalar | 0.0001% |
| learned (graph) | 0.0001% |
| learned (node) | 0.0001% |

Both models converge to `0.22` for every body and match the oracle to roundoff.
The truth was `[0.22, 0.11, 0.0]`. This is not a model failure — it is
unidentifiability in the system: the milestone masses are `[1.0, 3e-06, 9.5e-04]`,
so the two bodies carrying the other exponents are effectively test particles,
and their exponents do not measurably change the dynamics. The data cannot
distinguish the two laws.

### Per-body exponents on a system where every body pulls

The milestone system cannot test per-body inference at all, so the script got a
second system: three equal-mass bodies on the figure-eight orbit (Chenciner &
Montgomery), scaled into this package's units. It is bound, strongly interacting,
and symmetric between the bodies. Truth is `[0.06, 0.03, 0.0]`; 8 starts, 10-step
rollouts over the bound window.

| method | rollout RMS |
|---|---|
| Newtonian prior | 0.6076% |
| fitted scalar | 0.4429% |
| learned (graph) | 0.4497% |
| learned (node) | 0.4498% |
| oracle | 0.0000% |

Now the perturbation is genuinely visible (prior error ~0.6%) and all three
learned/fitted methods beat the prior in 8/8 starts. But node mode is *identical*
to graph mode to four decimal places, and neither finds the per-body structure:
graph predicts `0.0154`, node predicts `0.0154` per body with a spread of
`1.8e-05`. The truth's mean per-body exponent is `0.03`. Both models found one
small number and kept it.

### The honest reading

Two things are now established that were not before:

- **The head does not infer per state.** On a moving exponent it outputs a
  constant, and that constant is very close to the offline fitted average. The
  Phase 14 description "predicts the exponent per state" is supported only in the
  degenerate sense that a constant is a function of the state.
- **Per-body exponents are unidentifiable on the milestone system**, and the
  equal-mass test that avoids that limit shows node mode collapsing to graph
  mode rather than using its extra freedom.

One thing is not established: the scripts test epoch count as the only lever.
No learning-rate search, no architecture change, no per-node normalisation was
tried, and the node head shares one MLP across bodies with no mechanism that
would push different bodies apart in the absence of a driving gradient
difference. "Does not track under this training setup" is the measured claim;
"cannot track" is not.

A dynamical explanation was the obvious one to reach for — that on a given
trajectory the exponent trades off against the masses and initial conditions, so
a constant explains the accelerations almost as well as the true varying law.
**That is measurably false, and it is worth saying so plainly.** Two direct
measurements:

- Fitting one scalar per snapshot to the truth's accelerations recovers the true
  exponent at *every* snapshot (at k = 0, 100, …, 2000 the best-fit `delta`
  equals the scheduled one to three decimals, with residual MSE `0`). A
  per-state exponent is perfectly identifiable from this data.
- In the model's own normalised MSE, the true per-state law scores `0.000e+00`
  and the best constant scores `3.170e-06`. A head that tracked would be
  strictly better than the one that collapses.

So the data is not the obstacle and the loss is not the obstacle. The obstacle is
in the model. Three further measurements locate it:

- **The head cannot represent the target even when handed it directly.** Taking
  the backbone's pre-computed embeddings and fitting only `delta_head` to the
  oracle per-state exponents, the loss plateaus at `2.133e-03` and the output is a
  constant with spread `0.0000` against a target spread of `0.0323`.
- **The head's input has no usable signal.** Over the whole trajectory the
  embedding varies by a median `1.09e-04` per column against a row norm of
  `0.577` — a ratio of `1.9e-04`. A least-squares regression of trajectory index
  on the embedding gives `R² = -1167`, i.e. far worse than predicting the mean.
- **The gradient agrees.** At the constant solution the bias gets `4.5e-05` while
  `delta_head`'s input weights get `2.3e-06`, falling to `6e-11` at the
  backbone — five orders of magnitude smaller. Widening the bound eightfold does
  not change the picture.

The cause is structural, not just optimisation. `delta_head` is a `Linear` on a
mean-pooled embedding that the message passing has compressed almost to a point.
It is the only route by which any state information could reach the exponent, so
once that signal is at `1e-04` there is nothing for the head to vary with, and the
bias is the only parameter that moves. The model cannot track a varying exponent
by construction, which also explains the flat `2.3e-07` spread Phase 14 reported
and read as a constant truth rather than as a crippled input path.

That this survives as a real result rather than a bug report is the point: the
Phase 14 conclusion — the architecture reaches the right answer on a constant law
and cannot do better than the offline estimator — stands, and now has a mechanism
attached to it.

## Does giving the exponent a route fix it? (Phase 16)

Phase 15 concluded the collapse was structural: `delta_head` saw only a mean-pooled
embedding, and that embedding carried no state. The obvious test of that conclusion
is to hand the head a route that does carry state — the raw node features and the
node encoder's output, prepended to the message-passed embedding
(`PowerLawSurrogate(head_skip=True)`), with the kernel, loss, split, seed, starts
and horizon unchanged.

`scripts/varying_exponent.py` now reports the inferred exponent over the held-out
states **and** over the training states separately. The split matters: Phase 15
reported only the held-out block, so a model that tracks in-sample and extrapolates
badly was indistinguishable from one that emits a constant.

### Ramp, `0.02 → 0.18`, milestone system, 60 epochs

| Arm | Rollout error | In-sample δ error | In-sample sd (target `3.31e-02`) | Held-out δ error | Held-out sd (target `6.60e-03`) |
|---|---|---|---|---|---|
| Newtonian prior | `1.0736%` | — | — | — | — |
| Fitted scalar (one number) | `0.6082%` | — | — | — | — |
| Plain wiring (Phases 14–15) | `0.5652%` | `2.88e-02` | `2.23e-06` | `9.56e-02` | `8.01e-07` |
| **Skip, jointly trained** | `0.8091%` | `3.28e-02` | `2.16e-02` | `1.32e-01` | `9.47e-03` |
| **Skip, backbone frozen** | `0.8867%` | `3.61e-02` | `2.91e-02` | `1.43e-01` | `4.42e-03` |

### Per-body, equal-mass figure-eight, truth `[0.06, 0.03, 0.0]`, node mode

| Arm | In-sample sd (target `2.45e-02`) | Held-out sd |
|---|---|---|
| Phase 15 (plain wiring) | `1.81e-05` | `1.81e-05` |
| Skip | `2.57e-03` | `1.40e-03` |

### The honest reading

The skip does exactly what it was meant to do to the *variance*: the exponent stops
being a constant and starts moving with the state — four orders of magnitude more
spread in-sample on the ramp, two orders brighter in node mode. Phase 15's
"no state-dependent route" claim is therefore too strong as written: the route was
absent, and supplying it is enough to make the head vary.

It is not enough to make the head *right*. In-sample tracking error does not improve
(`3.28e-02` against `2.88e-02`), held-out error roughly doubles (`1.32e-01` against
`9.56e-02`), and the rollout metric that this repository actually publishes gets
worse (`0.81%` against `0.57%`, still ahead of the fitted scalar but no longer by
much). Freezing the backbone — so the head trains alone on the same acceleration
loss, with the true exponent never shown to it — raises the spread further and does
not lower the error.

So the blocker is not routing alone. With a route present the head finds *a*
state-dependent exponent field, but not the true one: the objective is satisfied by a
field that is close on each state's accelerations without following the ramp. That
narrows Phase 15's mechanism from "the model cannot express it" to "the model can
express it and the training does not select the true field", which is a different
problem — a conditioning or identifiability problem in the loss.

This is why `head_skip` is off by default: it is a diagnostic arm, and on the
published rollout metric it is a regression. Enabling it is a one-argument change,
recorded here rather than adopted silently.

## Caveats

- One trajectory, one system (the synthetic milestone system). These are not results
  about N-body surrogates in general.
- Twelve starts, evenly spaced rather than randomly drawn, so the harness is
  deterministic — re-running it reproduces the table exactly rather than resampling it.
- The GNN's one-step MSE is roughly 5000× better than the MLP's, yet that buys nothing
  over the horizon. Per-step regression accuracy is not the binding constraint;
  accumulated autoregressive drift is.

## Does it generalise to systems it has never seen? (Phase 17)

Limitation 4 in `README.md` said cross-system generalisation was measured on five
hand-built systems under the old protocol. This section replaces that with a generated
distribution and a split the training loop cannot leak across.

Fifty systems are drawn from a seeded distribution — 2–4 planets, masses log-uniform in
`1e-6`–`1e-3` Msun, semi-major axes uniform in 0.4–5.5 AU and sorted, eccentricities
uniform to 0.4, random orbital phases — and integrated with REBOUND `whfast` for 600
steps at `dt = 0.01` yr. The split is **by system**: 30 train, 8 validation, 12 held out.
A held-out system contributes no timestep to training and no statistic to the
normaliser, which is fitted on training systems only.

Both models are ordinary one-step acceleration regressors on identical graphs, so the
only difference is whether message passing is available. Rollouts use the same
kick-drift-kick integrator for the prior and for both models, so the comparison is
internally consistent; the error is RMS position error after 60 steps (0.6 yr) relative
to the system's RMS radius at `t = 0`. The Newtonian prior is scored the same way and is
the number to beat.

| Arm | Model | One-step MSE (normalised) | Rollout @ 60 steps | Newtonian prior | Held-out systems beaten |
| --- | --- | ---: | ---: | ---: | ---: |
| 40 epochs | GNN | `1.73e-02` | `1.87e-01` | `1.71e-03` | 0 / 12 |
| 40 epochs | MLP | `8.00e-03` | `1.07e-01` | `1.71e-03` | 0 / 12 |
| 150 epochs | GNN | `2.44e-02` | `1.39e-01` | `1.71e-03` | 0 / 12 |
| 150 epochs | MLP | `5.66e-03` | `7.81e-02` | `1.71e-03` | 0 / 12 |

Runs: `results/phase17/generalisation.json` (40 epochs) and
`results/phase17/generalisation-long.json` (150). Reproduce with

```
python scripts/generalisation_systems.py --systems 50 --steps 600 --stride 2 --epochs 150
```

Three things follow, and only the first is comfortable.

**The answer to limitation 4 is no.** Neither model beats the Newtonian prior on a
single one of the twelve held-out systems, at either training budget. The gap is one to
two orders of magnitude in rollout error and roughly 3–14× in one-step error. Whatever
the models learn on 30 systems does not transfer to the other 12.

**The GNN's deficit is overfitting across systems, not architecture.** The table above
makes the GNN look strictly worse than the MLP, and that reading does not survive a
diagnosis (`results/phase17/diagnosis.json`). Two facts settle it.

First, it is overfitting in the system dimension. In the published 40-epoch arm the GNN
scores `1.07e-03` on its **training** systems — below the prior's own `1.71e-03` floor —
and `1.73e-02` on the held-out ones, a **23× gap**. It is fitting the 30 training systems'
configurations, not the law behind them, and the by-system split is what exposes that.

Second, the "degrades with training" appearance is a learning rate, not the model. At
`lr = 2e-3` the 150-epoch GNN reaches `4.13e-03` held-out one-step — *better* than the
MLP's best `5.66e-03`. At `lr = 1e-3` it reaches `2.44e-02`, at `5e-4` `8.82e-03`, and at
`4e-3` it diverges to `3.85e-01`. Correcting the rate reverses the one-step ranking; it
does not rescue the rollout, which stays at `1.01e-01` against the prior's `1.71e-03`.

Shrinking the model is not the fix either: `hidden = 16`, one message-passing layer lands
at `2.02e-02`, essentially unchanged from the full model's `1.73e-02`. So this is not
excess capacity that a smaller network would cure — the GNN is finding a shortcut in the
training systems' geometry that held-out systems do not share.

The lesson for the table above is that its MLP-over-GNN ordering at a single learning
rate is an artefact, and the honest statement is the weaker one: at the budgets tried, no
configuration of either model beats the prior on any held-out system.

**The prior sets an error floor that this dataset cannot push below.** The systems are
generated by exactly the law the prior encodes, so the prior's `1.71e-03` is integrator
mismatch (kick-drift-kick against `whfast`, plus the one-step central-difference label),
not physics it is missing. A learned model cannot beat that floor, only approach it. A
distribution generated under a law the prior cannot express is the experiment that would
make this comparison informative, and it is not this one.

### Metric note: a bug this phase found and fixed

The first version of the harness computed rollout error by subtracting the truth state
from the *whole* rolled history rather than from the state at the horizon. The arrays
broadcast, so the `t = 0` displacement — `0.04` AU, three orders of magnitude larger than
the drift — dominated the metric. Under that bug the prior scored `2.62e-01` on held-out
systems and both models looked statistically indistinguishable from it. With the index
fixed the prior scores `1.71e-03` and the models are clearly worse. Any earlier
comparison in this repository that found learned rollout "about as good as the prior"
should be re-read with that failure mode in mind.

### Caveats

- One seed, one distribution family. The distribution is wide but it is still one
  generator; nothing here says how these models behave on a resonance chain, a
  hierarchical triple, or a system with a gas disc.
- Twelve held-out systems is enough to say "never better" and not enough to estimate a
  tail. No error bars are claimed.
- The 40- and 150-epoch arms differ only in training budget; neither was tuned, and the
  choice of `hidden_dim = 64` and three message-passing layers is inherited from the
  milestone configuration rather than selected on this dataset.
- The diagnosis in `results/phase17/diagnosis.json` is a single seed and a post-hoc
  sweep, not a tuning protocol. It is strong enough to withdraw the MLP-over-GNN claim;
  it is not strong enough to assert the reverse one. A seeded sweep is the honest way to
  settle the ranking, and it has not been run.

## What happens when the prior is the wrong law? (Phase 18)

Limitation 1 in `README.md` said the analytic prior equals the target on this dataset, so
a residual model has nothing to learn, and that supplying a target the prior cannot
express was still open. This section supplies one.

The same fifty systems are integrated under a **soft-Yukawa** pair law,

    a_i = -G Σ_j m_j (r_ij / |r_ij|) e^(-|r_ij|/λ) / (|r_ij|² + ε²)^(3/2)

with `λ = ∞` and softening length `ε` as the control knob. At `ε = 0` the expression is
algebraically the Newtonian law and the dataset is Phase 17 again; as `ε` grows the true
force departs from what the prior can express. Misspecification is measured as the RMS
relative difference between the perturbed and Newtonian accelerations over the whole
training set: **23%** at `ε = 0.5` and **63%** at `ε = 1.0`. The prior, the residual GNN
and a plain GNN see identical graphs, identical labels (the true, perturbed acceleration)
and identical splits; the only difference is whether the prior is added as a backbone.

The residual arm is only a residual arm if `a_prior` is the *formula* rather than a copy
of the label. It was a copy until this phase, which is invisible on Newtonian data and
degenerate here: `a_prior == y` leaves a residual model nothing to correct by
construction. `trajectory_to_graphs` now recomputes the prior from the states, and
`tests/test_perturbed_law.py` pins the distinction.

| `ε` | Prior misspec. | Arm | One-step MSE | × prior | Rollout @ 60 steps | Prior rollout | Systems beaten |
| ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 0 (control) | `9e-17` | prior | `0.00e+00` | 1.00 | `5.37e-17` | — | — |
| 0 (control) | `9e-17` | residual | `6.18e-12` | n/a | `3.61e-06` | `5.37e-17` | 0 / 12 |
| 0 (control) | `9e-17` | plain | `4.61e-03` | n/a | `8.44e-02` | `5.37e-17` | 0 / 12 |
| 0.5 | 23% | prior | `1.16e-01` | 1.00 | `1.57e-01` | — | — |
| 0.5 | 23% | residual | `5.94e-02` | 0.51 | `1.10e-01` | `1.57e-01` | 10 / 12 |
| 0.5 | 23% | plain | `3.36e-04` | 0.003 | `7.25e-03` | `1.57e-01` | 10 / 12 |
| 1.0 | 63% | prior | `5.82e-01` | 1.00 | `3.12e-01` | — | — |
| 1.0 | 63% | residual | `5.08e-01` | 0.87 | `2.78e-01` | `3.12e-01` | 8 / 12 |
| 1.0 | 63% | plain | `1.91e-04` | 0.0003 | `2.01e-03` | `3.12e-01` | 12 / 12 |

Runs: `results/phase18/eps000.json` (control), `eps050.json` and `eps100.json`. Reproduce
with

```
python scripts/misspecified_prior.py --epsilon 0.5 --json results/phase18/eps050.json
```

**The `ε = 0` row is the control and it earns its place.** With `λ = ∞` and no softening,
the generated truth is Newtonian to machine precision (`9e-17` relative deviation), so the
prior is exact and no model can beat it — and none does, on any of the 12 systems. Two
things follow that no amount of prose could establish on its own. The perturbed-law
integrator and the dataset are consistent, because an exact prior means the labels and the
formula agree to `1e-16`; and the residual architecture does not vandalise a correct prior,
since the residual arm stays within `6e-12` one-step and `3.6e-06` rollout of an answer it
cannot improve on. Phase 17's "nothing beats the prior" is therefore a property of the data
and the models, not of this harness.

**The residual model does learn, and it learns the wrong thing.** At `ε = 0.5` it beats
the prior on 10 of 12 held-out systems and halves its one-step error — the first arm in
this repository to beat the Newtonian prior anywhere. But it recovers only **46%** of the
available correction energy, and at `ε = 1.0`, where three times as much correction is
needed, it recovers **4%**. The harder the prior is wrong, the less of the error the
residual learns to absorb.

**A model with no prior at all simply wins.** The plain GNN, trained identically,
reaches `3.36e-04` one-step at `ε = 0.5` — two orders of magnitude below the residual arm
and 340× below the prior. It is not correcting anything; it has learned the perturbed law
from 30 systems outright, and on the held-out 12 it is within a factor of 10 of the
prior's performance on Newtonian data in Phase 17 (`1.71e-03`).

**What that says about the backbone.** A residual connection is a strong prior on *where
the function lives*. When the provided law is right, that prior is worth everything — no
learned model in Phases 1–17 came close to it, and the control row above shows the
residual arm preserving it. When the provided law is wrong by 23%, the backbone drags a
competent function approximator down by two orders of magnitude relative to the same
architecture with the backbone removed. Providing a near-miss prior is worse than
providing none.

The one thing the residual arm does better than the plain net is not accuracy but
interpretation: its prediction decomposes into "the prior I was given" plus "a correction
of magnitude X". At `ε = 0.5` the correction it emits carries 46% of the energy the
correction actually needs (`residual_fraction` in the run file) and it improves on the
prior in the right direction on 10 of 12 systems. It is an honest residual model that has
learned less than half the physics — a more useful failure than a black box that is 340×
better and says nothing about why.

That is a negative result for the "residual-on-analytic-prior" design as a route to
unmodelled physics, and it closes limitation 1 with a measurement rather than a caveat:
the architecture meant to capture REBOUNDx and GR corrections is, on this evidence, the
thing preventing the model from capturing them.

### Is the residual arm badly tuned, or just wrong? A sweep

The number above — 46% of the correction, two orders of magnitude behind the plain arm —
was measured at `residual_scale = 1.0` and `lr = 1e-3`, i.e. the configuration that
suited the *plain* model. A residual net forced to start from a wrong prior plausibly
needs a different schedule, and one cell cannot tell "wrong design" from "wrong knob".
`scripts/sweep_misspecified_prior.py` sweeps the residual arm over
`lr ∈ {1e-3, 2e-3, 5e-3}` × `residual_scale ∈ {1, 0.1, 0.01}` at `ε = 0.5`, and trains
plain arms at the same three learning rates for comparison. Same systems, same split,
same seed, same 60 epochs.

| `lr` | `scale` | Arm | One-step MSE | Rollout @ 60 steps | Systems beaten | Correction recovered |
| ---: | ---: | --- | ---: | ---: | ---: | ---: |
| — | — | prior | `1.16e-01` | `1.57e-01` | — | — |
| 1e-3 | 1.0 | residual | **`1.10e-02`** | **`3.27e-02`** | 10 / 12 | 113% |
| 1e-3 | 0.1 | residual | `6.06e-02` | `1.31e-01` | 6 / 12 | 72% |
| 1e-3 | 0.01 | residual | `6.04e-02` | `2.41e-01` | 8 / 12 | 62% |
| 2e-3 | 1.0 | residual | `8.93e-02` | `1.33e-01` | 8 / 12 | 10% |
| 2e-3 | 0.1 | residual | `9.31e-02` | `1.47e-01` | 8 / 12 | 84% |
| 2e-3 | 0.01 | residual | `9.95e-02` | `1.34e-01` | 7 / 12 | 9% |
| 5e-3 | any | residual | `≥1.11e-01` | `≥1.47e-01` | ≤6 / 12 | ≤3% |
| 1e-3 | — | plain | `2.94e-04` | `7.19e-03` | 11 / 12 | — |
| 2e-3 | — | plain | `7.36e-04` | `8.64e-03` | 11 / 12 | — |
| 5e-3 | — | plain | `4.19e-03` | `2.48e-02` | 9 / 12 | — |

Run: `results/phase18/sweep-eps050.json`.

**The sweep found a configuration 5.4× better than the one this phase shipped.** At
`lr = 1e-3, scale = 1.0` the residual arm reaches `1.10e-02` one-step and `3.27e-02`
rollout — not `5.94e-02` / `1.10e-01` as in the table above, on the same data, split and
seed. The two configurations differ in nothing visible: both are `residual_scale = 1.0`
and both have `lr` at its default. The difference is the *seed passed to `train_gnn`*,
which this script re-applies before each `fit` and the main script applies once for both
arms. That is a reproducibility bug worth its own paragraph below, and it means the
published Phase 18 residual numbers are one unseeded draw rather than a protocol result.

**Even corrected, the ordering is the same and the margin is large.** The tuned residual
arm still recovers ~100% of the correction energy and still loses to the plain GNN by
37× one-step and 4.5× rollout. Tuning closes the *interpretability* gap (the residual
model now genuinely learns the perturbed law, rather than leaking prior into its output)
and leaves the *accuracy* ranking untouched.

**The sweep also shows the residual arm is fragile in a way the plain arm is not.** It
has a sharp optimum at `lr = 1e-3`, `scale = 1.0`: every other cell is 5–10× worse, and
`lr = 5e-3` collapses to the prior (0.3–3% correction recovered). The plain arm degrades
smoothly across a 5× learning-rate range (`2.9e-04` → `4.2e-03`) and beats the prior in
every cell. A backbone that must be tuned to a narrow optimum is a worse default than one
that does not, and only one seed per cell was run — the "optimum" may itself be a lucky
draw.

### The unseeded-comparison bug this sweep found

`scripts/misspecified_prior.py` calls `set_seed(args.seed)` once before building both
models, then trains the residual arm and the plain arm in sequence. `train_gnn` reseeds
internally at its own start, so the two arms do get the same initialisation and shuffling,
and the comparison within one run is fair in that sense. But the *script* is not
reproducible at the level of its own reported numbers: re-running the identical command
with an identical seed produced the two different residual results above, because the
model constructor runs before `train_gnn`'s reseed and the weights in between depend on
how much RNG the previous arm consumed. The plain arm is stable across the two runs
(`3.36e-04` vs `2.94e-04`), which is consistent with a converging model being insensitive
to initialisation; the residual arm is not.

The honest reading is that a single run of either script has an unreported run-to-run
variance of at least 5× on the residual arm. Every residual figure in this section must be
read as "one draw", and the cross-cell comparison in the sweep (which does reseed per cell)
is better evidence than any single published number. A proper multi-seed protocol is not
run here and should be before these numbers are quoted elsewhere.

### Caveats

- Two softening values, one seed, one distribution. The trend (more misspecification →
  less recovery) is consistent across the two arms but two points do not make a curve,
  and the crossover between "the prior still helps" and "the prior hurts" is not located.
- The residual arm was not tuned differently from the control: `residual_scale = 1.0`,
  the same 60 epochs and the same learning rate that worked for the plain arm. A model
  forced to start from a wrong prior plausibly needs a different schedule; nothing here
  rules out that a tuned residual backbone recovers more than 46%.
- Rollout error uses the same integrator and horizon as Phase 17, so the prior's numbers
  are internally comparable; they are *not* comparable to Phase 17's `1.71e-03`, which
  was measured on Newtonian truth.
- The perturbed law is analytic and smooth. REBOUNDx and GR corrections are not the same
  test, and a law that changes character across the system may behave unlike this one.
