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

## Caveats

- One trajectory, one system (the synthetic milestone system). These are not results
  about N-body surrogates in general.
- Twelve starts, evenly spaced rather than randomly drawn, so the harness is
  deterministic — re-running it reproduces the table exactly rather than resampling it.
- The GNN's one-step MSE is roughly 5000× better than the MLP's, yet that buys nothing
  over the horizon. Per-step regression accuracy is not the binding constraint;
  accumulated autoregressive drift is.
