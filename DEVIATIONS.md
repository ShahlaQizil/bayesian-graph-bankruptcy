# Deviations from the analysis plan

## D1 (2026-12-04): post-hoc control analyses for the Y-edge posteriors

**What prompted it.** After running the planned analysis, every edge between
`Bankrupt` (Y) and the 54 predictors had a posterior inclusion probability (PIP)
between 0.44 and 0.58. Predictors with a strong marginal link to bankruptcy, such
as ROA, were included. The two chains also disagreed on Y's neighbourhood, while
agreeing closely on the rest of the graph (r = 0.988 over all 1,485 edges). The
planned analysis cannot say why.

**What was added.** These analyses were added after the planned results had been
seen. They are labelled post hoc everywhere they are reported. Nothing in the
planned analysis changes. Script: `R/05_controls.R`. Each control runs one chain
with the same settings as the main fit (training data, `gcgm`, 20,000 iterations,
10,000 burn-in, seed 501).

- **C1 Negative control.** The real training data, plus two pure-noise columns
  unrelated to everything else:
  - `noise_cont` ~ N(0, 1);
  - `noise_bin` ~ Bernoulli(0.032), the same prevalence as bankruptcy.

  *Reading:* if the Y–noise edges get PIPs close to those of the real predictors,
  the Y-edge PIPs carry no information about Y. If the noise columns' edges to the
  other predictors are low, the model's handling of continuous nodes works and the
  problem is specific to the binary outcome.

- **C2 Positive control, rare outcome.** Y is replaced by a simulated outcome
  with a known neighbourhood. The predictors are the real training data on the
  normal-score scale. The simulated outcome follows
  `logit P(Y=1) = a - x54 - x68 - x01`: working capital/TA, retained earnings/TA
  and ROA, chosen before the simulation. `a` is set so that the mean probability
  is 3.2%.

  *Reading:* the share of PIP mass on the 3 true edges compared with the 51
  others.

  *Caveat:* a logistic outcome model does not imply exactly these 3 edges on
  the copula's latent scale, so the true edges should be high and the others lower,
  not zero.

- **C3 Positive control, common outcome.** As C2, but `a` is set so that the
  mean probability is 30%. Comparing C2 with C3 separates the effect of the
  outcome being rare from the effect of the data themselves.
