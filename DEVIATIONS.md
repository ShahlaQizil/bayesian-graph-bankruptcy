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

## D2 (2026-12-04): post-hoc probes after the negative control

**What prompted it.** In C1 the independent continuous noise column had a mean edge
PIP of 0.98 to the real predictors. In a correct analysis it should be near 0. In
the main fit, 1,428 of 1,485 edges had a PIP above 0.5. This raised the question
of whether the near-complete graph is real dependence among the ratios or an
artefact.

**What was added.** `R/07_probes.R` refits the same continuous predictors plus the
noise column with the binary nodes removed (5,000 iterations each, seed 7):

- with `gcgm`;
- with `ggm` on normal scores, sampled by `bdmcmc`;
- with `ggm` on normal scores, sampled by `bd-dmh`.

It also reports the density among continuous nodes for the saved main fit and for
C1–C3. Output: `results/tables/probes_binary_nodes.csv`.

**Result.**

- Without binary nodes, all three runs agree:
  - density among continuous nodes is 0.39–0.42;
  - the noise column's mean PIP is 0.004–0.006.
- With a rare binary outcome (main, C1, C2), the continuous subgraph is complete
  (density 1.000).
- With the same predictors and a common binary outcome (C3, 30%), it is 0.41.

The flag variable (7 ones in 4,773 firms) is present in C3 as well. So in these
runs the collapse goes with the outcome being rare, not with binary nodes as such.

**Not established.** The mechanism. It could be the sampling of the latent
variable for a binary node with few ones, chain mixing, or a misuse on my side.
I have not ruled any of these out.

## D3 (2026-12-04): random-subset baseline, input checks, information check for C2

These analyses were prompted by two external reviews of the first results. They are
post hoc.

**D3a. Random-subset baseline (results already seen once).** The question: is the
graph-based choice of predictors (M3, M4) better than an arbitrary choice? An
exploratory version of this check has **already been run once**, and its results
were seen before this entry was written. They are reported here for transparency:

- design: 200 random subsets of 25 of the 54 predictors; unpenalised logistic
  regression on training normal scores; test AUC;
- result: median 0.949, IQR 0.944–0.952, 5–95% range 0.938–0.955.

That run used seed 1 and a slightly different normal-score transform for the test
data (rank-based rather than the training-ECDF map of `R/03_evaluate.R`).

`R/08_random_subsets.R` is the clean, reproducible version:

- the same 200 × 25 design;
- seed 2026;
- the exact normal-score transform and test set of `R/03_evaluate.R`, with the
  binary flag kept as 0/1;
- unpenalised `glm`.

It writes `results/tables/random_subset_baseline.csv` with:

- the AUC, Brier score and log loss of each subset;
- a summary row;
- the percentile of M3's and M4's test AUC within the subset distribution.

Whatever this run gives is reported, whether or not it matches the exploratory
numbers.

**D3b. Input checks for C1 (no new analysis files; exploratory script, results
seen).** These rule out input mis-specification and column misalignment as
explanations for the C1 results:

- `not.cont` is a 0/1 vector of length 57 that flags exactly Y, x85 and noise_bin.
- Numbers of ones: Y 154, x85 7, noise_bin 169.
- The row and column names of the PIP matrix match the order of the data columns.
- The saved Y is identical to the real training Y.
- `noise_cont` has a maximum |r| of 0.034 with the 54 predictors.

**D3c. Information check for C2 (exploratory script, results seen).** The question
is whether the 3% simulated outcome in C2 carries enough information to find its
neighbours. A plain logistic `glm` of the C2 outcome on all 54 normal-scored
predictors (same simulation, same seed as `R/05_controls.R`) gives these |z|
values for the true neighbours:

- x68: 4.5;
- x01: 3.7;
- x54: 0.5. This one is weakened by collinearity with the other ratios.

The largest |z| among the other 51 predictors is 2.8. So two of the three true
neighbours are detectable in these data, but the fitted graphical model does not
pick them out (C2: true-edge PIPs 0.42–0.53).
