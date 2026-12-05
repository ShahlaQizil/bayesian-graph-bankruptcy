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

**D3b. Input checks for C1 (results seen before this entry was written).** These rule
out input mis-specification and column misalignment as explanations for the C1
results. They were first run with an exploratory script. Its cleaned version is
`R/13_check_inputs.R`, which writes `results/tables/check_inputs_C1.csv` (added
2026-12-05; same numbers):

- `not.cont` is a 0/1 vector of length 57 that flags exactly Y, x85 and noise_bin.
- Numbers of ones: Y 154, x85 7, noise_bin 169.
- The row and column names of the PIP matrix match the order of the data columns.
- The saved Y is identical to the real training Y.
- `noise_cont` has a maximum |r| of 0.034 with the 54 predictors.
- `noise_cont`'s PIPs to Y, x85 and noise_bin are 0.47, 0.53 and 0.57 (recorded in the
  table; not reported earlier).

**D3c. Information check for C2 (results seen before this entry was written).**
These checks were first run with an exploratory script. Its cleaned version is
`R/14_check_c2_glm.R`, which writes `results/tables/check_c2_glm.csv` (added
2026-12-05; same numbers). That table also lists the largest |z| values for the real
outcome. The C2 outcome is rebuilt with the seed and order of draws of
`R/05_controls.R`. The script asserts that it equals the saved C2 outcome (147
events). The question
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

## D4 (2026-12-04): synthetic study of graph recovery with a rare binary node (specification)

**Question.** Does the pattern seen in the real data also occur when the data come
exactly from the model that `gcgm` assumes? The pattern has two parts:

- the PIPs of the outcome's edges do not separate true from false edges;
- the continuous subgraph becomes complete.

If it occurs, it points to the model or sampler under rare binary nodes. If not, it
points to a feature of the real data.

**Data-generating model** (`R/09_simulation.R`). The graph and precision matrix are
fixed once (seed 4040).

- Nodes: 20 structured continuous nodes (`c01`–`c20`), one latent outcome node `Y`,
  and one isolated continuous node `iso` that has no edges.
- Graph among `c01`–`c20`: each pair is joined with probability 0.15.
- `Y` has exactly 3 neighbours, drawn at random among `c01`–`c20`.
- Precision matrix K: unit diagonal. Each edge among continuous nodes gets ±0.3,
  with a random sign. Each Y edge gets −0.4.
- If the smallest eigenvalue of K is below 0.2, the diagonal is raised until it is
  0.2. The covariance is then rescaled to unit variances, which keeps the graph.
- Each replication draws n rows from N(0, Σ). In the binary conditions, Y is the
  latent Y thresholded at its population (1 − prevalence) quantile. The true model
  therefore matches the Gaussian copula graphical model.
- The true graph, Y's neighbours and their partial correlations are written to
  `results/tables/simulation_truth.csv`.

**Conditions.**

- **Arm A (prevalence), n = 4,773:**
  - prevalence 3%, 10% and 30%;
  - a reference condition in which Y is kept continuous.
- **Arm B (about 150 events):**
  - n = 5,000 at 3%;
  - n = 1,500 at 10%;
  - n = 500 at 30%.

There are 30 replications per condition, each with its own seed
(100000 + 1000·condition + replication).

**Fit.** `BDgraph::bdgraph(method = "gcgm", algorithm = "bdmcmc", g.prior = 0.2,
df.prior = 3, g.start = "empty")`. Only Y is declared non-continuous, and only in the
binary conditions. The number of iterations and the burn-in are fixed after timing one
replication of the heaviest condition (n = 5,000, 3%; replication 0, not part of the
study). The choice is recorded below, in "D4 iteration choice", before the full run.
Only the run time of that replication is looked at.

**Metrics per replication.**

- For Y's 21 candidate edges (3 true and 18 false, including the edge to `iso`):
  - the mean PIP of the true and of the false edges, and the maximum PIP among the
    false edges;
  - precision and recall at PIP > 0.5;
  - AUPRC, computed as average precision. Chance level is 3/21 = 0.14.
- Density among the 20 structured continuous nodes (PIP > 0.5), with the edge
  recovery rates (TPR and FPR) for that subgraph.
- The mean PIP of `iso` over its 21 edges.

**Decision rule (fixed now).** "Collapse reproduced" means: in at least one of the
two 3% conditions (A: n = 4,773; B: n = 5,000), at least 50% of replications have a
density among continuous nodes above 0.9 *or* a mean PIP for `iso` above 0.5.
Otherwise the result is reported as "not reproduced in synthetic data". That would
point to a feature of the real data (non-Gaussian margins, ties, near-collinear
ratios, the scale artefacts) rather than to the model under rare binary nodes. Either
result is reported.

Recovery of Y's edges (the true versus false PIP gap, and AUPRC) is reported for every
condition. No threshold is set for it. Arm B separates prevalence from the number of
events.

**Outputs.**

- `results/tables/simulation_replications.csv`
- `simulation_summary.csv`
- `simulation_truth.csv`
- `simulation_verdict.txt`
- `results/figures/fig8_simulation.png`

**D4 iteration choice (recorded after the timing run, before the full run).** One
replication of the heaviest condition took 1.49 minutes at 5,000 iterations. The full
study uses **10,000 iterations with 5,000 burn-in**. That is twice the minimum
suggested, chosen to reduce the risk that a short chain causes or hides a collapse.
Estimated total: about 40 minutes on 14 parallel workers. Only the run time of the
timing replication was looked at.

**D4 result (added after the full run).** Not reproduced in synthetic data. The share
of replications with collapse was 0.00 in both 3% conditions, and 0.00 in every other
condition. All 210 replications recovered the true graph:
- median true Y-edge PIP 1.00;
- median false Y-edge PIP 0.006–0.038;
- AUPRC 1.00;
- density among the continuous nodes 0.195 (the truth), maximum 0.205;
- the largest mean PIP for `iso` was 0.05.

Following the rule above, this points to a feature of the real data rather than to
the model under a rare binary node. The study does not say which feature it is.

The first full run crashed before any fit, because the job list was not exported to
the cluster workers. The fix changed nothing in the design. After the run,
`R/09_simulation.R` gained a `figure` mode that redraws fig8 from the saved
replications, and two clipped panel titles were shortened. The numbers did not
change.

## D5 (2026-12-04): diagnostics and sensitivity on the real data (specification)

**D5a. Diagnostics of the saved main-fit chains** (`R/10_diagnostics.R`; no new
fitting). The computations use BDgraph's saved post-burn-in samples, 2,000 per chain,
with their BDMCMC weights.

For the 54 Y edges specifically:

- the running weighted PIP along each chain;
- the chain-to-chain correlation, the mean and maximum absolute difference, and the
  number of edges that fall on different sides of 0.5 in the two chains;
- the effective sample size of each edge indicator (`coda::effectiveSize`, unweighted;
  the coefficient of variation of the BDMCMC weights is reported to show whether
  that matters);
- the trace of Y's degree.

The trace of the overall graph size is already in `fig3_trace.png`.

Outputs:

- `results/tables/diag_y_edges.csv`
- `results/tables/diag_summary.csv`
- `results/figures/fig9_y_edge_diagnostics.png`

**D5b. Sensitivity runs** (`R/11_sensitivity.R`, summary in
`R/12_sensitivity_summary.R`). Each run is one chain, seed 33, with the main-fit
settings except for the one change listed:

| Run | Change | What it would show |
|---|---|---|
| `start_full` | `g.start = "full"` | Whether the dense solution depends on the starting graph |
| `prior_005` | `g.prior = 0.05` | Whether the Y-edge PIPs follow the prior odds with a fixed Bayes factor (about 4), and whether the continuous density responds to a sparser prior |
| `prior_05` | `g.prior = 0.5` | As above, with a denser prior |
| `long` | 60,000 iterations, 30,000 burn-in | Whether the main fit was too short |
| `ssgraph` | `ssgraph::ssgraph(method = "gcgm")`: spike-and-slab prior on the precision matrix, default `var1`/`var2`/`lambda`, `g.prior = 0.2`, `g.start = "empty"`, 20,000/10,000 | An independent sampler and prior. If it recovers a sparse continuous graph and informative Y edges, the pattern is specific to the BDMCMC/G-Wishart fit; if not, it is shared by both. |

For the two prior runs, the summary also reports the mean Y-edge PIP that would be
expected if each Y edge kept its main-fit Bayes factor under the new prior. Every
run reports:

- the minimum, mean and maximum Y-edge PIP;
- the density among continuous nodes (Y and the flag excluded; PIP > 0.5);
- the run time.

**Running ssgraph.** `ssgraph` is first timed on 500 iterations (`ssgraph_time`).
If the projected run time for 20,000 iterations is above 3 hours, it is not run
without the author's approval. In that case it is listed as not run.

No decision threshold is set. The results are reported descriptively, at the level the
evidence supports.

**D5a result (added after running; committed with the outputs above).** The two main
chains do not agree on the Y edges:

- the between-chain correlation of the 54 Y-edge PIPs is 0.004;
- the mean absolute difference is 0.053 and the maximum 0.223;
- 24 of 54 edges fall on different sides of 0.5;
- the median ESS of a Y-edge indicator is 96 (minimum 65) out of 2,000 saved
  samples;
- Y's degree moves between 14 and 39 (median 27 in both chains);
- the BDMCMC weights are nearly constant (CV 0.012), so the unweighted ESS is a fair
  guide.

The differences between Y edges in the main fit are therefore within Monte Carlo
noise.

**D5b result (added after running).** The ssgraph timing run projected 18 minutes
for 20,000 iterations, so ssgraph was run (17.5 minutes).

| Run | Y-edge PIP min / mean / max | Continuous density |
|---|---|---|
| main (2 chains, empty start) | 0.44 / 0.50 / 0.58 | 1.000 |
| `prior_005` | 0.40 / 0.50 / 0.62 (0.18 expected if the Bayes factors held) | 1.000 |
| `prior_05` | 0.43 / 0.52 / 0.62 (0.80 expected) | 1.000 |
| `long` | 0.46 / 0.51 / 0.59 | 1.000 |
| `start_full` | 0.00 / 0.29 / 1.00 (14 edges > 0.95, 1 at 0.83, 39 < 0.2) | 0.433 |
| `ssgraph` | 0.004 / 0.02 / 0.53 (one edge, `x19`, above 0.5) | 0.409 |

Descriptively:

1. From an empty start, BDMCMC gives Y-edge PIPs near 0.5 whatever the prior. So the
   values near 0.5 do not behave like a fixed Bayes factor applied to the prior odds.
2. A three-times-longer chain changes nothing.
3. Two other runs give a continuous density of 0.41–0.43, close to the runs without
   binary nodes (D2, 0.39–0.42):
   - BDMCMC started from the full graph;
   - the independent spike-and-slab sampler.

   The two runs disagree on Y's neighbourhood: 15 edges versus 1. Only `x19` is
   above 0.5 in both.

The complete continuous graph is therefore not stable across starting graph and
sampler. Each sensitivity run is a single chain, so these runs do not show which
answer, if any, is the correct posterior.

## Reproducibility check (2026-12-05)

All scripts R/00–R/12 were re-run in order from a clean state:
- `fits/` and `data/prepared.rds` were removed first;
- `data/data.csv` was kept and its checksum checked, so there was no download;
- each script ran in a fresh R session.

Every table and figure came out identical to the committed version, apart from run
times, with one exception: `R/07_probes.R` (D2).

Its three BDgraph calls did not set `cores = 1`. BDgraph therefore used several
threads, and the result was not bit-reproducible. On the re-run:
- density without binary nodes was 0.403–0.409, against 0.388–0.417 originally;
- the noise column's mean PIP was 0.005–0.008, against 0.004–0.006.

`cores = 1` has now been added. Two consecutive runs then gave identical output:
- density 0.393–0.401;
- noise mean PIP 0.005–0.008.

That output is now committed. The D2 values above are the original run and are kept
as reported. The conclusion does not change: without binary nodes the continuous
density is about 0.4, and the noise column's PIP stays below 0.01.

The other fitting scripts already set `cores = 1`:
- R/02 and R/05;
- R/09 (inside each worker);
- R/11.

## D6 (2026-12-05): random-subset ensemble baseline (specification, written before running)

**What prompted it.** A second external review. In D3, M4 (test AUC 0.955) is at the
95th percentile of single random 25-predictor models. But M4 is not a single model.
It averages logistic models over 3,883 distinct neighbourhoods of Y, with posterior
weights. Part of its edge over a single model may come from averaging alone, not from
the graph's choice of predictors. D6 separates the two.

**Design** (`R/15_random_ensemble.R`).

- A random ensemble averages K = 3,883 logistic models: the number of distinct
  neighbourhoods in M4.
- Each model uses a random subset of the 54 predictors. Its size is drawn from M4's
  posterior-weighted neighbourhood sizes (`y_markov_blankets.csv`: sizes 14–39,
  weighted mean 27.1).
- Predicted probabilities are averaged with equal weights. M4's weights are close to
  equal: their effective number is 3,775 of 3,883.
- Fitting and transform are identical to M4 in `R/03_evaluate.R`:
  - training normal scores, with the flag kept as 0/1;
  - unpenalised `glm`;
  - Firth's `logistf` if `glm` warns or does not converge.
- B = 50 ensembles, seed 6000 + ensemble number, run in parallel. The metrics are
  test AUC, Brier score and log loss. They are also recorded after the first 1, 10,
  100 and 1,000 models of each ensemble, to show how much averaging alone changes.
- The 3-hour rule applies. A timing run of one 200-model ensemble (`time` mode,
  ensemble 0, not part of the study) is done first. If the projected run time is
  above 3 hours, the run is not done without the author's approval.

**Outputs.**

- `results/tables/random_ensemble_baseline.csv`: one row per ensemble and step.
- `results/figures/fig10_random_ensemble.png`: test AUC against the number of models
  averaged, with M4, M3 and the lasso as reference lines (added before running).
- `results/tables/random_ensemble_summary.csv`, which reports:
  - the median and 5–95% range of the full-size ensemble AUCs;
  - the percentiles of M4, M3 and the lasso within that distribution;
  - the median single-subset AUC from D3 for comparison;
  - the Firth share;
  - a paired stratified bootstrap (2,000 resamples, seed 2026, as in
    `R/03_evaluate.R`) of the test-AUC difference between M4 and the full-size
    ensemble whose AUC is closest to the median.

The spread across ensembles reflects only the random choice of subsets, not
test-set sampling. That is why the paired bootstrap is included.

**Decision rule (fixed now).**

- **"Graph adds nothing beyond averaging"**: M4's AUC is at or below the median of
  the random ensembles (percentile ≤ 50).
- **"Graph adds something beyond averaging"**: M4 is at or above the 95th
  percentile *and* the lower end of the paired bootstrap interval for M4 minus the
  median ensemble is above 0.
- **Otherwise**: "no clear evidence either way".

**Caveat recorded in advance.** The test set and the M4, M3 and lasso AUCs were
already known when this was written, as were the D3 results. The D6 result itself
had not been seen. One test split with 66 events limits what any verdict can show.

## D7 (2026-12-05): Y-edge PIPs against independent logistic-regression evidence (specification, written before computing)

**What prompted it, and what had been seen.** This check was suggested after a
pattern was **noticed in the full-start run's results** (D5b), so for that run it is
not a test. The 8 predictors with the largest |z| in the full `glm` of the real
outcome (D3c, `check_c2_glm.csv`) are x46, x57, x34, x19, x44, x51, x22 and x70.
All 8 are among the 15 Y edges with PIP > 0.5 in the `g.start = "full"` run.

What else had been seen before this entry was written:
- the main fit's Y-edge PIPs (fig1, `y_edge_pip.csv`);
- the ssgraph run's PIPs: only x19 was above 0.5, so its top-8 count is already
  known to be 1;
- the correlations of each sensitivity run's Y-edge PIPs with the pooled main fit.

No Spearman correlation with |z| had been computed for any run.

**Reference.** |z| of each of the 54 predictors in the full `glm` of the real
training outcome on normal scores, recomputed exactly as in `R/14_check_c2_glm.R`.
`R/16_pip_vs_glm.R` asserts that its top 8 match `check_c2_glm.csv`.

**Metric (fixed now, the same for every run).**
- The Spearman correlation between the 54 Y-edge PIPs and |z|.
- Also reported:
  - how many of the top-8 |z| predictors have PIP > 0.5;
  - the number of Y edges with PIP > 0.5;
  - the top-8 count expected by chance, 8 × (edges with PIP > 0.5) / 54.

**Runs.** These use existing outputs only, with no new fits:
- main chains 1 and 2;
- the pooled main fit;
- `g.prior = 0.05` and `0.5`;
- the 3× longer chain;
- `g.start = "full"`;
- `ssgraph`.

**Reading rule (fixed now).** A run is called "consistent with the glm evidence" if
its Spearman correlation is at least 0.27. That is about the two-sided 5% critical
value for n = 54. The README may then say: "a run started from the full graph found a
neighbourhood consistent with independent logistic-regression evidence; the
empty-start main fit did not". It may say this only if the full-start run meets the
rule and the pooled main fit does not.

Even then, this is supporting evidence for a mixing problem. It is not evidence that
the full-start neighbourhood is the true one:
- |z| from a single `glm` is itself affected by collinearity;
- the full-start run is a single chain;
- for that run the pattern was noticed before this check was defined.

**Output.** `results/tables/pip_vs_glm.csv`.

**D7 result (added after computing).**

| Run | Spearman ρ (PIP vs \|z\|) | Top-8 \|z\| with PIP > 0.5 | Edges with PIP > 0.5 (chance count for top 8) |
|---|---|---|---|
| main chain 1 | −0.01 | 4 | 27 (4.0) |
| main chain 2 | −0.08 | 3 | 29 (4.3) |
| main fit, pooled | −0.09 | 3 | 25 (3.7) |
| `g.prior = 0.05` | 0.18 | 6 | 32 (4.7) |
| `g.prior = 0.5` | −0.15 | 5 | 32 (4.7) |
| 3× longer chain | −0.01 | 5 | 31 (4.6) |
| `g.start = "full"` | **0.42** | **8** | 15 (2.2) |
| `ssgraph` | **0.41** | 1 | 1 (0.1) |

By the rule above:
- the full-start run is consistent with the glm evidence (ρ ≥ 0.27);
- the pooled main fit is not;
- so the README wording is supported.

The ssgraph run also meets the rule. Its PIPs are small, but their ranking follows
|z|. It was not singled out before this check.

None of the empty-start BDMCMC runs exceeds ρ = 0.18, and their top-8 counts are
near chance. As fixed above, this supports a mixing problem in the empty-start fits.
It does not identify the true neighbourhood.

**D6 result (added after running).** The timing run projected 19 minutes, so the full
run went ahead.

Decision under the rule above: **"no clear evidence either way"**. M4 is at the 80th
percentile of the 50 full-size random ensembles: above the median, below the 95th
percentile.

Descriptively:
- **Full-size ensembles:** test AUC median 0.9547, 5–95% range 0.9546–0.9549.
- **M4:** 0.9548.
- **M4 minus the median ensemble:** +0.0001, paired bootstrap 95% interval
  [−0.0005, +0.0007].
- **Number of models averaged:** the median ensemble AUC is 0.950 for 1 model,
  0.9546 for 10, 0.9547 for 100 and 0.9547 for 3,883. Most of the gain comes from
  averaging about 10 random models.
- **M3** (0.953) is below every full-size ensemble (0th percentile).
- **The lasso** (0.956) is above every full-size ensemble (100th percentile).
- No model needed Firth's correction.

Equal-weight averages of random predictor subsets match M4's test AUC to within 0.001.
M4's advantage over single random subsets (D3) is therefore accounted for by model
averaging. These data give no sign of a contribution from the graph's choice of
predictors.

## D8 (2026-12-05): does a Bayesian graph over the predictors help a small neural network? (specification, written before running; exploratory)

**What prompted it.** An extension requested by the author after D6 and D7.

D5–D7 show that the outcome node makes the joint graph unreliable. D2 showed that a
graph over the continuous predictors alone is stable across samplers. D8 asks whether
such a graph is useful as prior structure for a small neural network that predicts
bankruptcy.

The script numbers differ from the request: `R/16` was already taken by D7, so the
graph script is `R/17_x_graph.R`.

**Step 1: graph over the predictors only** (`R/17_x_graph.R`).

- **Fit:** `bdgraph(method = "gcgm")` on the 53 continuous training predictors, with
  no outcome and no flag x85.
  - Settings: `g.prior = 0.2`, `df.prior = 3`, 20,000 iterations with 10,000 burn-in,
    `cores = 1`.
  - Two chains: `g.start = "empty"` (seed 171) and `g.start = "full"` (seed 172).
- **Usability rule (fixed now).** The graph is usable only if both hold:
  - the between-chain Pearson correlation of the 1,378 edge PIPs is ≥ 0.95;
  - the maximum absolute PIP difference is < 0.2.

  If the graph is not usable, the work **stops after step 1**. The decision is
  reported, and steps 3 onwards are not run. The Python script refuses to run unless
  `d8_x_graph_check.csv` says the graph is usable.
- **Outputs:**
  - `results/tables/d8_x_graph_check.csv`;
  - if usable, the pooled PIP matrix (mean of the two chains, `d8_x_graph_pip.csv`);
  - if usable, the sign matrix `d8_x_graph_sign.csv`, with s_ij = sign of the
    posterior-mean partial correlation −K_ij / √(K_ii K_jj). K is the mean of the two
    chains' `K_hat`. An exact zero is set to +1.
- **Data export** (git-ignored, never committed):
  - `data/d8_train.csv` and `data/d8_test.csv`: the normal scores of all 54 predictors
    with the transform of `R/03_evaluate.R` (training ECDF; x85 kept as 0/1);
  - `data/d8_reference_test_pred.csv`: the lasso's saved test predictions and a plain
    `glm` on all 54 predictors.

**Step 2: environment.** The installed Python 3.13.3 with torch 2.11.0+cpu, numpy 2.4.1
and matplotlib 3.10.8. Nothing new is installed. The versions are pinned in
`python/requirements.txt`.

**Step 3: models** (`python/d8_graph_mlp.py`). All models use the 54 predictors as
inputs.

- **P0:** logistic regression in torch (LBFGS to convergence, unpenalised). This is a
  sanity check: its test predictions must agree with the `glm` on the same predictors
  to a maximum absolute difference below 1e-3.
- **P1:** an MLP with one hidden layer of 32 ReLU units.
- **P2:** P1 plus λ · Σ_{i<j} PIP_ij · ‖W[:, i] − s_ij · W[:, j]‖² on the first-layer
  input weights of the 53 continuous predictors. x85 has no graph term.
- **P3 (control):** P2 with the PIP and sign matrices relabelled by a random
  permutation of the 53 predictor labels. There are 20 permutations (seeds 2127–2146),
  each tuned exactly like P2.

Training details:

- Loss: mean binary cross-entropy, plus weight decay × (sum of squared weights of both
  layers; biases excluded), plus the graph term.
- Optimiser: full-batch Adam with learning rate 0.01, at most 1,000 epochs.
- Early stopping on validation log loss with patience 50, keeping the best weights.
  - The validation set is a stratified 20% of each fit's own training data. Within CV
    this is an inner fold of the training folds.
  - For the final fits the split is fixed (seed 2026), so the 10 seeds differ only in
    weight initialisation.
- No class reweighting, so that calibration is preserved.
- Determinism: double precision, `torch.manual_seed`,
  `torch.use_deterministic_algorithms(True)`, one thread.

**Tuning** (training data only).

- 5-fold stratified CV (seed 2026).
- Grid: weight decay {1e-4, 1e-3} × λ {0, 0.01, 0.1, 1}. λ applies only to P2 and P3,
  so P1 has 2 configurations.
- Selection by mean CV log loss; on ties, the first in grid order.
- λ = 0 is in the grid, so P2 or a P3 can select "no graph".

**Final fit and test metrics.**

- Each selected configuration is refitted with seeds 1–10 on the full training set.
- Test metrics are those of M1–M4: AUC, Brier score, log loss, and calibration
  intercept and slope.
- They are reported for:
  - the seed-averaged prediction (mean of the 10 predicted probabilities);
  - the mean, minimum and maximum over the 10 seeds.
- **Primary metric:** log loss of the seed-averaged prediction.
- Paired stratified bootstrap (2,000 resamples, seed 2026) of the log-loss and AUC
  differences P2 − P1 and P2 − lasso, on the seed-averaged predictions.

**Decision rule (fixed now).**

- **"The graph helps the network"** only if both hold:
  - P2's test log loss is lower than that of at least 95% of the 20 P3 permutations,
    that is, at least 19;
  - the paired bootstrap 95% interval for the log-loss difference P2 − P1 lies
    entirely below 0.
- **Otherwise:** "no detectable benefit from the graph on this split".

**Determinism check.** The full script is run twice, and all `d8_*.csv` files and the
figure must be byte-identical.

**Time budget.** `python python/d8_graph_mlp.py time` times one fit first. If the
projected total is above 3 hours, the author is asked before the full run.

**Outputs.**

- `results/tables/`:
  - `d8_p0_check.csv`
  - `d8_cv.csv`
  - `d8_selected.csv`
  - `d8_test_seeds.csv`
  - `d8_test_summary.csv`
  - `d8_permutations.csv`
  - `d8_bootstrap.csv`
  - `d8_decision.csv`
- `results/figures/fig11_d8_graph_mlp.png`: P2 against the P3 distribution, with P1
  and the lasso marked.

**Caveat recorded in advance.** The test set, and the lasso's results on it, are
already known. This is one split with 66 events. The comparison is exploratory and
is reported at that level.

**D8 result (added after step 1): the graph is not usable, and D8 stops here.** The
two chains over the 53 continuous predictors took 3.2 minutes each.

- **Usability rule: not met.**
  - Between-chain Pearson correlation of the 1,378 edge PIPs: 0.78 (required ≥ 0.95).
  - Maximum absolute PIP difference: 0.999 (required < 0.2).
- **As fixed in advance, nothing further was run.**
  - No PIP or sign tables were written, and no data were exported.
  - Steps 3 onwards, P0–P3, were not run.
  - The Python script was not executed.

Descriptive breakdown of the two chains:
- 902 of the 1,378 pairs agree closely: 438 have PIP above 0.95 in both chains and
  464 below 0.05 in both.
- 188 pairs fall on different sides of 0.5, and 169 differ by more than 0.5.
- The densities are similar: 582 and 616 edges with PIP > 0.5 (0.42 and 0.45).

So, even without the outcome and the binary flag:
- the overall density of the predictor graph is stable across starting graphs;
- many individual edges are not.

The edge-level mixing problem is therefore not limited to the rare binary node. The
binary node is what drives the density to 1.000 (D1, D2, D5b).
