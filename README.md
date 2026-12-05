# Bayesian graph learning for bankruptcy prediction: a preliminary investigation of graph recovery under rare binary outcomes

This project learns a dependency graph over financial ratios and the bankruptcy outcome
with a Bayesian Gaussian copula graphical model (R package
[BDgraph](https://CRAN.R-project.org/package=BDgraph)). It then uses the graph to choose
predictors and to measure how much a firm's predicted risk depends on which graph is
true.

The data are 6,819 Taiwanese listed firms (UCI dataset 572, 'Taiwanese Bankruptcy
Prediction'), of which 220 went bankrupt. The predictors are 53 continuous
ratios and one binary indicator.

**Main findings:**

1. **The models predict well, but the graph adds little or nothing over random
   predictor subsets.**
   - Test AUC: 0.953 for the median-probability graph model (M3), 0.955 for the
     model-averaged graph model (M4), 0.956 for the lasso.
   - Single random subsets of 25 predictors give test AUC median 0.949 (5–95% range
     0.939–0.954). M3 is at their 86th percentile, M4 at the 95th and the lasso at
     the 96th.
   - M4 averages thousands of models. Equal-weight averages of the same number of
     random-subset models match it: median AUC 0.9547 against M4's 0.9548. The
     difference is +0.0001 [−0.0005, 0.0007]. Under the decision rule fixed in
     advance this is "no clear evidence either way" (D6). M4's edge over single
     random subsets is accounted for by model averaging, which reaches its plateau
     after about 10 models.
   - Paired AUC differences from the lasso lie within ±0.008. That is no evidence of
     a difference; it does not show equivalence.
2. **The outcome's neighbourhood is not recovered, and the main fit's posterior is not
   stable.**
   - In the main fit, every edge between bankruptcy and a predictor has a posterior
     inclusion probability (PIP) between 0.44 and 0.58. Pure noise columns get the
     same values.
   - The two chains are uncorrelated on these 54 edges (r = 0.004). The differences
     between edges are within Monte Carlo noise.
   - The PIPs stay near 0.5 when the prior edge probability is changed from 0.2 to
     0.05 or 0.5, and when the chain is three times longer.
   - The complete graph among the continuous ratios is not stable. Two runs give a
     density of 0.41–0.43 instead of 1.00:
     - the same sampler started from the full graph;
     - an independent spike-and-slab sampler (`ssgraph`).

     These two runs disagree on the outcome's neighbourhood (15 edges versus 1).
   - A run started from the full graph found a neighbourhood consistent with
     independent logistic-regression evidence; the empty-start main fit did not
     (D7). This supports a mixing problem. It does not establish the true
     neighbourhood.
3. **The pattern needs both a rare binary node and these real data.**
   - In controls on the real predictors, a simulated outcome is recovered at 30%
     prevalence but not at 3%. That holds even though a plain logistic regression
     finds two of its three true neighbours.
   - In synthetic data drawn from the model itself, a 3% outcome (about 145 events)
     was recovered in all 30 replications per condition. Each time, the true edges
     got PIP 1.00, the false ones about 0.01, and the continuous density matched the
     truth.
   - So, in this setting, rarity alone does not produce the pattern when the model is
     correct. Some feature of the real data, combined with a rare binary node, does.
     Which feature it is remains open.

Points 1 and 2 are consistent. The ratios are so redundant that almost any subset
predicts well, so good prediction is no evidence that the structure was recovered.

The analysis plan ([`ANALYSIS_PLAN.md`](ANALYSIS_PLAN.md)) and all analysis scripts were
committed before any model was fitted; see the commit history. Every later analysis is
post hoc and is described in [`DEVIATIONS.md`](DEVIATIONS.md). Each one was committed
before it was run, except where that file says a check had already been seen.

---

## Data

The direct source is the UCI Machine Learning Repository,
[dataset 572 "Taiwanese Bankruptcy Prediction"](https://archive.ics.uci.edu/dataset/572)
(CC BY 4.0). It has 6,819 firms, 95 ratios and 220 bankruptcies (3.2%). UCI lists
Liang, Lu, Tsai & Shih (2016), *European Journal of Operational Research* 252(2),
561–572, as the associated paper. This project uses the UCI file. It does not assume
that the file is identical to the paper's sample. `R/00_get_data.R` downloads the file
and checks its SHA-256.

The rules in `R/01_prepare.R` are fixed in advance, use the training split only, and
never look at the outcome. Profiling found several quality problems, which these rules
handle:

| Observed | Rule |
|---|---|
| `Net Income Flag` is constant | dropped |
| Most columns lie in [0, 1], but 23 columns contain values up to about 1e10 | > 1% of a column's values above 1: column dropped (11 columns); otherwise those values set to the training median (12 columns) |
| Near-duplicate columns, e.g. `Net Value Per Share` A/B/C, or `Debt ratio %` = 1 − `Net worth/Assets` | \|Spearman ρ\| > 0.95: keep the first (29 dropped) |

This leaves 54 predictors. The data are split once, stratified 70/30: training has
4,773 firms (154 bankruptcies) and the test set 2,046 firms (66 bankruptcies). See
[`results/tables/preparation_log.txt`](results/tables/preparation_log.txt).

## Methods

- **Graph.** `BDgraph::bdgraph(method = "gcgm")` fitted on the outcome and the 54
  predictors (55 nodes). The outcome and the flag are declared non-continuous.
  - Default prior: `g.prior = 0.2`, `df.prior = 3`.
  - BDMCMC sampler, started from the empty graph.
  - Two chains of 20,000 iterations with 10,000 burn-in.
- **Prediction models.** Logistic regressions on normal scores, which use the
  training empirical CDF.

  | Model | Predictors |
  |---|---|
  | M1 | four-ratio Altman-type logistic benchmark (not the original Z″ coefficients): working capital/TA, retained earnings/TA, ROA(C), total debt/net worth |
  | M2 Lasso | all 54 predictors; λ by 10-fold CV |
  | M3 | the outcome's neighbours in the median-probability graph (edge PIP > 0.5) |
  | M4 | Bayesian model averaging: one logistic model for each of the 3,883 distinct neighbourhoods sampled by the two chains, averaged with the posterior weights |

  Two of M1's ratios differ from Altman's:
  - Total debt/net worth is rank-inverse to Altman's book equity/total liabilities
    when equity is positive.
  - ROA(C) is "before interest and depreciation", so EBITDA-like, not EBIT/TA.
- **Evaluation.** On the untouched test set: AUC, Brier score, log loss and
  calibration intercept and slope, with 95% stratified bootstrap intervals (2,000
  resamples).

## Results

### Prediction (test set: 2,046 firms, 66 bankruptcies)

| Model | Predictors | AUC [95% CI] | Brier | Cal. intercept | Cal. slope |
|---|---|---|---|---|---|
| M1 Altman-type benchmark | 4 | 0.938 [0.913, 0.957] | 0.0256 | 0.06 | 1.06 |
| M2 Lasso | 25 | 0.956 [0.939, 0.971] | 0.0223 | 0.00 | 1.19 |
| M3 Graph, median-probability | 25 | 0.953 [0.936, 0.968] | 0.0235 | 0.02 | 1.04 |
| M4 Graph, model-averaged | 27 (mean) | 0.955 [0.938, 0.970] | 0.0224 | −0.01 | 1.17 |

Paired bootstrap differences from the lasso, in AUC:

- M3: −0.002 [−0.008, 0.003];
- M4: −0.001 [−0.004, 0.002];
- M1: −0.018 [−0.034, −0.005].

**Calibration.**

- M3's calibration intercept (0.02) and slope (1.04) are nearer the ideal (0 and 1)
  than M1's (0.06 and 1.06).
- The lasso and M4 have slopes above 1 (1.19 and 1.17).
- The bootstrap intervals for all four models overlap.

**Random-subset baseline** (D3, post hoc; `R/08_random_subsets.R`).

- 200 random subsets of 25 of the 54 predictors, each in an unpenalised logistic
  regression, give test AUC median 0.949 (IQR 0.945–0.952; 5–95% range 0.939–0.954).
- M3 (0.953) is at the 86th percentile of this distribution, M4 (0.955) at the 95th
  and the lasso (0.956) at the 96th.
- M4 also averages thousands of models, which by itself tends to help.
- So the graph-based choice of predictors gives no clear gain over a random choice of
  the same size.

**Random-subset ensembles** (D6, post hoc; `R/15_random_ensemble.R`).

The test separates the graph's choice of predictors from the effect of averaging.
Each ensemble:
- averages 3,883 logistic models, as many as M4 has neighbourhoods;
- gives each model a random predictor subset whose size is drawn from M4's
  posterior-weighted sizes;
- weights the models equally.

There are 50 such ensembles.

- Full-size ensembles: test AUC median 0.9547 (5–95% range 0.9546–0.9549). M4
  (0.9548) is at their 80th percentile.
- M4 minus the median ensemble: +0.0001, paired bootstrap 95% interval
  [−0.0005, 0.0007]. Decision, fixed in advance: "no clear evidence either way".
- Averaging about 10 random models already gives 0.9546.
- M3 lies below every full-size ensemble, and the lasso above every one.

![Random ensembles](results/figures/fig10_random_ensemble.png)
- M3 and M4 take their predictors from the main fit, whose neighbourhood of the
  outcome is not stable (see below). Their AUCs say nothing about whether that
  neighbourhood is right.

![Calibration](results/figures/fig4_calibration.png)

### Structure: the outcome's neighbourhood

![Edge PIPs to bankruptcy](results/figures/fig1_y_edge_pip.png)

The posterior does not reliably distinguish the outcome's neighbourhood from irrelevant
predictors under the fitted specification.

- All 54 bankruptcy–predictor edges sit near 0.5, and the two chains disagree on which
  of them pass 0.5.
- Over all 1,485 edges the two chains agree closely (r = 0.988). That agreement comes
  from the 1,428 edges that are essentially certain in both chains. Both chains start
  from the empty graph. The sensitivity runs below show that this near-certainty
  depends on the starting graph and the sampler.

With `g.prior = 0.2` a PIP of 0.5 would correspond to a Bayes factor of about 4.
The prior runs (D5b, below) do not support that reading. With fixed Bayes factors,
`g.prior = 0.05` and `0.5` would give mean PIPs of 0.18 and 0.80. The runs gave 0.50
and 0.52. The values near 0.5 do not respond to the prior as a converged posterior
would.

![PIP matrix](results/figures/fig6_pip_heatmap.png)

In the main fit the graph is near-complete. Only the two binary nodes, the outcome and
`Liability-Assets Flag`, have edges that stay near 0.5.

### Post-hoc analyses (see [`DEVIATIONS.md`](DEVIATIONS.md))

All analyses in this section were added after the planned results had been seen.

#### Controls on the real predictors (D1–D3)

![Controls](results/figures/fig7_controls.png)

| Analysis | Binary nodes in the model | Edges to Y | Density among continuous nodes | PIP of an independent continuous noise column |
|---|---|---|---|---|
| Main fit | Y (3.2%), flag | 0.44–0.58 for all 54 | 1.000 | — |
| C1: real Y plus noise columns | Y (3.2%), flag, binary noise | noise edges to Y 0.45 and 0.47, like the real predictors | 1.000 | 0.98 |
| C2: simulated Y with 3 known neighbours | Y (3.1%), flag | true 0.46, others 0.50 | 1.000 | — |
| C3: as C2 | Y (30%), flag | **true 1.00, others 0.03** | 0.409 | — |
| Probes: no binary nodes (`gcgm`; `ggm` with `bdmcmc` and `bd-dmh`) | none | — | 0.39–0.40 | 0.005–0.008 |

All rows use BDMCMC started from the empty graph.

**Input checks.** C1's inputs were checked: the non-continuous flags, the number of
ones per binary node, the column alignment of the PIP matrix, and the noise column's
independence (max |r| = 0.034). Input mis-specification and column misalignment are
ruled out (D3b).

**Information check.** In C2 the information is present, but the model does not use
it. A plain logistic regression of the simulated 3% outcome on all 54 predictors gives
|z| = 4.5 and 3.7 for two of the true neighbours. The third has |z| = 0.5 because of
collinearity. The largest |z| among the other 51 predictors is 2.8 (D3c). Yet the
graphical model gives the true edges PIPs of 0.42–0.53, no higher than the rest.

The flag, with only 7 ones, is present in C3 and does not cause the collapse there.

**Does adding Y change the estimand?** One objection is that adding Y changes what
the continuous subgraph means: the X–X block of the joint graph describes X *given* Y,
not X alone. In a Gaussian model with joint precision K:

- the precision of X given Y is K<sub>XX</sub>;
- the precision of X alone is K<sub>XX</sub> − k kᵀ / k<sub>YY</sub>, where k holds
  the X–Y entries of K.

The difference is rank-one and touches only pairs that are *both* neighbours of Y. It
therefore cannot explain:

- (a) the 0.98 PIP of an independent noise column, which is not a neighbour of Y;
- (b) a density of 1.000 in C2 against 0.41 in C3. Both have the same three-neighbour
  structure for Y.

It could in principle matter for the main fit, whose neighbourhood of Y is unknown.
That is why the controls exist.

#### Synthetic study (D4)

Does the pattern also appear when the data come exactly from the model?
`R/09_simulation.R` draws data from a latent Gaussian with a known sparse graph:
- the outcome Y, 20 structured continuous nodes and one isolated node;
- Y has 3 neighbours;
- the true continuous density is 0.19.

Y is thresholded at 3%, 10% or 30%, or kept continuous. Arm A uses n = 4,773, as in
the real data. Arm B holds the number of events near 150. There are 30 replications
per condition.

The decision rule was fixed before the run. "Collapse reproduced" means that, in at
least half the replications of a 3% condition, either:
- the continuous density is above 0.9, or
- the isolated node's mean PIP is above 0.5.

![Synthetic study](results/figures/fig8_simulation.png)

**Result: not reproduced in synthetic data.** None of the 210 replications collapsed.
In every condition:
- the median true Y-edge PIP was 1.00;
- the median false Y-edge PIP was 0.006–0.038;
- the AUPRC for Y's edges was 1.00;
- the continuous density was 0.195 (the truth; at most 0.205);
- the isolated node's mean PIP was at most 0.05.

A rare binary node, with the same n and number of events as the real data, is
therefore not enough to produce the pattern when the model is correct. The study does
not identify which feature of the real data matters. Candidates include:
- non-Gaussian margins and ties;
- the near-collinear ratios;
- scale artefacts left after cleaning.

The dashed vertical line at 0.9 in the density panel is the collapse threshold.

#### Chain diagnostics (D5a)

![Y-edge diagnostics](results/figures/fig9_y_edge_diagnostics.png)

`R/10_diagnostics.R` reads the saved post-burn-in samples of the two main chains.

- On the 54 Y edges the chains are uncorrelated (r = 0.004). The mean absolute
  difference is 0.053 (maximum 0.22), and 24 of 54 edges fall on different sides of
  0.5.
- The effective sample size of a Y-edge indicator is a median 96 (minimum 65) out of
  2,000 saved samples. That gives a Monte Carlo standard error of about 0.05.
- Y's degree moves between 14 and 39 in both chains.

The differences between Y edges in the main fit are therefore within Monte Carlo noise.
Any ranking of predictors by their main-fit PIP should not be read as informative.

#### Sensitivity runs (D5b)

`R/11_sensitivity.R` runs one chain per setting, otherwise identical to the main fit.

| Run | Y-edge PIP min / mean / max | Continuous density |
|---|---|---|
| Main fit (2 chains, empty start) | 0.44 / 0.50 / 0.58 | 1.000 |
| `g.prior = 0.05` | 0.40 / 0.50 / 0.62 | 1.000 |
| `g.prior = 0.5` | 0.43 / 0.52 / 0.62 | 1.000 |
| 60,000 iterations, 30,000 burn-in | 0.46 / 0.51 / 0.59 | 1.000 |
| `g.start = "full"` | 0.00 / 0.29 / 1.00 (15 edges > 0.5) | 0.433 |
| `ssgraph::ssgraph(method = "gcgm")`, spike-and-slab | 0.004 / 0.02 / 0.53 (1 edge > 0.5) | 0.409 |

Source: [`results/tables/sensitivity.csv`](results/tables/sensitivity.csv).

- From an empty start, BDMCMC gives Y-edge PIPs near 0.5 whatever the prior, and a
  three-times-longer chain changes nothing.
- Two runs give a continuous density close to the runs without binary nodes (0.39–0.40):
  BDMCMC from the full graph (0.433) and the spike-and-slab sampler (0.409).
- They disagree on Y's neighbourhood: 15 edges versus 1. Only one predictor (`x19`)
  is above 0.5 in both.

Each sensitivity run is a single chain. These runs show that the main fit's answer
depends on the starting graph and the sampler. They do not show which answer, if any,
is the correct posterior.

#### Agreement with logistic-regression evidence (D7)

This check was suggested by a pattern noticed in the full-start run's results, so for
that run it is not a test.

`R/16_pip_vs_glm.R` compares each run's 54 Y-edge PIPs with the |z| values from a
plain logistic regression of the real outcome on all 54 predictors. The metric was
fixed before it was computed for the other runs: the Spearman correlation. A run
counts as consistent if ρ ≥ 0.27.

| Run | Spearman ρ | Top-8 \|z\| predictors with PIP > 0.5 (chance) |
|---|---|---|
| Main fit, pooled (chains 1, 2: −0.01, −0.08) | −0.09 | 3 of 8 (3.7) |
| `g.prior = 0.05` / `0.5` | 0.18 / −0.15 | 6 / 5 (4.7) |
| 3× longer chain | −0.01 | 5 (4.6) |
| `g.start = "full"` | **0.42** | **8 of 8** (2.2) |
| `ssgraph` | **0.41** | 1 (0.1); only one edge above 0.5 |

Source: [`results/tables/pip_vs_glm.csv`](results/tables/pip_vs_glm.csv).

A run started from the full graph found a neighbourhood consistent with independent
logistic-regression evidence; the empty-start main fit did not. The spike-and-slab
run's PIPs are small, but they rank the predictors in a similar order.

This supports the reading that the empty-start BDMCMC fits mix poorly. It is not
evidence that the full-start neighbourhood is the true one:
- |z| from one regression is itself affected by collinearity;
- the full-start run is a single chain.

#### Graph-guided neural network (D8, exploratory)

The plan:
- learn a graph over the 53 continuous predictors alone, with no outcome and no
  flag;
- use it as a signed penalty on the first-layer weights of a small PyTorch network;
- compare that network with the same network without the penalty, and with
  permuted-graph controls.

A usability rule was fixed in advance. Two chains, one started from the empty graph
and one from the full graph, must agree:
- edge-PIP correlation ≥ 0.95;
- maximum PIP difference < 0.2.

**Result: the predictor graph was not usable, so the network comparison was not
run.**

- **The rule was not met.**
  - Correlation of the edge PIPs between the two chains: 0.78.
  - Maximum difference: 0.999.
  - 188 of the 1,378 pairs fall on different sides of 0.5.
- **The overall density is stable:** 0.42 and 0.45.
- **Most pairs agree closely:** 902 pairs are above 0.95 or below 0.05 in both chains.

So no claim is made about whether a Bayesian graph helps the network. What this does
show is that edge-level mixing is a problem even without the binary outcome. The
outcome node is what drives the density to 1.000.

#### What the post-hoc analyses suggest together

- On the real data, with a rare binary outcome, the main-fit sampler settles in a
  region where:
  - the continuous graph is complete;
  - the outcome's edges hover near 0.5, with no response to the prior.
- The same sampler on data that follow the model does not do this. A different start
  or a different sampler on the real data does not do it either.

- Without the outcome, the predictor graph keeps a stable density, but many single
  edges still depend on the starting graph (D8).

This is most consistent with a mixing problem on these real data. Two effects appear:
- with a rare binary node, the density collapses to 1.000;
- even without that node, individual edges depend on where the chain starts.

It is not a property of the model under rare outcomes in general. The mechanism is
**not** established. Misuse on my side is still possible, although
the input checks rule out the obvious forms.

### Structural uncertainty

![Structural uncertainty](results/figures/fig5_structural_uncertainty.png)

Across the posterior graphs, the 5–95% range of predicted risk has a median of 0.006
for non-bankrupt test firms and 0.23 for bankrupt ones. Given the findings above, this
spread is **not interpretable as genuine structural uncertainty**. It reflects a
posterior sample over the outcome's neighbourhood that:
- does not separate relevant from irrelevant predictors;
- is not stable across starting graph and sampler.

## Open questions

- **Which feature of the real data matters?** Possible synthetic experiments:
  - add heavy-tailed or tied margins;
  - add near-collinear blocks;
  - add the scale artefacts.

  Then see which one, combined with a 3% binary node, reproduces the pattern.
- **Mixing.**
  - Do several chains from the full graph, or several `ssgraph` chains, agree with
    each other?
  - How much longer must chains on the 53 predictors alone run before the empty-
    and full-start PIPs agree (D8)?
  - Do other BDgraph samplers for `gcgm` behave differently?
- **Remedies to try:**
  - learn the graph on the predictors only and model the outcome conditionally.
    This needs a predictor graph whose chains agree first, which D8 did not reach;
  - case–control subsampling with weights;
  - a separate prior on the outcome's edges.
- **Tabular foundation models.** Can a graph that is reliable on the continuous part
  still guide how such a model combines predictors, even when the outcome node is
  rare?

## Limitations

- A single split, with 66 test events, so the intervals are wide.
- The public data have no time order, so this is not a temporal validation.
- The 3.2% base rate is that of the UCI sample, not a population rate.
- The edges are conditional dependencies, not causal effects.
- Each sensitivity run is a single chain, and the synthetic study uses one fixed true
  graph with 22 nodes, smaller than the real 55-node problem.

## Reproduce

Tested with R 4.6.2, BDgraph 2.74, ssgraph 1.16, glmnet 5.2, logistf 1.26.1 and
coda 0.19-4.1; see [`results/session_info.txt`](results/session_info.txt). Times are
for one desktop machine.

```sh
Rscript R/00_get_data.R             # download + checksum
Rscript R/01_prepare.R              # cleaning, split
Rscript R/02_fit_bdgraph.R 1        # chain 1 (~3–7 min)
Rscript R/02_fit_bdgraph.R 2        # chain 2
Rscript R/03_evaluate.R             # models, metrics, bootstrap (~15 min)
Rscript R/04_figures.R
# post hoc (DEVIATIONS.md)
Rscript R/05_controls.R C1          # also C2, C3 (~7 min each)
Rscript R/06_controls_summary.R
Rscript R/07_probes.R
Rscript R/08_random_subsets.R
Rscript R/09_simulation.R run       # 210 fits in parallel (~40 min on 14 workers)
Rscript R/10_diagnostics.R
Rscript R/11_sensitivity.R start_full   # also prior_005, prior_05, long, ssgraph (3-18 min each)
Rscript R/12_sensitivity_summary.R
Rscript R/13_check_inputs.R         # D3b
Rscript R/14_check_c2_glm.R         # D3c
Rscript R/15_random_ensemble.R run  # D6 (~20 min on 14 workers)
Rscript R/16_pip_vs_glm.R           # D7
Rscript R/17_x_graph.R chain empty  # D8 step 1 (~3 min); also: chain full
Rscript R/17_x_graph.R summary      # D8 usability check (not met: steps below were not run)
# python python/d8_graph_mlp.py run # D8 steps 3+; refuses to run unless the graph is usable
```

## Licence

Code: MIT. Data: CC BY 4.0 (UCI), not redistributed here.

## Use of AI assistance

This project was carried out with substantial help from an AI assistant (Claude, Anthropic).
The assistant drafted the code, ran the analyses and drafted the text, under my direction.
I set the research questions and the analysis rules, approved each analysis before it was run,
obtained independent expert reviews and had their points addressed, and decided what is claimed.
All decisions and the final content are my responsibility.
