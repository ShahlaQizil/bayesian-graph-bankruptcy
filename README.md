# Bayesian graph learning for bankruptcy prediction: a preliminary investigation of graph recovery under rare binary outcomes

This project learns a dependency graph over financial ratios and the bankruptcy outcome
with a Bayesian Gaussian copula graphical model (R package
[BDgraph](https://CRAN.R-project.org/package=BDgraph)). It then uses the graph to choose
predictors and to measure how much a firm's predicted risk depends on which graph is
true.

The data are 6,819 firms, of which 220 went bankrupt. The predictors are 53 continuous
ratios and one binary indicator.

**Main findings:**

1. **The models predict well, but the graph adds little or nothing over random
   25-predictor subsets.**
   - Test AUC: 0.953 for the median-probability graph model (M3), 0.955 for the
     model-averaged graph model (M4), 0.956 for the lasso.
   - Random subsets of 25 predictors give test AUC median 0.949 (5–95% range
     0.939–0.954). M3 is at their 86th percentile, M4 at the 95th and the lasso at
     the 96th.
   - Paired AUC differences from the lasso lie within ±0.008. That is no evidence of
     a difference; it does not show equivalence.
2. **The posterior does not reliably distinguish the outcome's neighbourhood from
   irrelevant predictors under the fitted specification.**
   - Every edge between bankruptcy and a predictor has a posterior inclusion
     probability (PIP) between 0.44 and 0.58.
   - Pure noise columns get the same values.
3. **Controls point to the outcome's rarity.**
   - With a simulated outcome at **30%** prevalence and a known neighbourhood, the 3
     true edges get PIP 1.00 and the other 51 average 0.03.
   - With the same design at **3%**, the true edges cannot be told apart from the
     rest. A plain logistic regression on the same data does detect two of the three
     true neighbours, so the information is in the data, but the graphical model
     does not use it.
   - With a 3% binary outcome in the model, the graph among the *continuous* ratios
     also becomes complete: an independent noise column gets PIP 0.98. Without the
     binary outcome it gets 0.006, and the density is about 0.4 instead of 1.00.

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
  predictors (55 nodes). The outcome and the flag are declared non-continuous. Default
  prior (`g.prior = 0.2`, `df.prior = 3`), BDMCMC sampler, two chains of 20,000
  iterations with 10,000 burn-in.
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

![Calibration](results/figures/fig4_calibration.png)

### Structure: the outcome's neighbourhood

![Edge PIPs to bankruptcy](results/figures/fig1_y_edge_pip.png)

The posterior does not reliably distinguish the outcome's neighbourhood from irrelevant
predictors under the fitted specification.

- All 54 bankruptcy–predictor edges sit near 0.5, and the two chains disagree on which
  of them pass 0.5.
- Over all 1,485 edges the two chains agree closely (r = 0.988). That agreement comes
  from the 1,428 edges that are essentially certain.

This is not the posterior failing to learn anything. With `g.prior = 0.2` the prior
odds of an edge are 0.25, so a PIP of about 0.5 corresponds to a Bayes factor of about
4 *for every edge*, the noise edges included. An uninformative posterior would simply
return the prior, about 0.2. The model is moving away from the prior, but it moves
every Y edge in the same way.

![PIP matrix](results/figures/fig6_pip_heatmap.png)

The graph is near-complete. Only the two binary nodes, the outcome and
`Liability-Assets Flag`, have edges that stay near 0.5.

### Post-hoc controls (see [`DEVIATIONS.md`](DEVIATIONS.md))

![Controls](results/figures/fig7_controls.png)

| Analysis | Binary nodes in the model | Edges to Y | Density among continuous nodes | PIP of an independent continuous noise column |
|---|---|---|---|---|
| Main fit | Y (3.2%), flag | 0.44–0.58 for all 54 | 1.000 | — |
| C1: real Y plus noise columns | Y (3.2%), flag, binary noise | noise edges to Y 0.45 and 0.47, like the real predictors | 1.000 | 0.98 |
| C2: simulated Y with 3 known neighbours | Y (3.1%), flag | true 0.46, others 0.50 | 1.000 | — |
| C3: as C2 | Y (30%), flag | **true 1.00, others 0.03** | 0.409 | — |
| Probes: no binary nodes (`gcgm`; `ggm` with `bdmcmc` and `bd-dmh`) | none | — | 0.39–0.42 | 0.004–0.006 |

**Input checks.** C1's inputs were checked: the non-continuous flags, the number of
ones per binary node, the column alignment of the PIP matrix, and the noise column's
independence (max |r| = 0.034). Input mis-specification and column misalignment are
ruled out (D3b).

**Information check.** In C2 the information is present, but the model does not use
it. A plain logistic regression of the simulated 3% outcome on all 54 predictors gives
|z| = 4.5 and 3.7 for two of the true neighbours. The third has |z| = 0.5 because of
collinearity. The largest |z| among the other 51 predictors is 2.8 (D3c). Yet the
graphical model gives the true edges PIPs of 0.42–0.53, no higher than the rest.

So in these runs, a rare binary outcome goes with:

- PIPs on the outcome's edges that do not reflect information that is present in the
  data;
- a continuous part of the graph that becomes complete.

The flag, with only 7 ones, is present in C3 and does not cause the collapse there.
I have **not** established the mechanism. Candidates include the sampling of the
latent variable for a binary node with few ones, mixing, or a misuse on my side.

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

### Structural uncertainty

![Structural uncertainty](results/figures/fig5_structural_uncertainty.png)

Across the posterior graphs, the 5–95% range of predicted risk has a median of 0.006
for non-bankrupt test firms and 0.23 for bankrupt ones. Given the findings above, this
spread is **not interpretable as genuine structural uncertainty**. It reflects a
posterior over the outcome's neighbourhood that does not separate relevant from
irrelevant predictors.

## Open questions

- **Mechanism.** Why does a rare binary node make the whole continuous subgraph
  complete in this setting? Does it happen with other samplers (`bd-dmh`, `rjmcmc`)
  or with longer chains?
- **Remedies to try:**
  - learn the graph on the predictors only and model the outcome conditionally;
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

## Reproduce

Tested with R 4.6.2, BDgraph 2.74, glmnet 5.2 and logistf 1.26.1; see
[`results/session_info.txt`](results/session_info.txt).

```sh
Rscript R/00_get_data.R             # download + checksum
Rscript R/01_prepare.R              # cleaning, split
Rscript R/02_fit_bdgraph.R 1        # chain 1 (~7 min)
Rscript R/02_fit_bdgraph.R 2        # chain 2
Rscript R/03_evaluate.R             # models, metrics, bootstrap (~15 min)
Rscript R/04_figures.R
Rscript R/05_controls.R C1          # also C2, C3 (~7 min each)
Rscript R/06_controls_summary.R
Rscript R/07_probes.R
Rscript R/08_random_subsets.R
```

## Licence

Code: MIT. Data: CC BY 4.0 (UCI), not redistributed here.

The analysis was carried out with the help of an AI assistant (Claude).
