# Bayesian graph learning for bankruptcy prediction: what works, and where it breaks

This project learns a dependency graph over financial ratios and the bankruptcy outcome
with a Bayesian Gaussian copula graphical model (R package
[BDgraph](https://CRAN.R-project.org/package=BDgraph)). It then uses the graph to choose
predictors and to measure how much a firm's predicted risk depends on which graph is
true.

The data are 6,819 Taiwanese listed firms, of which 220 went bankrupt. The predictors
are 53 continuous ratios and one binary indicator.

**Main findings:**

1. **Prediction works.** Logistic models built on the graph, either the
   median-probability graph or averaged over graphs, predict held-out bankruptcies as
   well as the lasso (AUC 0.953 and 0.955 vs 0.956). They are well calibrated, and both
   beat a 4-ratio Altman-type model.
2. **The structure around a rare outcome is not identified.** Every edge between
   bankruptcy and a predictor has a posterior inclusion probability (PIP) between 0.44
   and 0.58. Pure noise columns get the same values.
3. **Controls point to the outcome's rarity.**
   - With a simulated outcome at **30%** prevalence and a known neighbourhood, the 3
     true edges get PIP 1.00 and the other 51 average 0.03.
   - With the same design at **3%**, the true edges cannot be told apart from the rest.
   - With a 3% binary outcome in the model, the graph among the *continuous* ratios
     also becomes complete: an independent noise column gets PIP 0.98. Without the
     binary outcome it gets 0.006, and the graph density is about 0.4 instead of 1.00.

So point 1 holds even though the structure is not identified. The ratios are so
redundant that almost any subset predicts well, and good prediction is no evidence
that the structure was recovered.

The analysis plan ([`ANALYSIS_PLAN.md`](ANALYSIS_PLAN.md)) and all analysis scripts were
committed before any model was fitted; see the commit history. The control analyses
were added after the first results and are reported as deviations
([`DEVIATIONS.md`](DEVIATIONS.md)).

---

## Data

[Taiwanese Bankruptcy Prediction](https://archive.ics.uci.edu/dataset/572) (UCI, CC BY
4.0). The source study is Liang, Lu, Tsai & Shih (2016), *European Journal of
Operational Research* 252(2), 561–572. It covers firms on the Taiwan Stock Exchange,
1999–2009, with 95 ratios and 220 bankruptcies (3.2%). `R/00_get_data.R` downloads the
file and checks its SHA-256.

The rules in `R/01_prepare.R` are fixed in advance, use the training split only, and
never look at the outcome. Profiling found several quality problems, which these rules
handle:

| Problem found | Rule |
|---|---|
| `Net Income Flag` is constant | dropped |
| The ratios are documented as scaled to [0, 1], but 23 columns contain values such as 9.99e9 | > 1% of a column affected: column dropped (11 columns); otherwise those values set to the training median (12 columns) |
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
  | M1 Altman-type | working capital/TA, retained earnings/TA, ROA, debt/net worth |
  | M2 Lasso | all 54 predictors; λ by 10-fold CV |
  | M3 | the outcome's neighbours in the median-probability graph (edge PIP > 0.5) |
  | M4 | Bayesian model averaging: one logistic model for each of the 3,883 distinct neighbourhoods sampled by the two chains, averaged with the posterior weights |

- **Evaluation.** On the untouched test set: AUC, Brier score, log loss and
  calibration intercept and slope, with 95% stratified bootstrap intervals (2,000
  resamples).

## Results

### Prediction (test set: 2,046 firms, 66 bankruptcies)

| Model | Predictors | AUC [95% CI] | Brier | Cal. intercept | Cal. slope |
|---|---|---|---|---|---|
| M1 Altman-type | 4 | 0.938 [0.913, 0.957] | 0.0256 | 0.06 | 1.06 |
| M2 Lasso | 25 | 0.956 [0.939, 0.971] | 0.0223 | 0.00 | 1.19 |
| M3 Graph, median-probability | 25 | 0.953 [0.936, 0.968] | 0.0235 | 0.02 | 1.04 |
| M4 Graph, model-averaged | 27 (mean) | 0.955 [0.938, 0.970] | 0.0224 | −0.01 | 1.17 |

Paired bootstrap differences from the lasso, in AUC:

- M3: −0.002 [−0.008, 0.003];
- M4: −0.001 [−0.004, 0.002];
- M1: −0.018 [−0.034, −0.005].

The four classic ratios lose some discrimination but stay the best calibrated.

![Calibration](results/figures/fig4_calibration.png)

### Structure: the outcome's neighbourhood is not identified

![Edge PIPs to bankruptcy](results/figures/fig1_y_edge_pip.png)

All 54 bankruptcy–predictor edges sit near 0.5, and the two chains disagree on which
of them pass 0.5. Over all 1,485 edges, the two chains agree closely (r = 0.988).
That agreement comes from the 1,428 edges that are essentially certain.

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

In these runs, the failure goes with the rarity of the binary outcome:

- it removes the information on the outcome's edges;
- it also turns the continuous part of the graph complete.

The flag, with only 7 ones, is present in C3 and does not cause the collapse there.
I have **not** established the mechanism. Candidates include the sampling of the
latent variable for a binary node with few ones, mixing, or a misuse on my side.

### Structural uncertainty

![Structural uncertainty](results/figures/fig5_structural_uncertainty.png)

Across the posterior graphs, the 5–95% range of predicted risk has a median of 0.006
for non-bankrupt test firms and 0.23 for bankrupt ones. Given the controls, this
spread reflects mainly the non-identified neighbourhood of the outcome, not genuine
uncertainty about the dependence structure.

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

- One train/test split with 66 test events, so the intervals are wide.
- The public data have no time order, so this is not a temporal validation.
- The 3.2% base rate reflects the original study's sample, not a population rate.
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
```

## Licence

Code: MIT. Data: CC BY 4.0 (UCI), not redistributed here.

The analysis was carried out with the help of an AI assistant (Claude).
