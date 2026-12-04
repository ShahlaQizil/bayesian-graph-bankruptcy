# Analysis plan

Written on 2026-12-04, after data preparation (`R/01_prepare.R`) and before any model
was fitted or any test-set result was seen. It is committed to git before the
analysis scripts are run, so the commit history shows the order.

This is an exploratory methods demonstration, not a confirmatory study. The plan
exists to keep the analysis honest: decision rules are fixed here, and nothing is
tuned on the test set.

## Data

Taiwanese Bankruptcy Prediction data (UCI 572, CC BY 4.0): 6,819 Taiwanese listed
firms, 1999–2009, 95 financial ratios, 220 bankruptcies (3.2%). Preparation rules
R1–R3 are in `R/01_prepare.R`. They are estimated on the training split only and are
blind to the outcome. They leave 54 predictors (53 continuous and 1 binary,
`Liability-Assets Flag`). Split: one stratified 70/30 split, seed 2026
(training: 4,773 firms, 154 events; test: 2,046 firms, 66 events).

## Questions

**Q1. Structure.** Which predictors are directly linked to bankruptcy in the
conditional-independence graph? How certain is each link?

**Q2. Prediction.** Does using the learned graph to choose predictors give
calibrated, discriminating predictions on held-out firms, compared with simple and
penalised baselines?

**Q3. Structural uncertainty.** How much does a firm's predicted probability change
across graphs that are all plausible under the posterior?

## Graph model

- Bayesian Gaussian copula graphical model (`BDgraph::bdgraph`, `method = "gcgm"`).
  The model covers the outcome Y and all 54 predictors (55 nodes). Y and the binary
  flag are declared non-continuous. The copula is rank-based, so the skewed and
  bounded ratios need no transformation for this step.
- Prior: BDgraph defaults (`g.prior = 0.2`, `df.prior = 3`), empty starting graph,
  `algorithm = "bdmcmc"`.
- Two chains (seeds 11 and 22), 20,000 iterations each, first 10,000 discarded as
  burn-in.
- Convergence checks, reported and not used to choose anything:
  - correlation and maximum absolute difference of the 1,485 edge posterior
    inclusion probabilities (PIPs) between the two chains;
  - trace of graph size;
  - agreement of Y's neighbourhood (PIP > 0.5) between the chains.
- Q1 output: the PIP of each Y–predictor edge, from the two chains pooled.

## Prediction models (Q2)

All predictors are first mapped to normal scores using the training empirical CDF.
This is the same transform the copula uses, and it is applied to the test data with
the training CDF. All models are logistic regressions fitted on the training split.

| Model | Predictors |
|---|---|
| M1 Altman-type | 4 ratios that mirror Altman's Z'': working capital/TA (x54), retained earnings/TA (x68), ROA(C) before interest and depreciation (x01), total debt/net worth (x36) |
| M2 Lasso | all 54, `glmnet`, λ by 10-fold CV (`lambda.min`), seed 2026 |
| M3 Graph median-probability | predictors whose Y-edge PIP > 0.5 (unpenalised `glm`) |
| M4 Graph BMA | posterior graphs from both chains (post burn-in, BDMCMC weights). For each distinct Markov blanket of Y, an unpenalised `glm` on that blanket. Predictions are averaged with the posterior weights. |

If an unpenalised fit separates (fitted probabilities of 0 or 1, or no
convergence), that model is refitted with Firth-type bias reduction.
This rule was added in advance. It is not a tuning step.

**Metrics on the test set:**

- AUC, Brier score, log loss;
- calibration intercept (calibration-in-the-large, offset on logit) and
  calibration slope.

**Uncertainty.** 95% percentile intervals from 2,000 bootstrap resamples of the
test set, stratified by outcome, seed 2026. Paired differences are reported for each
model against M2 for AUC and log loss.

## Structural uncertainty (Q3)

For each test firm, compute the weighted standard deviation and the weighted
5th–95th percentile range of its predicted probability across the posterior graphs
used in M4. Report:

- the distribution of these quantities;
- their summary separately for test events and non-events;
- the share of firms whose 5–95% range crosses the training base rate.

## What would count as a negative result

Any of the following is reported as found, without changing the models:

- M3 or M4 is not better than M1 or M2;
- the two chains disagree on Y's neighbourhood;
- predictions barely vary across graphs.

## Known limitations, stated in advance

- One split, 66 test events: intervals will be wide.
- No time ordering in the public data, so this is not a temporal validation.
- The copula graph is undirected and conditional. An edge is not a causal effect.
- The sampled firms follow the original study's design, so the 3.2% base rate is
  not a population rate.
