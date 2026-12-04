# D6 (DEVIATIONS.md): random-subset ENSEMBLE baseline. Separates the effect of the
# graph's choice of predictors (M4) from the effect of averaging many models.
# Each ensemble averages K logistic models on random predictor subsets, with subset
# sizes drawn from M4's posterior-weighted neighbourhood sizes, and is scored on the
# test set exactly like M4.
#
# Usage:
#   Rscript R/15_random_ensemble.R time   # one ensemble of 200 models; prints projected run time only
#   Rscript R/15_random_ensemble.R run    # B ensembles of K models (parallel)
#   Rscript R/15_random_ensemble.R figure # redraw fig10 from results/tables/random_ensemble_baseline.csv
suppressMessages({ library(logistf); library(parallel) })
source("R/config.R")
mode <- commandArgs(trailingOnly = TRUE)[1]
stopifnot(mode %in% c("time", "run", "figure"))

B      <- 50                       # number of random ensembles
mb     <- read.csv("results/tables/y_markov_blankets.csv")
K      <- nrow(mb)                 # models per ensemble = distinct blankets in M4 (3,883)
K_STEPS <- c(1, 10, 100, 1000, K)  # ensemble sizes reported along the way

d <- readRDS("data/prepared.rds")
# normal scores: same transform as R/03_evaluate.R (binary flag stays 0/1)
ns_fit <- function(x) { n <- length(x); Fn <- ecdf(x)
  function(z) qnorm(pmin(pmax(Fn(z) * n / (n + 1), 1 / (n + 1)), n / (n + 1))) }
Ztr <- d$Xtr; Zte <- d$Xte
for (v in names(Ztr)) {
  if (length(unique(Ztr[[v]])) <= 2) next
  f <- ns_fit(Ztr[[v]]); Ztr[[v]] <- f(Ztr[[v]]); Zte[[v]] <- f(Zte[[v]])
}
ytr <- d$ytr; yte <- d$yte
auc <- function(y, p) { r <- rank(p); n1 <- sum(y); n0 <- length(y) - n1
  (sum(r[y == 1]) - n1 * (n1 + 1) / 2) / (n1 * n0) }
clip <- function(p) pmin(pmax(p, 1e-12), 1 - 1e-12)
metrics <- function(p) { p <- clip(p)
  c(AUC = auc(yte, p), Brier = mean((yte - p)^2),
    LogLoss = -mean(yte * log(p) + (1 - yte) * log(1 - p))) }

# same fitting rule as fit_logit() in R/03_evaluate.R: glm, Firth if glm warns or fails
fit_pred <- function(vars) {
  df <- data.frame(y = ytr, Ztr[, vars, drop = FALSE])
  form <- reformulate(vars, "y")
  warn <- FALSE
  m <- withCallingHandlers(glm(form, binomial, df),
         warning = function(w) { warn <<- TRUE; invokeRestart("muffleWarning") })
  firth <- warn || !m$converged
  if (firth) m <- logistf(form, df)
  X <- cbind(1, as.matrix(Zte[, vars, drop = FALSE]))
  list(p = plogis(drop(X %*% coef(m)[c("(Intercept)", vars)])), firth = firth)
}

one_ensemble <- function(e, k = K) {
  set.seed(6000 + e)
  sizes <- sample(mb$size, k, replace = TRUE, prob = mb$w)   # M4's size profile
  P <- matrix(NA_real_, length(yte), k); firth <- logical(k)
  for (j in seq_len(k)) {
    r <- fit_pred(sort(sample(names(Ztr), sizes[j])))
    P[, j] <- r$p; firth[j] <- r$firth
  }
  steps <- K_STEPS[K_STEPS <= k]
  list(tab = do.call(rbind, lapply(steps, function(s) data.frame(ensemble = e, models = s,
         t(metrics(rowMeans(P[, seq_len(s), drop = FALSE]))), firth_share = mean(firth[seq_len(s)]),
         mean_size = mean(sizes[seq_len(s)])))),
       p = rowMeans(P))
}

# ---- figure: test AUC against the number of averaged random models -------------
draw_fig10 <- function(res) {
  tm <- read.csv("results/tables/test_metrics.csv")
  ref <- function(m) tm$estimate[tm$model == m & tm$metric == "AUC"]
  single <- read.csv("results/tables/random_subset_baseline.csv"); single <- single$AUC[!is.na(single$subset)]
  blue <- "#257de0"; orange <- "#f47230"; ink <- "#191919"; ink2 <- "#666666"; grid <- "#e6e6e6"
  png("results/figures/fig10_random_ensemble.png", width = 1600, height = 950, res = 150)
  par(las = 1, col.axis = ink2, fg = ink2, family = "sans", mar = c(4.5, 5.5, 3, 9.5))
  steps <- sort(unique(res$models)); yl <- range(res$AUC, single, ref("M4_Graph_BMA"), ref("M2_Lasso"))
  plot(NA, xlim = range(steps), ylim = yl, log = "x", bty = "n", xaxt = "n",
       xlab = "Number of random-subset models averaged (log scale)", ylab = "")
  title(ylab = "Test AUC", line = 4)
  axis(1, at = steps, labels = format(steps, big.mark = ","))
  abline(h = pretty(yl), col = grid)
  set.seed(1)
  for (s in steps) { v <- res$AUC[res$models == s]
    points(s * exp(runif(length(v), -0.08, 0.08)), v, pch = 16, col = adjustcolor(blue, 0.45), cex = 0.8) }
  lines(steps, tapply(res$AUC, res$models, median)[as.character(steps)], col = blue, lwd = 2)
  refs <- c(M4 = ref("M4_Graph_BMA"), M3 = ref("M3_Graph_MPM"), Lasso = ref("M2_Lasso"))
  abline(h = refs, col = c(orange, ink2, ink), lty = c(1, 2, 3), lwd = c(2, 1, 1))
  mtext(sprintf("%s %.3f", names(refs), refs), side = 4, at = refs + c(0.0004, -0.0004, 0.0012),
        line = 0.4, col = c(orange, ink2, ink), cex = 0.8)
  title(sprintf("D6: %d random ensembles (blue; line = median) vs graph models and lasso", length(unique(res$ensemble))),
        adj = 0, col.main = ink, cex.main = 0.95)
  dev.off()
}

if (mode == "figure") {
  invisible(draw_fig10(read.csv("results/tables/random_ensemble_baseline.csv")))
  quit(save = "no")
}

if (mode == "time") {
  t0 <- Sys.time(); invisible(one_ensemble(0, 200))   # ensemble 0 is not part of the study
  mins <- as.numeric(difftime(Sys.time(), t0, units = "mins"))
  workers <- max(1, detectCores() - 2)
  cat(sprintf("timing: 200 models %.2f min -> projected %d x %d models on %d workers: %.0f min\n",
              mins, B, K, workers, mins * K / 200 * ceiling(B / workers)))
  quit(save = "no")
}

cl <- makeCluster(max(1, detectCores() - 2))
invisible(clusterEvalQ(cl, suppressMessages(library(logistf))))
clusterExport(cl, c("mb", "K", "K_STEPS", "Ztr", "Zte", "ytr", "yte", "auc", "clip", "metrics",
                    "fit_pred", "one_ensemble"))
out <- parLapply(cl, seq_len(B), one_ensemble)
stopCluster(cl)
res <- do.call(rbind, lapply(out, `[[`, "tab"))
write.csv(res, "results/tables/random_ensemble_baseline.csv", row.names = FALSE)

# ---- summary: full-size ensembles vs M4, M3, lasso and the D3 single subsets ----
tm <- read.csv("results/tables/test_metrics.csv")
ref <- function(m) tm$estimate[tm$model == m & tm$metric == "AUC"]
full <- res[res$models == K, ]
single <- read.csv("results/tables/random_subset_baseline.csv"); single <- single$AUC[!is.na(single$subset)]
q <- quantile(full$AUC, c(0.05, 0.5, 0.95))
pct <- function(x) 100 * mean(full$AUC < x)
m4_pct <- pct(ref("M4_Graph_BMA"))
summ <- data.frame(
  ensembles = B, models_per_ensemble = K,
  ensemble_auc_median = q[2], ensemble_auc_p05 = q[1], ensemble_auc_p95 = q[3],
  single_subset_auc_median = median(single),
  M4_auc = ref("M4_Graph_BMA"), M4_percentile = m4_pct,
  M3_auc = ref("M3_Graph_MPM"), M3_percentile = pct(ref("M3_Graph_MPM")),
  lasso_auc = ref("M2_Lasso"), lasso_percentile = pct(ref("M2_Lasso")),
  firth_share = mean(full$firth_share), row.names = NULL)

# paired stratified bootstrap on the test set (as in R/03_evaluate.R): M4 minus the
# ensemble whose AUC is closest to the median (lowest index on ties)
e_med <- full$ensemble[which.min(abs(full$AUC - q[2]))]
p_ens <- out[[e_med]]$p
p_m4 <- readRDS("fits/predictions.rds")$pred$M4_Graph_BMA
stopifnot(abs(auc(yte, p_m4) - ref("M4_Graph_BMA")) < 1e-12)
set.seed(SEED)
i1 <- which(yte == 1); i0 <- which(yte == 0)
dd <- replicate(2000, { i <- c(sample(i1, replace = TRUE), sample(i0, replace = TRUE))
  auc(yte[i], p_m4[i]) - auc(yte[i], p_ens[i]) })
summ$median_ensemble_id <- e_med
summ$M4_minus_median_ensemble_auc <- auc(yte, p_m4) - auc(yte, p_ens)
summ$diff_lo95 <- quantile(dd, 0.025); summ$diff_hi95 <- quantile(dd, 0.975)
# decision rule fixed in DEVIATIONS.md D6 before running
summ$verdict <- if (m4_pct <= 50) "graph adds nothing beyond averaging" else
  if (m4_pct >= 95 && summ$diff_lo95 > 0) "graph adds something beyond averaging" else
  "no clear evidence either way"
write.csv(summ, "results/tables/random_ensemble_summary.csv", row.names = FALSE)
print(t(summ))
print(aggregate(AUC ~ models, res, median))
invisible(draw_fig10(res))
