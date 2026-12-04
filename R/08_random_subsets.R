# D3a (DEVIATIONS.md): random-subset baseline for the graph-based predictor choice.
# 200 random subsets of 25 of the 54 predictors; unpenalised logistic regression on
# training normal scores (same transform as R/03_evaluate.R); test-set metrics.
source("R/config.R")
d <- readRDS("data/prepared.rds")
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

set.seed(SEED)
B <- 200; k <- 25
res <- do.call(rbind, lapply(seq_len(B), function(b) {
  v <- sort(sample(names(Ztr), k))
  m <- suppressWarnings(glm(ytr ~ ., data = data.frame(ytr = ytr, Ztr[, v]), family = binomial))
  p <- clip(predict(m, newdata = Zte[, v], type = "response"))
  data.frame(subset = b, AUC = auc(yte, p), Brier = mean((yte - p)^2),
             LogLoss = -mean(yte * log(p) + (1 - yte) * log(1 - p)),
             converged = m$converged, predictors = paste(v, collapse = " "))
}))
tm <- read.csv("results/tables/test_metrics.csv")
ref <- function(m) tm$estimate[tm$model == m & tm$metric == "AUC"]
q <- quantile(res$AUC, c(0.05, 0.25, 0.5, 0.75, 0.95))
summ <- data.frame(subset = NA,
  AUC = NA, Brier = NA, LogLoss = NA, converged = all(res$converged),
  predictors = sprintf(paste0("SUMMARY over %d subsets: AUC median %.3f, IQR %.3f-%.3f, 5-95%% %.3f-%.3f; ",
    "M3 AUC %.3f at percentile %.0f; M4 AUC %.3f at percentile %.0f; M2 lasso AUC %.3f at percentile %.0f"),
    B, q[3], q[2], q[4], q[1], q[5],
    ref("M3_Graph_MPM"), 100 * mean(res$AUC < ref("M3_Graph_MPM")),
    ref("M4_Graph_BMA"), 100 * mean(res$AUC < ref("M4_Graph_BMA")),
    ref("M2_Lasso"), 100 * mean(res$AUC < ref("M2_Lasso"))))
write.csv(rbind(res, summ), "results/tables/random_subset_baseline.csv", row.names = FALSE)
cat(summ$predictors, "\n")
