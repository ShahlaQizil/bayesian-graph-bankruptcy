# D7 (DEVIATIONS.md): do the Y-edge PIPs of each run line up with independent
# logistic-regression evidence? Reference: |z| of each of the 54 predictors in the
# full glm of the real training outcome on normal scores (as in R/14_check_c2_glm.R).
# Existing outputs only; no new fits.
# Writes results/tables/pip_vs_glm.csv.
d <- readRDS("data/prepared.rds")
X <- d$Xtr
ns <- function(x) qnorm(rank(x, ties.method = "average") / (length(x) + 1))
Z <- as.data.frame(lapply(X, ns))
z <- abs(coef(summary(glm(d$ytr ~ ., data = Z, family = binomial)))[-1, 3])
stopifnot(length(z) == 54)
# must agree with the top 8 recorded by R/14
chk <- read.csv("results/tables/check_c2_glm.csv")
chk <- chk[chk$analysis == "real Y, full glm", ]
top8 <- names(sort(z, decreasing = TRUE))[1:8]
stopifnot(identical(top8, chk$predictor), all(abs(round(z[top8], 2) - chk$abs_z) < 1e-9))

yp <- read.csv("results/tables/y_edge_pip.csv")
ypip <- function(P) P["Y", names(z)]
runs <- list(
  "main chain 1 (empty start)"   = setNames(yp$pip_chain1, yp$short)[names(z)],
  "main chain 2 (empty start)"   = setNames(yp$pip_chain2, yp$short)[names(z)],
  "main fit, pooled"             = setNames(yp$pip_pooled, yp$short)[names(z)],
  "g.prior = 0.05"               = ypip(readRDS("fits/sens_prior_005.rds")$pip),
  "g.prior = 0.5"                = ypip(readRDS("fits/sens_prior_05.rds")$pip),
  "3x longer chain"              = ypip(readRDS("fits/sens_long.rds")$pip),
  "g.start = full"               = ypip(readRDS("fits/sens_start_full.rds")$pip),
  "ssgraph (spike-and-slab)"     = ypip(readRDS("fits/sens_ssgraph.rds")$pip))
stopifnot(all(vapply(runs, function(v) !anyNA(v) && length(v) == 54, logical(1))))

res <- do.call(rbind, lapply(names(runs), function(r) { v <- runs[[r]]
  n_sel <- sum(v > 0.5)
  data.frame(run = r,
             spearman_pip_vs_abs_z = cor(v, z, method = "spearman"),
             top8_abs_z_with_pip_gt_0.5 = sum(v[top8] > 0.5),
             edges_with_pip_gt_0.5 = n_sel,
             top8_expected_by_chance = 8 * n_sel / 54,
             consistent_with_glm = cor(v, z, method = "spearman") >= 0.27)
}))
dir.create("results/tables", showWarnings = FALSE, recursive = TRUE)
write.csv(res, "results/tables/pip_vs_glm.csv", row.names = FALSE)
cat("top 8 |z|:", paste(top8, collapse = " "), "\n")
print(res, digits = 3, right = FALSE)
