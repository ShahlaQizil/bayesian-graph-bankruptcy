# D3c (DEVIATIONS.md): is the information about the outcome's neighbours present
# in the data? Plain logistic regression (glm) on training normal scores, for
# (a) the C2 simulated 3% outcome and (b) the real outcome. No graph fitting.
# The C2 outcome is rebuilt exactly as in R/05_controls.R (seed 501, same order of
# random draws) and checked against the saved C2 fit (fits/control_C2.rds).
# Writes results/tables/check_c2_glm.csv.
d <- readRDS("data/prepared.rds")
X <- d$Xtr
ns <- function(x) qnorm(rank(x, ties.method = "average") / (length(x) + 1))

# ---- C2 outcome, same steps and seed as R/05_controls.R ---------------------
set.seed(501)
eta0 <- -(ns(X$x54) + ns(X$x68) + ns(X$x01))
a <- uniroot(function(a) mean(plogis(a + eta0)) - 0.032, c(-20, 20))$root
ysim <- rbinom(nrow(X), 1, plogis(a + eta0))
c2 <- readRDS("fits/control_C2.rds")
stopifnot(sum(ysim) == 147, sum(c2$y) == 147, identical(as.numeric(ysim), as.numeric(c2$y)))
truth <- c("x54", "x68", "x01")

# normal scores of all 54 predictors (a monotone recode of the binary flag x85
# leaves its |z| unchanged)
Z <- as.data.frame(lapply(X, ns))
absz <- function(y) abs(coef(summary(glm(y ~ ., data = Z, family = binomial)))[-1, 3])

zc2 <- absz(ysim)
others <- zc2[!names(zc2) %in% truth]
rows <- list(
  data.frame(analysis = "C2 simulated Y, full glm", predictor = truth, abs_z = zc2[truth],
             note = "true neighbour"),
  data.frame(analysis = "C2 simulated Y, full glm", predictor = names(which.max(others)),
             abs_z = max(others), note = "max among the other 51"))

# ---- real Y: full model and marginal models ---------------------------------
zr <- sort(absz(d$ytr), decreasing = TRUE)
zm <- sort(sapply(Z, function(v) abs(coef(summary(glm(d$ytr ~ v, family = binomial)))[2, 3])),
           decreasing = TRUE)
rows <- c(rows, list(
  data.frame(analysis = "real Y, full glm", predictor = names(zr)[1:8], abs_z = zr[1:8],
             note = paste("rank", 1:8)),
  data.frame(analysis = "real Y, marginal glm", predictor = names(zm)[1:5], abs_z = zm[1:5],
             note = paste("rank", 1:5))))
res <- do.call(rbind, rows); rownames(res) <- NULL
res$abs_z <- round(res$abs_z, 2)
dir.create("results/tables", showWarnings = FALSE, recursive = TRUE)
write.csv(res, "results/tables/check_c2_glm.csv", row.names = FALSE)
cat(sprintf("C2 events: %d (matches saved C2 fit)\n", sum(ysim)))
print(res, right = FALSE)
