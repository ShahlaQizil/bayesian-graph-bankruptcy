# Post-hoc control analyses (DEVIATIONS.md, D1).
# Usage: Rscript R/05_controls.R <C1|C2|C3>
suppressMessages(library(BDgraph))
source("R/config.R")
ctrl <- commandArgs(trailingOnly = TRUE)[1]
stopifnot(ctrl %in% c("C1", "C2", "C3"))
d <- readRDS("data/prepared.rds")
X <- d$Xtr
set.seed(501)

ns <- function(x) qnorm(rank(x, ties.method = "average") / (length(x) + 1))
if (ctrl == "C1") {
  X$noise_cont <- rnorm(nrow(X))
  X$noise_bin  <- rbinom(nrow(X), 1, 0.032)
  D <- cbind(Y = d$ytr, X)
  truth <- NA
} else {
  eta0 <- -(ns(X$x54) + ns(X$x68) + ns(X$x01))
  target <- if (ctrl == "C2") 0.032 else 0.30
  a <- uniroot(function(a) mean(plogis(a + eta0)) - target, c(-20, 20))$root
  ysim <- rbinom(nrow(X), 1, plogis(a + eta0))
  D <- cbind(Y = ysim, X)
  truth <- c("x54", "x68", "x01")
  cat(sprintf("%s: intercept %.3f, simulated events %d (%.1f%%)\n",
              ctrl, a, sum(ysim), 100 * mean(ysim)))
}
not_cont <- as.integer(vapply(D, function(v) length(unique(v)) <= 2, logical(1)))
t0 <- Sys.time()
fit <- bdgraph(D, method = "gcgm", algorithm = "bdmcmc", iter = ITER, burnin = BURNIN,
               not.cont = not_cont, g.prior = 0.2, df.prior = 3, g.start = "empty",
               save = TRUE, cores = 1, verbose = FALSE)
pl <- BDgraph::plinks(fit, round = 10)
pl <- pl + t(pl)
dir.create("fits", showWarnings = FALSE)
saveRDS(list(pip = pl, y = D$Y, truth = truth,
             minutes = as.numeric(difftime(Sys.time(), t0, units = "mins"))),
        sprintf("fits/control_%s.rds", ctrl))
cat(ctrl, "done\n")
