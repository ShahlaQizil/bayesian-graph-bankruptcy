# D8 step 1 (DEVIATIONS.md): Bayesian graph over the 53 continuous predictors only
# (no outcome, no binary flag x85), for use as a prior structure in a neural network.
# Usage:
#   Rscript R/17_x_graph.R chain empty   # chain started from the empty graph
#   Rscript R/17_x_graph.R chain full    # chain started from the full graph
#   Rscript R/17_x_graph.R summary       # usability check; PIP and sign tables; data export
suppressMessages(library(BDgraph))
source("R/config.R")
args <- commandArgs(trailingOnly = TRUE)
d <- readRDS("data/prepared.rds")
Xc <- d$Xtr[, setdiff(names(d$Xtr), "x85")]
stopifnot(ncol(Xc) == 53, all(vapply(Xc, function(v) length(unique(v)) > 2, logical(1))))

if (args[1] == "chain") {
  start <- args[2]; stopifnot(start %in% c("empty", "full"))
  set.seed(c(empty = 171, full = 172)[[start]])
  t0 <- Sys.time()
  fit <- bdgraph(Xc, method = "gcgm", algorithm = "bdmcmc", iter = ITER, burnin = BURNIN,
                 not.cont = rep(0L, ncol(Xc)), g.prior = 0.2, df.prior = 3, g.start = start,
                 save = FALSE, cores = 1, verbose = FALSE)
  P <- BDgraph::plinks(fit, round = 10); P <- pmax(P, t(P))
  dimnames(P) <- list(names(Xc), names(Xc))
  K <- fit$K_hat; dimnames(K) <- list(names(Xc), names(Xc))
  dir.create("fits", showWarnings = FALSE)
  mins <- as.numeric(difftime(Sys.time(), t0, units = "mins"))
  saveRDS(list(pip = P, K_hat = K, start = start, minutes = mins), sprintf("fits/x_graph_%s.rds", start))
  cat(sprintf("x graph, start %s: done in %.1f min\n", start, mins))
  quit(save = "no")
}
stopifnot(args[1] == "summary")

ch <- lapply(c("empty", "full"), function(s) readRDS(sprintf("fits/x_graph_%s.rds", s)))
ut <- upper.tri(ch[[1]]$pip)
a <- ch[[1]]$pip[ut]; b <- ch[[2]]$pip[ut]
r <- cor(a, b); maxdiff <- max(abs(a - b))
usable <- r >= 0.95 && maxdiff < 0.2                        # rule fixed in DEVIATIONS.md D8
check <- data.frame(nodes = ncol(Xc), pairs = sum(ut),
                    density_empty_start = mean(a > 0.5), density_full_start = mean(b > 0.5),
                    pip_correlation_between_chains = r, pip_max_abs_diff = maxdiff,
                    minutes_empty = ch[[1]]$minutes, minutes_full = ch[[2]]$minutes, usable = usable)
dir.create("results/tables", showWarnings = FALSE, recursive = TRUE)
write.csv(check, "results/tables/d8_x_graph_check.csv", row.names = FALSE)
print(t(check))
if (!usable) { cat("Graph NOT usable under the D8 rule: stop here (no PIP/sign tables, no data export).\n"); quit(save = "no") }

P <- (ch[[1]]$pip + ch[[2]]$pip) / 2
K <- (ch[[1]]$K_hat + ch[[2]]$K_hat) / 2                     # posterior-mean precision, chains pooled
pcor <- -K / sqrt(outer(diag(K), diag(K)))
S <- sign(pcor); S[S == 0] <- 1; diag(S) <- 0
write.csv(P, "results/tables/d8_x_graph_pip.csv")
write.csv(S, "results/tables/d8_x_graph_sign.csv")

# normal scores exactly as in R/03_evaluate.R (training ECDF; binary flag stays 0/1)
ns_fit <- function(x) { n <- length(x); Fn <- ecdf(x)
  function(z) qnorm(pmin(pmax(Fn(z) * n / (n + 1), 1 / (n + 1)), n / (n + 1))) }
Ztr <- d$Xtr; Zte <- d$Xte
for (v in names(Ztr)) {
  if (length(unique(Ztr[[v]])) <= 2) next
  f <- ns_fit(Ztr[[v]]); Ztr[[v]] <- f(Ztr[[v]]); Zte[[v]] <- f(Zte[[v]])
}
# reference predictions on the test set: the lasso (M2, saved by R/03) and a plain
# glm on all 54 predictors (for the P0 sanity check)
pr <- readRDS("fits/predictions.rds")
g <- glm(y ~ ., binomial, data.frame(y = d$ytr, Ztr))
ref <- data.frame(lasso = pr$pred$M2_Lasso, glm_all54 = predict(g, Zte, type = "response"))
stopifnot(identical(as.integer(pr$yte), as.integer(d$yte)))
write.csv(data.frame(y = d$ytr, Ztr), "data/d8_train.csv", row.names = FALSE)   # data/ is git-ignored
write.csv(data.frame(y = d$yte, Zte), "data/d8_test.csv", row.names = FALSE)
write.csv(ref, "data/d8_reference_test_pred.csv", row.names = FALSE)
cat("Wrote PIP and sign tables, and data/d8_*.csv\n")
