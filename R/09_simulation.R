# D4 (DEVIATIONS.md): synthetic study of graph recovery with a rare binary node.
# The data come from a latent Gaussian with a known sparse precision matrix, so the
# true model matches the Gaussian copula graphical model.
#
# Usage:
#   Rscript R/09_simulation.R time    # one replication of the heaviest condition; prints run time only
#   Rscript R/09_simulation.R run     # all conditions x 30 replications (parallel)
#   Rscript R/09_simulation.R figure  # redraw fig8 from results/tables/simulation_replications.csv
suppressMessages({ library(BDgraph); library(parallel) })
mode <- commandArgs(trailingOnly = TRUE)[1]
stopifnot(mode %in% c("time", "run", "figure"))

SIM_ITER   <- 10000   # fixed in DEVIATIONS.md D4 after the timing run
SIM_BURNIN <- 5000
REPS       <- 30
GRAPH_SEED <- 4040

# ---- true graph and precision matrix (fixed once) ---------------------------
# nodes: Y (latent), c01..c20 (structured continuous), iso (isolated continuous)
set.seed(GRAPH_SEED)
pc <- 20
nodes <- c("Y", sprintf("c%02d", 1:pc), "iso")
p <- length(nodes)
A <- matrix(0L, p, p, dimnames = list(nodes, nodes))
cont <- sprintf("c%02d", 1:pc)
# sparse random graph among the 20 continuous nodes (edge probability 0.15)
for (i in 1:(pc - 1)) for (j in (i + 1):pc) if (runif(1) < 0.15) A[cont[i], cont[j]] <- A[cont[j], cont[i]] <- 1L
y_nb <- sort(sample(cont, 3))                  # Y has exactly 3 neighbours
A["Y", y_nb] <- A[y_nb, "Y"] <- 1L
# precision: unit diagonal, off-diagonal +-0.3 on edges (Y edges -0.4), then
# diagonal raised until the smallest eigenvalue is at least 0.2
K <- matrix(0, p, p, dimnames = list(nodes, nodes))
for (i in 1:(p - 1)) for (j in (i + 1):p) if (A[i, j] == 1) {
  K[i, j] <- K[j, i] <- if (nodes[i] == "Y") -0.4 else sample(c(-0.3, 0.3), 1)
}
diag(K) <- 1
ev <- min(eigen(K, symmetric = TRUE, only.values = TRUE)$values)
if (ev < 0.2) diag(K) <- diag(K) + (0.2 - ev)
S <- cov2cor(solve(K))                         # unit variances; same graph
true_density <- mean(A[cont, cont][upper.tri(A[cont, cont])])
pcor_y <- -K["Y", y_nb] / sqrt(K["Y", "Y"] * diag(K)[y_nb])

conditions <- data.frame(
  id   = 1:7,
  arm  = c("A", "A", "A", "A", "B", "B", "B"),
  n    = c(4773, 4773, 4773, 4773, 5000, 1500, 500),
  prev = c(0.03, 0.10, 0.30, NA, 0.03, 0.10, 0.30),   # NA = Y kept continuous
  stringsAsFactors = FALSE)
conditions$label <- ifelse(is.na(conditions$prev),
  sprintf("%s: n=%d, Y continuous", conditions$arm, conditions$n),
  sprintf("%s: n=%d, prev=%g%%", conditions$arm, conditions$n, 100 * conditions$prev))

simulate <- function(n, prev, seed) {
  set.seed(seed)
  Z <- matrix(rnorm(n * p), n, p) %*% chol(S)
  colnames(Z) <- nodes
  D <- as.data.frame(Z)
  if (!is.na(prev)) D$Y <- as.integer(Z[, "Y"] > qnorm(1 - prev))
  D
}

auprc <- function(score, truth) {             # average precision
  o <- order(-score); t <- truth[o]
  sum(cumsum(t)[t == 1] / which(t == 1)) / sum(t)
}

one_rep <- function(cond, rep, iter = SIM_ITER, burnin = SIM_BURNIN) {
  seed <- 100000 + 1000 * cond$id + rep
  D <- simulate(cond$n, cond$prev, seed)
  not_cont <- as.integer(names(D) == "Y" & !is.na(cond$prev))
  t0 <- Sys.time()
  f <- bdgraph(D, method = "gcgm", algorithm = "bdmcmc", iter = iter, burnin = burnin,
               not.cont = not_cont, g.prior = 0.2, df.prior = 3, g.start = "empty",
               save = FALSE, cores = 1, verbose = FALSE)
  mins <- as.numeric(difftime(Sys.time(), t0, units = "mins"))
  P <- BDgraph::plinks(f, round = 10); P <- pmax(P, t(P))
  y_cand <- setdiff(nodes, "Y")
  y_pip <- P["Y", y_cand]; y_true <- as.integer(y_cand %in% y_nb)
  sel <- y_pip > 0.5
  cc <- P[cont, cont][upper.tri(P[cont, cont])]
  ac <- A[cont, cont][upper.tri(A[cont, cont])]
  data.frame(condition = cond$id, label = cond$label, arm = cond$arm, n = cond$n,
             prev = cond$prev, rep = rep, seed = seed, events = if (is.na(cond$prev)) NA else sum(D$Y),
             y_true_pip_mean = mean(y_pip[y_true == 1]), y_false_pip_mean = mean(y_pip[y_true == 0]),
             y_false_pip_max = max(y_pip[y_true == 0]),
             y_precision = if (any(sel)) mean(y_true[sel]) else NA, y_recall = mean(sel[y_true == 1]),
             y_auprc = auprc(y_pip, y_true),
             cont_density = mean(cc > 0.5), cont_tpr = mean(cc[ac == 1] > 0.5), cont_fpr = mean(cc[ac == 0] > 0.5),
             iso_pip_mean = mean(P["iso", setdiff(nodes, "iso")]), minutes = mins)
}

# ---- figure --------------------------------------------------------------------
draw_fig8 <- function(res) {
  blue <- "#257de0"; orange <- "#f47230"; ink <- "#191919"; ink2 <- "#666666"; grid <- "#e6e6e6"
  png("results/figures/fig8_simulation.png", width = 1600, height = 1150, res = 150)
  par(mfrow = c(2, 2), mar = c(4, 13.5, 2.6, 1), oma = c(0, 0, 1.6, 0), las = 1,
      col.axis = ink2, fg = ink2, family = "sans")
  labs <- conditions$label; ypos <- rev(seq_along(labs))
  strip <- function(var, title, xlim, ref = NULL, extra = NULL) {
    plot(NA, xlim = xlim, ylim = c(0.5, length(labs) + 0.5), yaxt = "n", bty = "n", xlab = "", ylab = "")
    abline(v = pretty(xlim), col = grid)
    if (!is.null(ref)) abline(v = ref, col = ink2, lty = 2)
    axis(2, at = ypos, labels = labs, tick = FALSE, col.axis = ink, cex.axis = 0.8)
    for (k in seq_along(labs)) {
      v <- res[res$condition == conditions$id[k], var]
      points(v, ypos[k] + runif(length(v), -0.2, 0.2), pch = 16, col = adjustcolor(blue, 0.5), cex = 0.8)
      if (!is.null(extra)) { v2 <- res[res$condition == conditions$id[k], extra]
        points(v2, ypos[k] + runif(length(v2), -0.2, 0.2), pch = 16, col = adjustcolor(orange, 0.6), cex = 0.8) }
    }
    title(title, adj = 0, col.main = ink, cex.main = 0.95)
  }
  set.seed(1)
  strip("y_false_pip_mean", "Y-edge PIP: true (orange), false (blue)", c(0, 1), extra = "y_true_pip_mean")
  strip("y_auprc", sprintf("AUPRC for Y's edges (chance = %.2f)", 3 / (p - 1)), c(0, 1), ref = 3 / (p - 1))
  strip("cont_density", sprintf("Density, continuous nodes (truth %.2f)", true_density),
        c(0, 1), ref = c(true_density, 0.9))
  strip("iso_pip_mean", "Mean PIP of the isolated node (collapse > 0.5)", c(0, 1), ref = 0.5)
  mtext(sprintf("Synthetic study (D4): %d replications per condition, BDgraph gcgm, %d iterations", max(res$rep), SIM_ITER),
        outer = TRUE, adj = 0, col = ink, cex = 0.85)
  dev.off()
}

if (mode == "figure") {
  invisible(draw_fig8(read.csv("results/tables/simulation_replications.csv")))
  quit(save = "no")
}

if (mode == "time") {
  cond <- conditions[conditions$id == 5, ]     # heaviest: n = 5000, 3%
  r <- one_rep(cond, rep = 0)                  # rep 0 is not part of the study
  cat(sprintf("timing: one replication (%s), iter %d: %.2f min\n", cond$label, SIM_ITER, r$minutes))
  quit(save = "no")
}

# ---- full run ----------------------------------------------------------------
jobs <- expand.grid(rep = 1:REPS, id = conditions$id)
cl <- makeCluster(max(1, detectCores() - 2))
invisible(clusterEvalQ(cl, suppressMessages(library(BDgraph))))
clusterExport(cl, c("conditions", "jobs", "simulate", "auprc", "one_rep", "nodes", "p", "S", "A", "cont",
                    "y_nb", "SIM_ITER", "SIM_BURNIN"))
res <- do.call(rbind, parLapply(cl, seq_len(nrow(jobs)), function(k)
  one_rep(conditions[conditions$id == jobs$id[k], ], jobs$rep[k])))
stopCluster(cl)
dir.create("results/tables", showWarnings = FALSE, recursive = TRUE)
write.csv(res, "results/tables/simulation_replications.csv", row.names = FALSE)

summ <- do.call(rbind, lapply(split(res, res$condition), function(r) data.frame(
  condition = r$condition[1], label = r$label[1], reps = nrow(r),
  events_median = median(r$events),
  y_true_pip = median(r$y_true_pip_mean), y_false_pip = median(r$y_false_pip_mean),
  y_precision = median(r$y_precision, na.rm = TRUE), y_recall = median(r$y_recall),
  y_auprc = median(r$y_auprc),
  cont_density_median = median(r$cont_density), cont_density_max = max(r$cont_density),
  iso_pip_median = median(r$iso_pip_mean), iso_pip_max = max(r$iso_pip_mean),
  share_collapse = mean(r$cont_density > 0.9 | r$iso_pip_mean > 0.5),
  minutes_median = median(r$minutes))))
write.csv(summ, "results/tables/simulation_summary.csv", row.names = FALSE)
truth <- data.frame(graph_seed = GRAPH_SEED, true_cont_density = true_density,
                    y_neighbours = paste(y_nb, collapse = " "),
                    y_partial_correlations = paste(sprintf("%.3f", pcor_y), collapse = " "),
                    n_cont_edges = sum(A[cont, cont]) / 2, sim_iter = SIM_ITER, sim_burnin = SIM_BURNIN)
write.csv(truth, "results/tables/simulation_truth.csv", row.names = FALSE)

c3 <- summ$share_collapse[summ$condition %in% c(1, 5)]
verdict <- if (any(c3 >= 0.5)) "COLLAPSE REPRODUCED" else "NOT REPRODUCED in synthetic data"
cat("Decision rule (3% conditions, share of replications with collapse):",
    paste(sprintf("%.2f", c3), collapse = " / "), "->", verdict, "\n")
writeLines(verdict, "results/tables/simulation_verdict.txt")
print(summ, digits = 3)
invisible(draw_fig8(res))
