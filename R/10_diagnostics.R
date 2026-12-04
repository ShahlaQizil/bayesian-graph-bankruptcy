# D5a (DEVIATIONS.md): MCMC diagnostics of the saved main-fit chains, focused on
# the 54 edges between Y and the predictors. No new fitting.
suppressMessages(library(coda))
chains <- lapply(1:2, function(k) readRDS(sprintf("fits/chain%d.rds", k)))
nodes <- chains[[1]]$nodes; p <- length(nodes)
# position of edge (1, j) in BDgraph's upper-triangle (column-major) string
pos_y <- (2:p - 2) * (2:p - 1) / 2 + 1
y_names <- nodes[-1]

ind <- lapply(chains, function(ch) {
  f <- ch$fit
  M <- t(vapply(f$sample_graphs[f$all_graphs], function(s)
    as.integer(strsplit(s, "")[[1]][pos_y]), integer(p - 1)))
  colnames(M) <- y_names
  list(M = M, w = f$all_weights)
})
pip <- sapply(ind, function(x) colSums(x$M * x$w) / sum(x$w))   # 54 x 2
ess <- sapply(ind, function(x) apply(x$M, 2, function(v) if (var(v) == 0) NA else effectiveSize(mcmc(v))))
per_edge <- data.frame(short = y_names, pip_chain1 = pip[, 1], pip_chain2 = pip[, 2],
                       abs_diff = abs(pip[, 1] - pip[, 2]), ess_chain1 = ess[, 1], ess_chain2 = ess[, 2],
                       saved_samples = nrow(ind[[1]]$M))
write.csv(per_edge, "results/tables/diag_y_edges.csv", row.names = FALSE)

deg <- lapply(ind, function(x) rowSums(x$M))
summ <- data.frame(
  y_edges = length(y_names), saved_samples_per_chain = nrow(ind[[1]]$M),
  y_pip_correlation_between_chains = cor(pip[, 1], pip[, 2]),
  y_pip_mean_abs_diff = mean(per_edge$abs_diff), y_pip_max_abs_diff = max(per_edge$abs_diff),
  y_edges_on_different_sides_of_0.5 = sum((pip[, 1] > 0.5) != (pip[, 2] > 0.5)),
  y_ess_median = median(ess, na.rm = TRUE), y_ess_min = min(ess, na.rm = TRUE),
  y_degree_chain1_median = median(deg[[1]]), y_degree_chain2_median = median(deg[[2]]),
  y_degree_range = paste(range(unlist(deg)), collapse = "-"),
  weight_cv_chain1 = sd(ind[[1]]$w) / mean(ind[[1]]$w))
write.csv(summ, "results/tables/diag_summary.csv", row.names = FALSE)
print(t(summ))

# figure: running PIP of the 54 Y edges (both chains) + Y degree trace
blue <- "#257de0"; orange <- "#f47230"; ink <- "#191919"; ink2 <- "#666666"; grid <- "#e6e6e6"
png("results/figures/fig9_y_edge_diagnostics.png", width = 1600, height = 1000, res = 150)
layout(matrix(c(1, 2, 3, 3), 2, byrow = TRUE))
par(las = 1, col.axis = ink2, fg = ink2, family = "sans", mar = c(4.2, 4.5, 2.6, 1))
for (k in 1:2) {
  M <- ind[[k]]$M; w <- ind[[k]]$w
  run <- apply(M, 2, function(v) cumsum(v * w) / cumsum(w))
  matplot(run, type = "l", lty = 1, col = adjustcolor(c(blue, orange)[k], 0.35), ylim = c(0, 1), bty = "n",
          xlab = "Saved sample after burn-in", ylab = "Running PIP")
  abline(h = c(0.2, 0.5), col = ink2, lty = c(3, 2))
  title(sprintf("Chain %d: running PIP of the 54 Y edges", k), adj = 0, col.main = ink, cex.main = 0.95)
}
plot(deg[[1]], type = "l", col = blue, ylim = range(unlist(deg)), bty = "n",
     xlab = "Saved sample after burn-in", ylab = "Number of Y edges")
lines(deg[[2]], col = orange)
legend("topright", c("chain 1", "chain 2"), col = c(blue, orange), lwd = 2, bty = "n", text.col = ink, cex = 0.85)
title("Degree of Y along the chains (dotted line in the top panels: prior 0.2)", adj = 0, col.main = ink, cex.main = 0.95)
dev.off()
