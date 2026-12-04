# Summarise the post-hoc controls (DEVIATIONS.md, D1): table + figure.
blue <- "#257de0"; orange <- "#f47230"; ink <- "#191919"; ink2 <- "#666666"; grid <- "#e6e6e6"
main <- read.csv("results/tables/y_edge_pip.csv")
C <- lapply(c(C1 = "C1", C2 = "C2", C3 = "C3"), function(k) readRDS(sprintf("fits/control_%s.rds", k)))

ypip <- function(ctrl) { p <- C[[ctrl]]$pip["Y", ]; p[names(p) != "Y"] }
p1 <- ypip("C1"); real <- setdiff(names(p1), c("noise_cont", "noise_bin"))
others <- function(v) { p <- C$C1$pip[v, ]; p[!names(p) %in% c("Y", v)] }

rows <- list(
  data.frame(analysis = "Main (real Y, 3.2%)", edge_group = "54 real predictors",
             n = nrow(main), mean_pip = mean(main$pip_pooled),
             min_pip = min(main$pip_pooled), max_pip = max(main$pip_pooled)),
  data.frame(analysis = "C1 negative control", edge_group = "54 real predictors",
             n = length(real), mean_pip = mean(p1[real]), min_pip = min(p1[real]), max_pip = max(p1[real])),
  data.frame(analysis = "C1 negative control", edge_group = "Y - noise_cont",
             n = 1, mean_pip = p1["noise_cont"], min_pip = p1["noise_cont"], max_pip = p1["noise_cont"]),
  data.frame(analysis = "C1 negative control", edge_group = "Y - noise_bin",
             n = 1, mean_pip = p1["noise_bin"], min_pip = p1["noise_bin"], max_pip = p1["noise_bin"]),
  data.frame(analysis = "C1 negative control", edge_group = "noise_cont - 54 predictors",
             n = 54, mean_pip = mean(others("noise_cont")[real]), min_pip = min(others("noise_cont")[real]),
             max_pip = max(others("noise_cont")[real])),
  data.frame(analysis = "C1 negative control", edge_group = "noise_bin - 54 predictors",
             n = 54, mean_pip = mean(others("noise_bin")[real]), min_pip = min(others("noise_bin")[real]),
             max_pip = max(others("noise_bin")[real])))
for (k in c("C2", "C3")) {
  p <- ypip(k); tr <- C[[k]]$truth; prev <- sprintf("%.1f%%", 100 * mean(C[[k]]$y))
  lab <- sprintf("%s positive control (simulated Y, %s)", k, prev)
  rows <- c(rows, list(
    data.frame(analysis = lab, edge_group = "3 true edges", n = 3, mean_pip = mean(p[tr]),
               min_pip = min(p[tr]), max_pip = max(p[tr])),
    data.frame(analysis = lab, edge_group = "51 other edges", n = 51, mean_pip = mean(p[!names(p) %in% tr]),
               min_pip = min(p[!names(p) %in% tr]), max_pip = max(p[!names(p) %in% tr]))))
}
res <- do.call(rbind, rows); rownames(res) <- NULL
write.csv(res, "results/tables/controls_summary.csv", row.names = FALSE)
print(res, digits = 3)

# figure: Y-edge PIPs per analysis, special edges highlighted
png("results/figures/fig7_controls.png", width = 1500, height = 800, res = 150)
par(family = "sans", col.axis = ink2, fg = ink2, las = 1, mar = c(4.5, 17, 3.2, 1))
labs <- c("Main analysis (real Y, 3.2%)", "C1 negative control (real Y + noise)",
          sprintf("C2 simulated Y, %.1f%%", 100 * mean(C$C2$y)),
          sprintf("C3 simulated Y, %.1f%%", 100 * mean(C$C3$y)))
plot(NA, xlim = c(0, 1), ylim = c(0.5, 4.5), yaxt = "n", bty = "n", xaxs = "i",
     xlab = "Posterior inclusion probability of edges to Y", ylab = "")
abline(v = seq(0, 1, 0.25), col = grid)
axis(2, at = 4:1, labels = labs, tick = FALSE, col.axis = ink, cex.axis = 0.85)
set.seed(1); jit <- function(n) runif(n, -0.18, 0.18)
strip <- function(y, p, hot) {
  points(p[!hot], y + jit(sum(!hot)), pch = 16, col = adjustcolor(blue, 0.55), cex = 0.9)
  points(p[hot], rep(y, sum(hot)), pch = 21, bg = orange, col = "white", cex = 1.6)
}
strip(4, main$pip_pooled, rep(FALSE, nrow(main)))
strip(3, p1, names(p1) %in% c("noise_cont", "noise_bin"))
for (k in c("C2", "C3")) { p <- ypip(k); strip(if (k == "C2") 2 else 1, p, names(p) %in% C[[k]]$truth) }
legend("bottomright", c("real predictor", "noise column (C1) / true edge (C2, C3)"), pch = c(16, 21),
       col = c(adjustcolor(blue, 0.55), "white"), pt.bg = c(NA, orange), pt.cex = c(0.9, 1.6),
       bty = "n", text.col = ink, cex = 0.8, inset = c(0, -0.02))
title("Post-hoc controls: can the graph find the outcome's neighbours?", adj = 0, col.main = ink, cex.main = 1)
dev.off()
