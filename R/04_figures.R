# Figures for the README (static PNG). Palette: validated default categorical
# slots (blue #257de0, orange #f47230); text in neutral inks.
source("R/config.R")
blue <- "#257de0"; orange <- "#f47230"; ink <- "#191919"; ink2 <- "#666666"; grid <- "#e6e6e6"
d      <- readRDS("data/prepared.rds")
pip    <- readRDS("fits/pip_pooled.rds")
trace  <- readRDS("fits/trace.rds")
pr     <- readRDS("fits/predictions.rds")
y_pip  <- read.csv("results/tables/y_edge_pip.csv")
out <- function(f, w, h, expr) {
  png(file.path("results/figures", f), width = w, height = h, res = 150)
  op <- par(family = "sans", col.axis = ink2, col.lab = ink, fg = ink2, las = 1)
  on.exit({ par(op); dev.off() })
  expr
}
short_name <- function(s, n = 46) ifelse(nchar(s) > n, paste0(substr(s, 1, n - 1), "…"), s)

# 1. Posterior inclusion probability of each predictor's edge to bankruptcy
out("fig1_y_edge_pip.png", 1500, 1050, {
  top <- head(y_pip, 20)[20:1, ]
  par(mar = c(4.2, 21, 2.6, 1))
  plot(NA, xlim = c(0, 1), ylim = c(0.5, 20.5), yaxt = "n", xlab = "Posterior inclusion probability of the edge to Bankrupt",
       ylab = "", bty = "n", xaxs = "i")
  abline(v = seq(0, 1, 0.25), col = grid); abline(v = 0.5, col = ink2, lty = 2)
  axis(2, at = 1:20, labels = short_name(top$name), tick = FALSE, cex.axis = 0.8, col.axis = ink)
  segments(pmin(top$pip_chain1, top$pip_chain2), 1:20, pmax(top$pip_chain1, top$pip_chain2), 1:20, col = grid, lwd = 2)
  points(top$pip_chain1, 1:20, pch = 21, bg = blue, col = "white", cex = 1.4)
  points(top$pip_chain2, 1:20, pch = 21, bg = orange, col = "white", cex = 1.4)
  legend("bottomright", c("chain 1", "chain 2"), pch = 21, pt.bg = c(blue, orange), col = "white",
         pt.cex = 1.4, bty = "n", text.col = ink, cex = 0.85)
  title("Which ratios are directly linked to bankruptcy? (top 20 of 54)", adj = 0, col.main = ink, cex.main = 1)
})

# 2. Chain agreement over all edges
out("fig2_chain_agreement.png", 900, 900, {
  ut <- upper.tri(pip)
  c1 <- readRDS("fits/chain1.rds"); c2 <- readRDS("fits/chain2.rds")
  p1 <- BDgraph::plinks(c1$fit, round = 10); p2 <- BDgraph::plinks(c2$fit, round = 10)
  par(mar = c(4.5, 4.5, 2.6, 1))
  plot(p1[ut], p2[ut], pch = 16, col = adjustcolor(blue, 0.5), cex = 0.7, xlim = c(0, 1), ylim = c(0, 1),
       xlab = "Edge PIP, chain 1", ylab = "Edge PIP, chain 2", bty = "n")
  abline(0, 1, col = ink2, lty = 2)
  title(sprintf("Two independent chains, %d edges (r = %.3f)", sum(ut), cor(p1[ut], p2[ut])),
        adj = 0, col.main = ink, cex.main = 1)
})

# 3. Trace of graph size
out("fig3_trace.png", 1400, 650, {
  par(mar = c(4.5, 4.5, 2.6, 1))
  rng <- range(trace$size)
  plot(NA, xlim = range(trace$step), ylim = rng, xlab = "Saved iteration after burn-in",
       ylab = "Number of edges", bty = "n")
  for (k in 1:2) with(trace[trace$chain == k, ], lines(step, size, col = c(blue, orange)[k], lwd = 1))
  legend("topright", c("chain 1", "chain 2"), col = c(blue, orange), lwd = 2, bty = "n", text.col = ink, cex = 0.85)
  title("Graph size along the two chains", adj = 0, col.main = ink, cex.main = 1)
})

# 4. Calibration on the test set: small multiples, 5 risk-quantile bins
out("fig4_calibration.png", 1400, 1250, {
  par(mfrow = c(2, 2), mar = c(4.3, 5.6, 2.4, 1), oma = c(0, 0.5, 2, 0), mgp = c(4.2, 0.8, 0))
  lims <- c(0.001, 0.6)
  for (m in names(pr$pred)) {
    p <- pr$pred[[m]]; y <- pr$yte
    bin <- cut(p, unique(quantile(p, seq(0, 1, 0.2))), include.lowest = TRUE)
    obs <- tapply(y, bin, mean); n <- tapply(y, bin, length); k <- tapply(y, bin, sum); pm <- tapply(p, bin, mean)
    wil <- t(mapply(function(k, n) suppressWarnings(prop.test(k, n, correct = FALSE)$conf.int), k, n))
    plot(NA, log = "xy", xlim = lims, ylim = lims, xlab = "Mean predicted risk", ylab = "Observed share bankrupt", bty = "n")
    abline(0, 1, col = ink2, lty = 2)
    segments(pm, pmax(wil[, 1], lims[1]), pm, wil[, 2], col = blue, lwd = 2)
    points(pm, pmax(obs, lims[1]), pch = 21, bg = blue, col = "white", cex = 1.5)
    rug(pmin(pmax(p, lims[1]), lims[2]), col = adjustcolor(ink2, 0.15))
    title(gsub("_", " ", m), adj = 0, col.main = ink, cex.main = 1)
  }
  mtext("  Calibration on the test set (2,046 firms, 66 bankruptcies): 5 risk bins, 95% Wilson intervals; bins with 0 events drawn at the axis floor",
        outer = TRUE, adj = 0, col = ink, cex = 0.8, line = 0.5)
})

# 5. Structural uncertainty per test firm
out("fig5_structural_uncertainty.png", 1500, 750, {
  su <- pr$su[order(pr$su$p_bma), ]; x <- seq_len(nrow(su))
  par(mar = c(4.5, 5.6, 2.6, 1), mgp = c(4.2, 0.8, 0))
  plot(NA, xlim = range(x), ylim = range(c(su$q05, su$q95, 1e-4)), log = "y", bty = "n",
       xlab = "Test firms, sorted by model-averaged risk", ylab = "Predicted risk (log scale)")
  col <- ifelse(su$y == 1, orange, adjustcolor(blue, 0.35))
  segments(x, su$q05, x, su$q95, col = col, lwd = ifelse(su$y == 1, 1.6, 0.8))
  points(x[su$y == 1], su$p_bma[su$y == 1], pch = 21, bg = orange, col = "white", cex = 0.9)
  abline(h = pr$base_rate, col = ink2, lty = 2)
  text(40, pr$base_rate, "training base rate (3.2%)", adj = c(0, -0.5), col = ink2, cex = 0.75)
  legend("topleft", c("non-bankrupt firm: 5-95% range across graphs", "bankrupt firm (dot = averaged risk)"),
         col = c(adjustcolor(blue, 0.6), orange), lwd = 2, bty = "n", text.col = ink, cex = 0.8)
  title("How much does a firm's predicted risk change across plausible graphs?", adj = 0, col.main = ink, cex.main = 1)
})

# 6. Full posterior edge-probability matrix (Y first): how dense is the graph?
out("fig6_pip_heatmap.png", 1200, 1150, {
  ramp <- colorRampPalette(c("#ffffff", "#cce3fd", "#84b9f3", "#338ced", "#2370cd", "#0f4a96", "#0e3d7e"))(100)
  M <- pip; diag(M) <- NA; p <- nrow(M)
  par(mar = c(3.5, 3.5, 4.2, 6.5))
  image(1:p, 1:p, M[, p:1], col = ramp, zlim = c(0, 1), axes = FALSE, xlab = "", ylab = "", useRaster = TRUE)
  b <- which(rownames(M) == "x85")
  axis(1, at = c(1, b), labels = c("Y", "flag"), tick = FALSE, col.axis = orange, font = 2, line = -0.6)
  axis(2, at = c(p, p + 1 - b), labels = c("Y", "flag"), tick = FALSE, col.axis = orange, font = 2, line = -0.6)
  rect(b - 0.5, 0.5, b + 0.5, p + 0.5, border = orange, lwd = 1.5)
  mtext("54 predictors (training order)", side = 1, line = 1.6, col = ink2, cex = 0.8, adj = 0.55)
  rect(0.5, p - 0.5, p + 0.5, p + 0.5, border = orange, lwd = 1.5)
  ut <- upper.tri(pip)
  title(sprintf("Posterior edge probabilities: %d of %d edges have PIP > 0.5
The two binary nodes (outlined: Y and Liability-Assets Flag) sit near 0.5",
                sum(pip[ut] > 0.5), sum(ut)), adj = 0, col.main = ink, cex.main = 0.95)
  par(new = TRUE, mar = c(8, 0, 8, 2.2), fig = c(0.93, 1, 0, 1))
  image(1, seq(0, 1, length.out = 100), t(seq(0, 1, length.out = 100)), col = ramp, axes = FALSE, xlab = "", ylab = "")
  axis(4, at = seq(0, 1, 0.25), las = 1, cex.axis = 0.75, col.axis = ink2, tick = FALSE, line = -0.6)
  mtext("PIP", side = 3, line = 0.4, col = ink2, cex = 0.8)
})
cat("figures written\n")
