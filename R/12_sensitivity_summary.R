# D5b summary: one row per run (main chains for reference).
main <- lapply(1:2, function(k) readRDS(sprintf("fits/chain%d.rds", k)))
pip_main <- readRDS("fits/pip_pooled.rds")
cont_density <- function(P) { keep <- !rownames(P) %in% c("Y", "x85"); Q <- P[keep, keep]; mean(Q[upper.tri(Q)] > 0.5) }
ypip <- function(P) P["Y", colnames(P) != "Y"]
# Bayes factor of each Y edge in the main fit (prior 0.2): posterior odds / prior odds
bf_main <- (ypip(pip_main) / (1 - ypip(pip_main))) / (0.2 / 0.8)
implied <- function(g) { po <- bf_main * g / (1 - g); mean(po / (1 + po)) }

row <- function(run, settings, P, minutes, g) data.frame(
  run = run, settings = settings, minutes = round(minutes, 1),
  y_pip_min = min(ypip(P)), y_pip_mean = mean(ypip(P)), y_pip_max = max(ypip(P)),
  y_pip_mean_if_main_bayes_factors_held = if (is.na(g)) NA else implied(g),
  cont_density = cont_density(P))
rows <- list(row("main (2 chains pooled)", "gcgm bdmcmc, g.start empty, g.prior 0.2, 20k/10k",
                 pip_main, main[[1]]$minutes + main[[2]]$minutes, 0.2))
spec <- list(
  start_full = list("g.start = \"full\"", 0.2),
  prior_005  = list("g.prior = 0.05", 0.05),
  prior_05   = list("g.prior = 0.5", 0.5),
  long       = list("60k iterations / 30k burn-in", 0.2),
  ssgraph    = list("ssgraph::ssgraph(method = \"gcgm\"), spike-and-slab, default var1/var2/lambda, 20k/10k", NA))
for (r in names(spec)) {
  f <- sprintf("fits/sens_%s.rds", r)
  if (!file.exists(f)) { rows <- c(rows, list(data.frame(run = r, settings = paste(spec[[r]][[1]], "(NOT RUN)"),
    minutes = NA, y_pip_min = NA, y_pip_mean = NA, y_pip_max = NA,
    y_pip_mean_if_main_bayes_factors_held = NA, cont_density = NA))); next }
  s <- readRDS(f)
  rows <- c(rows, list(row(r, spec[[r]][[1]], s$pip, s$minutes, spec[[r]][[2]])))
}
res <- do.call(rbind, rows)
write.csv(res, "results/tables/sensitivity.csv", row.names = FALSE)
print(res, digits = 3)
