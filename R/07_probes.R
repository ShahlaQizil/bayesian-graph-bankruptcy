# Post-hoc probes (DEVIATIONS.md, D2): is the near-complete graph caused by the
# binary nodes? Same continuous predictors + an independent N(0,1) noise column,
# with the binary nodes (Y and Liability-Assets Flag) removed. 5,000 iterations each.
suppressMessages(library(BDgraph))
d <- readRDS("data/prepared.rds")
X <- d$Xtr; X$x85 <- NULL
set.seed(501); X$noise_cont <- rnorm(nrow(X))
ns <- function(x) qnorm(rank(x) / (length(x) + 1))
Z <- as.data.frame(lapply(X, ns))
runs <- list(
  "gcgm, bdmcmc, continuous only" = function() bdgraph(X, method = "gcgm", algorithm = "bdmcmc", iter = 5000, cores = 1,
                                                       not.cont = rep(0L, ncol(X)), verbose = FALSE),
  "ggm on normal scores, bdmcmc"  = function() bdgraph(Z, method = "ggm", algorithm = "bdmcmc", iter = 5000, cores = 1, verbose = FALSE),
  "ggm on normal scores, bd-dmh"  = function() bdgraph(Z, method = "ggm", algorithm = "bd-dmh", iter = 5000, cores = 1, verbose = FALSE))
dens <- function(P, drop = character(0)) {
  keep <- !rownames(P) %in% c(drop, "noise_cont"); Q <- P[keep, keep]; mean(Q[upper.tri(Q)] > 0.5)
}
noise <- function(P) { v <- P["noise_cont", !colnames(P) %in% c("noise_cont", "Y", "x85", "noise_bin")]
  c(mean(v), max(v)) }
res <- do.call(rbind, lapply(names(runs), function(nm) {
  set.seed(7); P <- plinks(runs[[nm]](), round = 10); P <- P + t(P)
  data.frame(run = nm, binary_nodes = "none", density_continuous = dens(P),
             noise_pip_mean = noise(P)[1], noise_pip_max = noise(P)[2])
}))
# the same quantities from the saved main fit and controls (binary nodes present)
pm <- readRDS("fits/pip_pooled.rds")
res <- rbind(res, data.frame(run = "main fit (gcgm, 2 chains)", binary_nodes = "Y 3.2% + flag",
                             density_continuous = dens(pm, c("Y", "x85")), noise_pip_mean = NA, noise_pip_max = NA))
for (k in c("C1", "C2", "C3")) {
  c_ <- readRDS(sprintf("fits/control_%s.rds", k)); P <- c_$pip
  res <- rbind(res, data.frame(run = sprintf("control %s (gcgm)", k),
    binary_nodes = sprintf("Y %.1f%% + flag%s", 100 * mean(c_$y), if (k == "C1") " + noise_bin" else ""),
    density_continuous = dens(P, c("Y", "x85", "noise_bin")),
    noise_pip_mean = if (k == "C1") noise(P)[1] else NA, noise_pip_max = if (k == "C1") noise(P)[2] else NA))
}
rownames(res) <- NULL
write.csv(res, "results/tables/probes_binary_nodes.csv", row.names = FALSE)
print(res, digits = 3)
