# D5b (DEVIATIONS.md): sensitivity runs on the real training data. One chain each,
# main-fit settings (gcgm, 55 nodes, 20,000 iterations, 10,000 burn-in,
# g.prior 0.2, df.prior 3, g.start "empty") except for the one setting named.
# Usage: Rscript R/11_sensitivity.R <start_full|prior_005|prior_05|long|ssgraph|ssgraph_time>
suppressMessages(library(BDgraph))
source("R/config.R")
run <- commandArgs(trailingOnly = TRUE)[1]
d <- readRDS("data/prepared.rds")
D <- cbind(Y = d$ytr, d$Xtr)
not_cont <- as.integer(vapply(D, function(v) length(unique(v)) <= 2, logical(1)))
set.seed(33)
t0 <- Sys.time()
bd <- function(...) {
  a <- modifyList(list(data = D, method = "gcgm", algorithm = "bdmcmc", iter = ITER, burnin = BURNIN,
                       not.cont = not_cont, g.prior = 0.2, df.prior = 3, g.start = "empty",
                       save = FALSE, cores = 1, verbose = FALSE), list(...))
  do.call(bdgraph, a)
}
ss <- function(iter, burnin) {
  suppressMessages(library(ssgraph))
  ssgraph::ssgraph(D, method = "gcgm", not.cont = not_cont, iter = iter, burnin = burnin,
                   g.prior = 0.2, g.start = "empty", save = FALSE, cores = 1, verbose = FALSE)
}
fit <- switch(run,
  start_full   = bd(g.start = "full"),
  prior_005    = bd(g.prior = 0.05),
  prior_05     = bd(g.prior = 0.5),
  long         = bd(iter = 3 * ITER, burnin = 3 * BURNIN),
  ssgraph      = ss(ITER, BURNIN),
  ssgraph_time = ss(500, 250),
  stop("unknown run"))
mins <- as.numeric(difftime(Sys.time(), t0, units = "mins"))
if (run == "ssgraph_time") {
  cat(sprintf("ssgraph timing: 500 iterations %.2f min -> projected %d iterations %.0f min\n",
              mins, ITER, mins * ITER / 500))
  quit(save = "no")
}
P <- BDgraph::plinks(fit, round = 10); P <- pmax(P, t(P))
dimnames(P) <- list(names(D), names(D))
dir.create("fits", showWarnings = FALSE)
saveRDS(list(pip = P, minutes = mins, run = run), sprintf("fits/sens_%s.rds", run))
cat(sprintf("%s done in %.1f min\n", run, mins))
