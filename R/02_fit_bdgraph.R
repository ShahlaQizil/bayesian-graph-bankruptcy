# Fit one BDMCMC chain of the Gaussian copula graphical model on the training data.
# Usage: Rscript R/02_fit_bdgraph.R <chain number: 1 or 2>
suppressMessages(library(BDgraph))
source("R/config.R")
chain <- as.integer(commandArgs(trailingOnly = TRUE)[1])
stopifnot(chain %in% seq_along(CHAIN_SEEDS))

d <- readRDS("data/prepared.rds")
D <- cbind(Y = d$ytr, d$Xtr)
not_cont <- as.integer(vapply(D, function(v) length(unique(v)) <= 2, logical(1)))
cat("non-continuous nodes:", names(D)[not_cont == 1], "\n")

set.seed(CHAIN_SEEDS[chain])
t0 <- Sys.time()
fit <- bdgraph(D, method = "gcgm", algorithm = "bdmcmc", iter = ITER, burnin = BURNIN,
               not.cont = not_cont, g.prior = 0.2, df.prior = 3, g.start = "empty",
               save = TRUE, cores = 1, verbose = FALSE)
elapsed <- as.numeric(difftime(Sys.time(), t0, units = "mins"))
dir.create("fits", showWarnings = FALSE)
saveRDS(list(fit = fit, nodes = names(D), seed = CHAIN_SEEDS[chain],
             minutes = elapsed), sprintf("fits/chain%d.rds", chain))
cat(sprintf("chain %d done in %.1f min\n", chain, elapsed))
