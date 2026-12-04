# Q1-Q3 of ANALYSIS_PLAN.md: graph summaries, prediction models M1-M4,
# test-set metrics with bootstrap intervals, and structural uncertainty.
suppressMessages({ library(glmnet); library(logistf) })
source("R/config.R")
d <- readRDS("data/prepared.rds")
chains <- lapply(seq_along(CHAIN_SEEDS), function(k) readRDS(sprintf("fits/chain%d.rds", k)))
nodes <- chains[[1]]$nodes
p <- length(nodes)
tab <- function(x, f) write.csv(x, file.path("results/tables", f), row.names = FALSE)
lookup <- d$lookup
label <- function(s) lookup$name[match(s, lookup$short)]

# ---------------------------------------------------------------- graphs ----
# decode BDgraph's saved graphs: each string is the upper triangle, column-major
decode <- function(s) {
  v <- as.integer(strsplit(s, "")[[1]])
  G <- matrix(0L, p, p, dimnames = list(nodes, nodes))
  G[upper.tri(G)] <- v
  G + t(G)
}
graph_table <- function(ch) {
  f <- ch$fit
  w <- f$graph_weights / sum(f$graph_weights)
  mats <- lapply(f$sample_graphs, decode)
  list(mats = mats, w = w)
}
gt <- lapply(chains, graph_table)

pip_matrix <- function(g) Reduce(`+`, Map(`*`, g$mats, g$w))
pip <- lapply(gt, pip_matrix)
pip_pooled <- (pip[[1]] + pip[[2]]) / 2

# sanity check against BDgraph's own computation
chk <- max(abs(BDgraph::plinks(chains[[1]]$fit, round = 10) -
               pip[[1]] * upper.tri(pip[[1]])))
stopifnot(chk < 1e-6)

ut <- upper.tri(pip[[1]])
conv <- data.frame(
  chain1_minutes = chains[[1]]$minutes, chain2_minutes = chains[[2]]$minutes,
  distinct_graphs_chain1 = length(gt[[1]]$w), distinct_graphs_chain2 = length(gt[[2]]$w),
  edge_pip_correlation = cor(pip[[1]][ut], pip[[2]][ut]),
  edge_pip_max_abs_diff = max(abs(pip[[1]][ut] - pip[[2]][ut])),
  edges_pip_gt_0.5_chain1 = sum(pip[[1]][ut] > 0.5),
  edges_pip_gt_0.5_chain2 = sum(pip[[2]][ut] > 0.5),
  y_nbhd_chain1 = paste(nodes[-1][pip[[1]]["Y", -1] > 0.5], collapse = " "),
  y_nbhd_chain2 = paste(nodes[-1][pip[[2]]["Y", -1] > 0.5], collapse = " "))
conv$y_nbhd_agree <- conv$y_nbhd_chain1 == conv$y_nbhd_chain2
tab(conv, "convergence.csv")

# graph-size trace (every saved iteration after burn-in)
trace <- do.call(rbind, lapply(seq_along(chains), function(k) {
  f <- chains[[k]]$fit
  size <- vapply(f$sample_graphs, function(s) sum(as.integer(strsplit(s, "")[[1]])), numeric(1))
  data.frame(chain = k, step = seq_along(f$all_graphs), size = size[f$all_graphs])
}))
saveRDS(trace, "fits/trace.rds")

y_pip <- data.frame(short = nodes[-1], name = label(nodes[-1]),
                    pip_chain1 = pip[[1]]["Y", -1], pip_chain2 = pip[[2]]["Y", -1],
                    pip_pooled = pip_pooled["Y", -1])
y_pip <- y_pip[order(-y_pip$pip_pooled), ]
tab(y_pip, "y_edge_pip.csv")
saveRDS(pip_pooled, "fits/pip_pooled.rds")

# ------------------------------------------------------- normal scores ----
ns_fit <- function(x) { n <- length(x); Fn <- ecdf(x)
  function(z) qnorm(pmin(pmax(Fn(z) * n / (n + 1), 1 / (n + 1)), n / (n + 1))) }
Ztr <- d$Xtr; Zte <- d$Xte
for (v in names(Ztr)) {
  if (length(unique(Ztr[[v]])) <= 2) next          # binary flag stays 0/1
  f <- ns_fit(Ztr[[v]]); Ztr[[v]] <- f(Ztr[[v]]); Zte[[v]] <- f(Zte[[v]])
}
ytr <- d$ytr; yte <- d$yte

# --------------------------------------------------------------- models ----
firth_used <- character(0)
fit_logit <- function(vars, tag) {
  df <- data.frame(y = ytr, Ztr[, vars, drop = FALSE])
  form <- if (length(vars)) reformulate(vars, "y") else y ~ 1
  warn <- FALSE
  m <- withCallingHandlers(glm(form, binomial, df),
         warning = function(w) { warn <<- TRUE; invokeRestart("muffleWarning") })
  if (warn || !m$converged) {
    firth_used <<- c(firth_used, tag)
    m <- logistf(form, df)
  }
  function(Z) {
    X <- cbind(1, as.matrix(Z[, vars, drop = FALSE]))
    plogis(drop(X %*% coef(m)[c("(Intercept)", vars)]))
  }
}

pred <- list()
m1_vars <- c("x54", "x68", "x01", "x36")
pred$M1_Altman_type <- fit_logit(m1_vars, "M1")(Zte)

set.seed(SEED)
foldid <- integer(length(ytr))
for (cl in 0:1) { i <- which(ytr == cl); foldid[i] <- sample(rep_len(1:10, length(i))) }
cvl <- cv.glmnet(as.matrix(Ztr), ytr, family = "binomial", foldid = foldid)
pred$M2_Lasso <- drop(predict(cvl, as.matrix(Zte), s = "lambda.min", type = "response"))
lasso_coef <- coef(cvl, s = "lambda.min")
lasso_vars <- setdiff(rownames(lasso_coef)[as.vector(lasso_coef != 0)], "(Intercept)")

m3_vars <- y_pip$short[y_pip$pip_pooled > 0.5]
pred$M3_Graph_MPM <- fit_logit(m3_vars, "M3")(Zte)

# M4: Bayesian model averaging over Markov blankets of Y, both chains pooled
mb <- do.call(rbind, lapply(seq_along(gt), function(k) {
  data.frame(mb = vapply(gt[[k]]$mats, function(G) paste(nodes[-1][G["Y", -1] == 1], collapse = " "),
                         character(1)),
             w = gt[[k]]$w / length(gt))
}))
mb <- aggregate(w ~ mb, mb, sum)
mb <- mb[order(-mb$w), ]
P <- vapply(seq_len(nrow(mb)), function(i) {
  vars <- if (nzchar(mb$mb[i])) strsplit(mb$mb[i], " ")[[1]] else character(0)
  fit_logit(vars, paste0("M4:", mb$mb[i]))(Zte)
}, numeric(nrow(Zte)))
P <- matrix(P, nrow = nrow(Zte))
pred$M4_Graph_BMA <- drop(P %*% mb$w)
tab(transform(mb, size = lengths(strsplit(mb$mb, " "))), "y_markov_blankets.csv")

model_vars <- data.frame(
  model = names(pred),
  n_predictors = c(length(m1_vars), length(lasso_vars), length(m3_vars),
                   sum(mb$w * lengths(strsplit(mb$mb, " ")))),
  predictors = c(paste(m1_vars, collapse = " "), paste(lasso_vars, collapse = " "),
                 paste(m3_vars, collapse = " "),
                 sprintf("%d distinct Markov blankets (top weight %.2f)", nrow(mb), mb$w[1])),
  firth = c(any(firth_used == "M1"), FALSE, any(firth_used == "M3"),
            sum(startsWith(firth_used, "M4:")) > 0))
tab(model_vars, "model_predictors.csv")

# -------------------------------------------------------------- metrics ----
auc <- function(y, p) { r <- rank(p); n1 <- sum(y); n0 <- length(y) - n1
  (sum(r[y == 1]) - n1 * (n1 + 1) / 2) / (n1 * n0) }
clip <- function(p) pmin(pmax(p, 1e-12), 1 - 1e-12)
metrics <- function(y, p) {
  p <- clip(p); lp <- qlogis(p)
  c(AUC = auc(y, p), Brier = mean((y - p)^2),
    LogLoss = -mean(y * log(p) + (1 - y) * log(1 - p)),
    CalIntercept = unname(coef(glm(y ~ 1 + offset(lp), binomial))[1]),
    CalSlope = unname(coef(glm(y ~ lp, binomial))[2]))
}
point <- t(vapply(pred, function(p) metrics(yte, p), numeric(5)))

set.seed(SEED)
i1 <- which(yte == 1); i0 <- which(yte == 0)
B <- 2000
boot <- array(NA_real_, c(B, length(pred), 5), list(NULL, names(pred), colnames(point)))
for (b in seq_len(B)) {
  i <- c(sample(i1, replace = TRUE), sample(i0, replace = TRUE))
  for (m in names(pred)) boot[b, m, ] <- suppressWarnings(metrics(yte[i], pred[[m]][i]))
}
ci <- function(x) quantile(x, c(0.025, 0.975), na.rm = TRUE)
res <- do.call(rbind, lapply(names(pred), function(m) {
  do.call(rbind, lapply(colnames(point), function(s) {
    q <- ci(boot[, m, s])
    data.frame(model = m, metric = s, estimate = point[m, s], lo95 = q[1], hi95 = q[2])
  }))
}))
tab(res, "test_metrics.csv")
diffs <- do.call(rbind, lapply(setdiff(names(pred), "M2_Lasso"), function(m) {
  do.call(rbind, lapply(c("AUC", "LogLoss"), function(s) {
    dd <- boot[, m, s] - boot[, "M2_Lasso", s]; q <- ci(dd)
    data.frame(model = m, vs = "M2_Lasso", metric = s,
               difference = point[m, s] - point["M2_Lasso", s], lo95 = q[1], hi95 = q[2])
  }))
}))
tab(diffs, "test_differences_vs_lasso.csv")

# ------------------------------------------------- structural uncertainty ----
wq <- function(x, w, q) { o <- order(x); cw <- cumsum(w[o]) / sum(w); x[o][findInterval(q, cw) + 1] }
base_rate <- mean(ytr)
su <- data.frame(
  y = yte, p_bma = pred$M4_Graph_BMA,
  sd = apply(P, 1, function(x) sqrt(sum(mb$w * (x - sum(mb$w * x))^2))),
  q05 = apply(P, 1, wq, w = mb$w, q = 0.05),
  q95 = apply(P, 1, wq, w = mb$w, q = 0.95))
su$width <- su$q95 - su$q05
su$crosses_base_rate <- su$q05 < base_rate & su$q95 > base_rate
saveRDS(list(su = su, pred = pred, yte = yte, base_rate = base_rate), "fits/predictions.rds")
summ <- function(g, s) data.frame(group = g, n = nrow(s),
  median_sd = median(s$sd), p90_sd = unname(quantile(s$sd, 0.9)),
  median_width_5_95 = median(s$width), p90_width_5_95 = unname(quantile(s$width, 0.9)),
  max_width_5_95 = max(s$width), share_crossing_base_rate = mean(s$crosses_base_rate))
tab(rbind(summ("all test firms", su), summ("events (bankrupt)", su[su$y == 1, ]),
          summ("non-events", su[su$y == 0, ])), "structural_uncertainty.csv")

cat("Firth used for:", if (length(firth_used)) length(firth_used) else 0, "fits\n")
print(conv, row.names = FALSE)
print(head(y_pip, 15), row.names = FALSE)
print(model_vars, row.names = FALSE)
print(round(point, 4))
print(diffs, row.names = FALSE)
print(read.csv("results/tables/structural_uncertainty.csv"))
