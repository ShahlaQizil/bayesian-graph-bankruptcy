# Data preparation. Every data-driven rule below is estimated on the TRAINING
# split only and never looks at the outcome, so the test split stays untouched.
#
# Rules (fixed in ANALYSIS_PLAN.md before any model was fitted):
#  R1  drop constant columns
#  R2  all predictors are documented as normalised to [0, 1]; values > 1 are
#      encoding artefacts (e.g. 9.99e9). If > 1% of training values in a column
#      are > 1, drop the column; otherwise set those values to NA and impute the
#      training median.
#  R3  redundancy: if |Spearman rho| > 0.95 between two columns (training data),
#      keep the one that comes first in the original column order.
#  Split: stratified 70/30 by outcome, seed from config.

source("R/config.R")
raw <- read.csv("data/data.csv", check.names = FALSE, fileEncoding = "UTF-8")
names(raw) <- trimws(names(raw))
y_name <- "Bankrupt?"
y <- raw[[y_name]]
X <- raw[, setdiff(names(raw), y_name)]
log_lines <- c(sprintf("rows %d, predictors %d, events %d (%.2f%%)",
                       nrow(X), ncol(X), sum(y), 100 * mean(y)))

# stratified split
set.seed(SEED)
idx1 <- which(y == 1); idx0 <- which(y == 0)
train_idx <- sort(c(sample(idx1, round(0.7 * length(idx1))),
                    sample(idx0, round(0.7 * length(idx0)))))
test_idx  <- setdiff(seq_len(nrow(X)), train_idx)
Xtr <- X[train_idx, ]; Xte <- X[test_idx, ]

# R1
const <- names(Xtr)[vapply(Xtr, function(v) length(unique(v)) == 1, logical(1))]
log_lines <- c(log_lines, paste("R1 constant, dropped:", paste(const, collapse = "; ")))
Xtr <- Xtr[, setdiff(names(Xtr), const)]; Xte <- Xte[, names(Xtr)]

# R2
share_gt1 <- vapply(Xtr, function(v) mean(v > 1), numeric(1))
drop_r2 <- names(share_gt1)[share_gt1 > 0.01]
fix_r2  <- names(share_gt1)[share_gt1 > 0 & share_gt1 <= 0.01]
log_lines <- c(log_lines,
  sprintf("R2 dropped (>1%% of values > 1): %d columns: %s", length(drop_r2),
          paste(sprintf("%s [%.1f%%]", drop_r2, 100 * share_gt1[drop_r2]), collapse = "; ")),
  sprintf("R2 repaired (values > 1 -> training median): %d columns: %s", length(fix_r2),
          paste(sprintf("%s [%d train / %d test]", fix_r2,
                        vapply(fix_r2, function(v) sum(Xtr[[v]] > 1), integer(1)),
                        vapply(fix_r2, function(v) sum(Xte[[v]] > 1), integer(1))),
                collapse = "; ")))
Xtr <- Xtr[, setdiff(names(Xtr), drop_r2)]; Xte <- Xte[, names(Xtr)]
for (v in fix_r2) {
  med <- median(Xtr[[v]][Xtr[[v]] <= 1])
  Xtr[[v]][Xtr[[v]] > 1] <- med
  Xte[[v]][Xte[[v]] > 1] <- med
}
# test values > 1 in columns that were clean in training: same repair
for (v in names(Xte)) {
  bad <- Xte[[v]] > 1
  if (any(bad)) {
    log_lines <- c(log_lines, sprintf("R2 test-only repair: %s (%d values)", v, sum(bad)))
    Xte[[v]][bad] <- median(Xtr[[v]])
  }
}

# R3
rho <- abs(cor(Xtr, method = "spearman"))
keep <- character(0); dropped_r3 <- character(0)
for (v in names(Xtr)) {
  hit <- keep[rho[v, keep] > 0.95]
  if (length(hit)) {
    dropped_r3 <- c(dropped_r3, sprintf("%s (|rho| %.3f with %s)", v, rho[v, hit[1]], hit[1]))
  } else keep <- c(keep, v)
}
log_lines <- c(log_lines, sprintf("R3 dropped (redundant): %d columns: %s",
                                  length(dropped_r3), paste(dropped_r3, collapse = "; ")))
Xtr <- Xtr[, keep]; Xte <- Xte[, keep]

# short, syntactic names; keep a lookup table for reporting
short <- sprintf("x%02d", match(keep, names(X)))
lookup <- data.frame(short = short, name = keep, stringsAsFactors = FALSE)
names(Xtr) <- short; names(Xte) <- short

log_lines <- c(log_lines,
  sprintf("final predictors %d; train n=%d (events %d); test n=%d (events %d)",
          length(keep), nrow(Xtr), sum(y[train_idx]), nrow(Xte), sum(y[test_idx])))
dir.create("results/tables", recursive = TRUE, showWarnings = FALSE)
writeLines(log_lines, "results/tables/preparation_log.txt")
write.csv(lookup, "results/tables/variable_lookup.csv", row.names = FALSE)
saveRDS(list(Xtr = Xtr, Xte = Xte, ytr = y[train_idx], yte = y[test_idx],
             lookup = lookup), "data/prepared.rds")
cat(log_lines, sep = "\n")
