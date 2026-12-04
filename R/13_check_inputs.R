# D3b (DEVIATIONS.md): input and ordering checks for control C1. No new fitting.
# Rebuilds the C1 data exactly as R/05_controls.R does (seed 501, same order of
# random draws) and checks them against the saved C1 fit (fits/control_C1.rds).
# Writes results/tables/check_inputs_C1.csv (one row per check).
d <- readRDS("data/prepared.rds")
X <- d$Xtr
set.seed(501)
X$noise_cont <- rnorm(nrow(X))
X$noise_bin  <- rbinom(nrow(X), 1, 0.032)
D <- cbind(Y = d$ytr, X)
not_cont <- as.integer(vapply(D, function(v) length(unique(v)) <= 2, logical(1)))

c1 <- readRDS("fits/control_C1.rds")
P <- c1$pip
predictors <- names(d$Xtr)   # the 54 real predictors

res <- data.frame(check = c(
    "not.cont length", "number of data columns", "nodes flagged as non-continuous",
    "ones in Y", "ones in x85", "ones in noise_bin",
    "PIP row names equal data column order", "PIP column names equal data column order",
    "saved Y identical to real training Y",
    "max |r| of noise_cont with the 54 predictors",
    "PIP noise_cont - Y", "PIP noise_cont - x85", "PIP noise_cont - noise_bin"),
  value = c(
    length(not_cont), ncol(D), paste(names(D)[not_cont == 1], collapse = " "),
    sum(D$Y), sum(D$x85), sum(D$noise_bin),
    identical(rownames(P), names(D)), identical(colnames(P), names(D)),
    identical(as.numeric(c1$y), as.numeric(d$ytr)),
    sprintf("%.3f", max(abs(cor(X$noise_cont, X[, predictors])))),
    sprintf("%.3f", P["noise_cont", "Y"]), sprintf("%.3f", P["noise_cont", "x85"]),
    sprintf("%.3f", P["noise_cont", "noise_bin"])))
stopifnot(length(predictors) == 54)
dir.create("results/tables", showWarnings = FALSE, recursive = TRUE)
write.csv(res, "results/tables/check_inputs_C1.csv", row.names = FALSE)
print(res, right = FALSE)
