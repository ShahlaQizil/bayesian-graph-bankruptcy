"""D8 (DEVIATIONS.md): does a Bayesian graph over the predictors help a small neural network?

Models (binary bankruptcy outcome, 54 normal-scored predictors from R/17_x_graph.R):
  P0  logistic regression in torch (sanity check against glm on the same predictors)
  P1  MLP, one hidden layer of 32 ReLU units
  P2  P1 + signed graph penalty on the first-layer input weights:
      lambda * sum_{i<j} PIP_ij * || W[:, i] - s_ij * W[:, j] ||^2   (the 53 continuous predictors)
  P3  control: P2 with PIP and sign matrices relabelled by a random permutation of the
      predictor labels (20 permutations, each tuned exactly like P2)

Usage (from the repository root, after `Rscript R/17_x_graph.R summary`):
  python python/d8_graph_mlp.py time   # timing only: one P2 configuration on one CV fold
  python python/d8_graph_mlp.py run    # full study; writes results/tables/d8_*.csv and fig11
"""
import copy
import csv
import os
import sys
import time

import numpy as np
import torch

torch.set_num_threads(1)
torch.use_deterministic_algorithms(True)
torch.set_default_dtype(torch.float64)

SEED = 2026
WD_GRID = [1e-4, 1e-3]
LAMBDA_GRID = [0.0, 0.01, 0.1, 1.0]
N_FOLDS = 5
N_PERM = 20
SEEDS = list(range(1, 11))          # final fits
HIDDEN = 32
LR = 0.01
MAX_EPOCHS = 1000
PATIENCE = 50
VAL_SHARE = 0.2                     # inner early-stopping split of each fit's training data
N_BOOT = 2000
P0_TOLERANCE = 1e-3                 # max |p_torch - p_glm| on the test set


# ---------------------------------------------------------------- input ----
def read_table(path):
    with open(path, newline="") as f:
        rows = list(csv.reader(f))
    return rows[0], rows[1:]


def read_matrix(path):
    header, rows = read_table(path)
    names = header[1:]
    assert [r[0] for r in rows] == names
    return names, np.array([[float(v) for v in r[1:]] for r in rows])


def read_data(path):
    header, rows = read_table(path)
    a = np.array([[float(v) for v in r] for r in rows])
    return header[1:], a[:, 1:], a[:, 0]


# -------------------------------------------------------------- metrics ----
def clip(p):
    return np.clip(p, 1e-12, 1 - 1e-12)


def rank_avg(x):
    order = np.argsort(x, kind="mergesort")
    r = np.empty(len(x))
    r[order] = np.arange(1, len(x) + 1)
    _, inv = np.unique(x, return_inverse=True)
    return (np.bincount(inv, weights=r) / np.bincount(inv))[inv]


def auc(y, p):
    r = rank_avg(p)
    n1 = y.sum()
    n0 = len(y) - n1
    return (r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


def log_loss(y, p):
    p = clip(p)
    return -np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))


def logistic_newton(X, y, offset):
    b = np.zeros(X.shape[1])
    for _ in range(100):
        eta = X @ b + offset
        mu = 1 / (1 + np.exp(-eta))
        step = np.linalg.solve(X.T @ (X * (mu * (1 - mu))[:, None]), X.T @ (y - mu))
        b += step
        if np.max(np.abs(step)) < 1e-12:
            break
    return b


def metrics(y, p):
    p = clip(p)
    lp = np.log(p / (1 - p))
    one = np.ones((len(y), 1))
    return {"AUC": auc(y, p), "Brier": np.mean((y - p) ** 2), "LogLoss": log_loss(y, p),
            "CalIntercept": logistic_newton(one, y, lp)[0],
            "CalSlope": logistic_newton(np.column_stack([one, lp]), y, np.zeros(len(y)))[1]}


# --------------------------------------------------------------- models ----
class MLP(torch.nn.Module):
    def __init__(self, p):
        super().__init__()
        self.l1 = torch.nn.Linear(p, HIDDEN)
        self.l2 = torch.nn.Linear(HIDDEN, 1)

    def forward(self, x):
        return self.l2(torch.relu(self.l1(x))).squeeze(-1)


def stratified_split(y, share, seed):
    rng = np.random.default_rng(seed)
    val = np.concatenate([rng.choice(np.flatnonzero(y == c), int(round(share * np.sum(y == c))), replace=False)
                          for c in (0, 1)])
    mask = np.zeros(len(y), bool)
    mask[val] = True
    return np.flatnonzero(~mask), np.flatnonzero(mask)


def stratified_folds(y, k, seed):
    rng = np.random.default_rng(seed)
    fold = np.empty(len(y), int)
    for c in (0, 1):
        idx = np.flatnonzero(y == c)
        fold[rng.permutation(idx)] = np.arange(len(idx)) % k
    return fold


def graph_terms(P, S):
    """Upper-triangle PIP weights and signed weights, as tensors."""
    Pu = np.triu(P, 1)
    return torch.tensor(Pu), torch.tensor(Pu * S)


def graph_penalty(W1, gidx, Pu, PS):
    Wg = W1[:, gidx]                                  # hidden x 53
    G = Wg.T @ Wg
    n = torch.diagonal(G)
    # sum_{i<j} P_ij (||w_i||^2 + ||w_j||^2 - 2 s_ij w_i.w_j) = sum_{i<j} P_ij ||w_i - s_ij w_j||^2
    return (Pu * (n[:, None] + n[None, :])).sum() - 2 * (PS * G).sum()


def fit_mlp(X, y, wd, lam, graph, seed, split_seed):
    tr, va = stratified_split(y, VAL_SHARE, split_seed)
    Xt, yt = torch.tensor(X[tr]), torch.tensor(y[tr])
    Xv, yv = torch.tensor(X[va]), torch.tensor(y[va])
    torch.manual_seed(seed)
    m = MLP(X.shape[1])
    opt = torch.optim.Adam(m.parameters(), lr=LR)
    bce = torch.nn.BCEWithLogitsLoss()
    best, best_state, wait = np.inf, None, 0
    for _ in range(MAX_EPOCHS):
        opt.zero_grad()
        loss = bce(m(Xt), yt) + wd * (m.l1.weight.pow(2).sum() + m.l2.weight.pow(2).sum())
        if lam > 0:
            loss = loss + lam * graph_penalty(m.l1.weight, *graph)
        loss.backward()
        opt.step()
        with torch.no_grad():
            v = bce(m(Xv), yv).item()
        if v < best - 1e-10:
            best, best_state, wait = v, copy.deepcopy(m.state_dict()), 0
        else:
            wait += 1
            if wait >= PATIENCE:
                break
    m.load_state_dict(best_state)
    return m


def predict(m, X):
    with torch.no_grad():
        return torch.sigmoid(m(torch.tensor(X))).numpy()


def fit_logistic_torch(X, y):
    Xt, yt = torch.tensor(X), torch.tensor(y)
    w = torch.zeros(X.shape[1], requires_grad=True)
    b = torch.zeros(1, requires_grad=True)
    opt = torch.optim.LBFGS([w, b], lr=1, max_iter=5000, tolerance_grad=1e-12, tolerance_change=1e-14,
                            history_size=50, line_search_fn="strong_wolfe")
    bce = torch.nn.BCEWithLogitsLoss(reduction="sum")

    def closure():
        opt.zero_grad()
        loss = bce(Xt @ w + b, yt)
        loss.backward()
        return loss
    for _ in range(20):
        opt.step(closure)
    return lambda Z: torch.sigmoid(torch.tensor(Z) @ w.detach() + b.detach()).numpy()


# ----------------------------------------------------------------- main ----
def main(mode):
    header, rows = read_table("results/tables/d8_x_graph_check.csv")
    check = dict(zip(header, rows[0]))
    if check["usable"] != "TRUE":
        sys.exit("D8: the predictor graph is not usable under the D8 rule; stopping.")
    names, Xtr, ytr = read_data("data/d8_train.csv")
    names_te, Xte, yte = read_data("data/d8_test.csv")
    assert names == names_te and len(names) == 54
    gnames, P = read_matrix("results/tables/d8_x_graph_pip.csv")
    gnames_s, S = read_matrix("results/tables/d8_x_graph_sign.csv")
    assert gnames == gnames_s and len(gnames) == 53 and "x85" not in gnames
    gidx = torch.tensor([names.index(g) for g in gnames])
    graph_true = (gidx, *graph_terms(P, S))
    perms = [np.random.default_rng(SEED + 100 + k).permutation(len(gnames)) for k in range(1, N_PERM + 1)]
    graph_perm = [(gidx, *graph_terms(P[np.ix_(pi, pi)], S[np.ix_(pi, pi)])) for pi in perms]
    folds = stratified_folds(ytr, N_FOLDS, SEED)

    def cv_logloss(wd, lam, graph):
        out = []
        for k in range(N_FOLDS):
            tr, te = folds != k, folds == k
            m = fit_mlp(Xtr[tr], ytr[tr], wd, lam, graph, SEED, SEED + k)
            out.append(log_loss(ytr[te], predict(m, Xtr[te])))
        return float(np.mean(out))

    if mode == "time":
        t0 = time.time()
        tr = folds != 0
        fit_mlp(Xtr[tr], ytr[tr], 1e-3, 0.1, graph_true, SEED, SEED)
        sec = time.time() - t0
        n_fits = N_FOLDS * (len(WD_GRID) + len(WD_GRID) * len(LAMBDA_GRID) * (1 + N_PERM)) + len(SEEDS) * (2 + N_PERM)
        print(f"timing: one fit {sec:.1f} s -> {n_fits} fits, projected {sec * n_fits / 60:.0f} min (one thread)")
        return

    t_start = time.time()
    os.makedirs("results/tables", exist_ok=True)
    ref = read_table("data/d8_reference_test_pred.csv")
    ref = {h: np.array([float(r[i]) for r in ref[1]]) for i, h in enumerate(ref[0])}

    # P0: sanity check against glm on the same 54 predictors
    p0 = fit_logistic_torch(Xtr, ytr)(Xte)
    p0_diff = np.abs(p0 - ref["glm_all54"])
    write_csv("results/tables/d8_p0_check.csv", ["max_abs_diff_vs_glm", "mean_abs_diff_vs_glm", "tolerance", "passed"],
              [[p0_diff.max(), p0_diff.mean(), P0_TOLERANCE, bool(p0_diff.max() < P0_TOLERANCE)]])
    print(f"P0 vs glm: max |diff| {p0_diff.max():.2e}")

    # tuning by 5-fold CV log loss
    cv_rows, selected = [], {}
    specs = [("P1", 0, [(wd, 0.0) for wd in WD_GRID], None),
             ("P2", 0, [(wd, lam) for wd in WD_GRID for lam in LAMBDA_GRID], graph_true)]
    specs += [("P3", k + 1, [(wd, lam) for wd in WD_GRID for lam in LAMBDA_GRID], graph_perm[k]) for k in range(N_PERM)]
    for model, perm, grid, graph in specs:
        res = []
        for wd, lam in grid:
            ll = cv_logloss(wd, lam, graph)
            res.append((ll, wd, lam))
            cv_rows.append([model, perm, wd, lam, ll])
        ll, wd, lam = min(res, key=lambda t: t[0])           # first minimum in grid order
        selected[(model, perm)] = (wd, lam, ll, graph)
        print(f"{model} perm {perm}: wd {wd}, lambda {lam}, CV log loss {ll:.5f}")
    write_csv("results/tables/d8_cv.csv", ["model", "permutation", "weight_decay", "lambda", "cv_logloss"], cv_rows)
    write_csv("results/tables/d8_selected.csv", ["model", "permutation", "weight_decay", "lambda", "cv_logloss"],
              [[m, k, v[0], v[1], v[2]] for (m, k), v in selected.items()])

    # final fits: 10 seeds on the full training set; test predictions
    seed_rows, avg_pred = [], {}
    for (model, perm), (wd, lam, _, graph) in selected.items():
        preds = []
        for s in SEEDS:
            p = predict(fit_mlp(Xtr, ytr, wd, lam, graph, s, SEED), Xte)
            preds.append(p)
            seed_rows.append([model, perm, s] + list(metrics(yte, p).values()))
        avg_pred[(model, perm)] = np.mean(preds, axis=0)
    mnames = list(metrics(yte, p0).keys())
    write_csv("results/tables/d8_test_seeds.csv", ["model", "permutation", "seed"] + mnames, seed_rows)

    # summary: metrics of the seed-averaged prediction, plus mean and range over seeds
    summ = [["P0_logistic_torch", "single fit"] + list(metrics(yte, p0).values()),
            ["glm_all54", "single fit"] + list(metrics(yte, ref["glm_all54"]).values()),
            ["M2_lasso", "single fit"] + list(metrics(yte, ref["lasso"]).values())]
    sr = np.array([r[3:] for r in seed_rows], float)
    keys = [(r[0], r[1]) for r in seed_rows]
    for model in ("P1", "P2"):
        summ.append([model, "seed-averaged prediction"] + list(metrics(yte, avg_pred[(model, 0)]).values()))
        rows = sr[[k == (model, 0) for k in keys]]
        for lab, f in (("mean over seeds", np.mean), ("min over seeds", np.min), ("max over seeds", np.max)):
            summ.append([model, lab] + list(f(rows, axis=0)))
    write_csv("results/tables/d8_test_summary.csv", ["model", "summary"] + mnames, summ)

    perm_rows = []
    for k in range(1, N_PERM + 1):
        wd, lam, ll, _ = selected[("P3", k)]
        perm_rows.append([k, wd, lam, ll, log_loss(yte, avg_pred[("P3", k)]), auc(yte, avg_pred[("P3", k)])])
    write_csv("results/tables/d8_permutations.csv",
              ["permutation", "weight_decay", "lambda", "cv_logloss", "test_logloss", "test_auc"], perm_rows)

    # paired stratified bootstrap on the seed-averaged predictions
    p1, p2, pl = avg_pred[("P1", 0)], avg_pred[("P2", 0)], ref["lasso"]
    rng = np.random.default_rng(SEED)
    i1, i0 = np.flatnonzero(yte == 1), np.flatnonzero(yte == 0)
    boot = {c: {"LogLoss": [], "AUC": []} for c in ("P2 - P1", "P2 - lasso")}
    for _ in range(N_BOOT):
        i = np.concatenate([rng.choice(i1, len(i1)), rng.choice(i0, len(i0))])
        for c, q in (("P2 - P1", p1), ("P2 - lasso", pl)):
            boot[c]["LogLoss"].append(log_loss(yte[i], p2[i]) - log_loss(yte[i], q[i]))
            boot[c]["AUC"].append(auc(yte[i], p2[i]) - auc(yte[i], q[i]))
    brows = []
    for c, q in (("P2 - P1", p1), ("P2 - lasso", pl)):
        for met, f in (("LogLoss", log_loss), ("AUC", auc)):
            lo, hi = np.percentile(boot[c][met], [2.5, 97.5])
            brows.append([c, met, f(yte, p2) - f(yte, q), lo, hi])
    write_csv("results/tables/d8_bootstrap.csv", ["comparison", "metric", "difference", "lo95", "hi95"], brows)

    # decision rule fixed in DEVIATIONS.md D8
    p2_ll = log_loss(yte, p2)
    p3_ll = np.array([r[4] for r in perm_rows])
    share = float(np.mean(p2_ll < p3_ll))
    hi = [r for r in brows if r[0] == "P2 - P1" and r[1] == "LogLoss"][0][4]
    helps = share >= 0.95 and hi < 0
    verdict = "the graph helps the network" if helps else "no detectable benefit from the graph on this split"
    write_csv("results/tables/d8_decision.csv",
              ["P2_test_logloss", "P1_test_logloss", "share_of_permutations_P2_beats", "P2_minus_P1_logloss_hi95",
               "verdict"],
              [[p2_ll, log_loss(yte, p1), share, hi, verdict]])
    print(f"Decision: {verdict} (P2 beats {share:.0%} of permutations; P2 - P1 log loss upper 95% {hi:.5f})")

    figure(p3_ll, p2_ll, log_loss(yte, p1), log_loss(yte, pl))
    print(f"done in {(time.time() - t_start) / 60:.1f} min")


def write_csv(path, header, rows):
    with open(path, "w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(header)
        for r in rows:
            w.writerow([repr(float(v)) if isinstance(v, (float, np.floating)) else v for v in r])


def figure(p3_ll, p2_ll, p1_ll, lasso_ll):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    blue, orange, ink, ink2, grid = "#257de0", "#f47230", "#191919", "#666666", "#e6e6e6"
    fig, ax = plt.subplots(figsize=(10.7, 4.2), dpi=150)
    rng = np.random.default_rng(1)
    ax.scatter(p3_ll, 1 + rng.uniform(-0.12, 0.12, len(p3_ll)), s=28, color=blue, alpha=0.6,
               label=f"P3: graph with permuted labels ({len(p3_ll)} permutations)")
    ax.scatter([p2_ll], [1], s=90, color=orange, zorder=3, label="P2: MLP + graph penalty")
    ax.axvline(p1_ll, color=ink2, ls="--", lw=1, label="P1: MLP, no graph")
    ax.axvline(lasso_ll, color=ink, ls=":", lw=1, label="M2: lasso")
    ax.set_yticks([])
    ax.set_ylim(0.6, 1.6)
    ax.set_xlabel("Test log loss (seed-averaged prediction; lower is better)", color=ink)
    ax.grid(axis="x", color=grid)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.tick_params(colors=ink2)
    ax.legend(loc="upper left", frameon=False, fontsize=8, ncol=2)
    ax.set_title("D8: graph-guided neural network against permuted-graph controls", loc="left", color=ink,
                 fontsize=10, fontweight="bold")
    fig.tight_layout()
    fig.savefig("results/figures/fig11_d8_graph_mlp.png", metadata={"Software": None})
    plt.close(fig)


if __name__ == "__main__":
    assert len(sys.argv) == 2 and sys.argv[1] in ("time", "run")
    main(sys.argv[1])
