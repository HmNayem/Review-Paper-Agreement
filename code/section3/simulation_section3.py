#!/usr/bin/env python3
"""
Monte Carlo study for Section 3 ("Illustration") of
"A Review of Agreement and Predictive Performance Measures for Model Assessment and Validation"
(H. M. Nayem and B. M. G. Kibria).

For each repetition r = 1, ..., R and each of the four examples
(continuous, count, binary, multiclass) the script
  1. simulates a new data set from the data-generating process stated in Section 3,
  2. splits it 50/50 into training and test sets,
  3. fits the models described in Section 3 on the training half, and
  4. computes every measure reported in Tables 3-6 on the test half.
Results are appended to a long-format CSV (one row per repetition, example,
model and measure) after each repetition, so an interrupted run can be resumed.

Usage:
    python simulation_section3.py --reps 1000 --workers 2 --out mc_results.csv
    python simulation_section3.py --summarise mc_results.csv --summary mc_summary.csv
    python simulation_section3.py --reps 1000 --workers 2 --figures figure_stats.npz
        (refits the count, binary and multiclass examples with the same seeds and pools the
         statistics behind Figures 5-8 over all repetitions)

Random seeds: repetition r uses numpy.random.default_rng([r, j]) for example j
(1 = continuous, 2 = count, 3 = binary, 4 = multiclass) and random_state = r for
every scikit-learn model, so any repetition can be reproduced on its own.
"""
import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import argparse, csv, sys, time, warnings
import numpy as np
from scipy import stats, special, optimize
from sklearn.linear_model import LogisticRegression, PoissonRegressor, Ridge
from sklearn.preprocessing import SplineTransformer, StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.neighbors import KNeighborsRegressor, KNeighborsClassifier
from sklearn.ensemble import (RandomForestRegressor, RandomForestClassifier,
                              HistGradientBoostingRegressor, HistGradientBoostingClassifier)
from sklearn.neural_network import MLPRegressor, MLPClassifier
from sklearn.model_selection import KFold
from sklearn.metrics import (roc_auc_score, average_precision_score, accuracy_score,
                             balanced_accuracy_score, f1_score, cohen_kappa_score,
                             matthews_corrcoef)
from sklearn.exceptions import ConvergenceWarning

warnings.filterwarnings("ignore", category=ConvergenceWarning)
warnings.filterwarnings("ignore", category=RuntimeWarning)

EPS = 1e-6
P_COV = 6          # number of standard normal covariates in every example
MLP_LAYERS = (64, 64)

# ----------------------------------------------------------------------------- helpers
def mlp_reg(r, loss="squared_error"):
    return make_pipeline(StandardScaler(),
                         MLPRegressor(hidden_layer_sizes=MLP_LAYERS, loss=loss, random_state=r))

def mlp_clf(r):
    return make_pipeline(StandardScaler(),
                         MLPClassifier(hidden_layer_sizes=MLP_LAYERS, random_state=r))

def ccc(y, f):
    my, mf = y.mean(), f.mean()
    sxy = np.mean((y - my) * (f - mf))
    return 2 * sxy / (y.var() + f.var() + (my - mf) ** 2)

def crps_gauss(y, mu, s):
    z = (y - mu) / s
    return s * (z * (2 * stats.norm.cdf(z) - 1) + 2 * stats.norm.pdf(z) - 1 / np.sqrt(np.pi))

def crps_t(y, mu, s, nu):
    z = (y - mu) / s
    F, f = stats.t.cdf(z, nu), stats.t.pdf(z, nu)
    c = 2 * np.sqrt(nu) * np.exp(special.betaln(0.5, nu - 0.5) - 2 * special.betaln(0.5, nu / 2)) / (nu - 1)
    return s * (z * (2 * F - 1) + 2 * f * (nu + z ** 2) / (nu - 1) - c)

def oof_sigma(make_model, X, y, r, folds=5):
    """Residual SD from five-fold out-of-fold predictions on the training data."""
    res = np.empty_like(y)
    for tr, va in KFold(folds, shuffle=True, random_state=r).split(X):
        m = make_model().fit(X[tr], y[tr])
        res[va] = y[va] - m.predict(X[va])
    return np.sqrt(np.mean(res ** 2))

def rows(rep, example, model, measures):
    return [(rep, example, model, k, float(v)) for k, v in measures.items()]

# ----------------------------------------------------------------------------- 1. continuous
def sim_continuous(rep, n=4000):
    rng = np.random.default_rng([rep, 1])
    X = rng.standard_normal((n, P_COV))
    x1, x2, x3, x4 = X[:, 0], X[:, 1], X[:, 2], X[:, 3]
    y = 1 + x1 + 0.8 * np.sin(2 * x2) + 0.5 * x3 * x4 + (0.6 + 0.4 * np.abs(x1)) * rng.standard_normal(n)
    h = n // 2
    return X[:h], y[:h], X[h:], y[h:]

def cont_measures(y, mu, ytrain_mean, dist):
    """dist = ('norm', s) or ('t', s, nu); s may be an array."""
    if dist[0] == "norm":
        s = dist[1]
        crps = crps_gauss(y, mu, s); logs = -stats.norm.logpdf(y, mu, s)
        q = stats.norm.ppf(0.95) * s
    else:
        s, nu = dist[1], dist[2]
        crps = crps_t(y, mu, s, nu); logs = -stats.t.logpdf(y, nu, mu, s)
        q = stats.t.ppf(0.95, nu) * s
    return {"RMSE": np.sqrt(np.mean((y - mu) ** 2)), "MAE": np.mean(np.abs(y - mu)),
            "R2oos": 1 - np.sum((y - mu) ** 2) / np.sum((y - ytrain_mean) ** 2),
            "CRPS": np.mean(crps), "LogS": np.mean(logs),
            "Cov90": np.mean(np.abs(y - mu) <= q), "CCC": ccc(y, mu), "r": np.corrcoef(y, mu)[0, 1]}

def run_continuous(rep):
    Xtr, ytr, Xte, yte = sim_continuous(rep)
    ybar, out = ytr.mean(), []
    n, p = Xtr.shape[0], P_COV + 1
    D = np.column_stack([np.ones(n), Xtr]); Dte = np.column_stack([np.ones(len(yte)), Xte])
    beta, *_ = np.linalg.lstsq(D, ytr, rcond=None)
    s2 = np.sum((ytr - D @ beta) ** 2) / (n - p)
    mu = Dte @ beta
    out += rows(rep, "continuous", "OLS", cont_measures(yte, mu, ybar, ("norm", np.sqrt(s2))))
    # conjugate Bayesian linear regression with a vague (Jeffreys-limit) normal-inverse-gamma prior:
    # posterior predictive Student-t with n - p df and scale s * sqrt(1 + x'(D'D)^{-1}x)
    V = np.linalg.inv(D.T @ D)
    lev = np.einsum("ij,jk,ik->i", Dte, V, Dte)
    out += rows(rep, "continuous", "Bayesian", cont_measures(yte, mu, ybar, ("t", np.sqrt(s2 * (1 + lev)), n - p)))
    # additive cubic regression spline (6 knots per covariate)
    spl = make_pipeline(SplineTransformer(n_knots=6, degree=3), Ridge(alpha=1e-6)).fit(Xtr, ytr)
    df = spl[0].transform(Xtr[:1]).shape[1] + 1
    s_spl = np.sqrt(np.sum((ytr - spl.predict(Xtr)) ** 2) / (n - df))
    out += rows(rep, "continuous", "Spline", cont_measures(yte, spl.predict(Xte), ybar, ("norm", s_spl)))
    # algorithmic learners: Gaussian predictive with SD from five-fold out-of-fold residuals
    learners = {"RF": lambda: RandomForestRegressor(n_estimators=200, min_samples_leaf=5, random_state=rep, n_jobs=1),
                "GB": lambda: HistGradientBoostingRegressor(random_state=rep),
                "MLP": lambda: mlp_reg(rep)}
    for name, mk in learners.items():
        s = oof_sigma(mk, Xtr, ytr, rep)
        m = mk().fit(Xtr, ytr)
        out += rows(rep, "continuous", name, cont_measures(yte, m.predict(Xte), ybar, ("norm", s)))
    return out

# ----------------------------------------------------------------------------- 2. count
NB_SIZE = 1.2
def sim_count(rep, n=6000):
    rng = np.random.default_rng([rep, 2])
    X = rng.standard_normal((n, P_COV))
    x1, x2, x3, x4 = X[:, 0], X[:, 1], X[:, 2], X[:, 3]
    mu = np.exp(0.6 + 0.5 * x1 - 0.4 * x2 + 0.3 * np.tanh(2 * x3) + 0.25 * x1 * x4)
    y = rng.negative_binomial(NB_SIZE, NB_SIZE / (NB_SIZE + mu)).astype(float)
    h = n // 2
    return X[:h], y[:h], X[h:], y[h:]

def nb_negloglik(theta, D, y):
    beta, logr = theta[:-1], theta[-1]
    eta = D @ beta; mu = np.exp(eta); r = np.exp(logr)
    ll = (special.gammaln(y + r) - special.gammaln(r) - special.gammaln(y + 1)
          + r * (logr - np.log(r + mu)) + y * (eta - np.log(r + mu)))
    return -np.sum(ll)

def count_measures(y, mean, pmf):
    """pmf: (m, K+1) predictive probabilities on 0..K."""
    m, K1 = pmf.shape
    cdf = np.clip(np.cumsum(pmf, axis=1), 0, 1)
    yi = y.astype(int)
    ind = (np.arange(K1)[None, :] >= yi[:, None]).astype(float)
    rps = np.sum((cdf - ind) ** 2, axis=1)
    p_y = pmf[np.arange(m), np.minimum(yi, K1 - 1)]
    lo = np.argmax(cdf >= 0.05, axis=1); hi = np.argmax(cdf >= 0.95, axis=1)
    mu = np.maximum(mean, EPS)
    dev = 2 * (special.xlogy(y, y / mu) - (y - mu))
    return {"RMSE": np.sqrt(np.mean((y - mean) ** 2)), "MAE": np.mean(np.abs(y - mean)),
            "PoisDev": np.mean(dev), "RPS": np.mean(rps), "LogS": np.mean(-np.log(np.maximum(p_y, 1e-300))),
            "Cov90": np.mean((yi >= lo) & (yi <= hi)), "ZeroPred": np.mean(pmf[:, 0]), "ZeroObs": np.mean(y == 0)}

FIG_KMAX = 25
def count_fig_stats(y, pmf, rng):
    """Randomized PIT histogram counts (10 bins) and observed/expected frequencies for 0..FIG_KMAX."""
    cdf = np.cumsum(pmf, axis=1); yi = y.astype(int); idx = np.arange(len(y))
    upper = cdf[idx, yi]; lower = np.where(yi > 0, cdf[idx, np.maximum(yi - 1, 0)], 0.0)
    u = lower + rng.random(len(y)) * (upper - lower)
    pit = np.histogram(np.clip(u, 0, 1), bins=10, range=(0, 1))[0]
    obs = np.bincount(np.minimum(yi, FIG_KMAX + 1), minlength=FIG_KMAX + 2)[:FIG_KMAX + 1]
    exp_ = pmf[:, :FIG_KMAX + 1].sum(axis=0)
    return {"pit": pit, "obs": obs, "exp": exp_}

def run_count(rep, fig=None):
    Xtr, ytr, Xte, yte = sim_count(rep)
    K = int(max(300, 2 * max(ytr.max(), yte.max())))
    grid = np.arange(K + 1)
    pois_pmf = lambda mu: stats.poisson.pmf(grid[None, :], np.maximum(mu, EPS)[:, None])
    nb_pmf = lambda mu, r: stats.nbinom.pmf(grid[None, :], r, r / (r + mu[:, None]))
    out = []
    # Poisson GLM (main effects)
    pg = PoissonRegressor(alpha=0.0, max_iter=1000).fit(Xtr, ytr)
    mu = pg.predict(Xte)
    out += rows(rep, "count", "Poisson GLM", count_measures(yte, mu, pois_pmf(mu)))
    if fig is not None:
        fig["count", "Poisson GLM"] = count_fig_stats(yte, pois_pmf(mu), np.random.default_rng([rep, 92]))
    # negative binomial GLM (NB2) by maximum likelihood
    D = np.column_stack([np.ones(len(ytr)), Xtr]); Dte = np.column_stack([np.ones(len(yte)), Xte])
    th0 = np.r_[pg.intercept_, pg.coef_, 0.0]
    fit = optimize.minimize(nb_negloglik, th0, args=(D, ytr), method="BFGS")
    th = fit.x; mu = np.exp(Dte @ th[:-1]); r = np.exp(th[-1])
    out += rows(rep, "count", "NB GLM", count_measures(yte, mu, nb_pmf(mu, r)))
    if fig is not None:
        fig["count", "NB GLM"] = count_fig_stats(yte, nb_pmf(mu, r), np.random.default_rng([rep, 93]))
    # Bayesian NB: random-walk Metropolis, flat prior on beta, N(0, 10^2) prior on log size
    rng = np.random.default_rng([rep, 22])
    d = len(th); L = np.linalg.cholesky(fit.hess_inv * (2.38 ** 2 / d) + 1e-10 * np.eye(d))
    logpost = lambda t: -nb_negloglik(t, D, ytr) - 0.5 * (t[-1] / 10) ** 2
    cur, lp = th.copy(), logpost(th); draws = []
    for it in range(3000):
        prop = cur + L @ rng.standard_normal(d); lpp = logpost(prop)
        if np.log(rng.random()) < lpp - lp: cur, lp = prop, lpp
        if it >= 1000 and (it - 1000) % 20 == 0: draws.append(cur.copy())
    pmf = np.zeros((len(yte), K + 1)); mean = np.zeros(len(yte))
    for t in draws:
        mu_s = np.exp(Dte @ t[:-1]); pmf += nb_pmf(mu_s, np.exp(t[-1])); mean += mu_s
    pmf /= len(draws); mean /= len(draws)
    out += rows(rep, "count", "Bayesian NB", count_measures(yte, mean, pmf))
    # algorithmic learners scored with a Poisson predictive distribution
    learners = {"kNN": KNeighborsRegressor(n_neighbors=50),
                "RF": RandomForestRegressor(n_estimators=200, min_samples_leaf=5, random_state=rep, n_jobs=1),
                "GB": HistGradientBoostingRegressor(loss="poisson", random_state=rep),
                "MLP": mlp_reg(rep, loss="poisson")}
    for name, m in learners.items():
        mu = np.maximum(m.fit(Xtr, ytr).predict(Xte), 0.01)
        out += rows(rep, "count", name, count_measures(yte, mu, pois_pmf(mu)))
    return out

# ----------------------------------------------------------------------------- 3. binary
def sim_binary(rep, n=8000):
    rng = np.random.default_rng([rep, 3])
    X = rng.standard_normal((n, P_COV))
    x1, x2, x3, x4, x5 = X[:, 0], X[:, 1], X[:, 2], X[:, 3], X[:, 4]
    eta = -2.2 + x1 - 0.8 * x2 + 0.7 * x3 ** 2 - 0.6 * x1 * x4 + 0.6 * np.sin(2 * x5)
    y = (rng.random(n) < special.expit(eta)).astype(int)
    h = n // 2
    return X[:h], y[:h], X[h:], y[h:]

def ece_binary(y, p, bins=10):
    idx = np.minimum((p * bins).astype(int), bins - 1); e = 0.0
    for b in range(bins):
        s = idx == b
        if s.any(): e += s.mean() * abs(y[s].mean() - p[s].mean())
    return e

def binary_measures(y, p):
    p = np.clip(p, EPS, 1 - EPS)
    lp = special.logit(p)
    cal = LogisticRegression(C=np.inf, max_iter=1000).fit(lp[:, None], y)
    yhat = (p >= 0.5).astype(int)
    tp = np.sum((yhat == 1) & (y == 1)); tn = np.sum((yhat == 0) & (y == 0))
    return {"AUC": roc_auc_score(y, p), "PRAUC": average_precision_score(y, p),
            "Brier": np.mean((p - y) ** 2), "LogLoss": -np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)),
            "ECE": ece_binary(y, p), "Slope": cal.coef_[0, 0], "Intercept": cal.intercept_[0],
            "Se": tp / max(y.sum(), 1), "Sp": tn / max((1 - y).sum(), 1),
            "MCC": matthews_corrcoef(y, yhat), "Prevalence": y.mean()}

GRID = np.linspace(0, 1, 201)
def binary_fig_stats(y, p):
    from sklearn.metrics import roc_curve, precision_recall_curve
    fpr, tpr, _ = roc_curve(y, p)
    prec, rec, _ = precision_recall_curve(y, p)
    prec_env = np.maximum.accumulate(prec)            # interpolated precision: max precision at recall >= r
    pr = np.interp(GRID, rec[::-1], prec_env[::-1])
    order = np.argsort(p); groups = np.array_split(order, 10)
    return {"roc": np.interp(GRID, fpr, tpr), "pr": pr,
            "rel_p": np.array([p[g].mean() for g in groups]), "rel_y": np.array([y[g].mean() for g in groups])}

def run_binary(rep, fig=None):
    Xtr, ytr, Xte, yte = sim_binary(rep)
    out = []
    lr = LogisticRegression(C=np.inf, max_iter=2000).fit(Xtr, ytr)
    p_lr = lr.predict_proba(Xte)[:, 1]
    out += rows(rep, "binary", "Logistic", binary_measures(yte, p_lr))
    if fig is not None: fig["binary", "Logistic"] = binary_fig_stats(yte, p_lr)
    # Bayesian logistic regression, N(0, 10^2) prior on slopes, Laplace approximation,
    # predictive probability by the probit approximation
    C = 100.0
    bl = LogisticRegression(C=C, max_iter=2000).fit(Xtr, ytr)
    D = np.column_stack([np.ones(len(ytr)), Xtr]); Dte = np.column_stack([np.ones(len(yte)), Xte])
    w = np.r_[bl.intercept_, bl.coef_[0]]
    ph = special.expit(D @ w)
    prec = (D * (ph * (1 - ph))[:, None]).T @ D + np.diag(np.r_[0.0, np.full(P_COV, 1 / C)])
    S = np.linalg.inv(prec)
    m_ = Dte @ w; v_ = np.einsum("ij,jk,ik->i", Dte, S, Dte)
    p_b = special.expit(m_ / np.sqrt(1 + np.pi * v_ / 8))
    out += rows(rep, "binary", "Bayesian", binary_measures(yte, p_b))
    if fig is not None: fig["binary", "Bayesian"] = binary_fig_stats(yte, p_b)
    learners = {"kNN": KNeighborsClassifier(n_neighbors=75),
                "RF": RandomForestClassifier(n_estimators=200, min_samples_leaf=5, random_state=rep, n_jobs=1),
                "GB": HistGradientBoostingClassifier(random_state=rep),
                "MLP": mlp_clf(rep)}
    for name, m in learners.items():
        p_m = m.fit(Xtr, ytr).predict_proba(Xte)[:, 1]
        out += rows(rep, "binary", name, binary_measures(yte, p_m))
        if fig is not None: fig["binary", name] = binary_fig_stats(yte, p_m)
    return out

# ----------------------------------------------------------------------------- 4. multiclass
def sim_multiclass(rep, n=8000):
    """Four-class multinomial logit, class 4 as reference; coefficients chosen so that the
    class shares are about 0.27, 0.22, 0.23 and 0.27 and the Bayes-optimal accuracy is about 0.54."""
    rng = np.random.default_rng([rep, 4])
    X = rng.standard_normal((n, P_COV))
    x1, x2, x3, x4, x5, x6 = X.T
    eta = np.stack([-0.51 + 1.12 * x1 - 0.70 * x2 + 0.84 * np.sin(2 * x5),
                    -0.69 - 0.84 * x1 + 0.98 * x3 + 0.56 * x4,
                    -0.57 + 0.70 * x2 + 0.84 * x4 - 0.70 * (x6 ** 2 - 1),
                    np.zeros(n)], axis=1)
    P = special.softmax(eta, axis=1)
    y = (rng.random(n)[:, None] > np.cumsum(P, axis=1)).sum(axis=1)
    y = np.minimum(y, 3)
    h = n // 2
    return X[:h], y[:h], X[h:], y[h:]

def multiclass_measures(y, P):
    P = np.clip(P, EPS, 1); P = P / P.sum(1, keepdims=True)
    K = P.shape[1]; yhat = P.argmax(1); Y = np.eye(K)[y]
    conf = P.max(1); correct = (yhat == y).astype(float)
    idx = np.minimum((conf * 10).astype(int), 9); ece = 0.0
    for b in range(10):
        s = idx == b
        if s.any(): ece += s.mean() * abs(correct[s].mean() - conf[s].mean())
    return {"Accuracy": accuracy_score(y, yhat), "BalAcc": balanced_accuracy_score(y, yhat),
            "MacroF1": f1_score(y, yhat, average="macro"), "Kappa": cohen_kappa_score(y, yhat),
            "MCC": matthews_corrcoef(y, yhat),
            "M": roc_auc_score(y, P, multi_class="ovo", average="macro"),
            "Brier": np.mean(np.sum((P - Y) ** 2, axis=1)),
            "LogLoss": -np.mean(np.log(P[np.arange(len(y)), y])), "ECE": ece}

def bayes_mlogit(Xtr, ytr, Xte, rep, K=4, prior_sd=10.0, draws=200):
    """Bayesian multinomial logit (class K as reference): flat prior on intercepts, N(0, prior_sd^2) on slopes,
    Laplace approximation at the posterior mode; predictive probabilities averaged over posterior draws."""
    D = np.column_stack([np.ones(len(ytr)), Xtr]); Dte = np.column_stack([np.ones(len(Xte)), Xte])
    d, J = D.shape[1], K - 1
    Y = np.eye(K)[ytr][:, :J]
    pen = np.r_[0.0, np.full(d - 1, 1 / prior_sd ** 2)]
    def probs(Wf, X):
        E = np.column_stack([X @ Wf.reshape(d, J), np.zeros(len(X))])
        return special.softmax(E, axis=1)
    def f(wf):
        W_ = wf.reshape(d, J); P = probs(wf, D)
        nll = -np.sum(np.log(P[np.arange(len(ytr)), ytr])) + 0.5 * np.sum(pen[:, None] * W_ ** 2)
        g = D.T @ (P[:, :J] - Y) + pen[:, None] * W_
        return nll, g.ravel()
    res = optimize.minimize(f, np.zeros(d * J), jac=True, method="L-BFGS-B")
    P = probs(res.x, D)[:, :J]
    H = np.zeros((d * J, d * J))
    for a in range(J):
        for b in range(J):
            wab = P[:, a] * ((a == b) - P[:, b])
            H[a::J, b::J] = (D * wab[:, None]).T @ D
    H += np.diag(np.repeat(pen, J))
    L = np.linalg.cholesky(np.linalg.inv(H))
    rng = np.random.default_rng([rep, 44])
    Pte = np.zeros((len(Xte), K))
    for _ in range(draws):
        Pte += probs(res.x + L @ rng.standard_normal(d * J), Dte)
    return Pte / draws

def run_multiclass(rep, fig=None):
    Xtr, ytr, Xte, yte = sim_multiclass(rep)
    learners = {"Multinomial logit": LogisticRegression(C=np.inf, max_iter=3000),
                "kNN": KNeighborsClassifier(n_neighbors=75),
                "RF": RandomForestClassifier(n_estimators=200, min_samples_leaf=5, random_state=rep, n_jobs=1),
                "GB": HistGradientBoostingClassifier(random_state=rep),
                "MLP": mlp_clf(rep)}
    out = []
    for name, m in learners.items():
        P_m = m.fit(Xtr, ytr).predict_proba(Xte)
        out += rows(rep, "multiclass", name, multiclass_measures(yte, P_m))
        if fig is not None:
            fig["multiclass", name] = {"conf": np.bincount(4 * yte + P_m.argmax(1), minlength=16).reshape(4, 4)}
    P_b = bayes_mlogit(Xtr, ytr, Xte, rep)
    out += rows(rep, "multiclass", "Bayesian", multiclass_measures(yte, P_b))
    if fig is not None:
        fig["multiclass", "Bayesian"] = {"conf": np.bincount(4 * yte + P_b.argmax(1), minlength=16).reshape(4, 4)}
    return out

# ----------------------------------------------------------------------------- driver
def one_rep(rep):
    t = time.time()
    out = run_continuous(rep) + run_count(rep) + run_binary(rep) + run_multiclass(rep)
    return rep, out, time.time() - t

def fig_rep(rep):
    fig = {}
    out = run_count(rep, fig) + run_binary(rep, fig) + run_multiclass(rep, fig)
    bayes_rows = [r for r in out if r[1] == "multiclass" and r[2] == "Bayesian"]
    return rep, bayes_rows, fig

def run_figures(reps, workers, stats_path, rows_path):
    """Pool figure statistics over repetitions 1..reps; the Bayesian multinomial rows go to rows_path."""
    from multiprocessing import get_context
    pool = get_context("fork").Pool(workers)
    acc, n = {}, 0
    with open(rows_path, "w", newline="") as f:
        wtr = csv.writer(f); wtr.writerow(["rep", "example", "model", "measure", "value"])
        for k, (rep, brows, fig) in enumerate(pool.imap_unordered(fig_rep, range(1, reps + 1)), 1):
            wtr.writerows(brows); f.flush(); n += 1
            for key, dct in fig.items():
                for stat, v in dct.items():
                    name = "|".join(key) + "|" + stat
                    acc[name] = acc.get(name, 0) + np.asarray(v, dtype=float)
            if k % 25 == 0 or k == reps:
                np.savez(stats_path, n=n, **acc)
                print(f"{k}/{reps} repetitions pooled", flush=True)
    pool.close(); pool.join()

def done_reps(path):
    if not os.path.exists(path): return set()
    with open(path) as f:
        return {int(r["rep"]) for r in csv.DictReader(f) if r["measure"] == "__done__"}

def run(reps, workers, path):
    todo = [r for r in range(1, reps + 1) if r not in done_reps(path)]
    new = not os.path.exists(path)
    with open(path, "a", newline="") as f:
        w = csv.writer(f)
        if new: w.writerow(["rep", "example", "model", "measure", "value"])
        if workers > 1:
            from multiprocessing import get_context
            pool = get_context("fork").Pool(workers)
            it = pool.imap_unordered(one_rep, todo)
        else:
            pool, it = None, map(one_rep, todo)
        for k, (rep, out, secs) in enumerate(it, 1):
            w.writerows(out); w.writerow([rep, "all", "all", "__done__", secs]); f.flush()
            if k % 10 == 0 or k == len(todo):
                print(f"{k}/{len(todo)} repetitions done (last took {secs:.1f} s)", flush=True)
        if pool: pool.close(); pool.join()

def summarise(path, out_path):
    import pandas as pd
    d = pd.read_csv(path)
    d = d[d.measure != "__done__"]
    s = (d.groupby(["example", "model", "measure"])["value"]
           .agg(mean="mean", sd="std", n="count").reset_index())
    s["mc_se"] = s["sd"] / np.sqrt(s["n"])
    s.to_csv(out_path, index=False)
    return s

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=1000)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--out", default="mc_results.csv")
    ap.add_argument("--summarise", default=None)
    ap.add_argument("--summary", default="mc_summary.csv")
    ap.add_argument("--figures", default=None, help="write pooled figure statistics (.npz) to this path")
    ap.add_argument("--bayes-rows", default="mc_results_bayes_multiclass.csv")
    a = ap.parse_args()
    if a.figures:
        run_figures(a.reps, a.workers, a.figures, a.bayes_rows)
    elif a.summarise:
        summarise(a.summarise, a.summary)
    else:
        print("numpy", np.__version__, "scipy", __import__("scipy").__version__,
              "scikit-learn", __import__("sklearn").__version__, "python", sys.version.split()[0], flush=True)
        run(a.reps, a.workers, a.out)
