"""Illustrative comparison of model families under each response type (Section 9)."""
import numpy as np, json, warnings, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path
from scipy import stats, special, optimize
from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.preprocessing import SplineTransformer, StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor, HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.neural_network import MLPClassifier, MLPRegressor
from sklearn import metrics as M
import statsmodels.api as sm
warnings.filterwarnings("ignore")
plt.rcParams.update({"font.family": "serif", "font.size": 10, "axes.spines.top": False, "axes.spines.right": False, "savefig.dpi": 220})
rng = np.random.default_rng(11)
ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "figures"
OUT.mkdir(parents=True, exist_ok=True)
RESULTS = ROOT / "results"
RESULTS.mkdir(parents=True, exist_ok=True)
R = {}
COL = {"Parametric": "#33557a", "Nonparametric": "#27ae60", "Bayesian": "#e67e22", "ML (RF)": "#8e44ad", "ML (GBM)": "#c0392b", "DL (MLP)": "#7f8c8d"}

def covariates(n, p=6):
    X = rng.normal(size=(n, p)); return X

# ====================== CONTINUOUS ======================
n = 4000; X = covariates(n)
mu = 1 + X[:, 0] + 0.8 * np.sin(2 * X[:, 1]) + 0.5 * X[:, 2] * X[:, 3]
sig = 0.6 + 0.4 * np.abs(X[:, 0])
y = mu + sig * rng.normal(size=n)
tr, te = slice(0, 2000), slice(2000, None)
def bayes_lin(Xtr, ytr, Xte, tau2=100.0):
    # conjugate normal-inverse-gamma with vague prior; posterior predictive is Student-t
    A = np.c_[np.ones(len(Xtr)), Xtr]; B = np.c_[np.ones(len(Xte)), Xte]
    V0inv = np.eye(A.shape[1]) / tau2; a0, b0 = 1e-2, 1e-2
    Vn = np.linalg.inv(V0inv + A.T @ A); mn = Vn @ A.T @ ytr
    an = a0 + len(ytr) / 2; bn = b0 + 0.5 * (ytr @ ytr - mn @ np.linalg.inv(Vn) @ mn)
    loc = B @ mn; scale = np.sqrt(bn / an * (1 + np.einsum("ij,jk,ik->i", B, Vn, B)))
    return loc, scale, 2 * an
models = {
    "Parametric": make_pipeline(LinearRegression()),
    "Nonparametric": make_pipeline(SplineTransformer(n_knots=6, degree=3), LinearRegression()),
    "ML (RF)": RandomForestRegressor(300, min_samples_leaf=5, random_state=0, n_jobs=-1),
    "ML (GBM)": HistGradientBoostingRegressor(max_iter=300, learning_rate=0.05, random_state=0),
    "DL (MLP)": make_pipeline(StandardScaler(), MLPRegressor(hidden_layer_sizes=(64, 64), alpha=1e-3, max_iter=2000, early_stopping=True, random_state=0)),
}
def crps_gauss(y, m, s):
    z = (y - m) / s; return np.mean(s * (z * (2 * stats.norm.cdf(z) - 1) + 2 * stats.norm.pdf(z) - 1 / np.sqrt(np.pi)))
def crps_t(y, m, s, nu):
    # closed form for Student-t (Jordan et al.); approximated here by Gaussian when nu large
    return crps_gauss(y, m, s * np.sqrt(nu / (nu - 2)))
def ccc(a, b):
    return 2 * np.cov(a, b, bias=True)[0, 1] / (a.var() + b.var() + (a.mean() - b.mean()) ** 2)
cont = {}
for name, mdl in models.items():
    # residual scale from 5-fold out-of-fold residuals on training data (honest plug-in)
    from sklearn.model_selection import cross_val_predict
    oof = cross_val_predict(mdl, X[tr], y[tr], cv=5)
    s = np.std(y[tr] - oof, ddof=1)
    mdl.fit(X[tr], y[tr]); yh = mdl.predict(X[te])
    q = stats.norm.ppf(0.95)
    cont[name] = dict(yh=yh, s=np.full(yh.size, s))
loc, scale, nu = bayes_lin(X[tr], y[tr], X[te]); cont["Bayesian"] = dict(yh=loc, s=scale, nu=nu)
order = ["Parametric", "Nonparametric", "Bayesian", "ML (RF)", "ML (GBM)", "DL (MLP)"]
rows = []
yt = y[te]
for k in order:
    yh, s = cont[k]["yh"], cont[k]["s"]
    if k == "Bayesian":
        lo, hi = yh + stats.t.ppf(.05, nu) * s, yh + stats.t.ppf(.95, nu) * s
        cr = crps_t(yt, yh, s, nu); ls = -np.mean(stats.t.logpdf(yt, nu, yh, s))
    else:
        lo, hi = yh - 1.645 * s, yh + 1.645 * s; cr = crps_gauss(yt, yh, s); ls = -np.mean(stats.norm.logpdf(yt, yh, s))
    rmse = np.sqrt(np.mean((yt - yh) ** 2)); mae = np.mean(np.abs(yt - yh))
    r2 = 1 - np.sum((yt - yh) ** 2) / np.sum((yt - y[tr].mean()) ** 2)
    rows.append(dict(model=k, RMSE=rmse, MAE=mae, R2oos=r2, CRPS=cr, LogS=ls, Cov90=np.mean((yt >= lo) & (yt <= hi)),
                     CCC=ccc(yt, yh), r=np.corrcoef(yt, yh)[0, 1]))
R["continuous"] = rows

# ====================== COUNT ======================
n = 6000; X = covariates(n, 5)
eta = 0.6 + 0.5 * X[:, 0] - 0.4 * X[:, 1] + 0.3 * np.tanh(2 * X[:, 2]) + 0.25 * X[:, 3] * X[:, 0]
muc = np.exp(eta); kshape = 1.2   # NB size -> overdispersion
yc = rng.negative_binomial(kshape, kshape / (kshape + muc))
tr, te = slice(0, 3000), slice(3000, None)
A = sm.add_constant(X); At = A[tr]; Ae = A[te]
pois = sm.GLM(yc[tr], At, family=sm.families.Poisson()).fit()
nbm = sm.NegativeBinomial(yc[tr], At).fit(disp=0)
alpha_nb = nbm.params[-1]; mu_nb = np.exp(Ae @ nbm.params[:-1])
cnt = {"Parametric (Poisson GLM)": ("pois", pois.predict(Ae), None),
       "Parametric (NB GLM)": ("nb", mu_nb, 1 / alpha_nb)}
knn = make_pipeline(StandardScaler(), KNeighborsRegressor(50)).fit(X[tr], yc[tr])
rf = RandomForestRegressor(300, min_samples_leaf=10, random_state=0, n_jobs=-1).fit(X[tr], yc[tr])
gbm = HistGradientBoostingRegressor(loss="poisson", max_iter=300, learning_rate=0.05, random_state=0).fit(X[tr], yc[tr])
mlp = make_pipeline(StandardScaler(), MLPRegressor(hidden_layer_sizes=(64, 64), loss='poisson', alpha=1e-3, max_iter=2000, early_stopping=True, random_state=0)).fit(X[tr], yc[tr])
# Bayesian NB via Laplace approximation (posterior predictive by Monte Carlo)
def nb_negll(th, A, y):
    b, la = th[:-1], th[-1]; r = np.exp(-la); m = np.exp(A @ b)
    return -np.sum(special.gammaln(y + r) - special.gammaln(r) - special.gammaln(y + 1) + r * np.log(r / (r + m)) + y * np.log(m / (r + m))) + 0.5 * np.sum(b ** 2) / 10
th0 = np.r_[nbm.params[:-1], np.log(alpha_nb)]
C = np.array(nbm.cov_params()); J = np.eye(len(th0)); J[-1, -1] = 1 / alpha_nb   # delta method to log(alpha)
prop = J @ C @ J.T * (2.38 ** 2 / len(th0))
cur = th0.copy(); lp = -nb_negll(cur, At, yc[tr]); keep = []; acc = 0
for it in range(8000):   # random-walk Metropolis, N(0,10) prior on coefficients, flat on log(alpha)
    cand = rng.multivariate_normal(cur, prop); lc = -nb_negll(cand, At, yc[tr])
    if np.log(rng.uniform()) < lc - lp: cur, lp = cand, lc; acc += 1
    if it >= 2000 and it % 15 == 0: keep.append(cur.copy())
draws = np.array(keep); R["mh_accept"] = acc / 8000
cnt["Bayesian (NB, MCMC)"] = ("bayes", draws, None)
for k, mdl in [("Nonparametric (k-NN)", knn), ("ML (RF)", rf), ("ML (GBM, Poisson loss)", gbm)]:
    cnt[k] = ("pois", np.clip(mdl.predict(X[te]), 1e-3, None), None)
cnt["DL (MLP, Poisson loss)"] = ("pois", np.clip(mlp.predict(X[te]), 1e-3, None), None)
yte = yc[te]; K = np.arange(0, 200)
def pmf_matrix(kind, m, r):
    if kind == "pois": return stats.poisson.pmf(K[None, :], m[:, None])
    if kind == "nb": return stats.nbinom.pmf(K[None, :], r, r / (r + m[:, None]))
    P = np.zeros((len(yte), K.size))
    for d in draws:
        r = np.exp(-d[-1]); mm = np.exp(Ae @ d[:-1]); P += stats.nbinom.pmf(K[None, :], r, r / (r + mm[:, None]))
    return P / len(draws)
crow = []; PITS = {}; PMF = {}
for k, (kind, m, r) in cnt.items():
    P = pmf_matrix(kind, m, r); PMF[k] = P
    mean = P @ K
    F = np.cumsum(P, 1); Iy = (K[None, :] >= yte[:, None]).astype(float)
    rps = np.mean(np.sum((F - Iy) ** 2, 1))
    logs = -np.mean(np.log(np.clip(P[np.arange(len(yte)), yte], 1e-300, None)))
    lo = np.argmax(F >= 0.05, 1); hi = np.argmax(F >= 0.95, 1)
    dev = 2 * np.mean(np.where(yte > 0, yte * np.log(np.clip(yte, 1, None) / mean), 0) - (yte - mean))
    # randomised PIT
    Fy = F[np.arange(len(yte)), yte]; Fy1 = np.where(yte > 0, F[np.arange(len(yte)), yte - 1], 0)
    PITS[k] = Fy1 + rng.uniform(size=len(yte)) * (Fy - Fy1)
    crow.append(dict(model=k, RMSE=np.sqrt(np.mean((yte - mean) ** 2)), MAE=np.mean(np.abs(yte - mean)), PoisDev=dev,
                     RPS=rps, LogS=logs, Cov90=np.mean((yte >= lo) & (yte <= hi)), ZeroObs=np.mean(yte == 0), ZeroExp=np.mean(P[:, 0])))
R["count"] = crow
# Fig 7: PIT histograms + rootograms
fig, ax = plt.subplots(2, 2, figsize=(9.5, 6))
for j, k in enumerate(["Parametric (Poisson GLM)", "Parametric (NB GLM)"]):
    ax[0, j].hist(PITS[k], bins=10, range=(0, 1), density=True, color=["#c0392b", "#33557a"][j], edgecolor="white")
    ax[0, j].axhline(1, color="k", ls="--", lw=1); ax[0, j].set_ylim(0, 2.6)
    ax[0, j].set_title(f"({'ab'[j]}) Randomised PIT: {k.split('(')[1][:-1]}", fontsize=10); ax[0, j].set_xlabel("PIT value")
    obs = np.bincount(yte, minlength=K.size)[:16]; exp = PMF[k].sum(0)[:16]
    kk = np.arange(16)
    ax[1, j].bar(kk, np.sqrt(obs), bottom=np.sqrt(exp) - np.sqrt(obs), color="#bdc3c7", edgecolor="#7f8c8d", width=.8)
    ax[1, j].plot(kk, np.sqrt(exp), "o-", color=["#c0392b", "#33557a"][j], ms=4)
    ax[1, j].axhline(0, color="k", lw=.8); ax[1, j].set_xlabel("Count $y$"); ax[1, j].set_ylabel("$\\sqrt{\\mathrm{frequency}}$")
    ax[1, j].set_title(f"({'cd'[j]}) Hanging rootogram: {k.split('(')[1][:-1]}", fontsize=10)
ax[0, 0].set_ylabel("Density")
fig.tight_layout(); fig.savefig(OUT / "fig7_count_pit.png"); plt.close()

# ====================== BINARY ======================
n = 8000; X = covariates(n)
eta = -2.2 + 1.0 * X[:, 0] - 0.8 * X[:, 1] + 0.7 * X[:, 2] ** 2 - 0.6 * X[:, 0] * X[:, 3] + 0.6 * np.sin(2 * X[:, 4])
pb = special.expit(eta); yb = rng.binomial(1, pb)
tr, te = slice(0, 4000), slice(4000, None)
def bayes_logit(Xtr, ytr, Xte, tau2=4.0, ndraw=1000):
    A = np.c_[np.ones(len(Xtr)), Xtr]; B = np.c_[np.ones(len(Xte)), Xte]
    f = lambda b: -np.sum(ytr * (A @ b) - np.logaddexp(0, A @ b)) + 0.5 * b @ b / tau2
    o = optimize.minimize(f, np.zeros(A.shape[1]), method="BFGS")
    p = special.expit(A @ o.x); H = A.T @ (A * (p * (1 - p))[:, None]) + np.eye(A.shape[1]) / tau2
    d = rng.multivariate_normal(o.x, np.linalg.inv(H), ndraw)
    return special.expit(B @ d.T).mean(1)
bm = {"Parametric": make_pipeline(StandardScaler(), LogisticRegression(C=1e6, max_iter=2000)),
      "Nonparametric": make_pipeline(StandardScaler(), KNeighborsClassifier(75)),
      "ML (RF)": RandomForestClassifier(500, min_samples_leaf=3, random_state=0, n_jobs=-1),
      "ML (GBM)": HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, random_state=0),
      "DL (MLP)": make_pipeline(StandardScaler(), MLPClassifier(hidden_layer_sizes=(64, 64), alpha=1e-4, max_iter=3000, random_state=0))}
probs = {}
for k, mdl in bm.items():
    mdl.fit(X[tr], yb[tr]); probs[k] = np.clip(mdl.predict_proba(X[te])[:, 1], 1e-6, 1 - 1e-6)
probs["Bayesian"] = bayes_logit(X[tr], yb[tr], X[te])
ybt = yb[te]
def ece(y, p, B=10):
    bins = np.minimum((p * B).astype(int), B - 1); e = 0
    for b in range(B):
        idx = bins == b
        if idx.any(): e += idx.mean() * abs(y[idx].mean() - p[idx].mean())
    return e
def cal_slope(y, p):
    lp = special.logit(p); f = sm.GLM(y, sm.add_constant(lp), family=sm.families.Binomial()).fit()
    g = sm.GLM(y, np.ones((len(y), 1)), family=sm.families.Binomial(), offset=lp).fit()
    return f.params[1], g.params[0]
brow = []
for k in order:
    p = probs[k]; yhat = (p >= 0.5).astype(int); sl, citl = cal_slope(ybt, p)
    tn, fp, fn, tp = M.confusion_matrix(ybt, yhat).ravel()
    brow.append(dict(model=k, AUC=M.roc_auc_score(ybt, p), PRAUC=M.average_precision_score(ybt, p), Brier=M.brier_score_loss(ybt, p),
                     LogLoss=M.log_loss(ybt, p), ECE=ece(ybt, p), Slope=sl, CITL=citl, Sens=tp / (tp + fn), Spec=tn / (tn + fp),
                     MCC=M.matthews_corrcoef(ybt, yhat)))
R["binary"] = brow; R["prevalence"] = float(ybt.mean())
# Fig 5: ROC + PR
fig, ax = plt.subplots(1, 2, figsize=(9.5, 3.8))
for k in order:
    fpr, tpr, _ = M.roc_curve(ybt, probs[k]); pr, rc, _ = M.precision_recall_curve(ybt, probs[k])
    ax[0].plot(fpr, tpr, color=COL[k], lw=1.3, label=k); ax[1].plot(rc, pr, color=COL[k], lw=1.3, label=k)
ax[0].plot([0, 1], [0, 1], "k:", lw=.8); ax[0].set_xlabel("1 − specificity (FPR)"); ax[0].set_ylabel("Sensitivity (TPR)"); ax[0].set_title("(a) ROC curves", fontsize=10)
ax[1].axhline(ybt.mean(), color="k", ls=":", lw=.8); ax[1].text(0.62, ybt.mean() + .02, f"prevalence = {ybt.mean():.2f}", fontsize=8)
ax[1].set_xlabel("Recall"); ax[1].set_ylabel("Precision"); ax[1].set_title("(b) Precision–recall curves", fontsize=10)
ax[0].legend(frameon=False, fontsize=8, loc="lower right")
fig.tight_layout(); fig.savefig(OUT / "fig5_roc_pr.png"); plt.close()
# Fig 6: reliability
fig, ax = plt.subplots(figsize=(5.2, 4.4))
for k in ["Parametric", "Nonparametric", "ML (RF)", "DL (MLP)", "ML (GBM)"]:
    pt, pp = __import__("sklearn.calibration", fromlist=["x"]).calibration_curve(ybt, probs[k], n_bins=10, strategy="quantile")
    ax.plot(pp, pt, "o-", ms=3.5, color=COL[k], lw=1.2, label=k)
ax.plot([0, 1], [0, 1], "k--", lw=.8, label="Perfect calibration")
ax.set_xlabel("Mean predicted probability (decile bins)"); ax.set_ylabel("Observed event frequency"); ax.legend(frameon=False, fontsize=8)
ax.set_xlim(0, 1); ax.set_ylim(0, 1)
fig.tight_layout(); fig.savefig(OUT / "fig6_reliability.png"); plt.close()

# ====================== MULTICLASS ======================
n = 8000; X = covariates(n, 6); Kc = 4
W = np.array([[1.0, -0.5, 0.3, 0, 0.4, 0], [-0.6, 1.0, 0, 0.5, 0, 0.3], [0, 0.4, -1.0, 0.6, 0.2, 0], [0, 0, 0, 0, 0, 0]])
eta = X @ W.T; eta[:, 2] += 0.8 * X[:, 0] * X[:, 1]; eta[:, 0] += 0.6 * np.sin(2 * X[:, 3]); eta[:, 3] += 0.5
P = special.softmax(eta, 1); ym = np.array([rng.choice(Kc, p=pi) for pi in P])
tr, te = slice(0, 4000), slice(4000, None)
mm = {"Parametric": make_pipeline(StandardScaler(), LogisticRegression(C=1e6, max_iter=3000)),
      "Nonparametric": make_pipeline(StandardScaler(), KNeighborsClassifier(75)),
      "ML (RF)": RandomForestClassifier(500, min_samples_leaf=3, random_state=0, n_jobs=-1),
      "ML (GBM)": HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, random_state=0),
      "DL (MLP)": make_pipeline(StandardScaler(), MLPClassifier(hidden_layer_sizes=(64, 64), alpha=1e-4, max_iter=3000, random_state=0))}
mrow = []; ymt = ym[te]; Y1 = np.eye(Kc)[ymt]; preds = {}
for k, mdl in mm.items():
    mdl.fit(X[tr], ym[tr]); Pp = np.clip(mdl.predict_proba(X[te]), 1e-6, 1); Pp /= Pp.sum(1, keepdims=True)
    yh = Pp.argmax(1); preds[k] = yh; conf = Pp.max(1)
    mrow.append(dict(model=k, Acc=M.accuracy_score(ymt, yh), BalAcc=M.balanced_accuracy_score(ymt, yh), MacroF1=M.f1_score(ymt, yh, average="macro"),
                     Kappa=M.cohen_kappa_score(ymt, yh), MCC=M.matthews_corrcoef(ymt, yh), AUC_HT=M.roc_auc_score(ymt, Pp, multi_class="ovo"),
                     Brier=np.mean(np.sum((Pp - Y1) ** 2, 1)), LogLoss=M.log_loss(ymt, Pp), ECE=ece((yh == ymt).astype(float), conf)))
R["multiclass"] = mrow; R["class_freq"] = np.bincount(ymt).tolist()
cm = M.confusion_matrix(ymt, preds["ML (GBM)"], normalize="true")
fig, ax = plt.subplots(figsize=(4.6, 3.9))
im = ax.imshow(cm, cmap="Blues", vmin=0, vmax=1)
for i in range(Kc):
    for j in range(Kc): ax.text(j, i, f"{cm[i, j]:.2f}", ha="center", va="center", color="white" if cm[i, j] > .5 else "black", fontsize=9)
ax.set_xticks(range(Kc)); ax.set_yticks(range(Kc)); ax.set_xticklabels([f"C{j+1}" for j in range(Kc)]); ax.set_yticklabels([f"C{j+1}" for j in range(Kc)])
ax.set_xlabel("Predicted class"); ax.set_ylabel("True class"); fig.colorbar(im, fraction=.046)
ax.spines[:].set_visible(True)
fig.tight_layout(); fig.savefig(OUT / "fig8_confusion.png"); plt.close()

with (RESULTS / "model_metrics.json").open("w") as results_file:
    json.dump(R, results_file, indent=1, default=float)
for key in ["continuous", "count", "binary", "multiclass"]:
    print("==", key)
    for r in R[key]: print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items()})
print(R["prevalence"], R["class_freq"])
