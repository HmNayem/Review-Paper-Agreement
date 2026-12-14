import numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from scipy import stats
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "figures"
OUT.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({"font.family": "serif", "font.size": 10, "axes.spines.top": False,
                     "axes.spines.right": False, "savefig.dpi": 220})
rng = np.random.default_rng(2026)

# ---------- Figure 1: absolute vs relational agreement ----------
x = rng.uniform(0, 100, 120)
fig, ax = plt.subplots(1, 3, figsize=(9.5, 3.2), sharex=True)
ys = [x + rng.normal(0, 3, x.size),
      rng.uniform(0, 100, x.size),
      20 + 0.5 * x + rng.normal(0, 2, x.size)]
titles = ["(a) Absolute agreement", "(b) No agreement", "(c) Relational agreement only"]
for a, y, t in zip(ax, ys, titles):
    a.scatter(x, y, s=9, color="#33557a", alpha=.75)
    a.plot([0, 100], [0, 100], "k--", lw=1, label="Identity $y=x$")
    if t.startswith("(c)"):
        a.plot([0, 100], [20, 70], color="#c0392b", lw=1.5, label="Fitted $y=\\hat\\beta_0+\\hat\\beta_1x$")
        a.legend(frameon=False, fontsize=8, loc="upper left")
    a.set_title(t, fontsize=10); a.set_xlabel("Reference $X$"); a.set_xlim(0, 100); a.set_ylim(-5, 110)
ax[0].set_ylabel("New method $Y$")
fig.tight_layout(); fig.savefig(OUT / "fig1_agreement.png"); plt.close()

# ---------- Figure 2: Bland-Altman ----------
true = rng.uniform(2, 9, 80)
a_ = true + rng.normal(0, .35, 80)
b_ = 0.3 + 1.04 * true + rng.normal(0, .35, 80)
m = (a_ + b_) / 2; d = b_ - a_
md, sd = d.mean(), d.std(ddof=1)
fig, ax = plt.subplots(figsize=(5.6, 3.6))
ax.scatter(m, d, s=12, color="#33557a")
for v, lab in [(md, "Mean difference"), (md + 1.96 * sd, "Upper LoA"), (md - 1.96 * sd, "Lower LoA")]:
    ax.axhline(v, color="#c0392b" if lab != "Mean difference" else "k", ls="--" if lab != "Mean difference" else "-", lw=1)
    ax.text(m.max() + .1, v, f"{lab}\n{v:.2f}", va="center", fontsize=8)
ax.axhline(0, color="grey", lw=.6)
b1 = np.polyfit(m, d, 1)
mm = np.linspace(m.min(), m.max(), 10); ax.plot(mm, np.polyval(b1, mm), color="#e67e22", lw=1.2, label="Proportional-bias trend")
ax.legend(frameon=False, fontsize=8, loc="upper left", bbox_to_anchor=(0, 1.12))
ax.set_xlabel("Mean of two methods, $(Y_i+X_i)/2$"); ax.set_ylabel("Difference, $Y_i-X_i$")
ax.set_xlim(m.min() - .3, m.max() + 1.6)
fig.tight_layout(); fig.savefig(OUT / "fig2_blandaltman.png"); plt.close()

# ---------- Figure 3: taxonomy schematic ----------
fig, ax = plt.subplots(figsize=(9.5, 5.0)); ax.axis("off"); ax.set_xlim(0, 10); ax.set_ylim(0, 6.2)
def box(x, y, w, h, txt, fc, fs=8.5, bold=False):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.03,rounding_size=0.08", fc=fc, ec="#333", lw=.8))
    ax.text(x + w / 2, y + h / 2, txt, ha="center", va="center", fontsize=fs, weight="bold" if bold else "normal", wrap=True)
fams = ["Parametric", "Nonparametric", "Bayesian", "Machine\nlearning", "Deep\nlearning"]
cols = ["#dbe7f3", "#e3f1df", "#f6e6d0", "#ece0f1", "#f3dcdc"]
for i, (f, c) in enumerate(zip(fams, cols)):
    box(0.15 + i * 1.97, 5.2, 1.8, 0.8, f, c, 9, True)
rows = [("Model-internal\n(fit, complexity)", ["LRT, deviance,\nAIC/BIC, $R^2$", "GCV, effective\ndf, bandwidth", "DIC, WAIC,\nPSIS-LOO, BF, PPC", "OOB error,\nregularisation path", "Train/val loss,\nearly stopping"]),
        ("Predictive accuracy\n(out-of-sample)", ["", "", "", "", ""]),
        ("Agreement\n(obs. vs. pred.)", ["", "", "", "", ""])]
box(0.15, 3.85, 9.7, 0.95, "", "#fafafa")
ax.text(0.25, 4.62, "Family-specific (model-internal) criteria", fontsize=8.5, style="italic")
for i, t in enumerate(rows[0][1]):
    ax.text(0.15 + i * 1.97 + 0.9, 4.15, t, ha="center", va="center", fontsize=7.8)
box(0.15, 1.35, 9.7, 2.3, "", "#fafafa")
ax.text(0.25, 3.43, "Family-agnostic (out-of-sample) criteria, indexed by the response type", fontsize=8.5, style="italic")
resp = [("Continuous", "MSE, RMSE, MAE,\nMAPE/MASE, $R^2_{oos}$,\npinball loss, CRPS,\nlog score, PIT, coverage"),
        ("Count", "Deviance, Pearson $\\chi^2$,\nRPS, log score,\nrandomised PIT,\nrootogram, zero fit"),
        ("Binary", "AUC, PR-AUC, Brier,\nlog loss, calibration\nslope/ECE, sens/spec,\nMCC, net benefit"),
        ("Multiclass", "Accuracy, macro/micro\nF$_1$, Cohen's $\\kappa$,\nmulticlass AUC,\nmulticlass Brier, ECE")]
for i, (r, t) in enumerate(resp):
    box(0.35 + i * 2.4, 1.55, 2.2, 1.7, "", "white")
    ax.text(0.35 + i * 2.4 + 1.1, 3.0, r, ha="center", fontsize=9, weight="bold")
    ax.text(0.35 + i * 2.4 + 1.1, 2.15, t, ha="center", va="center", fontsize=7.6)
box(0.15, 0.15, 9.7, 1.0, "", "#fff8e1")
ax.text(5.0, 0.65, "Agreement layer (Section 3): Bland–Altman limits, CCC, MSD/TDI/CP, relational indices (AMSD, ACP, ATDI),\n"
        "ICC, Cohen's / weighted $\\kappa$, Krippendorff's $\\alpha$ — applied to $(y_i,\\hat y_i)$ or to two models' predictions",
        ha="center", va="center", fontsize=8)
fig.tight_layout(); fig.savefig(OUT / "fig3_taxonomy.png"); plt.close()

# ---------- Figure 4: bias-variance and double descent schematic ----------
fig, ax = plt.subplots(1, 2, figsize=(9.5, 3.3))
c = np.linspace(0.3, 10, 200)
bias2 = 4 / c; var = 0.05 * c ** 1.6; noise = 0.6
ax[0].plot(c, bias2, label="Squared bias", color="#33557a"); ax[0].plot(c, var, label="Variance", color="#e67e22")
ax[0].plot(c, bias2 + var + noise, "k", lw=2, label="Expected test error")
ax[0].plot(c, noise + 4.5 / (c + 0.5) - 0.02 * c, color="#7f8c8d", ls="--", label="Training error")
ax[0].axhline(noise, color="grey", lw=.6, ls=":"); ax[0].text(8, noise - .35, "Irreducible $\\sigma^2$", fontsize=8)
ax[0].set_ylim(0, 6); ax[0].set_xlabel("Model complexity"); ax[0].set_ylabel("Error"); ax[0].legend(frameon=False, fontsize=8)
ax[0].set_title("(a) Classical U-shaped risk", fontsize=10)
# double descent simulated with random features least squares
n = 60; d_true = 20
Xd = rng.normal(size=(n, d_true)); beta = rng.normal(size=d_true) / np.sqrt(d_true)
yd = Xd @ beta + rng.normal(0, .5, n)
Xt = rng.normal(size=(2000, d_true)); yt = Xt @ beta + rng.normal(0, .5, 2000)
ps = np.unique(np.round(np.geomspace(2, 600, 45)).astype(int)); te = []; tr = []
for p in ps:
    errs = []; trs = []
    for rep in range(20):
        W = rng.normal(size=(d_true, p)) / np.sqrt(d_true)
        F = np.maximum(Xd @ W, 0); Ft = np.maximum(Xt @ W, 0)
        coef = np.linalg.pinv(F) @ yd
        errs.append(np.mean((Ft @ coef - yt) ** 2)); trs.append(np.mean((F @ coef - yd) ** 2))
    te.append(np.mean(errs)); tr.append(max(np.mean(trs),1e-3))
ax[1].plot(ps, te, "k", lw=2, label="Test MSE"); ax[1].plot(ps, tr, color="#7f8c8d", ls="--", label="Training MSE")
ax[1].axvline(n, color="#c0392b", lw=1, ls=":"); ax[1].text(n * 1.1, 1e-2, "interpolation\nthreshold $p=n$", fontsize=8, color="#c0392b")
ax[1].set_xscale("log"); ax[1].set_yscale("log"); ax[1].set_xlabel("Number of random features $p$ (n = 60)")
ax[1].set_ylabel("MSE (training floored at $10^{-3}$)"); ax[1].set_ylim(5e-4, max(te)*3); ax[1].legend(frameon=False, fontsize=8); ax[1].set_title("(b) Double descent (min-norm random-feature regression)", fontsize=10)
fig.tight_layout(); fig.savefig(OUT / "fig4_biasvar.png"); plt.close()
print("done 1-4")
