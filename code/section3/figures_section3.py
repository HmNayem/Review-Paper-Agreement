#!/usr/bin/env python3
"""
Figures 5-8 of Section 3, pooled over all Monte Carlo repetitions.

Input: the .npz written by
    python simulation_section3.py --reps 1000 --workers 2 --figures figure_stats.npz
and mc_summary.csv (for the mean AUC in the legend of Figure 6).

Usage:
    python figures_section3.py figure_stats.npz mc_summary.csv OUTDIR
"""
import argparse
import csv
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

GRID = np.linspace(0, 1, 201)
MODELS = [  # key, label, colour, line style, marker
    ("Logistic", "Logistic regression", "#0072B2", "-", "o"),
    ("Bayesian", "Bayesian logistic", "#56B4E9", (0, (4, 2)), "D"),
    ("kNN", "$k$-NN ($k$ = 75)", "#009E73", "-", "^"),
    ("RF", "Random forest", "#E69F00", "-", "s"),
    ("GB", "Gradient boosting", "#D55E00", (0, (1, 1.2)), "v"),
    ("MLP", "Neural network (MLP)", "#CC79A7", (0, (6, 1.5, 1, 1.5)), "P"),
]

def plain_style():
    plt.rcParams.update({"font.size": 9, "axes.labelsize": 9, "axes.titlesize": 9, "legend.fontsize": 8,
                         "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.spines.top": False,
                         "axes.spines.right": False, "legend.frameon": False, "savefig.dpi": 400,
                         "savefig.bbox": "tight", "axes.titlelocation": "left"})

def letter(ax, s):
    ax.text(-0.16, 1.04, s, transform=ax.transAxes, fontweight="bold", fontsize=10, va="bottom")

def load(stats_path, summary_path):
    z = np.load(stats_path); n = int(z["n"])
    S = {}
    with open(summary_path) as f:
        for r in csv.DictReader(f):
            S[(r["example"], r["model"], r["measure"])] = float(r["mean"])
    return z, n, S

def figure5(z, n, path):
    fig, axs = plt.subplots(2, 2, figsize=(6.5, 4.6))
    for j, (key, name) in enumerate([("Poisson GLM", "Poisson GLM"), ("NB GLM", "Negative binomial GLM")]):
        pit = z[f"count|{key}|pit"]; dens = pit / pit.sum() * 10
        ax = axs[0, j]
        ax.bar(np.arange(10) / 10 + 0.05, dens, width=0.1, color="#9BB7D4", edgecolor="#3B5B7A", linewidth=0.6)
        ax.axhline(1, color="black", lw=0.8, ls=(0, (4, 2)))
        ax.set_xlim(0, 1); ax.set_ylim(0, max(1.6, dens.max() * 1.1))
        ax.set_xlabel("Randomized PIT value"); ax.set_ylabel("Density" if j == 0 else "")
        ax.set_title(name + (": U-shaped, too narrow" if j == 0 else ": close to uniform"))
        letter(ax, "ab"[j])
        obs = z[f"count|{key}|obs"] / n; exp_ = z[f"count|{key}|exp"] / n
        k = np.arange(len(obs)); top = np.sqrt(exp_)
        ax = axs[1, j]
        ax.bar(k, np.sqrt(obs), bottom=top - np.sqrt(obs), width=0.8, color="#BFBFBF", edgecolor="#6B6B6B", linewidth=0.5)
        ax.plot(k, top, color="#B2182B", lw=1.2, marker="o", ms=2.5)
        ax.axhline(0, color="black", lw=0.8)
        ax.set_xlabel("Count $y$"); ax.set_ylabel("$\\sqrt{\\mathrm{Frequency}}$" if j == 0 else "")
        ax.set_title("Poisson GLM: too few zeros predicted" if j == 0 else "Negative binomial GLM: frequencies match")
        letter(ax, "cd"[j])
    lim = max(axs[1, 0].get_ylim()[1], axs[1, 1].get_ylim()[1]); low = min(axs[1, 0].get_ylim()[0], axs[1, 1].get_ylim()[0])
    for ax in axs[1]: ax.set_ylim(low, lim); ax.margins(x=0.02)
    lim = max(axs[0, 0].get_ylim()[1], axs[0, 1].get_ylim()[1])
    for ax in axs[0]: ax.set_ylim(0, lim)
    fig.tight_layout(h_pad=1.2, w_pad=1.5)
    fig.savefig(path); return fig

def figure6(z, n, S, path):
    fig, axs = plt.subplots(1, 2, figsize=(6.5, 3.6))
    prev = S[("binary", "Logistic", "Prevalence")]
    for key, lab, col, ls, mk in MODELS:
        axs[0].plot(GRID, z[f"binary|{key}|roc"] / n, color=col, ls=ls, lw=1.3,
                    label=f"{lab} ({S[('binary', key, 'AUC')]:.3f})")
        axs[1].plot(GRID, z[f"binary|{key}|pr"] / n, color=col, ls=ls, lw=1.3, label=lab)
    axs[0].plot([0, 1], [0, 1], color="#6B6B6B", lw=0.7, ls=":")
    axs[0].set_xlabel("False positive rate"); axs[0].set_ylabel("True positive rate")
    axs[0].set_title("ROC curves (mean AUC in legend)")
    axs[1].axhline(prev, color="#6B6B6B", lw=0.7, ls=":")
    axs[1].text(0.02, prev - 0.02, f"prevalence {prev:.2f}", ha="left", va="top", fontsize=7, color="#6B6B6B")
    axs[1].set_xlabel("Recall"); axs[1].set_ylabel("Precision"); axs[1].set_ylim(0, 1.02)
    axs[1].set_title("Precision–recall curves")
    for ax, l in zip(axs, "ab"): ax.set_xlim(0, 1); letter(ax, l)
    axs[0].set_ylim(0, 1.02)
    h, l = axs[0].get_legend_handles_labels()
    fig.tight_layout(w_pad=2.0, rect=(0, 0.14, 1, 1))
    fig.legend(h, l, loc="lower center", ncol=3, fontsize=7, handlelength=2.6, bbox_to_anchor=(0.5, 0.0),
               columnspacing=1.4)
    fig.savefig(path); return fig

def figure7(z, n, S, path):
    fig, ax = plt.subplots(figsize=(4.8, 4.0))
    ax.plot([0, 1], [0, 1], color="#6B6B6B", lw=0.8, ls=":", label="Perfect calibration")
    for key, lab, col, ls, mk in MODELS:
        p = z[f"binary|{key}|rel_p"] / n; y = z[f"binary|{key}|rel_y"] / n
        ax.plot(p, y, color=col, ls=ls, lw=1.1, marker=mk, ms=4.5, mfc="white" if key == "Bayesian" else col,
                mec=col, label=f"{lab} (slope {S[('binary', key, 'Slope')]:.2f})")
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.margins(0.02)
    ax.set_xlabel("Mean predicted probability (decile bin)"); ax.set_ylabel("Observed event rate")
    ax.set_title("Reliability: k-NN under-, boosting and network overconfident")
    ax.legend(loc="lower right", fontsize=7, handlelength=2.6)
    fig.tight_layout(); fig.savefig(path); return fig

def figure8(z, n, path):
    C = z["multiclass|GB|conf"]; R = C / C.sum(axis=1, keepdims=True)
    fig, ax = plt.subplots(figsize=(3.6, 3.1))
    im = ax.imshow(R, cmap="Blues", vmin=0, vmax=1)
    for i in range(4):
        for j in range(4):
            ax.text(j, i, f"{R[i, j]:.2f}", ha="center", va="center", fontsize=8,
                    color="white" if R[i, j] > 0.7 else "black")
    labs = ["C1", "C2", "C3", "C4"]
    ax.set_xticks(range(4), labs); ax.set_yticks(range(4), labs)
    ax.set_xlabel("Predicted class"); ax.set_ylabel("True class")
    ax.set_title("Gradient boosting, row-normalized")
    for s in ax.spines.values(): s.set_visible(False)
    ax.tick_params(length=0)
    cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04); cb.set_label("Proportion of true class")
    cb.ax.tick_params(labelsize=7)
    fig.tight_layout(); fig.savefig(path); return fig

def make_all(stats_path, summary_path, outdir, close=True):
    os.makedirs(outdir, exist_ok=True)
    z, n, S = load(stats_path, summary_path)
    figs = {"figure5_count_diagnostics.png": figure5(z, n, f"{outdir}/figure5_count_diagnostics.png"),
            "figure6_roc_pr.png": figure6(z, n, S, f"{outdir}/figure6_roc_pr.png"),
            "figure7_reliability.png": figure7(z, n, S, f"{outdir}/figure7_reliability.png"),
            "figure8_confusion_gb.png": figure8(z, n, f"{outdir}/figure8_confusion_gb.png")}
    if close:
        for f in figs.values(): plt.close(f)
    return figs

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate pooled Section 3 figures 5-8.")
    parser.add_argument("stats_path", help="NPZ file created with simulation_section3.py --figures")
    parser.add_argument("summary_path", help="Monte Carlo summary CSV")
    parser.add_argument("outdir", help="Directory for generated PNG figures")
    args = parser.parse_args()
    plain_style()
    make_all(args.stats_path, args.summary_path, args.outdir)
