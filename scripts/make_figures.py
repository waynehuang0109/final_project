"""Redraw the two figures of the report and slides from the saved result files (no data, no GPU needed).

    python scripts/make_figures.py                       ->  figures/fig_training_curves.png, figures/fig_confusion.png
    python scripts/make_figures.py --results DIR --out DIR   (e.g. to draw from a new run)

Inputs (written by the training/evaluation notebook and baseline_test_eval.py):
    results/final/training_histories.json   validation curves of the 9 network runs (it, train_loss, val_loss, val_acc)
    results/final/confusion_s0.json         test-set confusion matrices: seed-0 networks and the boosted trees ('bdt')
"""
import argparse
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import FixedFormatter, FixedLocator, NullLocator

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))     # repository root
ap = argparse.ArgumentParser()
ap.add_argument("--results", default=os.path.join(ROOT, "results", "final"))
ap.add_argument("--out", default=os.path.join(ROOT, "figures"))
args = ap.parse_args()
RES, OUT = args.results, args.out
os.makedirs(OUT, exist_ok=True)
plt.rcParams.update({"font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8, "legend.fontsize": 7,
                     "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.spines.top": False, "axes.spines.right": False})
COL = {"part": "#3B6FB6", "irc": "#B85028", "pfn": "#7D8597"}
LS = {0: "-", 1: "--", 2: ":"}


def letter(ax, s, dx=-0.18):
    ax.text(dx, 1.04, s, transform=ax.transAxes, fontweight="bold", fontsize=9, va="bottom")


# ---------------- Figure 1: training curves ----------------
# (a) validation accuracy of all nine runs; line style = seed.
# (b) IRC-ParT only: validation loss (colour, eval mode) and training loss (grey, train mode, mean over the
#     preceding 500 iterations), log axis, to show the seed-1 collapse.
H = json.load(open(os.path.join(RES, "training_histories.json")))
fig, (a, b) = plt.subplots(1, 2, figsize=(7.2, 2.8), gridspec_kw=dict(wspace=0.32))
for m in ["part", "irc", "pfn"]:
    for s in [0, 1, 2]:
        h = np.array(H[f"{m}_s{s}"])
        a.plot(h[:, 0] / 1000, h[:, 3], color=COL[m], ls=LS[s], lw=1.3)
a.set(xlabel="iteration (thousands)", ylabel="validation accuracy", title="All nine runs")
a.set_ylim(0.1, 0.75); a.set_xlim(0, 13.2); a.set_xticks([0, 2, 4, 6, 8, 10])
for y, t, m in [(0.716, "ParT", "part"), (0.665, "IRC-ParT", "irc"), (0.578, "PFN", "pfn"), (0.166, "IRC-ParT\nseed 1", "irc")]:
    a.text(10.3, y, t, color=COL[m], va="center")
for s in [0, 1, 2]:
    h = np.array(H[f"irc_s{s}"])
    b.plot(h[:, 0] / 1000, h[:, 2], color=COL["irc"], ls=LS[s], lw=1.3, label=f"seed {s}")
    b.plot(h[:, 0] / 1000, h[:, 1], color="#999999", ls=LS[s], lw=1.0)
b.set(xlabel="iteration (thousands)", ylabel="cross-entropy", title="IRC-ParT: validation (colour), training (grey)")
b.set_yscale("log"); b.yaxis.set_major_locator(FixedLocator([1, 2, 4])); b.yaxis.set_major_formatter(FixedFormatter(["1", "2", "4"]))
b.yaxis.set_minor_locator(NullLocator()); b.set_ylim(0.8, 7); b.set_xticks([0, 2, 4, 6, 8, 10]); b.margins(x=0.02)
b.legend(loc="center right", bbox_to_anchor=(1.0, 0.42), frameon=False, handlelength=2.2)
letter(a, "a"); letter(b, "b")
fig.savefig(os.path.join(OUT, "fig_training_curves.png"), dpi=300, bbox_inches="tight")
plt.close(fig)

# ---------------- Figure 2: confusion matrices on the 500,000 test jets ----------------
# Rows normalised to 1 (50,000 jets per true class): the diagonal is the per-class efficiency.
C = json.load(open(os.path.join(RES, "confusion_s0.json")))
LAB = ["QCD", r"$Hb\bar b$", r"$Hc\bar c$", r"$Hgg$", r"$H4q$", r"$H\ell\nu qq'$", r"$Zq\bar q$", r"$Wqq'$", r"$tbqq'$", r"$tb\ell\nu$"]
PAN = [("part_s0", "ParT"), ("irc_s0", "IRC-ParT"), ("pfn_s0", "PFN"), ("bdt", "boosted trees (baseline)")]
fig, axs = plt.subplots(2, 2, figsize=(7.2, 7.0), gridspec_kw=dict(wspace=0.08, hspace=0.32))
for ax, (k, t), L in zip(axs.flat, PAN, "abcd"):
    cm = np.array(C[k], float)
    assert (cm.sum(1) == 50000).all(), k
    cm /= cm.sum(1, keepdims=True)
    ax.imshow(cm, cmap="Oranges", vmin=0, vmax=1)
    for i in range(10):
        for j in range(10):
            if cm[i, j] >= 0.05:
                ax.text(j, i, f"{cm[i, j]:.2f}".lstrip("0"), ha="center", va="center", fontsize=7,
                        color="white" if cm[i, j] > 0.55 else "black")
    ax.set_xticks(range(10)); ax.set_yticks(range(10))
    ax.set_xticklabels(LAB, rotation=90); ax.set_yticklabels(LAB if L in "ac" else [])
    ax.set_title(f"{t}  (accuracy {np.trace(cm) / 10:.3f})")
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.tick_params(length=0)
    letter(ax, L, dx=-0.30 if L in "ac" else -0.06)
for ax in axs[1]:
    ax.set_xlabel("predicted class")
for ax in axs[:, 0]:
    ax.set_ylabel("true class")
fig.savefig(os.path.join(OUT, "fig_confusion.png"), dpi=300, bbox_inches="tight")
plt.close(fig)
print("wrote", os.path.join(OUT, "fig_training_curves.png"), "and", os.path.join(OUT, "fig_confusion.png"))
