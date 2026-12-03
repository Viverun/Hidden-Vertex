"""Make the TMLR paper figures from saved test-set scores.

Usage: python make_figures.py BANK_NPZ SCORES_DIR MATCHED_JSON OUTDIR
  BANK_NPZ     results/part2/bank.npz
  SCORES_DIR   folder with seed{0,1,2}/test_scores.parquet (event-level GAE)
  MATCHED_JSON results/part3/matched_all_scores.json
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

BLUE, ORANGE, AQUA, YELLOW, MAGENTA, GREEN = (
    "#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17")
INK, GRID = "#333333", "#dddddd"

plt.rcParams.update({
    "font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8, "legend.fontsize": 7,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.edgecolor": INK,
    "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK, "text.color": INK,
    "axes.spines.top": False, "axes.spines.right": False, "lines.linewidth": 1.5,
    "pdf.fonttype": 42,
})

bank_path, scores_dir, matched_path, outdir = map(Path, sys.argv[1:5])
outdir.mkdir(parents=True, exist_ok=True)

b = np.load(bank_path)
y = b["y"].astype(int)
N = b["cov_multiplicity"]
HT = b["cov_ht"]
ptmean = HT / N
node_mean = b["s11"]

seeds = []
for s in range(3):
    d = pd.read_parquet(scores_dir / f"seed{s}" / "test_scores.parquet")
    assert np.array_equal(d["label"].to_numpy(), y), "row order differs from bank"
    seeds.append(d)

# Figure: signal is simpler (fewer, harder particles), and the latent score tracks N.
fig, ax = plt.subplots(1, 3, figsize=(6.75, 2.2), constrained_layout=True)
kw = dict(histtype="step", density=True, linewidth=1.5)
nb = np.linspace(0, 400, 41)
ax[0].hist(N[y == 0], bins=nb, color=BLUE, **kw)
ax[0].hist(N[y == 1], bins=nb, color=ORANGE, linestyle="--", **kw)
ax[0].set_xlabel("particle multiplicity $N$")
ax[0].set_ylabel("density")
ax[0].set_title("(a) multiplicity", loc="left")

pb = np.linspace(0, 60, 41)
ax[1].hist(ptmean[y == 0], bins=pb, color=BLUE, label="background (QCD)", **kw)
ax[1].hist(ptmean[y == 1], bins=pb, color=ORANGE, linestyle="--", label="signal", **kw)
fig.legend(loc="outside upper center", ncol=2, frameon=False)
ax[1].set_xlabel(r"$\langle p_\mathrm{T}\rangle = H_\mathrm{T}/N$ [GeV]")
ax[1].set_title(r"(b) mean $p_\mathrm{T}$ per particle", loc="left")

knn = seeds[0]["knn"].to_numpy()
edges = np.quantile(N, np.linspace(0, 1, 11))
centres = 0.5 * (edges[1:] + edges[:-1])
for cls, col, mk, ls, lab in [(0, BLUE, "o", "-", "background"), (1, ORANGE, "s", "--", "signal")]:
    med = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (N >= lo) & (N <= hi) & (y == cls)
        med.append(np.median(knn[m]) if m.sum() >= 50 else np.nan)
    ax[2].plot(centres, med, color=col, marker=mk, markersize=4, linestyle=ls, label=lab)
ax[2].set_xlabel("multiplicity $N$ (decile centres)")
ax[2].set_ylabel("median latent $k$NN score")
ax[2].set_title("(c) GAE latent $k$NN score", loc="left")
for a in ax:
    a.grid(True, color=GRID, linewidth=0.5)
    a.set_axisbelow(True)
fig.savefig(outdir / "complexity.pdf")
plt.close(fig)

# Figure: AUC within multiplicity deciles.
def within_bin(score):
    out = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (N >= lo) & (N <= hi)
        if min((y[m] == 0).sum(), (y[m] == 1).sum()) < 50:
            out.append(np.nan)
        else:
            out.append(roc_auc_score(y[m], score[m]))
    return np.array(out)

def seed_avg(col):
    return np.nanmean([within_bin(d[col].to_numpy()) for d in seeds], axis=0)

curves = [
    (r"$\langle p_\mathrm{T}\rangle$", within_bin(ptmean), BLUE, "o", "-"),
    (r"$H_\mathrm{T}$", within_bin(HT), ORANGE, "s", "--"),
    ("node-level GAE (mean)", within_bin(node_mean), AQUA, "^", "-."),
    ("event-level GAE: Chamfer", seed_avg("chamfer"), YELLOW, "v", ":"),
    ("event-level GAE: latent $k$NN", seed_avg("knn"), MAGENTA, "D", "-"),
    ("event-level GAE: latent GMM", seed_avg("gmm"), GREEN, "P", "--"),
]
fig, a = plt.subplots(figsize=(4.8, 2.6), constrained_layout=True)
a.axhline(0.5, color="#888888", linestyle=":", linewidth=1)
for lab, v, col, mk, ls in curves:
    a.plot(centres, v, color=col, marker=mk, markersize=4, linestyle=ls, label=lab)
a.set_xlabel("particle multiplicity $N$ (decile centres)")
a.set_ylabel("ROC AUC within bin")
a.set_ylim(0.2, 0.9)
a.grid(True, color=GRID, linewidth=0.5)
a.set_axisbelow(True)
a.legend(frameon=False, bbox_to_anchor=(1.01, 1), loc="upper left")
fig.savefig(outdir / "withinbin.pdf")
plt.close(fig)

# Figure: plain vs complexity-matched AUC.
res = json.loads(matched_path.read_text())["results"]
rows = [
    ("-|mjj-3500 GeV| (oracle)", "oracle mass window"),
    ("-tau21 (leading jet)", r"$-\tau_{21}$ (leading jet)"),
    ("kNN, jet4", "$k$NN, jet4"),
    ("GMM, jet4", "GMM, jet4"),
    ("WNAE pilot, jet5", "WNAE pilot, jet5"),
    ("mean pT per particle", r"$\langle p_\mathrm{T}\rangle$"),
    ("HT (sum pT)", r"$H_\mathrm{T}$"),
    ("mjj", r"$m_{jj}$"),
    ("Node-level GAE (Part 1 AE, mean)", "node-level GAE (mean)"),
    ("MLP autoencoder, jet4", "MLP autoencoder, jet4"),
    ("Event-level GAE: Chamfer", "event-level GAE: Chamfer"),
    ("Event-level GAE: kNN", "event-level GAE: $k$NN"),
    ("Event-level GAE: GMM", "event-level GAE: GMM"),
]
fig, a = plt.subplots(figsize=(5.2, 3.2), constrained_layout=True)
ypos = np.arange(len(rows))[::-1]
for yy, (key, lab) in zip(ypos, rows):
    r = res[key]
    vals = [r["plain"], r["mult"], r["mult_ht"]]
    a.plot([min(vals), max(vals)], [yy, yy], color=GRID, linewidth=2, zorder=1)
for j, (k, col, mk, lab) in enumerate([
        ("plain", BLUE, "o", "plain"),
        ("mult", ORANGE, "s", "matched in $N$"),
        ("mult_ht", GREEN, "D", r"matched in $(N, H_\mathrm{T})$")]):
    a.scatter([res[key][k] for key, _ in rows], ypos, color=col, marker=mk, s=22,
              label=lab, zorder=3, edgecolor="white", linewidth=0.6)
a.axvline(0.5, color="#888888", linestyle=":", linewidth=1)
a.axvline(0.811, color="#888888", linestyle="--", linewidth=1)
a.text(0.811, len(rows) - 0.4, " bar 0.811", fontsize=6.5, va="bottom", color=INK)
a.set_yticks(ypos)
a.set_yticklabels([lab for _, lab in rows])
a.set_xlabel("ROC AUC")
a.set_xlim(0.35, 0.95)
a.grid(True, axis="x", color=GRID, linewidth=0.5)
a.set_axisbelow(True)
a.legend(frameon=False, loc="lower right", fontsize=6.5)
fig.savefig(outdir / "matched.pdf")
plt.close(fig)

for lab, v, *_ in curves:
    print(f"{lab:35s}", np.round(v, 3))
