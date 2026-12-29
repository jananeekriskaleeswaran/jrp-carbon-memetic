"""Figure 1 of the paper (allowance regimes, Section 7.1) from regimes_exact.csv, with plain matplotlib.
Replaces make_figures.py, whose solver-comparison figure used methods the paper no longer reports. Usage: python3 make_figure1.py"""
import os, numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
HERE = os.path.dirname(os.path.abspath(__file__))
plt.rcParams.update({"font.size": 9, "axes.labelsize": 9, "axes.titlesize": 9, "legend.fontsize": 8, "xtick.labelsize": 7,
                     "ytick.labelsize": 7, "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
                     "axes.titlelocation": "left", "savefig.dpi": 400, "savefig.bbox": "tight", "pdf.fonttype": 42})
def letter(ax, s, dx, dy):
    ax.text(dx, dy, s, transform=ax.transAxes, fontweight="bold", fontsize=10, va="bottom", ha="left")
X = pd.read_csv(os.path.join(HERE, "regimes_exact.csv"))
ref = X[X.K_rel == 0.7].set_index(["inst", "prices"])
X["tech_rel"] = X.apply(lambda r: r.tech / ref.loc[(r.inst, r.prices)].tech, axis=1)
X["dE"] = X.apply(lambda r: 100 * (r.E_rel / ref.loc[(r.inst, r.prices)].E_rel - 1), axis=1)
fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.1))
for p, c, lab, ls in [("0.1/0.1", "#5D6D7E", "Buy = sell = 0.10 $/kg", "--"), ("0.12/0.08", "#C0392B", "Buy 0.12, sell 0.08 $/kg", "-")]:
    sub = X[X.prices == p]
    for ax, col in zip(axes, ["tech_rel", "dE"]):
        f = 100 if col == "tech_rel" else 1
        for _, s in sub.groupby("inst"): ax.plot(s.K_rel, s[col] * f, color=c, lw=0.5, alpha=0.35, ls=ls)
        mm = sub.groupby("K_rel")[col].mean() * f
        ax.plot(mm.index, mm.values, color=c, lw=2, ls=ls, label=lab if ax is axes[0] else None)
axes[0].set_ylabel("Technology spend\n(% of spend at allowance 0.70)"); axes[1].set_ylabel("Emissions change (%)")
for ax in axes: ax.set_xlabel("Allowance (share of baseline emissions)"); ax.margins(0.05)
axes[0].set_title("A seller invests less in technology"); axes[1].set_title("\u2026and emits more")
fig.legend(loc="lower center", ncol=2, bbox_to_anchor=(0.5, 0.0), handlelength=2.5)
for ax, L in zip(axes, "ab"): letter(ax, L, -0.26, 1.06)
fig.tight_layout(w_pad=3, rect=(0, 0.09, 1, 1)); fig.savefig(os.path.join(HERE, "fig_allowance_regimes.png")); plt.close(fig)
print("figure written")
