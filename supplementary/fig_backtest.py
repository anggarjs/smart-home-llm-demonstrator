"""Gambar 3 (v9): sebaran MAE per jendela, 7 model termasuk TCN."""
import sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

BLUE, INK, MUTED, GRID = "#2a78d6", "#0b0b0b", "#52514e", "#dddcd8"
plt.rcParams.update({
    "font.family": "serif", "font.serif": ["TeX Gyre Termes", "Liberation Serif", "DejaVu Serif"],
    "font.size": 8, "legend.fontsize": 7, "xtick.labelsize": 7, "ytick.labelsize": 7,
    "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.5, "axes.axisbelow": True, "legend.frameon": False, "pdf.fonttype": 42,
    "savefig.bbox": "tight", "savefig.pad_inches": 0.02})
src, src_tcn, out = sys.argv[1:4]
bt = pd.concat([pd.read_csv(src, parse_dates=["start"]), pd.read_csv(src_tcn, parse_dates=["start"])]).dropna(subset=["mae"])
order = ["Seasonal Naive", "SARIMA", "Gradient Boosting", "Random Forest", "MLP", "DLinear", "TCN"]
labels = ["Seasonal\nnaive", "SARIMA", "Gradient\nboosting", "Random\nforest", "MLP", "DLinear", "TCN"]
W = bt.pivot(index="start", columns="model", values="mae")[order].dropna()
fig, ax = plt.subplots(figsize=(3.5, 1.5))
bp = ax.boxplot([W[m] for m in order], widths=0.55, patch_artist=True, showfliers=True,
                medianprops={"color": INK, "lw": 1.2},
                boxprops={"facecolor": "#e8eef8", "edgecolor": MUTED, "lw": 0.8},
                whiskerprops={"color": MUTED, "lw": 0.8}, capprops={"color": MUTED, "lw": 0.8},
                flierprops={"marker": "o", "ms": 2.5, "mfc": "none", "mec": MUTED, "mew": 0.6})
bp["boxes"][0].set_facecolor("#efefed")
ax.plot(range(1, len(order) + 1), [W[m].mean() for m in order], ls="none", marker="D", ms=3.5, color=BLUE, label="Mean")
ax.set_xticks(range(1, len(order) + 1), labels, fontsize=6.2)
ax.set_ylabel("MAE per window (kWh)")
ax.grid(axis="x", visible=False)
ax.legend(loc="upper right", handlelength=1)
fig.savefig(out)
print("ok", len(W))
