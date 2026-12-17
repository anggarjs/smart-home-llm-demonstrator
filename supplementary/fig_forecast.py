"""Gambar untuk paper IEEE (vektor PDF, lebar kolom 3,5 in / halaman 7,16 in)."""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

comp = pd.read_csv("/home/claude/work/comp_2010.csv", index_col=0, parse_dates=True)

BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
INK, MUTED, GRID, BASE = "#0b0b0b", "#52514e", "#dddcd8", "#8a8986"

plt.rcParams.update({
    "font.family": "serif", "font.serif": ["TeX Gyre Termes", "Liberation Serif"],
    "font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8, "legend.fontsize": 7,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.edgecolor": MUTED, "axes.labelcolor": INK,
    "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.5, "axes.axisbelow": True,
    "legend.frameon": False, "pdf.fonttype": 42, "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
})

# --- Fig. 2: pola beban --------------------------------------------------------
import matplotlib.dates as mdates
fig, ax = plt.subplots(figsize=(7.16, 1.35))
ax.plot(comp.index, comp["Aktual"], color=INK, lw=1.3, label="Actual")
ax.plot(comp.index, comp["Seasonal Naive"], color=BASE, lw=0.9, ls=":", label="Seasonal naive")
ax.plot(comp.index, comp["SARIMA"], color=ORANGE, lw=1.0, ls="--", label="SARIMA")
ax.plot(comp.index, comp["Gradient Boosting"], color=BLUE, lw=1.0, ls="-.", label="Gradient boosting")
ax.set_ylabel("Hourly energy (kWh)")
ax.set_xlim(comp.index[0], comp.index[-1]); ax.set_ylim(0, None)
ax.xaxis.set_major_locator(mdates.DayLocator()); ax.xaxis.set_major_formatter(mdates.DateFormatter("%d %b"))
ax.legend(ncol=4, loc="upper right", bbox_to_anchor=(1.0, 1.17))
fig.savefig("/home/claude/work/paper/fig/fig_forecast.pdf"); print("ok")
