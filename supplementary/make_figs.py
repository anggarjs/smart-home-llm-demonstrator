"""Gambar untuk paper IEEE (vektor PDF, lebar kolom 3,5 in / halaman 7,16 in)."""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

H = json.load(open("/home/claude/ppt/hasil.json"))
comp = pd.read_csv("/home/claude/ppt/comp_2010.csv", index_col=0, parse_dates=True)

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
fig, (a, b) = plt.subplots(1, 2, figsize=(3.5, 1.55), gridspec_kw={"width_ratios": [1.05, 1]})
hrs = list(range(24))
a.plot(hrs, H["per_jam"]["Hari kerja"], color=BLUE, lw=1.4, label="Weekday")
a.plot(hrs, H["per_jam"]["Akhir pekan"], color=ORANGE, lw=1.4, ls="--", label="Weekend")
a.set_xticks([0, 6, 12, 18, 23])
a.set_xlim(0, 23)
a.set_ylim(0, None)
a.set_xlabel("Hour of day")
a.set_ylabel("Mean power (kW)")
a.set_title("(a) Daily profile", loc="left")
a.legend(loc="lower right", handlelength=1.8)
mon = ["J", "F", "M", "A", "M", "J", "J", "A", "S", "O", "N", "D"]
vals = list(H["per_bulan"].values())
cols = [BLUE if m in (0, 11) else (ORANGE if m == 7 else BASE) for m in range(12)]
b.bar(range(12), vals, color=cols, width=0.72)
b.set_xticks([0, 3, 6, 9], ["Jan", "Apr", "Jul", "Oct"])
b.set_ylabel("kWh/day")
b.set_title("(b) Mean daily energy by month", loc="left")
b.grid(axis="x", visible=False)
for m in (7, 11):
    b.text(m, vals[m] + 0.8, f"{vals[m]:.1f}", ha="center", va="bottom", fontsize=6.5, color=INK)
b.set_ylim(0, 41)
fig.tight_layout(w_pad=1.0)
fig.savefig("fig/fig_patterns.pdf")

# --- Fig. 3: aktual vs prediksi ----------------------------------------------------
fig, ax = plt.subplots(figsize=(7.16, 1.35))
ax.plot(comp.index, comp["Aktual"], color=INK, lw=1.3, label="Actual")
ax.plot(comp.index, comp["Seasonal Naive"], color=BASE, lw=0.9, ls=":", label="Seasonal naive")
ax.plot(comp.index, comp["SARIMA"], color=ORANGE, lw=1.0, ls="--", label="SARIMA")
ax.plot(comp.index, comp["Gradient Boosting"], color=BLUE, lw=1.0, ls="-.", label="Gradient boosting")
ax.set_ylabel("Energy (kWh/h)")
ax.set_xlim(comp.index[0], comp.index[-1])
ax.set_ylim(0, None)
import matplotlib.dates as mdates
ax.xaxis.set_major_locator(mdates.DayLocator())
ax.xaxis.set_major_formatter(mdates.DateFormatter("%d %b"))
ax.legend(ncol=4, loc="upper right", bbox_to_anchor=(1.0, 1.17))
fig.savefig("fig/fig_forecast.pdf")
print("ok")

# --- Fig. 4: sebaran MAE per jendela (rolling-origin backtest) ---------------------
bt = pd.read_csv("/home/claude/paper/backtest_hourly.csv", parse_dates=["start"]).dropna(subset=["mae"])
order = ["Seasonal Naive", "SARIMA", "Gradient Boosting", "Random Forest", "MLP", "DLinear"]
labels = ["Seasonal\nnaive", "SARIMA", "Gradient\nboosting", "Random\nforest", "MLP", "DLinear"]
W = bt.pivot(index="start", columns="model", values="mae")[order].dropna()
fig, ax = plt.subplots(figsize=(3.5, 1.5))
bp = ax.boxplot([W[m] for m in order], widths=0.55, patch_artist=True, showfliers=True,
                medianprops={"color": INK, "lw": 1.2},
                boxprops={"facecolor": "#e8eef8", "edgecolor": MUTED, "lw": 0.8},
                whiskerprops={"color": MUTED, "lw": 0.8}, capprops={"color": MUTED, "lw": 0.8},
                flierprops={"marker": "o", "ms": 2.5, "mfc": "none", "mec": MUTED, "mew": 0.6})
bp["boxes"][0].set_facecolor("#efefed")
means = [W[m].mean() for m in order]
ax.plot(range(1, 7), means, ls="none", marker="D", ms=3.5, color=BLUE, label="Mean")
ax.set_xticks(range(1, 7), labels, fontsize=6.5)
ax.set_ylabel("MAE per window (kWh)")
ax.grid(axis="x", visible=False)
ax.legend(loc="upper right", handlelength=1)
fig.savefig("fig/fig_backtest.pdf")
print("fig_backtest ok", len(W))
