"""Analisis statistik hasil rolling-origin backtest per jam (v9: + TCN).

Pemakaian: python stats_hourly.py backtest_hourly.csv backtest_tcn.csv stats_hourly.json
Urutan pemakaian bilangan acak bootstrap dipertahankan seperti v8 (model lama dulu, TCN terakhir),
sehingga selang kepercayaan model lama tidak berubah.
"""
import sys
import json

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

SRC, SRC_TCN, OUT = sys.argv[1:4]
raw = pd.concat([pd.read_csv(SRC, parse_dates=["start"]), pd.read_csv(SRC_TCN, parse_dates=["start"])])
df = raw.dropna(subset=["mae"])
base = ["Seasonal Naive", "SARIMA", "Gradient Boosting", "Random Forest", "MLP", "DLinear"]
models = base + ["TCN"]
W = df.pivot(index="start", columns="model", values="mae")[models].dropna()
R = df.pivot(index="start", columns="model", values="rmse")[models].loc[W.index]
E = df.pivot(index="start", columns="model", values="energy_err_pct")[models].loc[W.index]
M = df.pivot(index="start", columns="model", values="mape")[models].loc[W.index]
n_all = df["start"].nunique()
n_excl = int(raw.groupby("start")["mae"].apply(lambda s: s.isna().all()).sum())
n_all = n_all + n_excl
rng = np.random.default_rng(0)


def boot_ci(x, B=10000):
    x = np.asarray(x)
    idx = rng.integers(0, len(x), size=(B, len(x)))
    m = x[idx].mean(axis=1)
    return float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


summary = {}


def summarize(m):
    lo, hi = boot_ci(W[m])
    summary[m] = {"mae_mean": W[m].mean(), "mae_ci": [lo, hi], "mae_std": W[m].std(),
                  "rmse_mean": R[m].mean(), "abs_energy_err_mean": E[m].abs().mean(),
                  "mape_mean": M[m].mean(),
                  "wins": int((W.idxmin(axis=1) == m).sum()),
                  "skill_vs_naive_pct": (1 - W[m].mean() / W["Seasonal Naive"].mean()) * 100}


for m in base:
    summarize(m)

# Uji Wilcoxon berpasangan (MAE per jendela), koreksi Holm
pairs = [("Gradient Boosting", m) for m in ["Seasonal Naive", "SARIMA", "Random Forest", "MLP", "DLinear"]] + \
        [("SARIMA", "Seasonal Naive"), ("Random Forest", "Seasonal Naive"), ("MLP", "Seasonal Naive"), ("DLinear", "Seasonal Naive")]
tests = []


def test_pair(a, b):
    d = W[a] - W[b]
    stat, p = wilcoxon(W[a], W[b])
    lo, hi = boot_ci(d)
    dd = d.values[d.values != 0]
    rk = pd.Series(np.abs(dd)).rank().values
    r_rb = (rk[dd > 0].sum() - rk[dd < 0].sum()) / rk.sum()  # matched-pairs rank-biserial
    tests.append({"a": a, "b": b, "mean_diff": float(d.mean()), "ci": [lo, hi], "p": float(p),
                  "a_better_frac": float((d < 0).mean()), "rank_biserial": float(r_rb)})


for a, b in pairs:
    test_pair(a, b)
summarize("TCN")
for a, b in [("TCN", "Seasonal Naive"), ("Gradient Boosting", "TCN")]:
    test_pair(a, b)
order = np.argsort([t["p"] for t in tests])
k = len(tests)
running = 0.0
for rank, i in enumerate(order):
    adj = min(1.0, (k - rank) * tests[i]["p"])
    running = max(running, adj)
    tests[i]["p_holm"] = running

season = {12: "DJF", 1: "DJF", 2: "DJF", 3: "MAM", 4: "MAM", 5: "MAM",
          6: "JJA", 7: "JJA", 8: "JJA", 9: "SON", 10: "SON", 11: "SON"}
mid = W.index + pd.Timedelta(days=3)
by_season = W.groupby(mid.month.map(season)).mean()[models].round(3)
n_season = W.groupby(mid.month.map(season)).size()

out = {"n_windows_total": int(n_all), "n_windows_used": int(len(W)), "n_excluded_imputed": n_excl,
       "first": str(W.index.min().date()), "last": str(W.index.max().date()),
       "summary": summary, "tests": tests,
       "by_season": by_season.to_dict(orient="index"), "n_season": n_season.to_dict(),
       "mean_sec": df.groupby("model")["sec"].mean().round(1).to_dict(),
       "median_sec": df.groupby("model")["sec"].median().round(1).to_dict()}
json.dump(out, open(OUT, "w"), indent=1, default=float)
pd.set_option("display.width", 160)
print(f"jendela: {len(W)} dipakai dari {n_all} ({n_excl} dikeluarkan) {out['first']}..{out['last']}")
print(pd.DataFrame(summary).T[["mae_mean", "mae_ci", "rmse_mean", "abs_energy_err_mean", "mape_mean",
                               "wins", "skill_vs_naive_pct"]].round(3))
print(pd.DataFrame(tests)[["a", "b", "mean_diff", "ci", "a_better_frac", "rank_biserial", "p", "p_holm"]].round(4))
print(by_season, n_season.to_dict())
