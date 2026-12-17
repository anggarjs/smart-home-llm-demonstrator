"""Rolling-origin backtest model per jam: jendela uji 7 hari setiap 14 hari, 2008-2010.

Hasil per jendela ditulis bertahap ke backtest_hourly.csv (bisa dilanjutkan bila terputus).
"""
import os
import sys
import time
import warnings

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
sys.path.insert(0, "/home/claude/smart_home")
import data_source as ds  # noqa: E402
import predictor as pm  # noqa: E402
import processing as pr  # noqa: E402

OUT = "/home/claude/paper/backtest_hourly.csv"
H = 168
MAX_IMPUTED = 0.10

clean = pr.clean_hourly(ds.load_hourly())
s = clean["total_kwh"]
imputed = clean["flag"] != "asli"
last_start = s.index[-1] - pd.Timedelta(hours=H - 1)
starts = pd.date_range("2008-01-07", last_start.normalize(), freq="14D")

done = set()
if os.path.exists(OUT):
    prev = pd.read_csv(OUT, parse_dates=["start"])
    done = set(zip(prev["start"], prev["model"]))

for st in starts:
    todo = {n: f for n, f in pm.BENCHMARK_MODELS.items() if (st, n) not in done}
    if not todo:
        continue
    test_idx = pd.date_range(st, periods=H, freq="h")
    frac_imp = float(imputed.reindex(test_idx).mean())
    test = s.reindex(test_idx)
    train = s.loc[: st - pd.Timedelta(hours=1)]
    rows = []
    for name, f in todo.items():  # 5 model dashboard + DLinear
        t0 = time.time()
        if frac_imp > MAX_IMPUTED:
            mae = rmse = mape = de = np.nan
        else:
            p = f(train, H)
            p.index = test_idx
            e = test.values - p.values
            mae = float(np.mean(np.abs(e)))
            rmse = float(np.sqrt(np.mean(e ** 2)))
            mape = float(np.mean(np.abs(e) / np.maximum(np.abs(test.values), 1e-6)) * 100)
            de = float((p.sum() - test.sum()) / test.sum() * 100)
        rows.append({"start": st, "model": name, "mae": mae, "rmse": rmse, "mape": mape,
                     "energy_err_pct": de, "imputed_frac": frac_imp, "sec": time.time() - t0})
    pd.DataFrame(rows).to_csv(OUT, mode="a", header=not os.path.exists(OUT), index=False)
    print(f"{st:%Y-%m-%d} imputed={frac_imp:.2f}", flush=True)
print("SELESAI", flush=True)
