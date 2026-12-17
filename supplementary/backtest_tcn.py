"""Rolling-origin backtest TCN, jendela dan metrik sama persis dengan backtest_hourly.py.

Hasil ditambahkan ke backtest_tcn.csv (bisa dilanjutkan bila terputus); digabung dengan
backtest_hourly.csv oleh stats_hourly.py.
"""
import os, sys, time, warnings
import numpy as np
import pandas as pd
warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import data_source as ds  # noqa: E402
import processing as pr  # noqa: E402
import tcn  # noqa: E402

OUT = sys.argv[1] if len(sys.argv) > 1 else "backtest_tcn.csv"
H, MAX_IMPUTED = 168, 0.10
clean = pr.clean_hourly(ds.load_hourly())
s = clean["total_kwh"]; imputed = clean["flag"] != "asli"
last_start = s.index[-1] - pd.Timedelta(hours=H - 1)
starts = pd.date_range("2008-01-07", last_start.normalize(), freq="14D")
done = set(pd.read_csv(OUT, parse_dates=["start"])["start"]) if os.path.exists(OUT) else set()
for st in starts:
    if st in done:
        continue
    idx = pd.date_range(st, periods=H, freq="h")
    frac = float(imputed.reindex(idx).mean()); test = s.reindex(idx)
    t0 = time.time()
    if frac > MAX_IMPUTED:
        mae = rmse = mape = de = np.nan
    else:
        p = pd.Series(tcn.forecast_tcn(s.loc[: st - pd.Timedelta(hours=1)], H), index=idx)
        e = test.values - p.values
        mae = float(np.mean(np.abs(e))); rmse = float(np.sqrt(np.mean(e ** 2)))
        mape = float(np.mean(np.abs(e) / np.maximum(np.abs(test.values), 1e-6)) * 100)
        de = float((p.sum() - test.sum()) / test.sum() * 100)
    pd.DataFrame([{"start": st, "model": "TCN", "mae": mae, "rmse": rmse, "mape": mape, "energy_err_pct": de,
                   "imputed_frac": frac, "sec": time.time() - t0}]).to_csv(OUT, mode="a", header=not os.path.exists(OUT), index=False)
    print(f"{st:%Y-%m-%d} mae={mae:.3f} {time.time()-t0:.0f}s", flush=True)
print("SELESAI", flush=True)
