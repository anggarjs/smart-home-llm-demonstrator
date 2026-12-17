"""
Tahap 2b — Predictor.

Memprediksi konsumsi energi per jam (kWh) dengan tiga model:
  1. Seasonal Naive : nilai jam yang sama minggu lalu (baseline pembanding)
  2. SARIMA         : (1,0,1)x(1,1,1,24), dilatih pada 28 hari terakhir
  3. Gradient Boosting (ML): fitur kalender + lag, prediksi rekursif

Evaluasi: data `test_days` hari terakhir sebelum titik akhir dijadikan
data uji (tidak dilihat saat pelatihan), lalu dihitung MAE, RMSE, MAPE.

Juga:
  forecast_bill()         : proyeksi tagihan sampai akhir bulan
"""

import warnings

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

LAGS = [1, 2, 3, 24, 48, 168]
SARIMA_TRAIN_DAYS = 28
ML_TRAIN_DAYS = 365


# ---------------------------------------------------------------------------
# Metrik
# ---------------------------------------------------------------------------
def metrics(actual: pd.Series, pred: pd.Series) -> dict:
    a, p = actual.values, pred.values
    err = a - p
    return {
        "MAE (kWh)": float(np.mean(np.abs(err))),
        "RMSE (kWh)": float(np.sqrt(np.mean(err ** 2))),
        "MAPE (%)": float(np.mean(np.abs(err) / np.maximum(np.abs(a), 1e-6)) * 100),
        "Error total energi (%)": float((p.sum() - a.sum()) / a.sum() * 100),
    }


# ---------------------------------------------------------------------------
# Model 1: Seasonal naive
# ---------------------------------------------------------------------------
def forecast_naive(history: pd.Series, horizon: int) -> pd.Series:
    """Ulangi pola 168 jam (1 minggu) terakhir."""
    last_week = history.iloc[-168:].values
    reps = int(np.ceil(horizon / 168))
    vals = np.tile(last_week, reps)[:horizon]
    idx = pd.date_range(history.index[-1] + pd.Timedelta(hours=1), periods=horizon, freq="h")
    return pd.Series(vals, index=idx, name="Seasonal Naive")


# ---------------------------------------------------------------------------
# Model 2: SARIMA
# ---------------------------------------------------------------------------
def forecast_sarima(history: pd.Series, horizon: int) -> pd.Series:
    from statsmodels.tsa.statespace.sarimax import SARIMAX

    y = history.iloc[-SARIMA_TRAIN_DAYS * 24:].asfreq("h")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = SARIMAX(y, order=(1, 0, 1), seasonal_order=(1, 1, 1, 24),
                        enforce_stationarity=False, enforce_invertibility=False)
        fit = model.fit(disp=False, maxiter=50)
        fc = fit.forecast(horizon)
    return fc.clip(lower=0).rename("SARIMA")


# ---------------------------------------------------------------------------
# Model 3: Gradient Boosting (rekursif)
# ---------------------------------------------------------------------------
def _calendar(idx: pd.DatetimeIndex) -> pd.DataFrame:
    return pd.DataFrame({
        "jam": idx.hour,
        "hari": idx.dayofweek,
        "bulan": idx.month,
        "akhir_pekan": (idx.dayofweek >= 5).astype(int),
        "jam_sin": np.sin(2 * np.pi * idx.hour / 24),
        "jam_cos": np.cos(2 * np.pi * idx.hour / 24),
    }, index=idx)


def _features(y: pd.Series) -> pd.DataFrame:
    X = _calendar(y.index)
    for lag in LAGS:
        X[f"lag_{lag}"] = y.shift(lag)
    X["rata_24j"] = y.shift(1).rolling(24).mean()
    X["rata_7h"] = y.shift(1).rolling(168).mean()
    return X


def _make_estimator(kind: str):
    """Model ML dengan fitur yang sama (kalender + lag)."""
    if kind == "Random Forest":
        from sklearn.ensemble import RandomForestRegressor
        return RandomForestRegressor(n_estimators=100, min_samples_leaf=5, max_features=0.5,
                                     n_jobs=-1, random_state=0)
    if kind == "MLP":
        from sklearn.neural_network import MLPRegressor
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler
        return make_pipeline(StandardScaler(),
                             MLPRegressor(hidden_layer_sizes=(64, 32), alpha=1e-3, learning_rate_init=1e-3,
                                          max_iter=300, early_stopping=True, random_state=0))
    return HistGradientBoostingRegressor(max_iter=300, learning_rate=0.05,
                                         max_leaf_nodes=31, random_state=0)


def _forecast_recursive(history: pd.Series, horizon: int, kind: str) -> pd.Series:
    y = history.iloc[-ML_TRAIN_DAYS * 24:]
    X = _features(y)
    ok = X.notna().all(axis=1)
    model = _make_estimator(kind)
    model.fit(X[ok], y[ok])
    if hasattr(model, "n_jobs"):
        model.n_jobs = 1          # prediksi satu baris: paralel justru lebih lambat

    # Prediksi rekursif: hasil prediksi jam ke-t dipakai sebagai lag untuk t+1
    buf = y.iloc[-200:].copy()
    preds = []
    for _ in range(horizon):
        t = buf.index[-1] + pd.Timedelta(hours=1)
        buf.loc[t] = np.nan
        x = _features(buf).iloc[[-1]]
        p = max(float(model.predict(x)[0]), 0.0)
        buf.loc[t] = p
        preds.append((t, p))
    return pd.Series(dict(preds), name=kind)


def forecast_ml(history: pd.Series, horizon: int) -> pd.Series:
    return _forecast_recursive(history, horizon, "Gradient Boosting")


def forecast_rf(history: pd.Series, horizon: int) -> pd.Series:
    return _forecast_recursive(history, horizon, "Random Forest")


def forecast_mlp(history: pd.Series, horizon: int) -> pd.Series:
    return _forecast_recursive(history, horizon, "MLP")


MODELS = {
    "Seasonal Naive": forecast_naive,
    "SARIMA": forecast_sarima,
    "Gradient Boosting": forecast_ml,
    "Random Forest": forecast_rf,
    "MLP": forecast_mlp,
}


# ---------------------------------------------------------------------------
# Evaluasi & prediksi
# ---------------------------------------------------------------------------
def evaluate(series: pd.Series, end: pd.Timestamp, test_days: int = 7) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Latih sampai (end - test_days), uji pada test_days terakhir.

    Return: (tabel metrik per model, dataframe aktual vs prediksi)
    """
    series = series.loc[:end]
    horizon = test_days * 24
    train, test = series.iloc[:-horizon], series.iloc[-horizon:]
    preds = {name: f(train, horizon) for name, f in MODELS.items()}
    comp = pd.DataFrame({"Aktual": test.values}, index=test.index)
    rows = {}
    for name, p in preds.items():
        p.index = test.index
        comp[name] = p.values
        rows[name] = metrics(test, p)
    return pd.DataFrame(rows).T, comp


def forecast(series: pd.Series, end: pd.Timestamp, horizon: int, model: str) -> pd.Series:
    return MODELS[model](series.loc[:end], horizon)


def forecast_bill(series: pd.Series, end: pd.Timestamp, tarif: float,
                  model: str = "Gradient Boosting") -> dict:
    """Proyeksi energi & biaya sampai akhir bulan berjalan."""
    series = series.loc[:end]
    month_start = end.to_period("M").start_time
    month_end = end.to_period("M").end_time.floor("h")
    actual_kwh = float(series.loc[month_start:end].sum())
    remaining = int((month_end - end) / pd.Timedelta(hours=1))
    pred_kwh = float(forecast(series, end, remaining, model).sum()) if remaining > 0 else 0.0
    total = actual_kwh + pred_kwh
    return {
        "bulan": end.strftime("%B %Y"),
        "kwh_aktual": actual_kwh,
        "kwh_prediksi_sisa": pred_kwh,
        "kwh_total": total,
        "biaya_total": total * tarif,
        "jam_tersisa": remaining,
    }


# ---------------------------------------------------------------------------
# Prediksi bulanan (untuk tagihan beberapa bulan ke depan)
# ---------------------------------------------------------------------------
MAX_MONTHS = 12


def _full_monthly(daily: pd.Series) -> pd.Series:
    """Total energi per bulan, hanya bulan yang datanya lengkap dari tanggal 1."""
    mt = daily.resample("MS").sum()
    if len(mt) and daily.index[0].day != 1:
        mt = mt.iloc[1:]          # bulan pertama dataset tidak lengkap
    return mt


def _predict_month(hist: pd.Series, month: pd.Timestamp) -> tuple[float, str]:
    """Metode utama: bulan yang sama tahun lalu (seasonal naive tahunan)."""
    ly = month - pd.DateOffset(years=1)
    if ly in hist.index:
        return float(hist[ly]), "bulan yang sama tahun lalu"
    same = hist[hist.index.month == month.month]
    if len(same):
        return float(same.mean()), "rata-rata bulan yang sama tahun-tahun sebelumnya"
    return float(hist.iloc[-12:].mean()), "rata-rata bulan-bulan terakhir (data musiman belum cukup)"


def backtest_monthly(series: pd.Series, end: pd.Timestamp) -> dict:
    """Uji historis: untuk setiap bulan awal, prediksi 2 bulan ke depan
    hanya dengan data sebelumnya, lalu bandingkan dengan aktual."""
    daily = series.loc[:end].resample("D").sum()
    cur = end.to_period("M").start_time
    mt = _full_monthly(daily)
    mt = mt[mt.index < cur]
    errs = []
    for o in mt.index:
        hist = mt[mt.index < o]
        if len(hist) < 12:
            continue
        for k in (0, 1):
            m = o + pd.DateOffset(months=k)
            if m in mt.index:
                p, _ = _predict_month(hist, m)
                errs.append(abs(p - mt[m]) / mt[m] * 100)
    if not errs:
        return {"mape_bulanan": None, "jumlah_uji": 0}
    return {"mape_bulanan": float(np.mean(errs)), "jumlah_uji": len(errs)}


def forecast_months(series: pd.Series, end: pd.Timestamp, n_months: int, tarif: float) -> dict:
    """Prediksi energi & tagihan untuk n bulan kalender PENUH setelah bulan berjalan.

    Metode "bulan yang sama tahun lalu" dipilih karena pada uji historis
    (origin Jan 2008 - Sep 2010) paling akurat dibanding rata-rata musiman x
    level terkini dan Gradient Boosting harian (MAPE ~15% vs ~16% vs ~19%).
    """
    n = int(min(max(int(n_months), 1), MAX_MONTHS))
    daily = series.loc[:end].resample("D").sum()
    cur = end.to_period("M").start_time
    mt = _full_monthly(daily)
    hist = mt[mt.index < cur]
    if hist.empty:
        raise ValueError("Data historis belum cukup untuk prediksi bulanan.")
    bt = backtest_monthly(series, end)
    mape = bt["mape_bulanan"]
    rows = []
    for k in range(1, n + 1):
        m = cur + pd.DateOffset(months=k)
        kwh, metode = _predict_month(hist, m)
        row = {"bulan": m, "kwh": kwh, "biaya": kwh * tarif, "metode": metode}
        if mape is not None:
            row["biaya_min"] = kwh * (1 - mape / 100) * tarif
            row["biaya_max"] = kwh * (1 + mape / 100) * tarif
        rows.append(row)
    total = sum(r["kwh"] for r in rows)
    return {
        "bulan": rows,
        "total_kwh": total,
        "total_biaya": total * tarif,
        "mape_bulanan": mape,
        "jumlah_uji": bt["jumlah_uji"],
        "tarif": tarif,
    }


# ---------------------------------------------------------------------------
# DLinear (Zeng dkk., AAAI 2023) -- baseline pembanding untuk backtest paper.
# Tidak dipakai di dashboard. Input L jam diurai menjadi tren (moving average,
# kernel 25, padding nilai tepi) dan musiman (sisa); keduanya dipetakan linear
# langsung ke H jam ke depan (prediksi langsung, tidak rekursif). Bobot dua
# lapisan linear diestimasi sekaligus dengan regresi ridge (bentuk tertutup)
# pada semua jendela dalam 365 hari terakhir, bukan dengan gradient descent.
# ---------------------------------------------------------------------------
DLINEAR_L = 336
DLINEAR_KERNEL = 25


def _decompose(X: np.ndarray, k: int = DLINEAR_KERNEL):
    pad = (k - 1) // 2
    Xp = np.concatenate([np.repeat(X[:, :1], pad, axis=1), X, np.repeat(X[:, -1:], pad, axis=1)], axis=1)
    c = np.cumsum(np.pad(Xp, ((0, 0), (1, 0))), axis=1)
    trend = (c[:, k:] - c[:, :-k]) / k
    return X - trend, trend


def forecast_dlinear(history: pd.Series, horizon: int, alpha: float = 1.0) -> pd.Series:
    from numpy.lib.stride_tricks import sliding_window_view
    from sklearn.linear_model import Ridge

    L, H = DLINEAR_L, 168
    y = history.iloc[-ML_TRAIN_DAYS * 24:].to_numpy(dtype=float)
    W = sliding_window_view(y, L + H)
    X, Y = W[:, :L], W[:, L:]
    s, t = _decompose(X)
    model = Ridge(alpha=alpha).fit(np.hstack([s, t]), Y)
    xs, xt = _decompose(y[-L:][None, :])
    p = np.clip(model.predict(np.hstack([xs, xt]))[0], 0, None)
    reps = int(np.ceil(horizon / H))
    vals = np.tile(p, reps)[:horizon]
    idx = pd.date_range(history.index[-1] + pd.Timedelta(hours=1), periods=horizon, freq="h")
    return pd.Series(vals, index=idx, name="DLinear")


BENCHMARK_MODELS = {**MODELS, "DLinear": forecast_dlinear}
