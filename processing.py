"""
Tahap 2a — Data processing.

Fungsi:
  clean_hourly()      : membersihkan data per jam (gap pendek -> interpolasi,
                        gap panjang -> diisi profil musiman), dengan penanda.
  quality_report()    : ringkasan kualitas data dan daftar gap.
  daily_summary()     : energi & biaya harian.
  usage_patterns()    : profil per jam (hari kerja vs akhir pekan), per hari, per bulan.
  submeter_share()    : porsi energi per sub-meter.
  detect_anomalies()  : hari dengan konsumsi tidak wajar (robust z-score).
"""

import numpy as np
import pandas as pd

ENERGY_COLS = ["total_kwh", "Sub_metering_1", "Sub_metering_2", "Sub_metering_3", "Lainnya"]
MAX_INTERP_HOURS = 3   # gap <= 3 jam diinterpolasi linear


# ---------------------------------------------------------------------------
# Pembersihan
# ---------------------------------------------------------------------------
def _gap_lengths(isna: pd.Series) -> pd.Series:
    """Panjang blok NaN (dalam jam) untuk setiap baris yang NaN."""
    block = (isna != isna.shift()).cumsum()
    return isna.groupby(block).transform("sum").where(isna, 0)


def clean_hourly(h: pd.DataFrame) -> pd.DataFrame:
    """Bersihkan data per jam.

    - Gap <= MAX_INTERP_HOURS : interpolasi linear  (flag 'interpolasi')
    - Gap lebih panjang       : diisi rata-rata jam & hari yang sama dari
                                4 minggu sebelumnya (flag 'isi_profil')
    - Data asli               : flag 'asli'
    """
    h = h.copy()
    isna = h["total_kwh"].isna()
    gap_len = _gap_lengths(isna)
    short = isna & (gap_len <= MAX_INTERP_HOURS)
    long_ = isna & (gap_len > MAX_INTERP_HOURS)

    h["flag"] = np.where(short, "interpolasi", np.where(long_, "isi_profil", "asli"))

    cols = ENERGY_COLS + ["voltage", "reactive_kw", "active_kw"]
    interp = h[cols].interpolate(method="time", limit_area="inside")
    h.loc[short, cols] = interp.loc[short, cols]

    # Gap panjang: rata-rata dari jam yang sama pada minggu-minggu sebelumnya
    if long_.any():
        lagged = [h[cols].shift(168 * k) for k in range(1, 5)]
        profile = pd.concat(lagged).groupby(level=0).mean()
        h.loc[long_, cols] = profile.loc[long_, cols]
        # bila masih NaN (awal data), pakai rata-rata per jam-dalam-minggu
        how = h.index.dayofweek * 24 + h.index.hour
        fallback = h[cols].groupby(how).transform("mean")
        h[cols] = h[cols].fillna(fallback)

    h["active_kw"] = h["total_kwh"]   # 1 jam -> kWh == kW rata-rata
    return h


def quality_report(raw: pd.DataFrame) -> dict:
    """Ringkasan kualitas data mentah per jam."""
    isna = raw["total_kwh"].isna()
    block = (isna != isna.shift()).cumsum()
    gaps = (raw[isna].assign(block=block[isna]).reset_index()
            .groupby("block")["timestamp"].agg(["min", "max", "count"])
            .rename(columns={"min": "mulai", "max": "selesai", "count": "durasi_jam"})
            .sort_values("durasi_jam", ascending=False).reset_index(drop=True))
    return {
        "jumlah_jam": len(raw),
        "jam_kosong": int(isna.sum()),
        "persen_kosong": float(isna.mean() * 100),
        "jumlah_gap": len(gaps),
        "gap_pendek": int((gaps["durasi_jam"] <= MAX_INTERP_HOURS).sum()),
        "gap_panjang": int((gaps["durasi_jam"] > MAX_INTERP_HOURS).sum()),
        "gaps": gaps,
    }


# ---------------------------------------------------------------------------
# Agregasi & pola
# ---------------------------------------------------------------------------
def daily_summary(h: pd.DataFrame, tarif: float) -> pd.DataFrame:
    d = h[ENERGY_COLS].resample("D").sum()
    d["biaya_rp"] = d["total_kwh"] * tarif
    d["hari"] = d.index.day_name()
    d["akhir_pekan"] = d.index.dayofweek >= 5
    return d


def usage_patterns(h: pd.DataFrame) -> dict:
    t = h["total_kwh"]
    tipe = np.where(h.index.dayofweek >= 5, "Akhir pekan", "Hari kerja")
    hourly = t.groupby([tipe, h.index.hour]).mean().unstack(0)
    hourly.index.name = "jam"

    daily = t.resample("D").sum()
    nama_hari = ["Sen", "Sel", "Rab", "Kam", "Jum", "Sab", "Min"]
    by_dow = daily.groupby(daily.index.dayofweek).mean()
    by_dow.index = [nama_hari[i] for i in by_dow.index]

    nama_bulan = ["Jan", "Feb", "Mar", "Apr", "Mei", "Jun",
                  "Jul", "Agu", "Sep", "Okt", "Nov", "Des"]
    by_month = daily.groupby(daily.index.month).mean()
    by_month.index = [nama_bulan[i - 1] for i in by_month.index]

    peak_hour = int(t.groupby(h.index.hour).mean().idxmax())
    return {"per_jam": hourly, "per_hari": by_dow, "per_bulan": by_month,
            "jam_puncak": peak_hour}


def submeter_share(h: pd.DataFrame, names: dict) -> pd.DataFrame:
    s = h[list(names)].sum().rename(index=names)
    out = s.to_frame("energy_kwh")
    out["persen"] = out["energy_kwh"] / out["energy_kwh"].sum() * 100
    return out.sort_values("energy_kwh", ascending=False)


# ---------------------------------------------------------------------------
# Deteksi anomali
# ---------------------------------------------------------------------------
def detect_anomalies(h: pd.DataFrame, window_days: int = 28, z_thresh: float = 3.0) -> pd.DataFrame:
    """Hari dengan konsumsi tidak wajar dibanding 28 hari sebelumnya.

    Memakai robust z-score: (x - median) / (1.4826 * MAD), supaya tidak
    terpengaruh oleh anomali itu sendiri. Hari yang sebagian besar
    datanya hasil pengisian (isi_profil) tidak dinilai.
    """
    d = h["total_kwh"].resample("D").sum().to_frame("kwh")
    if "flag" in h:
        d["persen_isi"] = (h["flag"] != "asli").resample("D").mean() * 100
    else:
        d["persen_isi"] = 0.0
    roll = d["kwh"].shift(1).rolling(window_days, min_periods=14)
    med = roll.median()
    mad = roll.apply(lambda x: np.median(np.abs(x - np.median(x))), raw=True)
    d["median_28h"] = med
    d["z"] = (d["kwh"] - med) / (1.4826 * mad)
    d["status"] = np.select([d["z"] >= z_thresh, d["z"] <= -z_thresh],
                            ["Tinggi", "Rendah"], "Normal")
    d.loc[d["persen_isi"] > 50, "status"] = "Normal"
    return d


# ---------------------------------------------------------------------------
# Estimasi kulkas (dataset tidak mengukur kulkas secara terpisah)
# ---------------------------------------------------------------------------
FRIDGE_QUIET_MAX_KWH = 0.08   # jam "tenang" di sub-meter 2: <= 80 Wh/jam


def estimate_fridge(h: pd.DataFrame) -> dict | None:
    """Estimasi energi kulkas dari beban dasar Sub_metering_2.

    Sub_metering_2 (ruang laundry) = mesin cuci + pengering + kulkas + lampu.
    Mesin cuci/pengering muncul sebagai lonjakan besar (~37 Wh/menit), sedangkan
    kulkas berupa beban kecil yang menyala-mati (0-2 Wh/menit). Rata-rata
    sub-meter 2 pada jam "tenang" (<= 80 Wh/jam, tanpa mesin cuci/pengering)
    dianggap sebagai daya rata-rata kulkas, lalu dikalikan jumlah jam.

    Validasi terhadap data per menit: ambang 80 Wh/jam memberi rata-rata
    20,2 W vs 20,0 W dari metode per menit; 96,7% jam terklasifikasi sama.
    Ini ESTIMASI: beban dasar juga bisa berisi lampu/beban kecil lain.
    """
    s2 = h["Sub_metering_2"]
    ok = h["flag"] == "asli" if "flag" in h else s2.notna()
    quiet = s2[ok & (s2 <= FRIDGE_QUIET_MAX_KWH)]
    if len(quiet) < 24:
        return None
    watt = float(quiet.mean() * 1000)
    hours = len(h)
    kwh = watt * hours / 1000
    days = hours / 24
    return {
        "daya_rata_rata_w": watt,
        "kwh": kwh,
        "kwh_per_hari": kwh / days,
        "jumlah_jam": hours,
        "persen_jam_tenang": float(len(quiet) / max(ok.sum(), 1) * 100),
        "porsi_dari_submeter2_persen": float(kwh / s2.sum() * 100) if s2.sum() > 0 else None,
        "porsi_dari_total_persen": float(kwh / h["total_kwh"].sum() * 100),
    }
