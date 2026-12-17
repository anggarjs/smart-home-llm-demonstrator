"""
Lapisan sumber data (data layer) untuk Smart Home Dashboard.

Sumber data:
  - Listrik  : dataset UCI "Individual Household Electric Power Consumption"
               (satu rumah di Prancis, per menit, Des 2006 - Nov 2010).

Letakkan file `household_power_consumption.txt` di folder `data/`.
Saat pertama kali dijalankan, file mentah (per menit, ~130 MB) dikonversi
menjadi data per jam `data/uci_hourly.parquet` agar dashboard cepat.
Konversi ini hanya merangkum (resample); pembersihan data dilakukan di
processing.py (tahap 2).
"""

from pathlib import Path

import numpy as np
import pandas as pd

DATA_DIR = Path(__file__).parent / "data"
RAW_FILE = DATA_DIR / "household_power_consumption.txt"
HOURLY_FILE = DATA_DIR / "uci_hourly.parquet"

# Nama sub-meter sesuai deskripsi dataset UCI
SUBMETER_NAMES = {
    "Sub_metering_1": "Dapur",                 # dishwasher, oven, microwave
    "Sub_metering_2": "Laundry",               # mesin cuci, pengering, kulkas, lampu
    "Sub_metering_3": "Pemanas Air & AC",      # water heater, AC
    "Lainnya": "Lainnya (tak terukur)",        # sisa = total - sub1 - sub2 - sub3
}
MIN_MINUTES_PER_HOUR = 45   # jam dengan data < 45 menit dianggap kosong


# ---------------------------------------------------------------------------
# Konversi data mentah per menit -> per jam
# ---------------------------------------------------------------------------
def build_hourly(raw_path: Path = RAW_FILE, out_path: Path = HOURLY_FILE) -> pd.DataFrame:
    """Baca file UCI per menit, rangkum per jam, simpan ke parquet.

    Satuan di file mentah:
      Global_active_power, Global_reactive_power : kW (rata-rata per menit)
      Voltage : V,  Global_intensity : A
      Sub_metering_1/2/3 : Wh energi aktif per menit
    """
    if not raw_path.exists():
        raise FileNotFoundError(
            f"File {raw_path.name} tidak ditemukan di folder {raw_path.parent}. "
            "Unduh dari UCI dan letakkan di sana."
        )
    df = pd.read_csv(raw_path, sep=";", na_values="?", low_memory=False)
    df["timestamp"] = pd.to_datetime(df["Date"] + " " + df["Time"], format="%d/%m/%Y %H:%M:%S")
    df = df.drop(columns=["Date", "Time"]).set_index("timestamp").astype("float64")

    # energi per menit (Wh)
    df["total_wh"] = df["Global_active_power"] * 1000 / 60
    df["Lainnya"] = df["total_wh"] - df[["Sub_metering_1", "Sub_metering_2", "Sub_metering_3"]].sum(axis=1)

    g = df.resample("h")
    hourly = pd.DataFrame({
        "n_minutes": g["Global_active_power"].count(),
        "total_kwh": g["total_wh"].sum(min_count=1) / 1000,
        "Sub_metering_1": g["Sub_metering_1"].sum(min_count=1) / 1000,
        "Sub_metering_2": g["Sub_metering_2"].sum(min_count=1) / 1000,
        "Sub_metering_3": g["Sub_metering_3"].sum(min_count=1) / 1000,
        "Lainnya": g["Lainnya"].sum(min_count=1) / 1000,
        "voltage": g["Voltage"].mean(),
        "reactive_kw": g["Global_reactive_power"].mean(),
        "active_kw": g["Global_active_power"].mean(),
    })

    # Jam yang datanya kurang lengkap -> skala ke 60 menit; sangat kurang -> NaN
    energy_cols = ["total_kwh", "Sub_metering_1", "Sub_metering_2", "Sub_metering_3", "Lainnya"]
    scale = 60 / hourly["n_minutes"].replace(0, np.nan)
    hourly[energy_cols] = hourly[energy_cols].mul(scale, axis=0)
    bad = hourly["n_minutes"] < MIN_MINUTES_PER_HOUR
    hourly.loc[bad, energy_cols + ["voltage", "reactive_kw", "active_kw"]] = np.nan

    hourly.index.name = "timestamp"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    hourly.to_parquet(out_path)
    return hourly


def load_hourly() -> pd.DataFrame:
    """Data per jam (format lebar). Membuat parquet bila belum ada."""
    if HOURLY_FILE.exists():
        return pd.read_parquet(HOURLY_FILE)
    return build_hourly()


def data_range() -> tuple[pd.Timestamp, pd.Timestamp]:
    h = load_hourly()
    return h.index.min(), h.index.max()


def load_power_data(days: int = 30, end: pd.Timestamp | None = None) -> pd.DataFrame:
    """Data per jam per 'perangkat' (sub-meter), format panjang.

    Kolom: timestamp, appliance, power_w, energy_kwh
    power_w = daya rata-rata dalam jam tersebut (= Wh dalam 1 jam).
    Nilai NaN berarti data kosong (belum dibersihkan).
    """
    h = load_hourly()
    end = end or h.index.max()
    start = end - pd.Timedelta(days=days) + pd.Timedelta(hours=1)
    w = h.loc[start:end, list(SUBMETER_NAMES)].rename(columns=SUBMETER_NAMES)
    long = w.reset_index().melt(id_vars="timestamp", var_name="appliance", value_name="energy_kwh")
    long["power_w"] = long["energy_kwh"] * 1000
    return long[["timestamp", "appliance", "power_w", "energy_kwh"]]
