"""
Tahap 3 — Integrasi AI (LLM) untuk Natural Language Query.

Cara kerja (function calling / tool use):
  1. Pengguna bertanya dalam bahasa biasa.
  2. LLM memilih "tool" (fungsi Python di bawah) yang perlu dipanggil,
     misalnya ringkasan_energi atau prediksi_konsumsi.
  3. Aplikasi menjalankan fungsi tersebut pada data hasil tahap 1-2,
     lalu mengirim hasilnya (JSON) kembali ke LLM.
  4. LLM menyusun jawaban berdasarkan angka dari tool.

Dengan cara ini LLM tidak mengarang angka: semua angka berasal dari
modul processing.py dan predictor.py.

Mode cadangan ("konteks"): bila API/model tidak mendukung function calling,
ringkasan data dikirim langsung di system prompt.

Penyedia LLM: apa pun yang kompatibel dengan format OpenAI Chat Completions
(DeepSeek, Ollama lokal, dll).
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from typing import Callable

import pandas as pd

import data_source as ds
import predictor as pm
import processing as pr

# ---------------------------------------------------------------------------
# Penyedia LLM (semua OpenAI-compatible)
# ---------------------------------------------------------------------------
PROVIDERS = {
    "DeepSeek": {
        "base_url": "https://api.deepseek.com",
        "model": "deepseek-flash",          # cek nama model terbaru di dokumentasi DeepSeek
        "env": "DEEPSEEK_API_KEY",
        "need_key": True,
    },
    "Ollama (lokal)": {
        "base_url": "http://localhost:11434/v1",
        "model": "llama3.1",                # ganti dengan model yang sudah di-pull
        "env": None,
        "need_key": False,
    },
    "Lainnya (OpenAI-compatible)": {
        "base_url": "",
        "model": "",
        "env": "LLM_API_KEY",
        "need_key": True,
    },
}

MAX_STEPS = 6          # batas putaran tool call per pertanyaan
MAX_HISTORY = 10       # jumlah pesan riwayat yang dikirim ke LLM


def make_client(base_url: str, api_key: str | None):
    from openai import OpenAI
    return OpenAI(base_url=base_url, api_key=api_key or "tidak-perlu", timeout=60, max_retries=1)


# ---------------------------------------------------------------------------
# Konteks data yang boleh diakses AI
# ---------------------------------------------------------------------------
@dataclass
class DataContext:
    clean: pd.DataFrame                 # data per jam hasil processing.clean_hourly
    end: pd.Timestamp                   # waktu "sekarang" (simulasi)
    tarif: float                        # Rp/kWh
    raw: pd.DataFrame | None = None     # data per jam sebelum dibersihkan
    forecast_fn: Callable | None = None  # opsional: fungsi prediksi ber-cache dari app
    bill_fn: Callable | None = None
    eval_fn: Callable | None = None

    @property
    def series(self) -> pd.Series:
        return self.clean["total_kwh"]


def _n(x, nd: int = 2):
    """Angka -> float Python biasa (aman untuk JSON)."""
    return None if pd.isna(x) else round(float(x), nd)


def _range(ctx: DataContext, mulai: str | None, selesai: str | None, default_days: int = 30):
    """Ubah teks tanggal menjadi rentang waktu; tidak boleh melewati 'sekarang'."""
    notes = []
    end_day = ctx.end.normalize()
    first = ctx.clean.index.min().normalize()
    s = pd.Timestamp(selesai).normalize() if selesai else end_day
    m = pd.Timestamp(mulai).normalize() if mulai else s - pd.Timedelta(days=default_days - 1)
    if s > end_day:
        s = end_day
        notes.append("Tanggal selesai dibatasi ke hari 'sekarang' (data setelahnya belum terjadi).")
    if m < first:
        m = first
        notes.append(f"Tanggal mulai dibatasi ke awal data ({first:%Y-%m-%d}).")
    if m > s:
        raise ValueError("Tanggal mulai berada setelah tanggal selesai atau setelah hari 'sekarang'.")
    hi = min(s + pd.Timedelta(hours=23), ctx.end)
    if hi.hour < 23:
        notes.append(f"Hari terakhir baru berisi data sampai pukul {hi:%H:%M}.")
    return m, hi, notes


# ---------------------------------------------------------------------------
# Tools: fungsi yang bisa dipanggil LLM
# ---------------------------------------------------------------------------
def ringkasan_energi(ctx: DataContext, tanggal_mulai: str | None = None,
                     tanggal_selesai: str | None = None) -> dict:
    lo, hi, notes = _range(ctx, tanggal_mulai, tanggal_selesai, default_days=30)
    h = ctx.clean.loc[lo:hi]
    d = h["total_kwh"].resample("D").sum()
    peak = h["total_kwh"].idxmax()
    return {
        "periode": f"{lo:%Y-%m-%d} s/d {hi:%Y-%m-%d %H:%M}",
        "jumlah_hari": len(d),
        "total_kwh": _n(h["total_kwh"].sum(), 1),
        "rata_rata_harian_kwh": _n(d.mean()),
        "biaya_rp": _n(h["total_kwh"].sum() * ctx.tarif, 0),
        "hari_tertinggi": {"tanggal": f"{d.idxmax():%Y-%m-%d}", "kwh": _n(d.max())},
        "hari_terendah": {"tanggal": f"{d.idxmin():%Y-%m-%d}", "kwh": _n(d.min())},
        "jam_puncak_rata_rata": int(h["total_kwh"].groupby(h.index.hour).mean().idxmax()),
        "daya_rata_rata_jam_tertinggi": {"waktu": f"{peak:%Y-%m-%d %H:00}",
                                         "kw": _n(h["total_kwh"].max())},
        "tegangan_rata_rata_v": _n(h["voltage"].mean(), 1),
        "persen_jam_hasil_pengisian_data": _n((h["flag"] != "asli").mean() * 100, 1),
        "catatan": notes,
    }


def porsi_submeter(ctx: DataContext, tanggal_mulai: str | None = None,
                   tanggal_selesai: str | None = None) -> dict:
    lo, hi, notes = _range(ctx, tanggal_mulai, tanggal_selesai, default_days=30)
    share = pr.submeter_share(ctx.clean.loc[lo:hi], ds.SUBMETER_NAMES)
    return {
        "periode": f"{lo:%Y-%m-%d} s/d {hi:%Y-%m-%d}",
        "porsi": {k: {"kwh": _n(r.energy_kwh, 1), "persen": _n(r.persen, 1)}
                  for k, r in share.iterrows()},
        "keterangan": {
            "Dapur": "dishwasher, oven, microwave",
            "Laundry": "mesin cuci, pengering, kulkas, lampu",
            "Pemanas Air & AC": "pemanas air listrik dan AC",
            "Lainnya (tak terukur)": "total dikurangi 3 sub-meter; beban yang tidak diukur terpisah",
        },
        "catatan": notes,
    }


def pola_pemakaian(ctx: DataContext, tanggal_mulai: str | None = None,
                   tanggal_selesai: str | None = None) -> dict:
    lo, hi, notes = _range(ctx, tanggal_mulai, tanggal_selesai, default_days=10_000)
    p = pr.usage_patterns(ctx.clean.loc[lo:hi])
    per_jam = {tipe: {int(j): _n(v) for j, v in col.items()} for tipe, col in p["per_jam"].items()}
    return {
        "periode": f"{lo:%Y-%m-%d} s/d {hi:%Y-%m-%d}",
        "daya_rata_rata_per_jam_kw": per_jam,
        "energi_rata_rata_per_hari_kwh": {k: _n(v) for k, v in p["per_hari"].items()},
        "energi_rata_rata_harian_per_bulan_kwh": {k: _n(v) for k, v in p["per_bulan"].items()},
        "jam_puncak": p["jam_puncak"],
        "catatan": notes,
    }


def daftar_anomali(ctx: DataContext, tanggal_mulai: str | None = None,
                   tanggal_selesai: str | None = None) -> dict:
    lo, hi, notes = _range(ctx, tanggal_mulai, tanggal_selesai, default_days=30)
    a = pr.detect_anomalies(ctx.clean.loc[:hi]).loc[lo:hi]
    flagged = a[a["status"] != "Normal"]
    return {
        "periode": f"{lo:%Y-%m-%d} s/d {hi:%Y-%m-%d}",
        "metode": "robust z-score terhadap median 28 hari sebelumnya, |z| >= 3",
        "jumlah_hari_dicek": len(a),
        "jumlah_anomali": len(flagged),
        "anomali": [
            {"tanggal": f"{t:%Y-%m-%d}", "kwh": _n(r.kwh), "median_28_hari": _n(r.median_28h),
             "z": _n(r.z, 1), "status": r.status}
            for t, r in flagged.tail(20).iterrows()
        ],
        "catatan": notes,
    }


def prediksi_konsumsi(ctx: DataContext, jam_ke_depan: int = 24,
                      model: str = "Gradient Boosting") -> dict:
    jam = int(min(max(int(jam_ke_depan), 1), 168))
    if model not in pm.MODELS:
        model = "Gradient Boosting"
    fn = ctx.forecast_fn or (lambda e, h, m: pm.forecast(ctx.series, e, h, m))
    fc = fn(ctx.end, jam, model)
    out = {
        "model": model,
        "mulai": f"{fc.index[0]:%Y-%m-%d %H:00}",
        "jam_ke_depan": jam,
        "total_kwh": _n(fc.sum(), 1),
        "biaya_rp": _n(fc.sum() * ctx.tarif, 0),
        "jam_beban_tertinggi": {"waktu": f"{fc.idxmax():%Y-%m-%d %H:00}", "kw": _n(fc.max())},
        "per_hari_kwh": {f"{t:%Y-%m-%d}": _n(v, 1) for t, v in fc.resample("D").sum().items()},
        "catatan": ["Prediksi makin tidak pasti untuk horizon yang lebih jauh.",
                    "Lihat evaluasi_model untuk tingkat kesalahan model."],
    }
    if jam <= 24:
        out["per_jam_kw"] = {f"{t:%H:00}": _n(v) for t, v in fc.items()}
    return out


def evaluasi_model(ctx: DataContext, hari_uji: int = 7) -> dict:
    hari = int(min(max(int(hari_uji), 1), 14))
    fn = ctx.eval_fn or (lambda e, d: pm.evaluate(ctx.series, e, d))
    met, comp = fn(ctx.end, hari)
    best = met["MAE (kWh)"].idxmin()
    return {
        "data_uji": f"{comp.index[0]:%Y-%m-%d %H:00} s/d {comp.index[-1]:%Y-%m-%d %H:00}",
        "metrik": {m: {k: _n(v, 3) for k, v in row.items()} for m, row in met.iterrows()},
        "model_terbaik_menurut_MAE": best,
        "catatan": "MAPE per jam tinggi karena banyak jam berbeban rendah; MAE/RMSE lebih tepat.",
    }


def proyeksi_tagihan(ctx: DataContext) -> dict:
    fn = ctx.bill_fn or (lambda e, t: pm.forecast_bill(ctx.series, e, t, "Gradient Boosting"))
    b = fn(ctx.end, ctx.tarif)
    return {
        "bulan": b["bulan"],
        "kwh_sudah_terpakai": _n(b["kwh_aktual"], 1),
        "kwh_prediksi_sisa_bulan": _n(b["kwh_prediksi_sisa"], 1),
        "kwh_total_proyeksi": _n(b["kwh_total"], 1),
        "biaya_total_proyeksi_rp": _n(b["biaya_total"], 0),
        "sisa_hari": b["jam_tersisa"] // 24,
        "tarif_rp_per_kwh": ctx.tarif,
        "catatan": "Biaya = kWh x tarif saja (tanpa pajak/abonemen). Tarif adalah asumsi pengguna.",
    }


def kualitas_data(ctx: DataContext) -> dict:
    raw = ctx.raw if ctx.raw is not None else ctx.clean
    q = pr.quality_report(raw)
    return {
        "jumlah_jam": q["jumlah_jam"],
        "jam_kosong": q["jam_kosong"],
        "persen_kosong": _n(q["persen_kosong"]),
        "gap_pendek_diinterpolasi": q["gap_pendek"],
        "gap_panjang_diisi_profil_mingguan": q["gap_panjang"],
        "gap_terpanjang": [
            {"mulai": f"{r.mulai:%Y-%m-%d %H:%M}", "selesai": f"{r.selesai:%Y-%m-%d %H:%M}",
             "durasi_jam": int(r.durasi_jam)}
            for r in q["gaps"].head(5).itertuples()
        ],
    }


def prediksi_tagihan_bulanan(ctx: DataContext, jumlah_bulan: int = 2) -> dict:
    r = pm.forecast_months(ctx.series, ctx.end, jumlah_bulan, ctx.tarif)
    mape = r["mape_bulanan"]
    return {
        "bulan_berjalan_tidak_termasuk": f"{ctx.end:%B %Y} (pakai proyeksi_tagihan untuk bulan ini)",
        "prediksi": [
            {"bulan": f"{b['bulan']:%B %Y}", "kwh": _n(b["kwh"], 1), "biaya_rp": _n(b["biaya"], 0),
             "rentang_biaya_rp": ([_n(b["biaya_min"], 0), _n(b["biaya_max"], 0)] if "biaya_min" in b else None),
             "metode": b["metode"]}
            for b in r["bulan"]
        ],
        "total_kwh": _n(r["total_kwh"], 1),
        "total_biaya_rp": _n(r["total_biaya"], 0),
        # rentang total dihitung di kode agar LLM tidak menjumlahkan sendiri
        # (pada evaluasi, LLM salah menyalin digit saat menjumlahkan 6 batas rentang)
        "rentang_total_biaya_rp": ([_n(sum(b["biaya_min"] for b in r["bulan"]), 0),
                                    _n(sum(b["biaya_max"] for b in r["bulan"]), 0)]
                                   if mape is not None else None),
        "tarif_rp_per_kwh": ctx.tarif,
        "akurasi_uji_historis": (
            f"rata-rata error {mape:.1f}% per bulan dari {r['jumlah_uji']} kali uji"
            if mape is not None else "belum bisa diuji (data historis < 1 tahun)"),
        "catatan": "Biaya = kWh x tarif (tanpa pajak/abonemen). Rentang = prediksi +/- error rata-rata historis.",
    }


# Pemetaan nama perangkat -> sub-meter UCI
_APPLIANCE_MAP = [
    # urutan penting: dicek dari atas (mis. "pencuci piring" harus kena dapur, bukan "cuci")
    (("kulkas", "lemari es", "refrigerator", "fridge", "freezer"), "kulkas"),
    (("dishwasher", "pencuci piring", "oven", "microwave", "dapur", "kompor"), "Sub_metering_1"),
    (("mesin cuci", "cuci", "pengering", "washing", "dryer", "laundry"), "Sub_metering_2"),
    (("water heater", "pemanas air", "pemanas", "ac", "air conditioner", "pendingin ruangan"),
     "Sub_metering_3"),
    (("lampu", "light"), "lampu"),
]


def estimasi_perangkat(ctx: DataContext, perangkat: str, tanggal_mulai: str | None = None,
                       tanggal_selesai: str | None = None) -> dict:
    lo, hi, notes = _range(ctx, tanggal_mulai, tanggal_selesai, default_days=30)
    h = ctx.clean.loc[lo:hi]
    name = (perangkat or "").lower().strip()
    target = next((t for keys, t in _APPLIANCE_MAP
                   if any(k == name or k in name.split() or (len(k) > 3 and k in name) for k in keys)),
                  None)
    base = {"perangkat_ditanya": perangkat, "periode": f"{lo:%Y-%m-%d} s/d {hi:%Y-%m-%d %H:%M}",
            "tarif_rp_per_kwh": ctx.tarif, "catatan": notes}

    if target == "kulkas":
        e = pr.estimate_fridge(h)
        if e is None:
            return base | {"status": "tidak bisa diestimasi", "alasan": "data pada periode ini terlalu sedikit"}
        return base | {
            "status": "ESTIMASI (kulkas tidak diukur terpisah di dataset)",
            "kwh": _n(e["kwh"], 1), "kwh_per_hari": _n(e["kwh_per_hari"]),
            "daya_rata_rata_w": _n(e["daya_rata_rata_w"], 1),
            "biaya_rp": _n(e["kwh"] * ctx.tarif, 0),
            "porsi_dari_total_persen": _n(e["porsi_dari_total_persen"], 1),
            "metode": ("Kulkas berada di Sub_metering_2 bersama mesin cuci, pengering, lampu. "
                       "Daya kulkas diestimasi dari rata-rata Sub_metering_2 pada jam tanpa mesin "
                       "cuci/pengering (<= 80 Wh/jam), lalu dikalikan jumlah jam."),
        }
    if target == "Sub_metering_2":
        e = pr.estimate_fridge(h)
        total = h["Sub_metering_2"].sum()
        washer = total - (e["kwh"] if e else 0)
        return base | {
            "status": "ESTIMASI (Sub_metering_2 dikurangi estimasi kulkas)",
            "kwh": _n(washer, 1), "biaya_rp": _n(washer * ctx.tarif, 0),
            "kwh_sub_meter_2_total": _n(total, 1),
            "metode": "Mesin cuci + pengering + lampu ruang laundry = Sub_metering_2 - estimasi kulkas.",
        }
    if target in ("Sub_metering_1", "Sub_metering_3"):
        kwh = h[target].sum()
        return base | {
            "status": f"TERUKUR sebagai kelompok ({ds.SUBMETER_NAMES[target]}), tidak per perangkat",
            "kelompok": ds.SUBMETER_NAMES[target],
            "isi_kelompok": ("dishwasher, oven, microwave" if target == "Sub_metering_1"
                             else "pemanas air listrik dan AC"),
            "kwh_kelompok": _n(kwh, 1), "biaya_rp": _n(kwh * ctx.tarif, 0),
            "porsi_dari_total_persen": _n(kwh / h["total_kwh"].sum() * 100, 1),
        }
    if target == "lampu":
        return base | {
            "status": "TIDAK TERUKUR TERPISAH",
            "alasan": ("Hanya lampu ruang laundry yang masuk Sub_metering_2; lampu lain masuk "
                       "kelompok 'Lainnya (tak terukur)' bersama beban lain."),
            "kwh_lainnya_tak_terukur": _n(h["Lainnya"].sum(), 1),
        }
    return base | {
        "status": "TIDAK TERUKUR TERPISAH",
        "alasan": "Perangkat ini tidak punya sub-meter sendiri; kemungkinan termasuk 'Lainnya (tak terukur)'.",
        "kwh_lainnya_tak_terukur": _n(h["Lainnya"].sum(), 1),
        "perangkat_yang_bisa_ditanyakan": ["kulkas (estimasi)", "mesin cuci/pengering (estimasi)",
                                           "dishwasher/oven/microwave (kelompok Dapur)",
                                           "pemanas air/AC (kelompok)"],
    }


# Daftar tool: nama -> (fungsi, deskripsi, parameter JSON schema)
_DATE = {"type": "string", "description": "Format YYYY-MM-DD. Kosongkan untuk default."}
TOOL_SPECS = {
    "ringkasan_energi": (
        ringkasan_energi,
        "Ringkasan konsumsi listrik total pada rentang tanggal: total kWh, rata-rata harian, "
        "biaya, hari tertinggi/terendah, jam puncak, tegangan. Default 30 hari terakhir.",
        {"tanggal_mulai": _DATE, "tanggal_selesai": _DATE},
    ),
    "porsi_submeter": (
        porsi_submeter,
        "Porsi energi per kelompok perangkat (sub-meter: Dapur, Laundry, Pemanas Air & AC, "
        "Lainnya). Pakai untuk pertanyaan 'perangkat apa yang paling boros'.",
        {"tanggal_mulai": _DATE, "tanggal_selesai": _DATE},
    ),
    "pola_pemakaian": (
        pola_pemakaian,
        "Pola pemakaian: profil daya per jam (hari kerja vs akhir pekan), rata-rata per hari "
        "dalam seminggu, dan per bulan. Default seluruh data sampai 'sekarang'.",
        {"tanggal_mulai": _DATE, "tanggal_selesai": _DATE},
    ),
    "daftar_anomali": (
        daftar_anomali,
        "Daftar hari dengan konsumsi tidak wajar (terlalu tinggi/rendah). Default 30 hari terakhir.",
        {"tanggal_mulai": _DATE, "tanggal_selesai": _DATE},
    ),
    "prediksi_konsumsi": (
        prediksi_konsumsi,
        "Prediksi konsumsi listrik ke depan mulai dari 'sekarang'.",
        {"jam_ke_depan": {"type": "integer", "description": "1 sampai 168 jam. Default 24."},
         "model": {"type": "string", "enum": list(pm.MODELS),
                   "description": "Default Gradient Boosting."}},
    ),
    "evaluasi_model": (
        evaluasi_model,
        "Akurasi model prediksi (MAE, RMSE, MAPE) pada data uji terakhir dan model terbaik.",
        {"hari_uji": {"type": "integer", "description": "1 sampai 14 hari. Default 7."}},
    ),
    "proyeksi_tagihan": (
        proyeksi_tagihan,
        "Proyeksi tagihan listrik sampai akhir bulan berjalan (aktual + prediksi).",
        {},
    ),
    "kualitas_data": (
        kualitas_data,
        "Kualitas dataset: jumlah data kosong dan cara pengisiannya.",
        {},
    ),
    "prediksi_tagihan_bulanan": (
        prediksi_tagihan_bulanan,
        "Prediksi kWh dan tagihan untuk beberapa bulan kalender penuh SETELAH bulan berjalan "
        "(misal '2 bulan ke depan'), lengkap dengan rentang dan akurasi historis.",
        {"jumlah_bulan": {"type": "integer", "description": "1 sampai 12. Default 2."}},
    ),
    "estimasi_perangkat": (
        estimasi_perangkat,
        "Pemakaian kWh & biaya untuk perangkat tertentu (kulkas, mesin cuci, AC, oven, lampu, dll). "
        "Menjelaskan apakah angkanya terukur, estimasi, atau tidak tersedia.",
        {"perangkat": {"type": "string", "description": "Nama perangkat, misal 'kulkas'."},
         "tanggal_mulai": _DATE, "tanggal_selesai": _DATE},
    ),
}

TOOLS = [
    {"type": "function",
     "function": {"name": name, "description": desc,
                  "parameters": {"type": "object", "properties": params, "required": []}}}
    for name, (_, desc, params) in TOOL_SPECS.items()
]


def call_tool(ctx: DataContext, name: str, arguments: str | dict | None) -> dict:
    """Jalankan tool dengan aman; error dikembalikan ke LLM sebagai JSON."""
    if name not in TOOL_SPECS:
        return {"error": f"Tool '{name}' tidak dikenal."}
    fn, _, params = TOOL_SPECS[name]
    try:
        args = json.loads(arguments) if isinstance(arguments, str) and arguments.strip() else (arguments or {})
        if not isinstance(args, dict):
            args = {}
        args = {k: v for k, v in args.items() if k in params and v not in (None, "")}
        return fn(ctx, **args)
    except Exception as e:  # noqa: BLE001 - error harus sampai ke LLM, bukan menghentikan app
        return {"error": f"{type(e).__name__}: {e}"}


# ---------------------------------------------------------------------------
# Prompt
# ---------------------------------------------------------------------------
def system_prompt(ctx: DataContext) -> str:
    first = ctx.clean.index.min()
    return f"""Kamu adalah asisten Smart Home Dashboard. Jawab dalam Bahasa Indonesia, ringkas dan jelas.

Fakta sistem:
- Waktu "sekarang" (simulasi): {ctx.end:%A, %d %B %Y %H:%M}. Data setelah waktu ini belum ada.
- Data listrik: dataset publik UCI "Individual Household Electric Power Consumption" (satu rumah di Prancis), tersedia {first:%Y-%m-%d} s/d {ctx.end:%Y-%m-%d}, resolusi per jam.
- Perangkat diukur per kelompok sub-meter (Dapur, Laundry, Pemanas Air & AC, Lainnya), bukan per perangkat tunggal.
- Tarif: Rp {ctx.tarif:,.2f}/kWh (asumsi pengguna, tanpa pajak/abonemen).

Aturan:
1. Semua angka WAJIB berasal dari hasil tool/data yang diberikan. Jangan mengarang angka.
2. Jika data tidak cukup untuk menjawab, katakan terus terang.
3. Sebut periode data yang dipakai dan bedakan data aktual vs prediksi.
4. Untuk "minggu ini/bulan ini/kemarin", hitung tanggal relatif terhadap waktu "sekarang" di atas.
5. Untuk perangkat tertentu (kulkas, mesin cuci, dll) pakai estimasi_perangkat dan sampaikan apakah angkanya terukur atau estimasi.
6. Untuk tagihan bulan-bulan berikutnya pakai prediksi_tagihan_bulanan; sebutkan rentang dan akurasinya.
7. Boleh memberi saran hemat energi, tapi tandai sebagai saran, bukan fakta dari data.
8. Jangan menjawab pertanyaan di luar topik rumah, energi, dan perangkat di dashboard ini."""


def context_snapshot(ctx: DataContext) -> dict:
    """Ringkasan data untuk mode tanpa function calling."""
    week_start = f"{ctx.end.normalize() - pd.Timedelta(days=6):%Y-%m-%d}"
    return {
        "ringkasan_energi_30_hari": call_tool(ctx, "ringkasan_energi", {}),
        "ringkasan_energi_7_hari": call_tool(ctx, "ringkasan_energi", {"tanggal_mulai": week_start}),
        "porsi_submeter_30_hari": call_tool(ctx, "porsi_submeter", {}),
        "anomali_30_hari": call_tool(ctx, "daftar_anomali", {}),
        "prediksi_24_jam": call_tool(ctx, "prediksi_konsumsi", {"jam_ke_depan": 24}),
        "proyeksi_tagihan": call_tool(ctx, "proyeksi_tagihan", {}),
    }


# ---------------------------------------------------------------------------
# Agent loop
# ---------------------------------------------------------------------------
@dataclass
class AgentResult:
    answer: str
    tool_log: list = field(default_factory=list)
    mode: str = "function calling"
    usage_tokens: int = 0


def _assistant_msg(msg) -> dict:
    return {
        "role": "assistant",
        "content": msg.content or "",
        "tool_calls": [
            {"id": c.id, "type": "function",
             "function": {"name": c.function.name, "arguments": c.function.arguments or "{}"}}
            for c in msg.tool_calls
        ],
    }


def _run(client, model: str, history: list[dict], ctx: DataContext, use_tools: bool) -> AgentResult:
    sys = system_prompt(ctx)
    log: list = []
    if not use_tools:
        snap = context_snapshot(ctx)
        sys += "\n\nDATA (hasil perhitungan dashboard):\n" + json.dumps(snap, ensure_ascii=False)
        log.append({"tool": "(ringkasan data dikirim di prompt)", "args": {}, "result": snap})
    messages = [{"role": "system", "content": sys}] + history[-MAX_HISTORY:]
    tokens = 0

    for _ in range(MAX_STEPS):
        kwargs = {"model": model, "messages": messages}
        if not os.environ.get("LLM_NO_TEMPERATURE"):  # sebagian model (mis. Claude terbaru) menolak temperature
            kwargs["temperature"] = 0.3
        if use_tools:
            kwargs |= {"tools": TOOLS, "tool_choice": "auto"}
        resp = client.chat.completions.create(**kwargs)
        if getattr(resp, "usage", None):
            tokens += resp.usage.total_tokens or 0
        msg = resp.choices[0].message
        if not getattr(msg, "tool_calls", None):
            return AgentResult(msg.content or "(jawaban kosong)", log,
                               "function calling" if use_tools else "konteks", tokens)
        messages.append(_assistant_msg(msg))
        for c in msg.tool_calls:
            result = call_tool(ctx, c.function.name, c.function.arguments)
            log.append({"tool": c.function.name, "args": c.function.arguments, "result": result})
            messages.append({"role": "tool", "tool_call_id": c.id,
                             "content": json.dumps(result, ensure_ascii=False, default=str)})

    return AgentResult("Maaf, pertanyaan ini butuh terlalu banyak langkah. Coba tanyakan lebih spesifik.",
                       log, "function calling", tokens)


def ask(client, model: str, history: list[dict], ctx: DataContext, use_tools: bool = True) -> AgentResult:
    """Kirim percakapan ke LLM. Bila function calling ditolak (HTTP 400/422), ulangi tanpa tools."""
    if not use_tools:
        return _run(client, model, history, ctx, use_tools=False)
    try:
        return _run(client, model, history, ctx, use_tools=True)
    except Exception as e:  # noqa: BLE001
        status = getattr(e, "status_code", None)
        if status in (400, 422):
            res = _run(client, model, history, ctx, use_tools=False)
            res.mode = f"konteks (function calling ditolak: HTTP {status})"
            return res
        raise
