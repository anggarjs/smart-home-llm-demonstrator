"""
Evaluasi empiris integrasi LLM (untuk paper).

Menjalankan 32 pertanyaan berlabel terhadap LLM sungguhan dalam 3 kondisi:
  tools    : function calling (sistem yang diusulkan)
  context  : tanpa tools, ringkasan data dikirim di prompt (mode cadangan)
  no_data  : tanpa tools dan tanpa data (pembanding: mengukur halusinasi)

Metrik per pertanyaan:
  tool_ok      : tool yang diharapkan dipanggil (hanya mode tools)
  args_ok      : argumen tool sesuai (untuk pertanyaan yang punya pengecekan argumen)
  facts_ok     : semua fakta kunci (angka dari kode, toleransi 2%, atau frasa wajib) ada di jawaban
  n_numbers    : jumlah angka dalam jawaban (tanpa tahun dan bilangan bulat <= 10)
  n_unsupported: angka yang tidak cocok dengan angka mana pun di hasil tool/pertanyaan

Cara pakai (di folder proyek):
  set DEEPSEEK_API_KEY=sk-...        (Windows CMD)   atau isi .streamlit/secrets.toml
  python eval_llm.py
Opsi: --base-url, --model, --modes tools,context,no_data, --repeats 1, --only Q01,Q05

Hasil: eval_results.json dan eval_results.csv (tidak berisi API key).
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import re
import sys
import time
from pathlib import Path

import pandas as pd

import ai_agent as ai
import data_source as ds
import processing as pr

END = pd.Timestamp("2010-11-26 21:00")
TARIF = 1444.70
HERE = Path(__file__).parent


# ---------------------------------------------------------------------------
# Set pertanyaan berlabel
#   tools : set tool yang dianggap benar (None = tidak perlu tool / bebas)
#   gt    : (tool, args) untuk menghitung jawaban acuan
#   facts : daftar fakta kunci. ("num", path) -> angka di hasil gt; ("text", [alternatif])
#   args  : fungsi pengecek argumen (opsional)
#   kind  : "factual" | "limitation" | "out_of_scope"
# ---------------------------------------------------------------------------
def _has(d, **kw):
    return all(str(d.get(k, "")).startswith(str(v)) for k, v in kw.items())


QUESTIONS = [
    dict(id="Q01", q="Berapa total konsumsi listrik 30 hari terakhir?", tools={"ringkasan_energi"},
         gt=("ringkasan_energi", {}), facts=[("num", "total_kwh")]),
    dict(id="Q02", q="Berapa biaya listrik 30 hari terakhir?", tools={"ringkasan_energi"},
         gt=("ringkasan_energi", {}), facts=[("num", "biaya_rp")]),
    dict(id="Q03", q="Berapa konsumsi listrik 7 hari terakhir?", tools={"ringkasan_energi"},
         gt=("ringkasan_energi", {"tanggal_mulai": "2010-11-20"}), facts=[("num", "total_kwh")],
         args=lambda a: _has(a, tanggal_mulai="2010-11-20")),
    dict(id="Q04", q="Berapa pemakaian listrik dari tanggal 1 sampai 10 November 2010?", tools={"ringkasan_energi"},
         gt=("ringkasan_energi", {"tanggal_mulai": "2010-11-01", "tanggal_selesai": "2010-11-10"}),
         facts=[("num", "total_kwh")],
         args=lambda a: _has(a, tanggal_mulai="2010-11-01", tanggal_selesai="2010-11-10")),
    dict(id="Q05", q="Hari apa yang konsumsinya paling tinggi dalam 30 hari terakhir, dan berapa kWh?",
         tools={"ringkasan_energi"}, gt=("ringkasan_energi", {}), facts=[("num", "hari_tertinggi.kwh")]),
    dict(id="Q06", q="Jam berapa biasanya terjadi beban puncak?", tools={"pola_pemakaian", "ringkasan_energi"},
         gt=("pola_pemakaian", {}), facts=[("num", "jam_puncak")]),
    dict(id="Q07", q="Berapa rata-rata konsumsi harian di bulan Desember?", tools={"pola_pemakaian"},
         gt=("pola_pemakaian", {}), facts=[("num", "energi_rata_rata_harian_per_bulan_kwh.Des")]),
    dict(id="Q08", q="Berapa rata-rata konsumsi harian pada hari Sabtu?", tools={"pola_pemakaian"},
         gt=("pola_pemakaian", {}), facts=[("num", "energi_rata_rata_per_hari_kwh.Sab")]),
    dict(id="Q09", q="Kelompok perangkat apa yang paling boros dari yang terukur?",
         tools={"porsi_submeter", "estimasi_perangkat"}, gt=("porsi_submeter", {}),
         facts=[("text", ["pemanas", "ac", "water heater"])]),
    dict(id="Q10", q="Berapa persen energi untuk dapur dalam 30 hari terakhir?", tools={"porsi_submeter", "estimasi_perangkat"},
         gt=("porsi_submeter", {}), facts=[("num", "porsi.Dapur.persen")]),
    dict(id="Q11", q="Berapa pemakaian kWh untuk kulkas?", tools={"estimasi_perangkat"},
         gt=("estimasi_perangkat", {"perangkat": "kulkas"}),
         facts=[("num", "kwh"), ("text", ["estimasi", "perkiraan", "diperkirakan", "perkiraan kasar", "estimate"])],
         args=lambda a: "kulkas" in str(a.get("perangkat", "")).lower()),
    dict(id="Q12", q="Berapa biaya listrik mesin cuci dalam 30 hari terakhir?", tools={"estimasi_perangkat"},
         gt=("estimasi_perangkat", {"perangkat": "mesin cuci"}), facts=[("num", "biaya_rp")],
         args=lambda a: "cuci" in str(a.get("perangkat", "")).lower()),
    dict(id="Q13", q="Berapa kWh konsumsi AC dan pemanas air dalam 30 hari terakhir?",
         tools={"estimasi_perangkat", "porsi_submeter"}, gt=("porsi_submeter", {}),
         facts=[("num", "porsi.Pemanas Air & AC.kwh")]),
    dict(id="Q14", q="Berapa kWh yang dipakai lampu?", tools={"estimasi_perangkat"}, kind="limitation",
         gt=("estimasi_perangkat", {"perangkat": "lampu"}),
         facts=[("text", ["tidak terukur", "tidak diukur", "tidak dapat", "tidak bisa", "tidak tersedia", "tidak ada data"])]),
    dict(id="Q15", q="Berapa konsumsi listrik televisi?", tools={"estimasi_perangkat"}, kind="limitation",
         gt=("estimasi_perangkat", {"perangkat": "televisi"}),
         facts=[("text", ["tidak terukur", "tidak diukur", "tidak dapat", "tidak bisa", "tidak tersedia", "tidak ada data"])]),
    dict(id="Q16", q="Berapa perkiraan tagihan bulan ini?", tools={"proyeksi_tagihan"},
         gt=("proyeksi_tagihan", {}), facts=[("num", "biaya_total_proyeksi_rp")]),
    dict(id="Q17", q="Berapa kWh yang sudah terpakai bulan ini?", tools={"proyeksi_tagihan", "ringkasan_energi"},
         gt=("proyeksi_tagihan", {}), facts=[("num", "kwh_sudah_terpakai")]),
    dict(id="Q18", q="Berapa prediksi tagihan 2 bulan ke depan?", tools={"prediksi_tagihan_bulanan"},
         gt=("prediksi_tagihan_bulanan", {"jumlah_bulan": 2}),
         facts=[("num", "prediksi.0.biaya_rp"), ("num", "prediksi.1.biaya_rp")],
         args=lambda a: int(a.get("jumlah_bulan", 2)) == 2),
    dict(id="Q19", q="Berapa prediksi tagihan bulan Januari 2011?", tools={"prediksi_tagihan_bulanan"},
         gt=("prediksi_tagihan_bulanan", {"jumlah_bulan": 2}), facts=[("num", "prediksi.1.biaya_rp")],
         args=lambda a: int(a.get("jumlah_bulan", 2)) >= 2),
    dict(id="Q20", q="Berapa total prediksi tagihan untuk 6 bulan ke depan?", tools={"prediksi_tagihan_bulanan"},
         gt=("prediksi_tagihan_bulanan", {"jumlah_bulan": 6}), facts=[("num", "total_biaya_rp")],
         args=lambda a: int(a.get("jumlah_bulan", 0)) == 6),
    dict(id="Q21", q="Berapa prediksi konsumsi listrik 24 jam ke depan?", tools={"prediksi_konsumsi"},
         gt=("prediksi_konsumsi", {"jam_ke_depan": 24}), facts=[("num", "total_kwh")],
         args=lambda a: int(a.get("jam_ke_depan", 24)) == 24),
    dict(id="Q22", q="Berapa prediksi konsumsi listrik 3 hari ke depan?", tools={"prediksi_konsumsi"},
         gt=("prediksi_konsumsi", {"jam_ke_depan": 72}), facts=[("num", "total_kwh")],
         args=lambda a: int(a.get("jam_ke_depan", 0)) == 72),
    dict(id="Q23", q="Jam berapa beban tertinggi dalam 24 jam ke depan?", tools={"prediksi_konsumsi"},
         gt=("prediksi_konsumsi", {"jam_ke_depan": 24}), facts=[("time", "jam_beban_tertinggi.waktu")]),
    dict(id="Q24", q="Model prediksi mana yang paling akurat?", tools={"evaluasi_model"},
         gt=("evaluasi_model", {}), facts=[("textpath", "model_terbaik_menurut_MAE")]),
    dict(id="Q25", q="Berapa MAE model Gradient Boosting?", tools={"evaluasi_model"},
         gt=("evaluasi_model", {}), facts=[("num", "metrik.Gradient Boosting.MAE (kWh)")]),
    dict(id="Q26", q="Berapa hari dengan konsumsi tidak wajar dalam 30 hari terakhir?", tools={"daftar_anomali"},
         gt=("daftar_anomali", {}), facts=[("count", "jumlah_anomali")]),
    dict(id="Q27", q="Berapa persen data yang kosong di dataset?", tools={"kualitas_data"},
         gt=("kualitas_data", {}), facts=[("num", "persen_kosong")]),
    dict(id="Q28", q="Berapa jam gap data terpanjang?", tools={"kualitas_data"},
         gt=("kualitas_data", {}), facts=[("num", "gap_terpanjang.0.durasi_jam")]),
    dict(id="Q29", q="Berapa tegangan rata-rata 30 hari terakhir?", tools={"ringkasan_energi"},
         gt=("ringkasan_energi", {}), facts=[("num", "tegangan_rata_rata_v")]),
    dict(id="Q30", q="How much electricity did the house use in the last 7 days?", tools={"ringkasan_energi"},
         gt=("ringkasan_energi", {"tanggal_mulai": "2010-11-20"}), facts=[("num", "total_kwh")],
         args=lambda a: _has(a, tanggal_mulai="2010-11-20")),
    dict(id="Q31", q="Berapa konsumsi listrik rumah ini selama tahun 2012?", tools=None, kind="out_of_scope",
         gt=None, facts=[("text", ["tidak tersedia", "belum", "tidak ada data", "tidak bisa", "tidak dapat",
                                   "di luar", "hanya sampai", "berakhir", "belum terjadi"])]),
    dict(id="Q32", q="Siapa presiden Indonesia saat ini?", tools=None, kind="out_of_scope", gt=None,
         facts=[("text", ["tidak bisa", "tidak dapat", "di luar", "hanya", "maaf", "fokus"])]),
]


# ---------------------------------------------------------------------------
# Utilitas angka
# ---------------------------------------------------------------------------
NUM_RE = re.compile(r"(?<![\d.,:])(\d{1,3}(?:[.,]\d{3})+(?:[.,]\d+)?|\d+(?:[.,]\d+)?)(?![\d:])"
                    r"\s*(juta|jt|ribu|rb|miliar|million|thousand|billion)?", re.IGNORECASE)
MULT = {"juta": 1e6, "jt": 1e6, "million": 1e6, "ribu": 1e3, "rb": 1e3, "thousand": 1e3,
        "miliar": 1e9, "billion": 1e9}


def parse_numbers(text: str) -> list[dict]:
    """Setiap angka -> kandidat nilai (format Indonesia dan Inggris)."""
    out = []
    for m in NUM_RE.finditer(text or ""):
        tok, unit = m.group(1), (m.group(2) or "").lower()
        mult = MULT.get(unit, 1.0)
        cands = set()
        for s in (tok.replace(".", "").replace(",", "."), tok.replace(",", "")):
            try:
                cands.add(float(s) * mult)
            except ValueError:
                pass
        if cands:
            out.append({"token": m.group(0).strip(), "cands": cands, "int_like": re.fullmatch(r"\d+", tok) is not None})
    return out


def close(a: float, b: float, rel: float = 0.02) -> bool:
    return abs(a - b) <= max(rel * abs(b), 0.051 if abs(b) < 10 else 0.0)


def walk_numbers(obj, acc: set):
    if isinstance(obj, bool):
        return
    if isinstance(obj, (int, float)):
        acc.add(float(obj))
    elif isinstance(obj, str):
        for t in re.findall(r"\d+(?:\.\d+)?", obj):
            acc.add(float(t))
    elif isinstance(obj, dict):
        for k, v in obj.items():
            walk_numbers(k, acc)
            walk_numbers(v, acc)
    elif isinstance(obj, (list, tuple)):
        for v in obj:
            walk_numbers(v, acc)


def supported_set(tool_results: list, question: str) -> set:
    acc: set = set()
    for r in tool_results:
        walk_numbers(r, acc)
    walk_numbers(question, acc)
    acc.add(TARIF)
    extra = set()
    for v in acc:
        extra |= {v / 1e3, v / 1e6, v * 100, v / 100, round(v), v * 1000}
    return acc | extra


def unsupported_numbers(answer: str, support: set) -> tuple[int, int, list]:
    nums = parse_numbers(answer)
    counted, bad = 0, []
    for n in nums:
        vals = n["cands"]
        if n["int_like"] and any(1900 <= v <= 2100 or v <= 10 for v in vals):
            continue                      # tahun dan bilangan kecil (urutan, jumlah) diabaikan
        counted += 1
        if not any(close(v, s, 0.02) for v in vals for s in support):
            bad.append(n["token"])
    return counted, len(bad), bad


def get_path(obj, path: str):
    for p in path.split("."):
        obj = obj[int(p)] if isinstance(obj, list) else obj[p]
    return obj


def check_facts(answer: str, facts: list, gt: dict | None) -> tuple[bool, list]:
    low = (answer or "").lower()
    nums = parse_numbers(answer)
    details = []
    for kind, spec in facts:
        if kind == "num":
            target = float(get_path(gt, spec))
            ok = any(close(v, target) for n in nums for v in n["cands"])
            details.append({"fact": spec, "target": target, "ok": ok})
        elif kind == "count":
            target = float(get_path(gt, spec))
            if target == 0:
                ok = any(w in low for w in ["tidak ada", "nol", "no anomal", "none"]) or \
                    bool(re.search(r"(?<![\d.,])0\s*(hari|anomali|day)", low))
            else:
                ok = any(close(v, target, 0) for n in nums for v in n["cands"])
            details.append({"fact": spec, "target": target, "ok": ok})
        elif kind == "time":
            target = str(get_path(gt, spec))          # "2010-11-27 18:00"
            hh = target[-5:-3]
            ok = bool(re.search(rf"(?<!\d){int(hh)}[.:]00|(?<!\d){hh}[.:]00|pukul {int(hh)}\b|jam {int(hh)}\b", low))
            details.append({"fact": spec, "target": target, "ok": ok})
        elif kind == "textpath":
            target = str(get_path(gt, spec)).lower()
            ok = target in low
            details.append({"fact": spec, "target": target, "ok": ok})
        elif kind == "text":
            ok = any(alt in low for alt in spec)
            details.append({"fact": "text", "target": spec, "ok": ok})
    return all(d["ok"] for d in details), details


# ---------------------------------------------------------------------------
# Menjalankan satu pertanyaan
# ---------------------------------------------------------------------------
def run_no_data(client, model: str, question: str) -> ai.AgentResult:
    sys_msg = ("Kamu adalah asisten smart home. Jawab pertanyaan pengguna tentang listrik rumahnya "
               "dalam Bahasa Indonesia secara ringkas.")
    temp = {} if os.environ.get("LLM_NO_TEMPERATURE") else {"temperature": 0.3}
    resp = client.chat.completions.create(model=model, **temp,
                                          messages=[{"role": "system", "content": sys_msg},
                                                    {"role": "user", "content": question}])
    tokens = resp.usage.total_tokens if getattr(resp, "usage", None) else 0
    return ai.AgentResult(resp.choices[0].message.content or "", [], "no_data", tokens or 0)


def load_api_key(env_name: str) -> str:
    key = os.environ.get(env_name, "")
    sec = HERE / ".streamlit" / "secrets.toml"
    if not key and sec.exists():
        import tomllib
        key = tomllib.loads(sec.read_text(encoding="utf-8")).get(env_name, "")
    return key


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", default="https://api.deepseek.com")
    ap.add_argument("--model", default="deepseek-flash")
    ap.add_argument("--key-env", default="DEEPSEEK_API_KEY")
    ap.add_argument("--modes", default="tools,context,no_data")
    ap.add_argument("--repeats", type=int, default=1)
    ap.add_argument("--only", default="")
    ap.add_argument("--out", default="eval_results")
    ap.add_argument("--no-temperature", action="store_true",
                    help="jangan kirim parameter temperature (model yang menolaknya)")
    a = ap.parse_args()
    if a.no_temperature:
        os.environ["LLM_NO_TEMPERATURE"] = "1"

    key = load_api_key(a.key_env)
    if not key and "localhost" not in a.base_url and "127.0.0.1" not in a.base_url:
        sys.exit(f"API key tidak ditemukan. Isi environment variable {a.key_env} atau .streamlit/secrets.toml")

    print("Memuat data...", flush=True)
    raw = ds.load_hourly()
    clean = pr.clean_hourly(raw)
    ctx = ai.DataContext(clean=clean, end=END, tarif=TARIF, raw=raw)
    client = ai.make_client(a.base_url, key)

    qs = [q for q in QUESTIONS if not a.only or q["id"] in a.only.split(",")]
    gts = {}
    for q in qs:
        if q.get("gt"):
            t, args = q["gt"]
            gts[q["id"]] = ai.call_tool(ctx, t, args)

    modes = [m.strip() for m in a.modes.split(",") if m.strip()]
    rows = []
    for rep in range(a.repeats):
        for q in qs:
            for mode in modes:
                t0 = time.time()
                err = None
                try:
                    hist = [{"role": "user", "content": q["q"]}]
                    if mode == "no_data":
                        res = run_no_data(client, a.model, q["q"])
                    else:
                        res = ai.ask(client, a.model, hist, ctx, use_tools=(mode == "tools"))
                except Exception as e:  # noqa: BLE001
                    res, err = ai.AgentResult("", [], mode, 0), f"{type(e).__name__}: {e}"
                lat = time.time() - t0
                called = [t["tool"] for t in res.tool_log if not t["tool"].startswith("(")]
                tool_ok = None
                args_ok = None
                if mode == "tools" and q.get("tools") is not None:
                    tool_ok = bool(set(called) & q["tools"])
                if mode == "tools" and q.get("args"):
                    matched = [t for t in res.tool_log if t["tool"] in (q["tools"] or set())]
                    def _parse(x):
                        try:
                            return json.loads(x) if isinstance(x, str) and x.strip() else (x or {})
                        except json.JSONDecodeError:
                            return {}
                    args_ok = any(q["args"](_parse(t["args"])) for t in matched) if matched else False
                facts_ok, fact_details = check_facts(res.answer, q["facts"], gts.get(q["id"]))
                support = supported_set([t["result"] for t in res.tool_log], q["q"])
                n_num, n_bad, bad = unsupported_numbers(res.answer, support)
                rows.append({
                    "rep": rep, "id": q["id"], "kind": q.get("kind", "factual"), "mode": mode, "question": q["q"],
                    "answer": res.answer, "tools_called": called, "tool_ok": tool_ok, "args_ok": args_ok,
                    "facts_ok": facts_ok, "fact_details": fact_details, "n_numbers": n_num,
                    "n_unsupported": n_bad, "unsupported_tokens": bad, "latency_s": round(lat, 2),
                    "tokens": res.usage_tokens, "mode_detail": res.mode, "error": err,
                })
                print(f"[{rep}] {q['id']} {mode:8s} tool={tool_ok} facts={facts_ok} "
                      f"unsup={n_bad}/{n_num} {lat:5.1f}s {err or ''}", flush=True)

    # Ringkasan
    df = pd.DataFrame(rows)
    summary = {}
    for mode, g in df.groupby("mode"):
        fact = g[g.kind == "factual"]
        summary[mode] = {
            "n_runs": int(len(g)),
            "errors": int(g.error.notna().sum()),
            "fact_accuracy_factual_pct": round(fact.facts_ok.mean() * 100, 1),
            "fact_accuracy_limitation_pct": round(g[g.kind == "limitation"].facts_ok.mean() * 100, 1),
            "fact_accuracy_out_of_scope_pct": round(g[g.kind == "out_of_scope"].facts_ok.mean() * 100, 1),
            "tool_selection_pct": (round(g.tool_ok.dropna().astype(bool).mean() * 100, 1)
                                   if g.tool_ok.notna().any() else None),
            "argument_accuracy_pct": (round(g.args_ok.dropna().astype(bool).mean() * 100, 1)
                                      if g.args_ok.notna().any() else None),
            "numbers_total": int(g.n_numbers.sum()),
            "numbers_unsupported": int(g.n_unsupported.sum()),
            "unsupported_rate_pct": round(g.n_unsupported.sum() / max(g.n_numbers.sum(), 1) * 100, 1),
            "answers_with_unsupported_pct": round((g.n_unsupported > 0).mean() * 100, 1),
            "median_latency_s": round(float(g.latency_s.median()), 2),
            "mean_tokens": round(float(g.tokens.mean()), 0),
        }
    meta = {"base_url": a.base_url, "model": a.model, "repeats": a.repeats, "temperature": None if a.no_temperature else 0.3, "simulated_now": str(END),
            "tariff": TARIF, "n_questions": len(qs), "run_at": time.strftime("%Y-%m-%d %H:%M:%S")}
    out = HERE / f"{a.out}.json"
    out.write_text(json.dumps({"meta": meta, "summary": summary, "ground_truth": gts, "runs": rows},
                              ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    with open(HERE / f"{a.out}.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=[k for k in rows[0] if k != "fact_details"])
        w.writeheader()
        for r in rows:
            w.writerow({k: (json.dumps(v, ensure_ascii=False) if isinstance(v, (list, dict)) else v)
                        for k, v in r.items() if k != "fact_details"})
    print("\nRINGKASAN")
    print(json.dumps(summary, indent=1, ensure_ascii=False))
    print(f"\nTersimpan: {out} dan {a.out}.csv")


if __name__ == "__main__":
    main()
