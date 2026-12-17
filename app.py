"""
Smart Home Dashboard — Tahap 1 (Dashboard), Tahap 2 (Processing & Predictor),
Tahap 3 (Integrasi AI)

Jalankan:
    pip install -r requirements.txt
    streamlit run app.py

Struktur:
    data_source.py  -> sumber data (dataset UCI)
    processing.py   -> tahap 2a: pembersihan, pola, anomali
    predictor.py    -> tahap 2b: model prediksi & evaluasi
    ai_agent.py     -> tahap 3: LLM + function calling ke data dashboard
    app.py          -> tampilan dashboard
"""

import os

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

import ai_agent as ai
import data_source as ds
import predictor as pm
import processing as pr

st.set_page_config(page_title="Smart Home Dashboard", page_icon="🏠", layout="wide")


# ---------------------------------------------------------------------------
# Data (di-cache supaya tidak dihitung ulang setiap interaksi)
# ---------------------------------------------------------------------------
@st.cache_data(show_spinner="Memuat data...")
def get_hourly():
    raw = ds.load_hourly()
    return raw, pr.clean_hourly(raw)


@st.cache_data(show_spinner="Melatih & menguji model (±5 detik)...")
def get_evaluation(end, test_days):
    _, clean = get_hourly()
    return pm.evaluate(clean["total_kwh"], end, test_days)


@st.cache_data(show_spinner="Membuat prediksi...")
def get_forecast(end, horizon, model):
    _, clean = get_hourly()
    return pm.forecast(clean["total_kwh"], end, horizon, model)


@st.cache_data(show_spinner="Memproyeksikan tagihan...")
def get_bill(end, tarif, model):
    _, clean = get_hourly()
    return pm.forecast_bill(clean["total_kwh"], end, tarif, model)


try:
    raw_all, clean_all = get_hourly()
except FileNotFoundError as e:
    st.error(str(e))
    st.stop()

data_start, data_end = clean_all.index.min(), clean_all.index.max()

# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------
st.sidebar.title("⚙️ Pengaturan")
end_date = st.sidebar.date_input(
    "Tanggal 'sekarang' (simulasi)", value=data_end.date(),
    min_value=(data_start + pd.Timedelta(days=60)).date(), max_value=data_end.date(),
    help="Dataset berakhir Nov 2010. Dashboard memutar ulang data seolah-olah "
         "tanggal ini adalah hari ini.",
)
end = min(pd.Timestamp(end_date) + pd.Timedelta(hours=23), data_end)
days = st.sidebar.slider("Rentang tampilan (hari)", 7, 60, 30)
tarif = st.sidebar.number_input(
    "Tarif listrik (Rp/kWh)", min_value=0.0, value=1444.70, step=10.0,
    help="Nilai default adalah asumsi. Cek tarif resmi PLN terbaru.",
)
st.sidebar.caption(
    "**Sumber data**\n\n"
    "- Listrik: dataset UCI *Individual Household Electric Power Consumption* "
    "(1 rumah di Prancis, 2006–2010)"
)

start = end - pd.Timedelta(days=days) + pd.Timedelta(hours=1)
clean = clean_all.loc[start:end]
raw = raw_all.loc[start:end]

daily = pr.daily_summary(clean, tarif)
total_kwh = daily["total_kwh"].sum()
today_kwh = daily["total_kwh"].iloc[-1]
now_kw = clean["total_kwh"].iloc[-1]

# ---------------------------------------------------------------------------
# Header & KPI
# ---------------------------------------------------------------------------
st.title("🏠 Smart Home Dashboard")
st.caption(f"Waktu simulasi: {end:%d %b %Y %H:%M} · Tahap 1–3: Monitoring, Prediksi & Tanya Data (AI)")

c1, c2, c3, c4 = st.columns(4)
c1.metric("Daya jam terakhir", f"{now_kw * 1000:,.0f} W")
c2.metric("Energi hari ini", f"{today_kwh:.2f} kWh")
c3.metric(f"Total {days} hari", f"{total_kwh:,.1f} kWh")
c4.metric(f"Biaya {days} hari", f"Rp {total_kwh * tarif:,.0f}",
          help="kWh × tarif. Belum termasuk pajak/biaya lain.")

tabs = st.tabs(["⚡ Konsumsi Daya", "🧹 Kualitas Data & Pola", "🔮 Prediksi",
                "💰 Tagihan Listrik", "🤖 Tanya Data (AI)"])

# ---------------------------------------------------------------------------
# Tab 1: Konsumsi daya
# ---------------------------------------------------------------------------
with tabs[0]:
    filled = (clean["flag"] != "asli").sum()
    if filled:
        st.info(f"{filled} jam dalam rentang ini adalah hasil pengisian data kosong "
                "(lihat tab Kualitas Data).")

    st.subheader("Profil daya total per jam")
    span_opt = st.select_slider("Tampilkan", ["24 jam", "7 hari", "Semua"], value="7 hari")
    span = {"24 jam": 24, "7 hari": 168, "Semua": len(clean)}[span_opt]
    fig = px.line(clean.tail(span).reset_index(), x="timestamp", y="total_kwh",
                  labels={"timestamp": "Waktu", "total_kwh": "Daya rata-rata (kW)"})
    st.plotly_chart(fig, width="stretch")

    col_a, col_b = st.columns(2)
    with col_a:
        st.subheader("Energi harian")
        fig = px.bar(daily.reset_index(), x="timestamp", y="total_kwh",
                     labels={"timestamp": "Tanggal", "total_kwh": "Energi (kWh)"})
        st.plotly_chart(fig, width="stretch")
    with col_b:
        st.subheader("Porsi energi per sub-meter")
        share = pr.submeter_share(clean, ds.SUBMETER_NAMES).reset_index()
        fig = px.pie(share, names="index", values="energy_kwh", hole=0.45)
        st.plotly_chart(fig, width="stretch")
        st.caption("'Lainnya' = total dikurangi 3 sub-meter (beban yang tidak diukur terpisah).")
        fridge = pr.estimate_fridge(clean)
        if fridge:
            st.caption(
                f"🧊 **Estimasi kulkas** ({days} hari): ±{fridge['kwh']:.1f} kWh "
                f"(±{fridge['kwh_per_hari']:.2f} kWh/hari, ±{fridge['daya_rata_rata_w']:.0f} W rata-rata, "
                f"Rp {fridge['kwh'] * tarif:,.0f}). Kulkas tidak diukur terpisah; diestimasi dari beban "
                "dasar sub-meter Laundry saat mesin cuci/pengering tidak menyala."
            )

    st.subheader("Tegangan rata-rata per jam")
    fig = px.line(clean.reset_index(), x="timestamp", y="voltage",
                  labels={"timestamp": "Waktu", "voltage": "Tegangan (V)"})
    st.plotly_chart(fig, width="stretch")

# ---------------------------------------------------------------------------
# Tab 2: Kualitas data & pola (tahap 2a)
# ---------------------------------------------------------------------------
with tabs[1]:
    q = pr.quality_report(raw_all)
    st.subheader("Kualitas data (seluruh dataset)")
    q1, q2, q3, q4 = st.columns(4)
    q1.metric("Total jam", f"{q['jumlah_jam']:,}")
    q2.metric("Jam kosong", f"{q['jam_kosong']:,}", f"{q['persen_kosong']:.2f}%", delta_color="off")
    q3.metric(f"Gap ≤ {pr.MAX_INTERP_HOURS} jam", q["gap_pendek"], "interpolasi linear", delta_color="off")
    q4.metric(f"Gap > {pr.MAX_INTERP_HOURS} jam", q["gap_panjang"], "isi profil mingguan", delta_color="off")

    with st.expander("Daftar gap data"):
        st.dataframe(q["gaps"], width="stretch", hide_index=True)

    st.subheader("Data mentah vs hasil pembersihan (rentang terpilih)")
    fig = go.Figure()
    fig.add_scatter(x=clean.index, y=clean["total_kwh"], name="Hasil pembersihan",
                    line=dict(color="#e45756"))
    fig.add_scatter(x=raw.index, y=raw["total_kwh"], name="Data mentah",
                    line=dict(color="#4c78a8"))
    fig.update_layout(yaxis_title="Energi (kWh/jam)", legend=dict(orientation="h"))
    st.plotly_chart(fig, width="stretch")
    st.caption("Garis merah yang terlihat tanpa garis biru = jam yang diisi.")

    st.subheader("Pola pemakaian (seluruh dataset)")
    pat = pr.usage_patterns(clean_all)
    p1, p2 = st.columns(2)
    with p1:
        fig = px.line(pat["per_jam"].reset_index().melt(id_vars="jam", var_name="Tipe hari",
                                                         value_name="kW"),
                      x="jam", y="kW", color="Tipe hari",
                      labels={"jam": "Jam", "kW": "Daya rata-rata (kW)"})
        fig.update_layout(title="Profil harian", legend=dict(orientation="h"))
        st.plotly_chart(fig, width="stretch")
    with p2:
        fig = px.bar(x=pat["per_bulan"].index, y=pat["per_bulan"].values,
                     labels={"x": "Bulan", "y": "kWh/hari"})
        fig.update_layout(title="Rata-rata energi harian per bulan")
        st.plotly_chart(fig, width="stretch")
    st.caption(f"Jam puncak rata-rata: {pat['jam_puncak']:02d}:00. "
               "Rata-rata harian per hari: "
               + ", ".join(f"{k} {v:.1f}" for k, v in pat["per_hari"].items()) + " kWh.")

    st.subheader("Deteksi anomali harian")
    anom = pr.detect_anomalies(clean_all).loc[start.normalize():end]
    fig = px.bar(anom.reset_index(), x="timestamp", y="kwh", color="status",
                 color_discrete_map={"Normal": "#9ecae9", "Tinggi": "#e45756", "Rendah": "#f58518"},
                 labels={"timestamp": "Tanggal", "kwh": "Energi (kWh)"})
    fig.add_scatter(x=anom.index, y=anom["median_28h"], name="Median 28 hari",
                    line=dict(color="gray", dash="dash"))
    st.plotly_chart(fig, width="stretch")
    st.caption("Robust z-score terhadap 28 hari sebelumnya; |z| ≥ 3 ditandai anomali.")
    flagged = anom[anom["status"] != "Normal"]
    if not flagged.empty:
        st.dataframe(flagged[["kwh", "median_28h", "z", "status"]].round(2),
                     width="stretch")

# ---------------------------------------------------------------------------
# Tab 3: Prediksi (tahap 2b)
# ---------------------------------------------------------------------------
with tabs[2]:
    st.subheader("Evaluasi model")
    test_days = st.radio("Panjang data uji", [3, 7, 14], index=1, horizontal=True,
                         format_func=lambda d: f"{d} hari")
    met, comp = get_evaluation(end, test_days)
    st.dataframe(met.style.format("{:.3f}").highlight_min(
        subset=["MAE (kWh)", "RMSE (kWh)"], color="#c7e9c0"), width="stretch")
    st.caption(
        f"Model dilatih dengan data sebelum {comp.index[0]:%d %b %Y}, lalu memprediksi "
        f"{test_days} hari berikutnya sekaligus tanpa melihat data aktual. "
        "MAPE per jam tinggi karena banyak jam berbeban rendah (pembagi kecil); "
        "MAE dan RMSE lebih tepat untuk membandingkan model."
    )
    fig = go.Figure()
    for col in comp.columns:
        fig.add_scatter(x=comp.index, y=comp[col], name=col,
                        line=dict(width=3 if col == "Aktual" else 1.5,
                                  color="black" if col == "Aktual" else None))
    fig.update_layout(yaxis_title="kWh/jam", legend=dict(orientation="h"))
    st.plotly_chart(fig, width="stretch")

    st.subheader("Prediksi ke depan")
    f1, f2 = st.columns(2)
    model_name = f1.selectbox("Model", list(pm.MODELS), index=2)
    horizon = f2.radio("Horizon", [24, 72, 168], index=0, horizontal=True,
                       format_func=lambda h: f"{h // 24} hari" if h > 24 else "24 jam")
    fc = get_forecast(end, horizon, model_name)
    hist = clean["total_kwh"].iloc[-168:]
    fig = go.Figure()
    fig.add_scatter(x=hist.index, y=hist.values, name="Historis (7 hari)", line=dict(color="#4c78a8"))
    fig.add_scatter(x=fc.index, y=fc.values, name=f"Prediksi ({model_name})",
                    line=dict(color="#e45756", dash="dot"))
    fig.update_layout(yaxis_title="kWh/jam", legend=dict(orientation="h"))
    st.plotly_chart(fig, width="stretch")
    k1, k2, k3 = st.columns(3)
    k1.metric("Prediksi energi", f"{fc.sum():.1f} kWh")
    k2.metric("Prediksi biaya", f"Rp {fc.sum() * tarif:,.0f}")
    k3.metric("Perkiraan jam puncak", f"{fc.idxmax():%d %b %H:%M}", f"{fc.max():.2f} kW",
              delta_color="off")

# ---------------------------------------------------------------------------
# Tab 4: Tagihan listrik
# ---------------------------------------------------------------------------
with tabs[3]:
    bill = get_bill(end, tarif, "Gradient Boosting")
    st.subheader(f"Proyeksi tagihan {bill['bulan']}")
    b1, b2, b3 = st.columns(3)
    b1.metric("Sudah terpakai", f"{bill['kwh_aktual']:.1f} kWh", f"Rp {bill['kwh_aktual'] * tarif:,.0f}",
              delta_color="off")
    b2.metric("Prediksi sisa bulan", f"{bill['kwh_prediksi_sisa']:.1f} kWh",
              f"{bill['jam_tersisa'] // 24} hari lagi", delta_color="off")
    b3.metric("Proyeksi total", f"Rp {bill['biaya_total']:,.0f}", f"{bill['kwh_total']:.0f} kWh",
              delta_color="off")
    st.caption("Proyeksi = pemakaian aktual awal bulan + prediksi Gradient Boosting untuk sisa bulan. "
               "Prediksi jauh ke depan makin tidak pasti.")

    st.subheader("Prediksi tagihan bulan-bulan berikutnya")
    n_bulan = st.slider("Jumlah bulan ke depan", 1, pm.MAX_MONTHS, 2)
    fm = pm.forecast_months(clean_all["total_kwh"], end, n_bulan, tarif)
    fm_df = pd.DataFrame([{
        "Bulan": f"{b['bulan']:%b %Y}", "Energi (kWh)": b["kwh"], "Tagihan (Rp)": b["biaya"],
        "Min (Rp)": b.get("biaya_min"), "Maks (Rp)": b.get("biaya_max"), "Metode": b["metode"],
    } for b in fm["bulan"]])
    m1, m2 = st.columns(2)
    m1.metric(f"Total {n_bulan} bulan", f"Rp {fm['total_biaya']:,.0f}", f"{fm['total_kwh']:,.0f} kWh",
              delta_color="off")
    m2.metric("Error rata-rata (uji historis)",
              f"±{fm['mape_bulanan']:.1f}%" if fm["mape_bulanan"] is not None else "belum bisa diuji",
              f"{fm['jumlah_uji']} kali uji", delta_color="off")
    fig = px.bar(fm_df, x="Bulan", y="Tagihan (Rp)",
                 error_y=(fm_df["Maks (Rp)"] - fm_df["Tagihan (Rp)"]) if fm["mape_bulanan"] else None)
    st.plotly_chart(fig, width="stretch")
    st.dataframe(fm_df, width="stretch", hide_index=True,
                 column_config={c: st.column_config.NumberColumn(format="Rp %.0f")
                                for c in ["Tagihan (Rp)", "Min (Rp)", "Maks (Rp)"]}
                 | {"Energi (kWh)": st.column_config.NumberColumn(format="%.1f")})
    st.caption("Metode: konsumsi bulan yang sama tahun lalu. Dipilih karena pada uji historis paling "
               "akurat dibanding rata-rata musiman dan Gradient Boosting harian. Rentang = ± error "
               "rata-rata historis. Bulan berjalan tidak termasuk (lihat proyeksi di atas).")

    st.subheader("Biaya harian")
    fig = px.bar(daily.reset_index(), x="timestamp", y="biaya_rp",
                 labels={"timestamp": "Tanggal", "biaya_rp": "Biaya (Rp)"})
    st.plotly_chart(fig, width="stretch")

    st.subheader("Rekap per bulan (rentang terpilih)")
    monthly = daily.groupby(daily.index.to_period("M").astype(str))[["total_kwh", "biaya_rp"]].sum()
    st.dataframe(
        monthly.rename(columns={"total_kwh": "Energi (kWh)", "biaya_rp": "Biaya (Rp)"}),
        width="stretch",
        column_config={"Energi (kWh)": st.column_config.NumberColumn(format="%.1f"),
                       "Biaya (Rp)": st.column_config.NumberColumn(format="Rp %.0f")},
    )

# ---------------------------------------------------------------------------
# Tab 5: Tanya Data AI (tahap 3)
# ---------------------------------------------------------------------------
def _secret(name):
    """API key dari .streamlit/secrets.toml atau environment variable."""
    if not name:
        return ""
    try:
        if name in st.secrets:
            return st.secrets[name]
    except Exception:  # noqa: BLE001 - secrets.toml tidak ada
        pass
    return os.environ.get(name, "")


def _friendly_error(e, base_url, model):
    if isinstance(e, ModuleNotFoundError) and "openai" in str(e):
        return ("Library `openai` belum terpasang. Jalankan `pip install -r requirements.txt` "
                "di terminal, lalu jalankan ulang aplikasi.")
    try:
        import openai
    except ModuleNotFoundError:
        return f"Terjadi error: {type(e).__name__}: {e}"
    if isinstance(e, openai.AuthenticationError):
        return "API key ditolak (salah atau tidak aktif). Cek kembali API key Anda."
    if isinstance(e, openai.APIConnectionError):
        return (f"Tidak bisa terhubung ke `{base_url}`. Cek koneksi internet, "
                "atau pastikan Ollama sudah berjalan bila memakai model lokal.")
    if isinstance(e, openai.NotFoundError):
        return f"Model `{model}` atau alamat API tidak ditemukan. Cek nama model dan Base URL."
    if isinstance(e, openai.RateLimitError):
        return "Batas pemakaian API tercapai. Tunggu sebentar lalu coba lagi."
    if getattr(e, "status_code", None) == 402:
        return "Saldo akun API tidak cukup. Isi saldo di dashboard penyedia LLM."
    return f"Terjadi error: {type(e).__name__}: {e}"


def _show_tool_log(log, mode, tokens):
    label = f"🔎 Data yang dipakai AI · {len(log)} panggilan · mode: {mode}"
    if tokens:
        label += f" · {tokens:,} token"
    with st.expander(label):
        if not log:
            st.caption("AI menjawab tanpa memanggil data.")
        for t in log:
            st.markdown(f"**{t['tool']}** `{t['args']}`")
            st.json(t["result"], expanded=False)


with tabs[4]:
    st.subheader("Tanya data rumah dengan bahasa sehari-hari")
    st.caption("AI tidak membaca data langsung. AI memanggil fungsi analisis dashboard "
               "(function calling), lalu menyusun jawaban dari hasilnya.")

    with st.expander("⚙️ Pengaturan AI"):
        prov = st.selectbox("Penyedia LLM", list(ai.PROVIDERS), key="ai_provider")
        preset = ai.PROVIDERS[prov]
        a1, a2 = st.columns(2)
        base_url = a1.text_input("Base URL", value=preset["base_url"], key=f"ai_url_{prov}")
        model = a2.text_input("Model", value=preset["model"], key=f"ai_model_{prov}")
        stored_key = _secret(preset["env"])
        typed_key = st.text_input(
            "API key", type="password", key=f"ai_key_{prov}",
            placeholder="(terbaca dari secrets/env)" if stored_key else "",
            help=f"Lebih aman disimpan di .streamlit/secrets.toml sebagai {preset['env']}."
            if preset["env"] else "Tidak perlu API key.",
        )
        api_key = typed_key or stored_key
        use_tools = st.checkbox("Gunakan function calling", value=True,
                                help="Matikan bila model tidak mendukung tools. "
                                     "Ringkasan data akan dikirim langsung di prompt.")

    # Konteks data untuk AI (memakai fungsi ber-cache dari tab lain)
    ai_ctx = ai.DataContext(
        clean=clean_all, end=end, tarif=tarif, raw=raw_all,
        forecast_fn=lambda e, h, m: get_forecast(e, h, m),
        bill_fn=lambda e, t: get_bill(e, t, "Gradient Boosting"),
        eval_fn=lambda e, d: get_evaluation(e, d),
    )

    # Riwayat chat; direset bila tanggal simulasi berubah
    if st.session_state.get("chat_end") != end:
        if st.session_state.get("chat"):
            st.info("Percakapan direset karena tanggal simulasi berubah.")
        st.session_state.chat = []
        st.session_state.chat_end = end

    # Tombol contoh: label pendek -> pertanyaan lengkap
    contoh = {"Tagihan 2 bulan": "Berapa prediksi tagihan 2 bulan ke depan?",
              "kWh kulkas": "Berapa pemakaian kWh untuk kulkas?",
              "Tagihan bulan ini": "Berapa perkiraan tagihan bulan ini?",
              "Paling boros": "Perangkat apa yang paling boros?",
              "Konsumsi 7 hari": "Berapa konsumsi listrik 7 hari terakhir?"}
    st.caption("Contoh pertanyaan:")
    cols = st.columns(len(contoh))
    for i, (label, q) in enumerate(contoh.items()):
        if cols[i].button(label, key=f"contoh_{i}", help=q, width="stretch"):
            st.session_state.pending = q

    # Semua pesan ditulis ke container ini supaya selalu di atas kotak input
    chat_box = st.container()
    with chat_box:
        for m in st.session_state.chat:
            with st.chat_message(m["role"]):
                st.markdown(m["content"])
                if m["role"] == "assistant":
                    _show_tool_log(m["tool_log"], m["mode"], m["tokens"])

    prompt = st.chat_input("Tanya tentang listrik, tagihan, prediksi, atau perangkat...")
    prompt = prompt or st.session_state.pop("pending", None)

    def _answer(question):
        """Kirim pertanyaan ke LLM dan tampilkan jawabannya di chat_box."""
        st.session_state.chat.append({"role": "user", "content": question})
        with st.chat_message("user"):
            st.markdown(question)
        with st.chat_message("assistant"):
            try:
                with st.spinner("AI sedang menganalisis data..."):
                    client = ai.make_client(base_url, api_key)
                    history = [{"role": m["role"], "content": m["content"]}
                               for m in st.session_state.chat]
                    res = ai.ask(client, model, history, ai_ctx, use_tools)
                st.markdown(res.answer)
                _show_tool_log(res.tool_log, res.mode, res.usage_tokens)
                st.session_state.chat.append({
                    "role": "assistant", "content": res.answer,
                    "tool_log": res.tool_log, "mode": res.mode, "tokens": res.usage_tokens,
                })
            except Exception as e:  # noqa: BLE001
                st.error(_friendly_error(e, base_url, model))
                st.session_state.chat.pop()   # pertanyaan gagal tidak disimpan

    if prompt:
        if preset["need_key"] and not api_key:
            st.warning("Isi API key dulu di ⚙️ Pengaturan AI.")
        elif not base_url or not model:
            st.warning("Isi Base URL dan Model di ⚙️ Pengaturan AI.")
        else:
            with chat_box:
                _answer(prompt)

    if st.session_state.chat and st.button("🗑️ Hapus percakapan"):
        st.session_state.chat = []
        st.rerun()
