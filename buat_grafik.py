import json
import time
import os
import platform
import numpy as np
import pandas as pd
import streamlit as st
import plotly.graph_objects as go
import joblib
import onnxruntime as ort

# ================= KONFIGURASI HALAMAN =================
st.set_page_config(
    page_title="VibeCheck AI – Sentiment Analysis",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ================= STYLING: GEN Z TECH AESTHETIC =================
st.markdown("""
<link href="https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&display=swap" rel="stylesheet">
<style>
    html, body, [class*="css"] {
        font-family: 'Plus Jakarta Sans', -apple-system, BlinkMacSystemFont, sans-serif;
    }
    .stApp {
        background-color: #F7F5FC;
        color: #17152B;
    }
    .block-container {
        padding-top: 1.5rem;
        padding-bottom: 3rem;
        max-width: 1240px;
    }
    h1, h2, h3 {
        color: #17152B !important;
        font-weight: 800 !important;
        letter-spacing: -0.03em;
    }
    p, div, span {
        color: #28234A;
    }

    /* Sidebar */
    section[data-testid="stSidebar"] {
        background: linear-gradient(180deg, #17152B 0%, #28234A 100%);
        border-right: 1px solid rgba(181, 139, 255, 0.15);
    }
    section[data-testid="stSidebar"] * {
        color: #F7F5FC !important;
    }
    section[data-testid="stSidebar"] .stRadio label {
        background: rgba(255,255,255,0.04);
        border-radius: 10px;
        padding: 8px 12px;
        margin-bottom: 6px;
        transition: all 0.2s ease;
        border: 1px solid transparent;
        cursor: pointer;
    }
    section[data-testid="stSidebar"] .stRadio label:hover {
        background: rgba(121, 87, 232, 0.25);
        border-color: rgba(181, 139, 255, 0.4);
        transform: translateX(3px);
    }
    section[data-testid="stSidebar"] .stRadio label[data-checked="true"] {
        background: linear-gradient(90deg, #7957E8, #36C5D8);
        border-color: transparent;
    }

    /* Buttons */
    .stButton>button {
        border-radius: 12px;
        font-weight: 700;
        background: linear-gradient(90deg, #7957E8, #36C5D8);
        color: #FFFFFF !important;
        border: none;
        padding: 0.65rem 1.2rem;
        transition: all 0.2s ease;
        box-shadow: 0 4px 14px rgba(121, 87, 232, 0.25);
    }
    .stButton>button:hover {
        transform: translateY(-2px);
        box-shadow: 0 6px 20px rgba(121, 87, 232, 0.4);
        filter: brightness(1.08);
    }

    /* Inputs */
    .stTextArea textarea {
        background: #FFFFFF !important;
        color: #17152B !important;
        border: 1.5px solid #B58BFF !important;
        border-radius: 14px !important;
        padding: 14px !important;
        font-size: 0.95rem !important;
        box-shadow: 0 2px 8px rgba(121, 87, 232, 0.08);
    }
    .stTextArea textarea:focus {
        border-color: #7957E8 !important;
        box-shadow: 0 0 0 3px rgba(121, 87, 232, 0.15) !important;
    }

    /* Metric Cards */
    .stMetric {
        background: #FFFFFF;
        border: 1px solid rgba(121, 87, 232, 0.15);
        border-radius: 16px;
        padding: 18px;
        box-shadow: 0 4px 20px rgba(23, 21, 43, 0.06);
        transition: all 0.25s ease;
    }
    .stMetric:hover {
        transform: translateY(-3px);
        box-shadow: 0 8px 28px rgba(121, 87, 232, 0.15);
        border-color: rgba(121, 87, 232, 0.35);
    }
    div[data-testid="stMetricValue"] {
        color: #7957E8 !important;
        font-size: 1.7rem !important;
        font-weight: 800;
    }
    div[data-testid="stMetricLabel"] {
        color: #28234A !important;
        font-size: 0.85rem !important;
        font-weight: 500;
    }

    /* Custom Cards */
    .card {
        background: #FFFFFF;
        border: 1px solid rgba(121, 87, 232, 0.12);
        border-radius: 18px;
        padding: 22px;
        margin-bottom: 16px;
        box-shadow: 0 4px 20px rgba(23, 21, 43, 0.05);
        transition: all 0.25s ease;
    }
    .card:hover {
        box-shadow: 0 8px 28px rgba(121, 87, 232, 0.12);
        border-color: rgba(121, 87, 232, 0.3);
    }
    .status-ok { color: #22C55E; font-weight: 700; }
    .status-fail { color: #EF4444; font-weight: 700; }
    .badge {
        display: inline-block;
        background: rgba(121, 87, 232, 0.12);
        color: #7957E8;
        border: 1px solid rgba(121, 87, 232, 0.3);
        padding: 4px 12px;
        border-radius: 999px;
        font-size: 0.75rem;
        font-weight: 700;
        margin-right: 6px;
        margin-bottom: 4px;
    }

    /* Result Box */
    .result-pos {
        background: linear-gradient(135deg, rgba(54, 197, 216, 0.15), rgba(34, 197, 94, 0.15));
        border-left: 5px solid #36C5D8;
        padding: 20px 24px;
        border-radius: 14px;
        color: #17152B;
        box-shadow: 0 4px 18px rgba(54, 197, 216, 0.15);
    }
    .result-neg {
        background: linear-gradient(135deg, rgba(239, 68, 68, 0.12), rgba(181, 139, 255, 0.12));
        border-left: 5px solid #EF4444;
        padding: 20px 24px;
        border-radius: 14px;
        color: #17152B;
        box-shadow: 0 4px 18px rgba(239, 68, 68, 0.15);
    }
    .muted { color: #6B688A; font-size: 0.9rem; }

    /* Hero Header */
    .hero-header {
        background: linear-gradient(135deg, #17152B 0%, #28234A 55%, #7957E8 100%);
        padding: 28px 32px;
        border-radius: 22px;
        margin-bottom: 22px;
        position: relative;
        overflow: hidden;
        box-shadow: 0 10px 40px rgba(23, 21, 43, 0.2);
    }
    .hero-header:before {
        content: "";
        position: absolute;
        top: -50%;
        right: -10%;
        width: 280px;
        height: 280px;
        background: radial-gradient(circle, rgba(54, 197, 216, 0.35), transparent 70%);
        filter: blur(40px);
    }
    .hero-title {
        font-size: 2rem;
        font-weight: 800;
        color: #F7F5FC !important;
        margin: 0;
        letter-spacing: -0.03em;
    }
    .hero-tagline {
        color: #36C5D8 !important;
        font-size: 0.9rem;
        font-weight: 600;
        margin-top: 4px;
        letter-spacing: 0.02em;
    }
    .hero-desc {
        color: #B58BFF !important;
        font-size: 0.9rem;
        margin-top: 8px;
        font-weight: 400;
        max-width: 680px;
    }

    /* Workflow Pipeline */
    .pipeline {
        display: flex;
        justify-content: space-between;
        align-items: stretch;
        gap: 8px;
        margin: 18px 0;
        flex-wrap: wrap;
    }
    .pipe-step {
        flex: 1;
        min-width: 110px;
        background: #FFFFFF;
        border: 1px solid rgba(121, 87, 232, 0.2);
        border-radius: 14px;
        padding: 14px 10px;
        text-align: center;
        box-shadow: 0 3px 14px rgba(23, 21, 43, 0.05);
        transition: all 0.2s ease;
    }
    .pipe-step:hover {
        transform: translateY(-3px);
        border-color: #7957E8;
        box-shadow: 0 6px 20px rgba(121, 87, 232, 0.2);
    }
    .pipe-icon {font-size: 1.4rem; margin-bottom: 6px;}
    .pipe-title {font-size: 0.75rem; font-weight: 700; color: #17152B;}
    .pipe-desc {font-size: 0.68rem; color: #6B688A; margin-top: 3px;}
    .pipe-arrow {
        display: flex; align-items: center; justify-content: center;
        font-size: 1.2rem; color: #7957E8; font-weight: 800;
    }

    /* Tech Stack */
    .tech-grid {
        display: flex; flex-wrap: wrap; gap: 10px; margin-top: 8px;
    }
    .tech-item {
        background: #FFFFFF;
        border: 1px solid rgba(121, 87, 232, 0.18);
        border-radius: 10px;
        padding: 8px 14px;
        font-size: 0.8rem;
        font-weight: 600;
        color: #28234A;
        box-shadow: 0 2px 6px rgba(23, 21, 43, 0.04);
    }
</style>
""", unsafe_allow_html=True)

# ================= LOAD MODEL & VECTORIZER =================
@st.cache_resource
def load_assets():
    kandidat = [
        "tfidf_vectorizer.joblib", "vectorizer.joblib", "tfidf.joblib",
        "vectorizer.pkl", "tfidf_vectorizer.pkl", "tfidf.pkl"
    ]
    vectorizer = None
    for nama in kandidat:
        if os.path.exists(nama):
            try:
                vectorizer = joblib.load(nama)
                break
            except Exception:
                continue

    if vectorizer is None and os.path.exists("model_sentimen.joblib"):
        try:
            obj = joblib.load("model_sentimen.joblib")
            if hasattr(obj, "steps"):
                for _, step in obj.steps:
                    if hasattr(step, "transform") and hasattr(step, "vocabulary_"):
                        vectorizer = step
                        break
            elif hasattr(obj, "transform") and hasattr(obj, "vocabulary_"):
                vectorizer = obj
        except Exception:
            pass

    session = None
    input_name = None
    input_type = None
    try:
        session = ort.InferenceSession("model_sentimen.onnx")
        inp = session.get_inputs()[0]
        input_name = inp.name
        input_type = inp.type
    except Exception:
        pass

    return vectorizer, session, input_name, input_type

vectorizer, session, input_name, input_type = load_assets()

@st.cache_data
def load_hasil():
    try:
        with open("hasil_pengujian.json", "r") as f:
            return json.load(f)
    except Exception:
        return None

hasil = load_hasil()

# ================= FUNGSI PREDIKSI =================
def prediksi(teks):
    if session is None:
        return None

    # Perbaikan: Cek tipe input ONNX (string vs float)
    if input_type and "string" in input_type:
        input_data = np.array([[teks]], dtype=object)
    else:
        if vectorizer is None:
            return None
        fitur = vectorizer.transform([teks])
        input_data = fitur.toarray().astype(np.float32) if hasattr(fitur, "toarray") else np.asarray(fitur, dtype=np.float32)
        bentuk = session.get_inputs()[0].shape
        if len(bentuk) == 3:
            input_data = input_data.reshape(1, 1, -1)

    t0 = time.perf_counter()
    out = session.run(None, {input_name: input_data})
    dt = (time.perf_counter() - t0) * 1000

    prob = np.array(out[-1]).flatten()
    if prob.size == 2:
        p_pos = float(prob[1])
    else:
        e = np.exp(prob - np.max(prob))
        p_pos = float((e / e.sum())[1])

    label = "POSITIF" if p_pos >= 0.5 else "NEGATIF"
    yakin = p_pos if label == "POSITIF" else 1 - p_pos
    return label, yakin, p_pos, dt

# ================= SESSION STATE =================
if "riwayat" not in st.session_state:
    st.session_state.riwayat = []
if "teks_input" not in st.session_state:
    st.session_state.teks_input = ""

# ================= SIDEBAR =================
with st.sidebar:
    st.markdown("## ⚡ VibeCheck AI")
    st.markdown('<div style="color:#B58BFF; font-size:0.85rem; font-weight:500; margin-bottom:20px;">AI Sentiment Analytics</div>', unsafe_allow_html=True)
    st.markdown("---")
    menu = st.radio(
        "Navigasi",
        ["Dashboard", "Sentiment Analysis", "Model Evaluation",
         "Performance & Benchmark", "System Information", "Analysis History"],
        label_visibility="collapsed"
    )
    st.markdown("---")
    st.markdown("**Status Komponen**")
    st.markdown(f'TF-IDF Vectorizer: <span class="{"status-ok" if vectorizer else "status-fail"}">{"Aktif" if vectorizer else "Tidak ditemukan"}</span>', unsafe_allow_html=True)
    st.markdown(f'ONNX Model: <span class="{"status-ok" if session else "status-fail"}">{"Aktif" if session else "Tidak ditemukan"}</span>', unsafe_allow_html=True)
    st.markdown(f'Data Evaluasi: <span class="{"status-ok" if hasil else "status-fail"}">{"Tersedia" if hasil else "Tidak tersedia"}</span>', unsafe_allow_html=True)
    if vectorizer is None and session is not None and input_type and "float" in input_type:
        st.warning("File vectorizer tidak ditemukan.")

# ================= HALAMAN: DASHBOARD =================
if menu == "Dashboard":
    st.markdown("""
    <div class="hero-header">
        <div class="hero-title">⚡ VibeCheck AI</div>
        <div class="hero-tagline">Understand Every Review. Decode Every Sentiment.</div>
        <div class="hero-desc">Platform analisis sentimen ulasan produk berbahasa Indonesia menggunakan TF-IDF Vectorizer dan MLP Neural Network, dengan ONNX Runtime sebagai engine inferensi berperforma tinggi.</div>
    </div>
    """, unsafe_allow_html=True)

    st.subheader("System Overview")
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.markdown("""
        <div class="card" style="text-align:center;">
            <div style="font-size:1.6rem;">🧠</div>
            <div style="font-weight:700; margin-top:6px;">Model AI</div>
            <div style="font-size:0.8rem; color:#6B688A;">MLP Neural Network</div>
        </div>
        """, unsafe_allow_html=True)
    with c2:
        st.markdown("""
        <div class="card" style="text-align:center;">
            <div style="font-size:1.6rem;">📊</div>
            <div style="font-weight:700; margin-top:6px;">Ekstraksi Fitur</div>
            <div style="font-size:0.8rem; color:#6B688A;">TF-IDF Vectorizer</div>
        </div>
        """, unsafe_allow_html=True)
    with c3:
        st.markdown("""
        <div class="card" style="text-align:center;">
            <div style="font-size:1.6rem;">⚙️</div>
            <div style="font-weight:700; margin-top:6px;">Engine Inferensi</div>
            <div style="font-size:0.8rem; color:#6B688A;">ONNX Runtime</div>
        </div>
        """, unsafe_allow_html=True)
    with c4:
        st.markdown("""
        <div class="card" style="text-align:center;">
            <div style="font-size:1.6rem;">🗂️</div>
            <div style="font-weight:700; margin-top:6px;">Dataset Uji</div>
            <div style="font-size:0.8rem; color:#6B688A;">8.235 Sampel</div>
        </div>
        """, unsafe_allow_html=True)

    st.subheader("Model Performance Summary")
    if hasil:
        m = hasil["model"]["ONNX"]
        c1, c2, c3, c4, c5 = st.columns(5)
        c1.metric("Accuracy", f"{m['akurasi']*100:.2f}%", help="Proporsi prediksi benar dari seluruh data uji.")
        c2.metric("Balanced Acc", f"{m['balanced_acc']*100:.2f}%", help="Rata-rata recall per kelas.")
        c3.metric("Precision", f"{m['precision_pos']*100:.2f}%", help="Proporsi prediksi positif yang benar-benar positif.")
        c4.metric("Recall", f"{m['recall_pos']*100:.2f}%", help="Proporsi data positif aktual yang berhasil diprediksi positif.")
        c5.metric("F1-Score", f"{m['f1_pos']*100:.2f}%", help="Rata-rata harmonik precision dan recall.")
    else:
        st.info("Data evaluasi belum tersedia.")

    st.subheader("AI Workflow Visualization")
    st.markdown("""
    <div class="pipeline">
        <div class="pipe-step">
            <div class="pipe-icon">📝</div>
            <div class="pipe-title">Product Review</div>
            <div class="pipe-desc">Input teks ulasan</div>
        </div>
        <div class="pipe-arrow">→</div>
        <div class="pipe-step">
            <div class="pipe-icon">🧹</div>
            <div class="pipe-title">Preprocessing</div>
            <div class="pipe-desc">Cleaning & normalisasi</div>
        </div>
        <div class="pipe-arrow">→</div>
        <div class="pipe-step">
            <div class="pipe-icon">📊</div>
            <div class="pipe-title">TF-IDF</div>
            <div class="pipe-desc">Ekstraksi fitur teks</div>
        </div>
        <div class="pipe-arrow">→</div>
        <div class="pipe-step">
            <div class="pipe-icon">🧠</div>
            <div class="pipe-title">MLP Neural Net</div>
            <div class="pipe-desc">Klasifikasi sentimen</div>
        </div>
        <div class="pipe-arrow">→</div>
        <div class="pipe-step">
            <div class="pipe-icon">⚙️</div>
            <div class="pipe-title">ONNX Runtime</div>
            <div class="pipe-desc">Engine inferensi</div>
        </div>
        <div class="pipe-arrow">→</div>
        <div class="pipe-step">
            <div class="pipe-icon">🎯</div>
            <div class="pipe-title">Prediction</div>
            <div class="pipe-desc">Positif / Negatif</div>
        </div>
    </div>
    """, unsafe_allow_html=True)

    st.subheader("Technology Stack")
    st.markdown("""
    <div class="tech-grid">
        <div class="tech-item">🐍 Python 3.11</div>
        <div class="tech-item">🌐 Streamlit</div>
        <div class="tech-item">📊 TF-IDF</div>
        <div class="tech-item">📚 Scikit-Learn</div>
        <div class="tech-item">🧠 MLP Neural Network</div>
        <div class="tech-item">⚙️ ONNX Runtime</div>
    </div>
    """, unsafe_allow_html=True)

    st.subheader("Project Information")
    col1, col2 = st.columns(2)
    with col1:
        st.markdown("""
        <div class="card">
            <h4 style="margin-top:0;">Domain Proyek</h4>
            <p><b>Intelligent Business Process & Predictive Analytics</b></p>
            <p>Permasalahan: Analisis sentimen ulasan produk secara otomatis.</p>
            <p>Tujuan: Membantu proses klasifikasi ulasan menjadi kategori sentimen berdasarkan model machine learning.</p>
        </div>
        """, unsafe_allow_html=True)
    with col2:
        st.markdown("""
        <div class="card">
            <h4 style="margin-top:0;">Status Sistem</h4>
            <p>TF-IDF Vectorizer: <span class="status-ok">Aktif</span></p>
            <p>ONNX Model: <span class="status-ok">Aktif</span></p>
            <p>Data Evaluasi: <span class="status-ok">Tersedia</span></p>
            <p>Multi-Platform: Desktop CLI + Web Streamlit</p>
        </div>
        """, unsafe_allow_html=True)

# ================= HALAMAN: SENTIMENT ANALYSIS =================
elif menu == "Sentiment Analysis":
    st.title("Sentiment Analysis")
    st.markdown('<div class="muted">Masukkan ulasan produk untuk dianalisis sentimennya secara real-time.</div>', unsafe_allow_html=True)
    st.markdown("#### Contoh Ulasan")
    contoh = {
        "Pujian": "Barangnya bagus banget, pengiriman cepat, penjual ramah. Puas!",
        "Kecewa": "Barang jelek, tidak sesuai deskripsi, saya kecewa.",
        "Keluhan Kemasan": "kemasan penyok dan barang bocor",
    }
    cols = st.columns(len(contoh))
    for i, (label_btn, teks_contoh) in enumerate(contoh.items()):
        with cols[i]:
            if st.button(label_btn, use_container_width=True):
                st.session_state.teks_input = teks_contoh

    teks = st.text_area(
        "Tulis ulasan produk:",
        value=st.session_state.teks_input,
        height=110,
        placeholder="Contoh: barang bagus, pengiriman cepat..."
    )

    if st.button("Analisis Sentimen", type="primary", use_container_width=True):
        if not teks.strip():
            st.warning("Ulasan kosong. Silakan ketik ulasan terlebih dahulu.")
        else:
            with st.spinner("Menganalisis..."):
                res = prediksi(teks)
            if res is None:
                st.error("Model atau vectorizer tidak tersedia.")
            else:
                label, yakin, p_pos, dt = res
                p_neg = 1 - p_pos
                st.session_state.riwayat.insert(0, {
                    "Ulasan": teks, "Hasil": label,
                    "Keyakinan": f"{yakin*100:.1f}%", "Waktu (ms)": f"{dt:.2f}"
                })
                box_cls = "result-pos" if label == "POSITIF" else "result-neg"
                st.markdown(f"""
                <div class="{box_cls}">
                    <div style="font-size:1.3rem; font-weight:800;">Hasil: {label}</div>
                    <div style="margin-top:6px;">Confidence Score: <b>{yakin*100:.1f}%</b></div>
                </div>
                """, unsafe_allow_html=True)
                m1, m2, m3 = st.columns(3)
                m1.metric("Probabilitas Positif", f"{p_pos*100:.1f}%")
                m2.metric("Probabilitas Negatif", f"{p_neg*100:.1f}%")
                m3.metric("Waktu Inferensi", f"{dt:.2f} ms")

                fig = go.Figure(go.Indicator(
                    mode="gauge+number", value=p_pos * 100, number={"suffix": "%"},
                    gauge={
                        "axis": {"range": [0, 100]},
                        "bar": {"color": "#7957E8"},
                        "steps": [
                            {"range": [0, 50], "color": "rgba(239,68,68,0.15)"},
                            {"range": [50, 100], "color": "rgba(54,197,216,0.15)"},
                        ],
                    },
                    title={"text": "Skala Probabilitas Positif"},
                ))
                fig.update_layout(
                    height=280,
                    margin=dict(l=20, r=20, t=50, b=10),
                    paper_bgcolor="rgba(0,0,0,0)",
                    font_color="#17152B"
                )
                st.plotly_chart(fig, use_container_width=True)
                st.markdown("#### Interpretasi")
                if label == "POSITIF":
                    st.markdown(f"Model mengklasifikasikan ulasan sebagai **POSITIF** dengan keyakinan **{yakin*100:.1f}%** (P positif = {p_pos*100:.1f}%, P negatif = {p_neg*100:.1f}%).")
                else:
                    st.markdown(f"Model mengklasifikasikan ulasan sebagai **NEGATIF** dengan keyakinan **{yakin*100:.1f}%** (P negatif = {p_neg*100:.1f}%, P positif = {p_pos*100:.1f}%).")

# ================= HALAMAN: MODEL EVALUATION =================
elif menu == "Model Evaluation":
    st.title("Model Evaluation")
    if not hasil:
        st.warning("Data evaluasi tidak tersedia.")
    else:
        st.markdown('<div class="muted">Metrik evaluasi klasifikasi berdasarkan data pengujian aktual.</div>', unsafe_allow_html=True)
        m = hasil["model"]["ONNX"]
        st.subheader("Metrik Klasifikasi")
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Accuracy", f"{m['akurasi']*100:.2f}%")
        c2.metric("Balanced Accuracy", f"{m['balanced_acc']*100:.2f}%")
        c3.metric("Precision (Pos)", f"{m['precision_pos']*100:.2f}%")
        c4.metric("Recall (Pos)", f"{m['recall_pos']*100:.2f}%")
        c5, c6, c7, c8 = st.columns(4)
        c5.metric("F1-Score (Pos)", f"{m['f1_pos']*100:.2f}%")
        c6.metric("Precision (Neg)", f"{m['precision_neg']*100:.2f}%")
        c7.metric("Recall (Neg)", f"{m['recall_neg']*100:.2f}%")
        c8.metric("F1-Score (Neg)", f"{m['f1_neg']*100:.2f}%")

        st.markdown("---")
        st.subheader("Penjelasan Metrik")
        st.markdown("""
        - **Accuracy**: Proporsi prediksi benar dari seluruh data uji.
        - **Balanced Accuracy**: Rata-rata recall per kelas, penting untuk data tidak seimbang.
        - **Precision**: Proporsi prediksi positif yang benar-benar positif.
        - **Recall**: Proporsi data positif aktual yang berhasil diprediksi positif.
        - **F1-Score**: Rata-rata harmonik precision dan recall.
        """)

        st.markdown("---")
        st.subheader("Classification Report")
        report_df = pd.DataFrame({
            "Kelas": ["Negatif", "Positif"],
            "Precision": [m["precision_neg"], m["precision_pos"]],
            "Recall": [m["recall_neg"], m["recall_pos"]],
            "F1-Score": [m["f1_neg"], m["f1_pos"]]
        })
        st.dataframe(report_df.style.format({"Precision": "{:.3f}", "Recall": "{:.3f}", "F1-Score": "{:.3f}"}), use_container_width=True, hide_index=True)

        st.markdown("---")
        st.subheader("Confusion Matrix & Grafik Training")
        if os.path.exists("confusion_matrix.png"):
            st.image("confusion_matrix.png", caption="Confusion Matrix", use_container_width=True)
        if os.path.exists("grafik_training.png"):
            st.image("grafik_training.png", caption="Grafik Training", use_container_width=True)

# ================= HALAMAN: PERFORMANCE & BENCHMARK =================
elif menu == "Performance & Benchmark":
    st.title("Performance & Benchmark")
    if not hasil:
        st.warning("Data benchmark tidak tersedia.")
    else:
        st.markdown('<div class="muted">Perbandingan performa inferensi Scikit-Learn vs ONNX Runtime berdasarkan pengujian aktual.</div>', unsafe_allow_html=True)
        sk = hasil["latensi_ms"]["scikit-learn"]
        on = hasil["latensi_ms"]["ONNX"]

        st.subheader("Ringkasan Efisiensi")
        c1, c2, c3 = st.columns(3)
        c1.metric("Ukuran ONNX", f"{hasil['ukuran_mb']['ONNX']:.2f} MB",
                  f"-{(1 - hasil['ukuran_mb']['ONNX']/hasil['ukuran_mb']['scikit-learn'])*100:.1f}%")
        c2.metric("Latensi ONNX (Rata-rata)", f"{on['rata2']:.3f} ms",
                  f"-{(1 - on['rata2']/sk['rata2'])*100:.1f}%")
        c3.metric("RAM ONNX", f"{hasil['ram_mb']['ONNX']['total']:.1f} MB",
                  f"-{(1 - hasil['ram_mb']['ONNX']['total']/hasil['ram_mb']['scikit-learn']['total'])*100:.1f}%")

        st.markdown("---")
        st.subheader("Tabel Benchmark Latensi")
        df_lat = pd.DataFrame({
            "Metrik": ["Rata-rata", "Median", "P95", "Maks"],
            "Scikit-Learn (ms)": [sk["rata2"], sk["median"], sk["p95"], sk["maks"]],
            "ONNX Runtime (ms)": [on["rata2"], on["median"], on["p95"], on["maks"]]
        })
        st.dataframe(df_lat, use_container_width=True, hide_index=True)

        fig_l = go.Figure()
        fig_l.add_bar(x=df_lat["Metrik"], y=df_lat["Scikit-Learn (ms)"], name="Scikit-Learn", marker_color="#B58BFF")
        fig_l.add_bar(x=df_lat["Metrik"], y=df_lat["ONNX Runtime (ms)"], name="ONNX Runtime", marker_color="#36C5D8")
        fig_l.update_layout(
            barmode="group",
            title="Perbandingan Latensi Inferensi",
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="#F7F5FC",
            font_color="#17152B",
            height=400
        )
        st.plotly_chart(fig_l, use_container_width=True)

        st.markdown("---")
        st.subheader("Konsistensi Lintas Platform")
        k = hasil["konsistensi"]
        st.markdown(f"""
        Pengujian konsistensi pada **{k['n']} sampel**:
        - **Label Sama**: {k['label_sama']} / {k['n']}
        - **Probabilitas Sama**: {k['prob_sama']} / {k['n']}
        - **Selisih Maksimum**: {k['selisih_maks']:.6f}
        - **Waktu Desktop**: {k['waktu_desktop_ms']:.3f} ms
        - **Waktu Web**: {k['waktu_web_ms']:.3f} ms
        """)

        st.markdown("---")
        st.subheader("Visualisasi Benchmark")
        for fname, cap in [("grafik_latensi.png", "Grafik Latensi"),
                           ("grafik_ram_ukuran.png", "Grafik RAM & Ukuran Model")]:
            if os.path.exists(fname):
                st.image(fname, caption=cap, use_container_width=True)

# ================= HALAMAN: SYSTEM INFORMATION =================
elif menu == "System Information":
    st.title("System Information")
    st.markdown('<div class="muted">Informasi teknis sistem berdasarkan pemeriksaan aktual.</div>', unsafe_allow_html=True)
    st.markdown("---")
    st.subheader("Komponen AI")
    c1, c2, c3 = st.columns(3)
    c1.metric("TF-IDF Vectorizer", "Aktif" if vectorizer else "Tidak ditemukan")
    c2.metric("ONNX Model", "Aktif" if session else "Tidak ditemukan")
    c3.metric("Data Evaluasi", "Tersedia" if hasil else "Tidak tersedia")

    st.markdown("---")
    st.subheader("Lingkungan Sistem")
    env_df = pd.DataFrame({
        "Komponen": ["Python", "Platform", "Streamlit", "ONNX Runtime", "Scikit-Learn"],
        "Versi": [
            platform.python_version(),
            platform.system() + " " + platform.release(),
            st.__version__,
            ort.__version__,
            joblib.__version__ if hasattr(joblib, "__version__") else "N/A"
        ]
    })
    st.dataframe(env_df, use_container_width=True, hide_index=True)

    if os.path.exists("requirements.txt"):
        st.markdown("---")
        st.subheader("Dependensi Proyek")
        with open("requirements.txt") as f:
            st.code(f.read(), language="text")

# ================= HALAMAN: ANALYSIS HISTORY =================
elif menu == "Analysis History":
    st.title("Analysis History")
    if not st.session_state.riwayat:
        st.info("Belum ada riwayat analisis.")
    else:
        st.markdown(f'<div class="muted">Menampilkan {len(st.session_state.riwayat)} riwayat prediksi terakhir.</div>', unsafe_allow_html=True)
        for item in st.session_state.riwayat[:10]:
            st.markdown(f"""
            <div class="card" style="display:flex; justify-content:space-between; align-items:center; padding:14px 18px;">
                <div style="flex:1; font-weight:600;">{item["Ulasan"]}</div>
                <div style="font-weight:800; margin-right:16px; color:#7957E8;">{item["Hasil"]}</div>
                <div style="color:#6B688A; margin-right:16px;">{item["Keyakinan"]}</div>
                <div style="color:#94A3B8; font-size:0.85rem;">{item["Waktu (ms)"]} ms</div>
            </div>
            """, unsafe_allow_html=True)
        st.markdown("---")
        if st.button("Hapus Semua Riwayat"):
            st.session_state.riwayat = []
            st.success("Riwayat berhasil dihapus.")