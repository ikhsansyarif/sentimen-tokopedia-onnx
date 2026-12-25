"""Pengujian: kinerja model, kecepatan, RAM, dan konsistensi web vs desktop.
Cara pakai: python uji_kinerja.py   (butuh data_bersih.csv, model_sentimen.joblib, model_sentimen.onnx)
"""
import json, subprocess, sys, time, platform
import numpy as np, pandas as pd, psutil
from sklearn import metrics as M

df = pd.read_csv("data_bersih.csv"); te = df[df.bagian == "test"].reset_index(drop=True)
hasil = {"cpu": platform.processor() or platform.machine(), "python": platform.python_version(), "n_test": len(te)}

# ---------- 1. Kinerja model (sklearn vs ONNX) ----------
import joblib, onnxruntime as ort
from praproses import bersihkan
skl = joblib.load("model_sentimen.joblib")
sesi = ort.InferenceSession("model_sentimen.onnx", providers=["CPUExecutionProvider"])
bersih = te.teks.map(bersihkan)
_, p_onnx = sesi.run(None, {"teks": bersih.values.astype(object).reshape(-1, 1)})
y = te.label.values
pred = {"scikit-learn": skl.predict(te.teks), "ONNX": (p_onnx[:, 1] >= 0.5).astype(int)}
hasil["model"] = {}
for nama, p in pred.items():
    hasil["model"][nama] = dict(
        akurasi=M.accuracy_score(y, p), balanced_acc=M.balanced_accuracy_score(y, p),
        precision_neg=M.precision_score(y, p, pos_label=0), recall_neg=M.recall_score(y, p, pos_label=0), f1_neg=M.f1_score(y, p, pos_label=0),
        precision_pos=M.precision_score(y, p), recall_pos=M.recall_score(y, p), f1_pos=M.f1_score(y, p))

# ---------- 2. Latensi: 1 ulasan per permintaan ----------
sampel = te.teks.sample(1000, random_state=1).tolist()
def ukur(fn):
    for s in sampel[:50]: fn(s)                      # pemanasan
    t = []
    for s in sampel:
        a = time.perf_counter(); fn(s); t.append((time.perf_counter() - a) * 1000)
    t = np.array(t); return dict(rata2=t.mean(), median=np.median(t), p95=np.percentile(t, 95), maks=t.max())
hasil["latensi_ms"] = {
    "scikit-learn": ukur(lambda s: skl.predict_proba([s])),
    "ONNX": ukur(lambda s: sesi.run(None, {"teks": np.array([[bersihkan(s)]], dtype=object)}))}

# ---------- 3. RAM: tiap model diukur di proses terpisah ----------
kode = """
import os, psutil, sys; p = psutil.Process(os.getpid()); a = p.memory_info().rss
if sys.argv[1] == 'onnx':
    import numpy as np, onnxruntime as ort; from praproses import bersihkan
    s = ort.InferenceSession('model_sentimen.onnx', providers=['CPUExecutionProvider'])
    for _ in range(50): s.run(None, {'teks': np.array([[bersihkan('barang bagus pengiriman cepat')]], dtype=object)})
else:
    import joblib; m = joblib.load('model_sentimen.joblib')
    for _ in range(50): m.predict_proba(['barang bagus pengiriman cepat'])
print(round(p.memory_info().rss / 1e6, 1), round(a / 1e6, 1))
"""
hasil["ram_mb"] = {}
for nama, arg in [("scikit-learn", "skl"), ("ONNX", "onnx")]:
    total, dasar = map(float, subprocess.check_output([sys.executable, "-c", kode, arg], text=True).split())
    hasil["ram_mb"][nama] = dict(total=total, tambahan_model=round(total - dasar, 1))

# ---------- 4. Konsistensi web vs desktop ----------
demo = ["pengiriman cepat barang bagus", "kecewa banget tidak sesuai pesanan", "barangnya rusak seller nggak respon", "nggak jelek kok", "mantap recommended"]
uji = demo + te.teks.sample(45, random_state=7).tolist()
from streamlit.testing.v1 import AppTest
web = AppTest.from_file("app_web.py", default_timeout=90).run()
web.sidebar.radio[0].set_value("Sentiment Analysis").run()      # buka halaman analisis
cocok_label = cocok_prob = 0; selisih = 0.0; waktu_d, waktu_w = [], []
for teks in uji:
    out = subprocess.check_output([sys.executable, "app_desktop.py", teks], text=True)
    d = {l.split(":")[0].strip(): l.split(":", 1)[1].strip() for l in out.splitlines() if ":" in l}
    web.text_area[0].set_value(teks).run()
    next(b for b in web.button if b.label == "Analisis Sentimen").click().run()
    kartu = " ".join(m.value for m in web.markdown)
    w_label = "NEGATIF" if 'class="result-neg"' in kartu else "POSITIF"
    w_prob = float([m.value for m in web.metric if m.label == "Probabilitas Positif"][0].strip("%")) / 100   # web menampilkan 1 desimal persen
    waktu_w.append(float([m.value for m in web.metric if m.label == "Waktu Inferensi"][0].split()[0])); waktu_d.append(float(d["Waktu"].split()[0]))
    selisih = max(selisih, abs(float(d["P(positif)"]) - w_prob))
    cocok_label += d["Hasil"] == w_label; cocok_prob += abs(float(d["P(positif)"]) - w_prob) <= 0.0005 + 1e-9   # toleransi pembulatan tampilan web
hasil["konsistensi"] = dict(n=len(uji), label_sama=int(cocok_label), prob_sama=int(cocok_prob), selisih_maks=selisih,
                            waktu_desktop_ms=float(np.mean(waktu_d)), waktu_web_ms=float(np.mean(waktu_w)))

# ---------- 5. Ukuran file ----------
import os
hasil["ukuran_mb"] = {"scikit-learn": os.path.getsize("model_sentimen.joblib") / 1e6, "ONNX": os.path.getsize("model_sentimen.onnx") / 1e6}
json.dump(hasil, open("hasil_pengujian.json", "w"), indent=2, default=float)
print(json.dumps(hasil, indent=2, default=float))

# ---------- 6. Grafik untuk halaman Benchmark dan makalah ----------
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
L = hasil["latensi_ms"]; ks = ["rata2", "median", "p95", "maks"]; nm = ["Rata-rata", "Median", "P95", "Maks"]
x = np.arange(4); fig, ax = plt.subplots(figsize=(7, 4))
ax.bar(x - 0.2, [L["scikit-learn"][k] for k in ks], 0.4, label="scikit-learn", color="#B58BFF")
ax.bar(x + 0.2, [L["ONNX"][k] for k in ks], 0.4, label="ONNX Runtime", color="#36C5D8")
ax.set_xticks(x); ax.set_xticklabels(nm); ax.set_ylabel("Latensi (ms)"); ax.set_title("Latensi inferensi 1 ulasan"); ax.legend()
plt.tight_layout(); plt.savefig("grafik_latensi.png", dpi=150); plt.close()
fig, ax = plt.subplots(1, 2, figsize=(8, 3.6))
for a_, (judul, sk, on, sat) in zip(ax, [("Memori tambahan model", hasil["ram_mb"]["scikit-learn"]["tambahan_model"], hasil["ram_mb"]["ONNX"]["tambahan_model"], "MB"),
                                         ("Ukuran file model", hasil["ukuran_mb"]["scikit-learn"], hasil["ukuran_mb"]["ONNX"], "MB")]):
    a_.bar(["scikit-learn", "ONNX"], [sk, on], color=["#B58BFF", "#36C5D8"]); a_.set_title(judul); a_.set_ylabel(sat)
    for i, v in enumerate([sk, on]): a_.text(i, v, f"{v:.1f}", ha="center", va="bottom")
plt.tight_layout(); plt.savefig("grafik_ram_ukuran.png", dpi=150); plt.close()