"""Melatih TF-IDF + MLP untuk klasifikasi sentimen.
Cara pakai: python latih_model.py data_bersih.csv
- Penyeimbangan hanya pada data train
- Early stopping berdasarkan F1 kelas negatif di data validasi
- Data test hanya dipakai sekali, di akhir
"""
import sys, copy, joblib, warnings
warnings.filterwarnings("ignore")
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn import metrics as M

df = pd.read_csv(sys.argv[1])
tr, va, te = (df[df.bagian == b] for b in ["train", "validasi", "test"])
neg = tr[tr.label == 0]
pos = tr[tr.label == 1]
base = pd.concat([neg, pos])
bal = pd.concat([pos] + [neg] * 20).sample(frac=1, random_state=42)  # ulasan negatif diperbanyak 20x (oversampling)

vec = TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=10000).fit(base.teks)
X, y = vec.transform(bal.teks), bal.label.values
Xv, yv = vec.transform(va.teks), va.label.values
f1neg = lambda a, b: M.f1_score(a, b, pos_label=0, zero_division=0)

clf = MLPClassifier(hidden_layer_sizes=(64,), alpha=1e-2, random_state=42)
best, best_f1, wait, hist = None, -1, 0, []
for epoch in range(1, 61):
    clf.partial_fit(X, y, classes=[0, 1])
    h = (f1neg(yv, clf.predict(Xv)), M.log_loss(y, clf.predict_proba(X)),
         M.balanced_accuracy_score(y, clf.predict(X)), M.balanced_accuracy_score(yv, clf.predict(Xv)))
    hist.append(h)
    if h[0] > best_f1 + 1e-4: best, best_f1, wait, be = copy.deepcopy(clf), h[0], 0, epoch
    else:
        wait += 1
        if wait >= 8: break
print(f"Berhenti di epoch {epoch}, model terbaik epoch {be}, F1 negatif validasi {best_f1:.3f}")

model = make_pipeline(vec, best)
joblib.dump(model, "model_sentimen.joblib")
yt = te.label.values; p = model.predict(te.teks)
print(M.classification_report(yt, p, target_names=["negatif", "positif"], digits=3))
print("balanced accuracy:", round(M.balanced_accuracy_score(yt, p), 3))
cm = M.confusion_matrix(yt, p); print(cm)

M.ConfusionMatrixDisplay(cm, display_labels=["Negatif", "Positif"]).plot(cmap="Blues", colorbar=False)
plt.title("Confusion Matrix (data test)"); plt.xlabel("Prediksi"); plt.ylabel("Sebenarnya")
plt.tight_layout(); plt.savefig("confusion_matrix.png", dpi=150); plt.close()
h = np.array(hist); e = range(1, len(h) + 1)
plt.plot(e, h[:, 2], label="Train"); plt.plot(e, h[:, 3], label="Validasi")
plt.axvline(be, ls="--", c="gray", label=f"Model terbaik (epoch {be})")
plt.xlabel("Epoch"); plt.ylabel("Balanced accuracy"); plt.title("Training vs Validasi"); plt.legend()
plt.tight_layout(); plt.savefig("grafik_training.png", dpi=150)

for s in ["barangnya rusak seller nggak respon", "pengiriman cepat barang bagus", "nggak jelek kok", "kecewa banget tidak sesuai pesanan", "mantap recommended"]:
    pr = model.predict_proba([s])[0]; print(s, "->", ["negatif", "positif"][pr.argmax()], f"{pr.max():.1%}")
