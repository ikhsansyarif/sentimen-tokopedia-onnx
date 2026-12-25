"""Konversi pipeline (TF-IDF + MLP) ke ONNX lalu cek hasilnya sama dengan model asli.
Cara pakai: python konversi_onnx.py data_bersih.csv
"""
from praproses import bersihkan
import sys, joblib, os, numpy as np, pandas as pd, onnxruntime as ort
from skl2onnx import convert_sklearn
from skl2onnx.common.data_types import StringTensorType

model = joblib.load("model_sentimen.joblib")
# Teks sudah huruf kecil dari tahap pembersihan (bersihkan_data.py), jadi lowercase di dalam ONNX
# dimatikan agar tidak butuh locale sistem. Hasil prediksi tidak berubah.
model.steps[0][1].lowercase = False
onx = convert_sklearn(model, initial_types=[("teks", StringTensorType([None, 1]))],
                      options={id(model.steps[-1][1]): {"zipmap": False}})
open("model_sentimen.onnx", "wb").write(onx.SerializeToString())

df = pd.read_csv(sys.argv[1]); te = df[df.bagian == "test"]
sess = ort.InferenceSession("model_sentimen.onnx", providers=["CPUExecutionProvider"])
X = te.teks.map(bersihkan).values.astype(object).reshape(-1, 1)
lab, prob = sess.run(None, {"teks": X})
p_skl = model.predict_proba(te.teks)
print("Label sama      :", f"{(lab == model.predict(te.teks)).mean():.4%}")
print("Selisih prob maks:", f"{np.abs(prob - p_skl).max():.2e}")
print("Ukuran joblib   :", round(os.path.getsize("model_sentimen.joblib") / 1e6, 2), "MB")
print("Ukuran ONNX     :", round(os.path.getsize("model_sentimen.onnx") / 1e6, 2), "MB")
