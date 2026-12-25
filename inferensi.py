"""Inti prediksi: dipakai bersama oleh web dan desktop (satu model ONNX, satu praproses)."""
import os, time
import numpy as np, onnxruntime as ort
from praproses import bersihkan

_DIR = os.path.dirname(os.path.abspath(__file__))
_sesi = ort.InferenceSession(os.path.join(_DIR, "model_sentimen.onnx"), providers=["CPUExecutionProvider"])

def prediksi(ulasan):
    """Mengembalikan (label, keyakinan 0-1, probabilitas_positif, waktu_ms)."""
    mulai = time.perf_counter()
    x = np.array([[bersihkan(ulasan)]], dtype=object)
    _, prob = _sesi.run(None, {"teks": x})
    ms = (time.perf_counter() - mulai) * 1000
    p_pos = float(prob[0][1])
    label = "Positif" if p_pos >= 0.5 else "Negatif"
    return label, max(p_pos, 1 - p_pos), p_pos, ms
