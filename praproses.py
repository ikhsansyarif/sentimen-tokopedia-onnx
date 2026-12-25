"""Praproses teks, dipakai bersama oleh web dan desktop agar hasilnya konsisten."""
import re

def bersihkan(teks):
    teks = str(teks).lower()
    teks = re.sub(r"https?://\S+", " ", teks)
    teks = re.sub(r"[^a-z\s]", " ", teks)
    teks = re.sub(r"(.)\1{2,}", r"\1", teks)
    # Buang kata 1 huruf. Scikit-learn mengabaikannya, tokenizer ONNX tidak,
    # jadi dibuang di sini supaya hasil keduanya identik.
    return " ".join(t for t in teks.split() if len(t) > 1)
