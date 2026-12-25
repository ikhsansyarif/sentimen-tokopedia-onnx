"""Membersihkan data ulasan Tokopedia dan membaginya 70/15/15.
Cara pakai: python bersihkan_data.py tokopedia_product_reviews_2025.csv
"""
import re, sys
import pandas as pd
from sklearn.model_selection import train_test_split

def bersihkan(teks):
    teks = str(teks).lower()
    teks = re.sub(r"https?://\S+", " ", teks)
    teks = re.sub(r"[^a-z\s]", " ", teks)          # buang angka, simbol, emoji
    teks = re.sub(r"(.)\1{2,}", r"\1", teks)       # baguuuus -> bagus
    return " ".join(teks.split())

df = pd.read_csv(sys.argv[1])
print("Data awal          :", len(df))
df = df[df.sentiment_label.isin(["positive", "negative"])]
print("Tanpa netral       :", len(df))
df = pd.DataFrame({"teks": df.review_text.map(bersihkan),
                   "label": (df.sentiment_label == "positive").astype(int)})
df = df[df.teks != ""]
print("Tanpa teks kosong  :", len(df))
# teks sama tapi label beda = membingungkan, buang semua
df = df[df.groupby("teks").label.transform("nunique") == 1]
df = df.drop_duplicates("teks")
print("Tanpa duplikat     :", len(df))

train, sisa = train_test_split(df, test_size=0.30, stratify=df.label, random_state=42)
val, test = train_test_split(sisa, test_size=0.50, stratify=sisa.label, random_state=42)
out = pd.concat([train.assign(bagian="train"), val.assign(bagian="validasi"), test.assign(bagian="test")])
out.to_csv("data_bersih.csv", index=False)
print(pd.crosstab(out.bagian, out.label.map({0: "negatif", 1: "positif"}), margins=True))
