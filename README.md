# Analisis Sentimen Ulasan Produk E-Commerce Berbahasa Indonesia

Klasifikasi ulasan produk (positif atau negatif) menggunakan **TF-IDF + Neural Network (MLP)**, dikompres ke format **ONNX**, dan dijalankan pada dua platform: **dashboard web** dan **aplikasi desktop terminal**.

Proyek UAS Kecerdasan Buatan (TIN7127), domain *Intelligent Business Process & Predictive Analytics*.

**Anggota kelompok**

| Nama | NIM |
| --- | --- |
| Ikhsan Syarif Hidayat | 24552010086 |
| Wifa Asrianin Nabila | 24552010099 |
| Vario Razan Nudhar | 24552010118 |
| Ridho Alpana | 24552010125 |
| Muhamad Miftahudin | 24552010116 |

**Dosen pengampu:** Faridi, S.Kom., M.Kom.
**Kampus:** Universitas Muhammadiyah Tangerang

## Masalah
Penjual online menerima ribuan ulasan. Membacanya satu per satu lambat, sehingga keluhan tentang kualitas barang atau pengiriman terlambat ditangani. Sistem ini mengklasifikasikan sentimen ulasan secara otomatis.

| Variabel | Isi |
| --- | --- |
| Input | Teks ulasan produk |
| Fitur | Bobot kata dan pasangan kata (TF-IDF, 10.000 fitur) |
| Target | 0 = negatif, 1 = positif |
| Output | Label dan probabilitas |

## Hasil

Data uji: 8.235 ulasan yang tidak dipakai saat training.

| Metrik | scikit-learn | ONNX |
| --- | --- | --- |
| Akurasi | 98,5% | 98,5% |
| Precision negatif | 0,493 | 0,493 |
| Recall negatif | 0,610 | 0,610 |
| F1 negatif | 0,545 | 0,545 |
| F1 positif | 0,993 | 0,993 |
| Ukuran file | 20,89 MB | **2,80 MB** |
| Latensi rata-rata | 0,759 ms | **0,117 ms** |
| Tambahan memori model | 170,2 MB | **48,0 MB** |

Konversi ke ONNX tidak mengubah hasil prediksi (label sama 100%, selisih probabilitas maksimum 1,5e-7). Hasil web dan desktop identik pada 50 ulasan uji.

Angka latensi dan memori diukur di satu laptop (ASUS TUF Gaming F15 FX507ZC4, Intel Core i5-12500H, RAM 8 GB, Windows, Python 3.11.9, hanya CPU). Jalankan `python uji_kinerja.py` untuk mengukur di perangkat Anda.

## Keterbatasan
- Ulasan negatif hanya sekitar 1,4% dari data, sehingga recall negatif masih 61%. Data latih negatif diperbanyak 20x (oversampling) untuk mengurangi ketimpangan.
- TF-IDF tidak memahami konteks, jadi sarkasme dan kalimat ambigu (misalnya "nggak jelek kok") bisa keliru.
- Ulasan netral tidak dilatihkan.

## Fitur dashboard web
Halaman: Dashboard, Sentiment Analysis (prediksi, gauge probabilitas, contoh cepat), Model Evaluation (metrik, confusion matrix), Performance & Benchmark (ONNX vs scikit-learn), System Information, dan Analysis History.

## Struktur
```text
├── bersihkan_data.py     membersihkan data dan membagi 70/15/15
├── latih_model.py        melatih TF-IDF + MLP
├── konversi_onnx.py      konversi ke ONNX dan verifikasi
├── praproses.py          praproses teks (dipakai bersama)
├── inferensi.py          inti prediksi ONNX (dipakai bersama)
├── app_web.py            dashboard web multi-halaman (Streamlit + Plotly)
├── app_desktop.py        aplikasi desktop terminal
├── uji_kinerja.py        pengujian model, latensi, RAM, konsistensi, pembuat grafik benchmark
├── model_sentimen.onnx   model yang dipakai aplikasi
└── requirements.txt
```

## Cara menjalankan
```bash
pip install -r requirements.txt

# aplikasi
python app_desktop.py
python -m streamlit run app_web.py

# mengulang dari awal (butuh dataset dari Kaggle, lihat bagian Dataset)
python bersihkan_data.py tokopedia_product_reviews_2025.csv
python latih_model.py data_bersih.csv
python konversi_onnx.py data_bersih.csv
python uji_kinerja.py
```

## Dataset
Tokopedia Product Reviews 2025, Salman Abdurrahman, Kaggle (lisensi MIT):
https://www.kaggle.com/datasets/salmanabdu/tokopedia-product-reviews-2025

File data mentah tidak disertakan di repositori ini. Unduh dari tautan di atas.
