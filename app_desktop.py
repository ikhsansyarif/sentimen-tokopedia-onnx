"""Aplikasi desktop terminal. Jalankan: python app_desktop.py  (atau: python app_desktop.py "teks ulasan")"""
import sys
from inferensi import prediksi

def tampil(teks):
    if not teks.strip():
        print("Ulasan kosong.\n"); return
    label, yakin, p_pos, ms = prediksi(teks)
    print(f"\nHasil     : {label.upper()}")
    print(f"Keyakinan : {yakin:.1%}")
    print(f"P(positif): {p_pos:.4f}")
    print(f"Waktu     : {ms:.1f} ms\n")

if len(sys.argv) > 1:
    tampil(" ".join(sys.argv[1:]))
else:
    print("=== ANALISIS SENTIMEN ULASAN PRODUK ===\nKetik ulasan, atau 'keluar' untuk berhenti.")
    while True:
        try: teks = input("Ulasan: ")
        except (EOFError, KeyboardInterrupt): break
        if teks.strip().lower() in ("keluar", "exit", "q"): break
        tampil(teks)
