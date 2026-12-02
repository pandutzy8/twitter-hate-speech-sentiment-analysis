# Analisis Sentimen Media Sosial dengan Machine Learning
### Penanganan Imbalanced Data — Fase 0–6 (Pipeline ML) SELESAI

Implementasi PRD *Social Media Sentiment Analysis Using Machine Learning with
Imbalanced Data Handling* — dataset Twitter, empat algoritma klasik, lima
metode penanganan imbalance, dengan **Bag of Words (BoW) sebagai satu-satunya
representasi fitur** sesuai metodologi jurnal referensi.

Sumbu eksperimen praktikum: **SEBELUM (baseline) vs SESUDAH penanganan
imbalanced data** — dibandingkan terhadap hasil yang dilaporkan jurnal.

---

## ⚠️ Catatan Penting: Pemetaan Label

Dataset ini adalah klasifikasi **hate-speech**, bukan positif/negatif murni:

| Label | Arti |
|---:|---|
| `0` | **Non-Hate** — tweet normal tanpa unsur kebencian |
| `1` | **Hate/Offensive** — tweet mengandung unsur rasis, seksis, atau serangan personal |

Pemetaan divalidasi via dokumentasi sumber dataset + inspeksi contoh aktual
(rincian: `reports/data_validation.md`). Konsekuensinya: tweet negatif biasa
(mis. *"I hate this service"*) **bukan** berarti label 1.

**Kondisi khusus file dataset:** file mentah hanya berisi 31.950 baris
(paper: 31.962) karena pernah disimpan ulang lewat Excel — 12 baris hilang
permanen, pemisah kolom jadi `;`, ada ~34 kolom kosong, emoji rusak
(double-encode), 1 tweet kosong, dan 3.202 duplikasi konten (4 di antaranya
berlabel bertentangan). Semua sudah dibersihkan & didokumentasikan.

---

## Perbandingan dengan Jurnal Referensi

Jurnal melaporkan akurasi pada validasi dengan Bag of Words + 4 algoritma.
Praktikum ini mereproduksi kondisi *baseline* (tanpa penanganan imbalance)
pada pipeline yang sama:

| Algoritma | Akurasi Jurnal | Akurasi Praktikum (baseline, BoW) |
|---|---:|---:|
| Random Forest | 95% | 0,9570 |
| Support Vector Classifier | 95% | 0,9556 |
| Logistic Regression | 94% | 0,9550 |
| Decision Tree | 93% | 0,9368 |

Selisihnya kecil (≤ 0,7 poin), sehingga pipeline praktikum dianggap **setara
dengan jurnal**. Setara di sini hanya berlaku pada *accuracy* — dan memang
di situlah letak masalahnya: pada data imbal 13:1, accuracy tinggi tidak
menjamin kelas minoritas dikenali. Eksperimen imbalance di bawah adalah
jawaban atas masalah tersebut.

---

## Hasil Ringkas Eksperimen (20 konfigurasi)

**Model terbaik: SVC (linear kernel) + Baseline + BoW**

| Metrik (validasi stratified 80:20) | Nilai |
|---|---:|
| Accuracy | 0,9556 |
| Macro F1 | **0,7938** |
| Recall kelas minoritas (Hate/Offensive) | 0,5164 |
| Precision kelas minoritas | 0,7482 |
| Weighted F1 | 0,9518 |
| Confusion matrix | TN=5418, FP=69, FN=192, TP=205 |

Temuan utama:

- **Baseline mengelabui dengan accuracy tinggi** — Random Forest baseline
  accuracy 0,9570 tetapi recall kelas 1 hanya 0,4962 (kelas minoritas hampir
  separuhnya luput). Inilah bahaya accuracy pada data imbalanced (PRD §9.6).
- **Oversampling menaikkan macro F1 & recall kelas minoritas** — mis.
  Logistic Regression: recall-1 0,4207 → 0,7078 dengan oversampling.
- **Undersampling memperbaiki recall tetapi menurunkan precision** karena
  banyak data mayoritas dibuang (mis. LogReg undersampling: recall-1 0,8388
  dengan precision-1 hanya 0,2995).
- **SMOTE tidak serta-merta lebih baik** — hasilnya sebanding dengan, bahkan
  kerap di bawah, oversampling acak. Sesuai kehati-hatian PRD §8.2 karena
  matriks BoW sparse berdimensi tinggi.
- **Tidak ada satu metode yang menang di semua algoritma** — keputusan
  pemilihan model harus memakai macro F1 + recall kelas minoritas, bukan
  accuracy.

Tabel perbandingan lengkap (20 baris): `reports/model_comparison.md`.
Grafik: `static/images/model_comparison.png`, `confusion_matrix_best.png`.

---

## Struktur Proyek

```
sentiment-analysis/
├── dataset/
│   ├── raw/                 # file CSV mentah (jangan diedit)
│   └── processed/           # train_clean.csv, test_clean.csv, cache preprocessing
├── notebooks/
│   └── exploration.ipynb    # notebook eksplorasi (EDA, preprocessing, ringkasan)
├── models/
│   ├── best_model.pkl       # model terbaik (SVC linear + baseline)
│   ├── vectorizer.pkl       # BoW (CountVectorizer) yang di-fit pada data training
│   ├── model_metadata.json  # metrik, pemetaan label, parameter, versi
│   ├── results.csv          # metrik 20 konfigurasi eksperimen
│   ├── train_metadata.json  # metadata split & konfigurasi training
│   └── preds/               # prediksi validation per konfigurasi
├── src/
│   ├── config.py            # path, random_state, pemetaan label
│   ├── data_loader.py       # pemuatan + validasi + pembersihan dataset (§4)
│   ├── preprocessing.py     # case folding → cleaning → tokenisasi →
│   │                        #   stopword (negasi dipertahankan) → stemming (§5)
│   ├── vectorization.py     # BoW (§6)
│   ├── imbalance.py         # class weight, under/oversampling, SMOTE (§8)
│   ├── train.py             # 20 konfigurasi eksperimen (§7–8)
│   ├── evaluate.py          # metrik, tabel perbandingan, pilih & simpan
│   │                        #   model terbaik (§9)
│   ├── eda.py               # visualisasi EDA (§10)
│   └── predict.py           # prediksi dari model tersimpan (§13)
├── static/images/           # semua figur (EDA + evaluasi)
├── reports/
│   ├── data_validation.md   # laporan validasi dataset
│   ├── preprocessing_examples.md  # contoh before/after preprocessing
│   └── model_comparison.md # tabel perbandingan 20 konfigurasi
├── templates/, database/    # untuk Fase 7–9 (aplikasi web — menyusul)
├── requirements.txt
└── venv/                    # virtual environment (tidak disinkronkan)
```

---

## Cara Menjalankan

Semua perintah dijalankan dari folder `sentiment-analysis/`:

```powershell
# 0. Setup (sekali saja)
python -m venv --system-site-packages venv
venv\Scripts\python -m pip install -r requirements.txt

# 1. Validasi & pembersihan dataset            (PRD §4)
venv\Scripts\python -m src.data_loader

# 2. EDA — membuat 5 visualisasi              (PRD §10)
venv\Scripts\python -m src.eda

# 3. Demo preprocessing before/after           (PRD §5.6)
venv\Scripts\python -m src.preprocessing

# 4. Training 20 konfigurasi (~3–6 menit)      (PRD §7–8)
venv\Scripts\python -m src.train

# 5. Evaluasi + pilih & simpan model terbaik   (PRD §9)
venv\Scripts\python -m src.evaluate

# 6. Uji prediksi dari model tersimpan
venv\Scripts\python -m src.predict
```

Notebook eksplorasi: buka `notebooks/exploration.ipynb` (VS Code / Jupyter).

---

## Keputusan Desain yang Didokumentasikan

1. **SVC berkernel linear** — SVC RBF tidak realistis untuk matriks teks
   sparse ~23,5rb × 9,5rb fitur (matriks kernel O(n²) → ribuan GB). Linear
   kernel adalah praktik standar SVM untuk teks; tercatat di
   `models/model_metadata.json`.
2. **BoW sebagai satu-satunya vectorizer** — sesuai metodologi jurnal
   referensi, sehingga seluruh 5 metode imbalance dijalankan di atas satu
   representasi fitur yang sama (4 × 5 = 20 konfigurasi) dan satu-satunya
   sumbu perbandingan adalah penanganan imbalance.
3. **Anti-leakage** — split stratified sebelum resampling; vectorizer &
   resampling hanya pada data training internal; validation selalu distribusi
   asli. Tercatat di `train_metadata.json`.
4. **Confidence asli saja** — probability ditampilkan hanya jika model
   menyediakan `predict_proba` (PRD §11.3). SVC tidak memiliki probability
   terkalibrasi, sehingga field-nya `None`.
5. **Preprocessing identik** training & prediksi — satu fungsi
   `preprocess_text()` di `src/preprocessing.py`.

---

## Status Pengembangan

| Fase | Isi | Status |
|---|---|---|
| 0 | Setup proyek, venv, requirements | ✅ Selesai |
| 1 | Perbaikan & validasi dataset | ✅ Selesai |
| 2 | EDA & visualisasi | ✅ Selesai |
| 3 | Preprocessing teks | ✅ Selesai |
| 4 | Eksperimen vectorization (BoW) | ✅ Selesai |
| 5 | Training & eksperimen imbalance | ✅ Selesai |
| 6 | Evaluasi, pemilihan & serialisasi model | ✅ Selesai |
| 7–9 | Aplikasi web Flask (dashboard, prediksi, riwayat) + pengujian | ⏳ Menyusul |
