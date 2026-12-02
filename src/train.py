"""Pelatihan model & eksperimen penanganan imbalanced data (PRD bagian 7-8).

Desain eksperimen (terstruktur, tidak membabi buta - PRD bagian 8.3):
    * Vectorization : BoW (CountVectorizer) - satu-satunya representasi
                      fitur, sesuai metodologi jurnal referensi.
    * Imbalance     : 5 metode (baseline, class_weight, undersampling,
                      oversampling, SMOTE) dibandingkan pada BoW
                      (4 algoritma x 5 metode = 20 run).
                      Total 20 konfigurasi.

    Sumbu perbandingan utama laporan: SEBELUM (baseline) vs SESUDAH
    penanganan imbalance.

Pencegahan data leakage (PRD bagian 8.4):
    1. Split stratified 80:20 dilakukan SEBELUM segala hal yang mempelajari data.
    2. Vectorizer hanya di-FIT pada data training internal.
    3. Resampling hanya dilakukan pada data training internal.
    4. Validation set SELALU memakai distribusi asli.

Catatan algoritma SVC (PRD bagian 7.4):
    SVC berkernel RBF tidak realistis untuk matriks teks sparse berukuran
    ~23.500 x 10.000 (matriks kernel O(n^2) -> ribuan GB & waktu Training
    berhari-hari). Oleh karena itu digunakan SVC berkernel LINEAR
    (SVC(kernel='linear')), sesuai praktik standar linear-SVM untuk teks
    berdimensi tinggi. Keputusan ini didokumentasikan di model_metadata.json.

Hasil:
    models/results.csv            - metrik seluruh konfigurasi
    models/preds/*.npy            - prediksi validation per konfigurasi
    models/train_metadata.json    - metadata pembagian data & konfigurasi

Cara menjalankan (dari folder sentiment-analysis):
    venv\\Scripts\\python -m src.train
"""
from __future__ import annotations

import json
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    precision_recall_fscore_support,
)
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

from .config import (
    MAJORITY_LABEL,
    MINORITY_LABEL,
    MODELS_DIR,
    PROCESSED_DIR,
    RANDOM_STATE,
    TEST_SIZE,
)
from .imbalance import METHODS, resample
from .preprocessing import preprocess_series
from .vectorization import build_vectorizer, vectorizer_info

ALGORITHMS = ["logreg", "rf", "dt", "svc"]

ALGO_LABEL = {
    "logreg": "Logistic Regression",
    "rf": "Random Forest",
    "dt": "Decision Tree",
    "svc": "SVC (linear kernel)",
}

PRED_DIR = MODELS_DIR / "preds"


# ---------------------------------------------------------------------------
# Model (PRD bagian 7)
# ---------------------------------------------------------------------------
def get_model(name: str, use_class_weight: bool):
    """Membuat instance model. class_weight='balanced' (PRD bagian 8.2.B)."""
    cw = "balanced" if use_class_weight else None
    if name == "logreg":
        return LogisticRegression(
            max_iter=2000, class_weight=cw, random_state=RANDOM_STATE
        )
    if name == "rf":
        return RandomForestClassifier(
            n_estimators=200, n_jobs=-1, class_weight=cw, random_state=RANDOM_STATE
        )
    if name == "dt":
        return DecisionTreeClassifier(class_weight=cw, random_state=RANDOM_STATE)
    if name == "svc":
        # Kernel linear: lihat catatan modul di atas.
        return SVC(
            kernel="linear", class_weight=cw, cache_size=2048,
            random_state=RANDOM_STATE,
        )
    raise ValueError(f"Algoritma tidak dikenal: {name!r}")


def get_model_params(model) -> dict:
    """Parameter penting model untuk dicatat (PRD bagian 7.5)."""
    keys = [
        "max_iter", "n_estimators", "kernel", "class_weight",
        "c", "criterion", "max_depth", "min_samples_split",
    ]
    return {k: v for k, v in model.get_params().items() if k in keys}


# ---------------------------------------------------------------------------
# Metrik (PRD bagian 9)
# ---------------------------------------------------------------------------
def compute_metrics(y_true, y_pred) -> dict:
    """Accuracy, precision/recall/F1 per kelas, macro & weighted F1, confusion matrix."""
    acc = accuracy_score(y_true, y_pred)
    p, r, f, support = precision_recall_fscore_support(
        y_true, y_pred, labels=[MAJORITY_LABEL, MINORITY_LABEL], zero_division=0
    )
    cm = confusion_matrix(y_true, y_pred, labels=[MAJORITY_LABEL, MINORITY_LABEL])
    return {
        "accuracy": round(float(acc), 4),
        "precision_0": round(float(p[0]), 4),
        "recall_0": round(float(r[0]), 4),
        "f1_0": round(float(f[0]), 4),
        "precision_1": round(float(p[1]), 4),
        "recall_1": round(float(r[1]), 4),
        "f1_1": round(float(f[1]), 4),
        "macro_f1": round(float(f.mean()), 4),
        "weighted_f1": round(float((f * np.array(support)).sum() / sum(support)), 4),
        "tn": int(cm[0, 0]), "fp": int(cm[0, 1]),
        "fn": int(cm[1, 0]), "tp": int(cm[1, 1]),
    }


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------
def load_preprocessed(force: bool = False) -> pd.DataFrame:
    """Memuat data training bersih + hasil preprocessing (di-cache).

    Kolom: id, label, tweet (asli), clean_text (hasil preprocessing).
    """
    cache = PROCESSED_DIR / "train_preprocessed.csv"
    if cache.exists() and not force:
        return pd.read_csv(cache, encoding="utf-8").fillna("")

    print("[..] Memuat dataset processed ...")
    df = pd.read_csv(PROCESSED_DIR / "train_clean.csv", encoding="utf-8").fillna("")
    print(f"[..] Preprocessing {len(df):,} teks (NLTK) ...")
    t0 = time.time()
    df["clean_text"] = preprocess_series(df["tweet"])
    kosong = (df["clean_text"] == "").sum()
    print(f"[..] Preprocessing selesai dalam {time.time() - t0:.1f} detik "
          f"({kosong} teks menjadi kosong setelah dibersihkan)")
    df.to_csv(cache, index=False, encoding="utf-8")
    return df


# ---------------------------------------------------------------------------
# Eksperimen utama
# ---------------------------------------------------------------------------
def run_experiments() -> pd.DataFrame:
    PRED_DIR.mkdir(parents=True, exist_ok=True)

    df = load_preprocessed()
    # Teks kosong setelah preprocessing: ganti dengan token pengaman
    df.loc[df["clean_text"] == "", "clean_text"] = "empty"

    X_text = df["clean_text"].tolist()
    y = df["label"].to_numpy()

    # --- Split stratified 80:20 SEBELUM vectorizer/resampling (PRD 8.4) ---
    X_tr, X_val, y_tr, y_val = train_test_split(
        X_text, y, test_size=TEST_SIZE, stratify=y, random_state=RANDOM_STATE
    )
    print(f"[OK] Split stratified: train {len(y_tr):,} | validation {len(y_val):,}")
    print(f"     distribusi train : {dict(zip(*np.unique(y_tr, return_counts=True)))}")
    print(f"     distribusi valid : {dict(zip(*np.unique(y_val, return_counts=True)))}")

    np.save(PRED_DIR / "y_val.npy", y_val)

    results: list[dict] = []
    results_path = MODELS_DIR / "results.csv"
    vec_infos: dict[str, dict] = {}
    total = 0

    # Vectorizer HANYA di-fit pada data training internal
    vec = build_vectorizer("bow")
    X_tr_vec = vec.fit_transform(X_tr)
    X_val_vec = vec.transform(X_val)
    vec_infos["bow"] = vectorizer_info(vec, "bow")
    print(f"\n=== Vectorizer BOW | fitur: {X_tr_vec.shape[1]:,} ===")

    for algo in ALGORITHMS:
        for method in METHODS:
            total += 1

            # Resampling HANYA pada data training internal
            X_res, y_res, info = resample(X_tr_vec, y_tr, method)
            model = get_model(
                algo, use_class_weight=(method == "class_weight")
            )

            t0 = time.time()
            model.fit(X_res, y_res)
            train_time = time.time() - t0

            y_pred = model.predict(X_val_vec)
            metrics = compute_metrics(y_val, y_pred)

            np.save(PRED_DIR / f"bow_{algo}_{method}.npy", y_pred)

            row = {
                "run": total,
                "vectorizer": "bow",
                "vocabulary_size": vec_infos["bow"]["vocabulary_size"],
                "algorithm": algo,
                "algorithm_label": ALGO_LABEL[algo],
                "method": method,
                "n_train_before_resample": info["jumlah_awal"],
                "n_train_after_resample": info["jumlah_akhir"],
                "class_0_train": info["distribusi_akhir"].get(0, 0),
                "class_1_train": info["distribusi_akhir"].get(1, 0),
                "train_time_sec": round(train_time, 2),
                **metrics,
            }
            results.append(row)
            # Persistensi inkremental agar progres aman jika terputus
            pd.DataFrame(results).to_csv(results_path, index=False, encoding="utf-8")

            print(
                f"[{total:2d}/20] {algo:6s} | {method:13s} | "
                f"acc {metrics['accuracy']:.4f} | macroF1 {metrics['macro_f1']:.4f} | "
                f"recall-1 {metrics['recall_1']:.4f} | {train_time:6.1f}s"
            )

    # Metadata eksperimen
    meta = {
    "timestamp": datetime.now().isoformat(timespec="seconds"),
        "jumlah_konfigurasi": total,
        "split": {
            "metode": "stratified train_test_split",
            "test_size": TEST_SIZE,
            "random_state": RANDOM_STATE,
            "n_train": len(y_tr),
            "n_validation": len(y_val),
        },
        "vectorizer_info": vec_infos,
        "algoritma": ALGO_LABEL,
        "metode_imbalance": METHODS,
        "catatan_svc": (
            "SVC berkernel linear dipakai karena SVC RBF tidak realistis pada "
            "matriks teks sparse ~23.5k x 10k (butuh ribuan GB memori matriks kernel)."
        ),
        "pencegahan_leakage": [
            "split sebelum resampling",
            "resampling hanya pada data training internal",
            "vectorizer hanya di-fit pada data training internal",
            "validation set selalu distribusi asli",
        ],
        "versi": {
            "python_sklearn": sklearn.__version__,
            "pandas": pd.__version__,
            "numpy": np.__version__,
        },
    }
    (MODELS_DIR / "train_metadata.json").write_text(
        json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    print(f"\n[OK] {total} konfigurasi selesai -> {results_path}")
    return pd.DataFrame(results)


if __name__ == "__main__":
    run_experiments()
