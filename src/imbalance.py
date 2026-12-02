"""Teknik penanganan imbalanced data (PRD bagian 8).

Metode yang dibandingkan:
    A. baseline       - tanpa resampling (distribusi asli)
    B. class_weight   - pembobotan kelas 'balanced' (bukan resampling)
    C. undersampling  - RandomUnderSampler (imbalanced-learn)
    D. oversampling   - RandomOverSampler (imbalanced-learn)
    E. smote          - SMOTE (imbalanced-learn)

Aturan PRD bagian 8.4 (pencegahan data leakage):
    * Resampling HANYA dilakukan pada data training internal
      (setelah train/validation split).
    * Validation set SELALU memakai distribusi aslinya.

Catatan teknis tentang SMOTE pada data teks (PRD bagian 8.2):
    Data BoW bersifat sparse berdimensi tinggi sehingga asumsi jarak
    tetangga yang dipakai SMOTE kurang representatif. Eksperimen SMOTE tetap
    dijalankan agar hasilnya dapat dibandingkan secara jujur, namun tidak
    diasumsikan akan lebih baik.

Cara menjalankan demo (dari folder sentiment-analysis):
    venv\\Scripts\\python -m src.imbalance
"""
from __future__ import annotations

import numpy as np
from imblearn.over_sampling import RandomOverSampler, SMOTE
from imblearn.under_sampling import RandomUnderSampler

from .config import MINORITY_LABEL, RANDOM_STATE

# Urutan metode sesuai PRD bagian 8.2 (A-E)
METHODS = ["baseline", "class_weight", "undersampling", "oversampling", "smote"]

METHOD_LABEL = {
    "baseline": "A. Baseline (tanpa resampling)",
    "class_weight": "B. Class Weight (balanced)",
    "undersampling": "C. Random Undersampling",
    "oversampling": "D. Random Oversampling",
    "smote": "E. SMOTE",
}


def get_sampler(method: str):
    """Mengembalikan sampler imbalanced-learn untuk metode resampling."""
    if method == "undersampling":
        return RandomUnderSampler(random_state=RANDOM_STATE)
    if method == "oversampling":
        return RandomOverSampler(random_state=RANDOM_STATE)
    if method == "smote":
        # k_neighbors kecil & eksplisit agar stabil pada data sparse
        return SMOTE(random_state=RANDOM_STATE, k_neighbors=5)
    return None  # baseline & class_weight tidak melakukan resampling


def resample(X, y, method: str):
    """Melakukan resampling pada data training.

    Mengembalikan (X_res, y_res, info). Untuk 'baseline'/'class_weight'
    data dikembalikan apa adanya dengan distribusi asli.
    """
    dist_awal = dict(zip(*np.unique(y, return_counts=True)))
    sampler = get_sampler(method)
    if sampler is None:
        X_res, y_res = X, y
    else:
        X_res, y_res = sampler.fit_resample(X, y)
    dist_akhir = dict(zip(*np.unique(y_res, return_counts=True)))
    info = {
        "metode": method,
        "jumlah_awal": int(len(y)),
        "jumlah_akhir": int(len(y_res)),
        "distribusi_awal": {int(k): int(v) for k, v in dist_awal.items()},
        "distribusi_akhir": {int(k): int(v) for k, v in dist_akhir.items()},
    }
    return X_res, y_res, info


if __name__ == "__main__":
    # Demo kecil: 40 mayoritas vs 8 minoritas
    rng = np.random.RandomState(0)
    X = rng.rand(48, 5)
    y = np.array([0] * 40 + [MINORITY_LABEL] * 8)
    for metode in METHODS:
        Xr, yr, info = resample(X, y, metode)
        print(f"{metode:14s} -> {info['jumlah_awal']} menjadi {info['jumlah_akhir']} | "
              f"distribusi akhir {info['distribusi_akhir']}")
