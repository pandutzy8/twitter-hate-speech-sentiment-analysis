"""Konversi teks menjadi representasi numerik (PRD bagian 6).

    6.1 Bag of Words (BoW) -> CountVectorizer

BoW satu-satunya representasi fitur pada praktikum ini - sesuai metodologi
jurnal referensi. Eksperimen sumbu-nya adalah penanganan imbalanced data
(PRD bagian 8), bukan perbandingan vectorizer.

Aturan PRD bagian 6.1 & 8.4:
    * Vectorizer hanya di-FIT pada data training internal.
    * Hasil fitur training, vocabulary, dan pengaturan dicatat.

Cara menjalankan (dari folder sentiment-analysis):
    venv\\Scripts\\python -m src.vectorization
"""
from __future__ import annotations

from sklearn.feature_extraction.text import CountVectorizer

from .config import MAX_FEATURES, MIN_DF


def build_vectorizer(method: str = "bow", max_features: int = MAX_FEATURES):
    """Membuat instance vectorizer. Vectorizer praktikum: 'bow'."""
    if method == "bow":
        return CountVectorizer(max_features=max_features, min_df=MIN_DF)
    raise ValueError(f"Metode vectorizer tidak dikenal: {method!r} (hanya 'bow')")


def vectorizer_info(vectorizer, method: str) -> dict:
    """Mencatat konfigurasi & hasil fit vectorizer (untuk laporan)."""
    return {
        "vectorizer": method,
        "max_features": vectorizer.max_features,
        "min_df": vectorizer.min_df,
        "vocabulary_size": len(vectorizer.vocabulary_),
    }


if __name__ == "__main__":
    contoh = [
        "i love this product it is very good",
        "this product is bad i hate it",
        "the product is very good and i love it",
    ]
    vec = build_vectorizer("bow")
    matriks = vec.fit_transform(contoh)
    info = vectorizer_info(vec, "bow")
    print("--- BOW ---")
    print("vocab:", list(vec.vocabulary_.keys()))
    print("shape:", matriks.shape)
    print("baris 0:", matriks[0].toarray().round(2).tolist())
    print(info)
