"""Fungsi prediksi sentimen dari model tersimpan (PRD bagian 13 & 11.3).

Alur prediksi (identik dengan training):
    teks -> preprocess_text() -> vectorizer.pkl -> best_model.pkl -> label

Aturan confidence (PRD bagian 11.3):
    * Probability HANYA ditampilkan jika model benar-benar menyediakannya
      (mis. Logistic Regression / Random Forest dengan predict_proba).
    * SVC tanpa probability terkalibrasi -> field probability None
      (decision score TIDAK dipalsukan menjadi probabilitas).

Cara menjalankan demo (dari folder sentiment-analysis):
    venv\\Scripts\\python -m src.predict
"""
from __future__ import annotations

import json
import sys

import joblib
import numpy as np

from .config import LABEL_MAP, MODELS_DIR
from .preprocessing import preprocess_text

_model = None
_vectorizer = None
_metadata = None


def load_artifacts():
    """Memuat model & vectorizer sekali saat aplikasi dimulai (PRD bagian 13)."""
    global _model, _vectorizer, _metadata
    if _model is None:
        _model = joblib.load(MODELS_DIR / "best_model.pkl")
        _vectorizer = joblib.load(MODELS_DIR / "vectorizer.pkl")
        _metadata = json.loads(
            (MODELS_DIR / "model_metadata.json").read_text(encoding="utf-8")
        )
    return _model, _vectorizer, _metadata


def predict_text(text: str) -> dict:
    """Memprediksi satu teks/tweet.

    Mengembalikan dict:
        input, preprocessed, label, label_name, probability (float|None),
        model_info (dict)
    """
    model, vectorizer, metadata = load_artifacts()

    cleaned = preprocess_text(text)
    if cleaned == "":
        cleaned_vec = "empty"  # teks kosong -> representasi aman (lihat catatan train)
    else:
        cleaned_vec = cleaned

    X = vectorizer.transform([cleaned_vec])
    pred = int(model.predict(X)[0])

    # Probability asli saja - tanpa nilai palsu (PRD bagian 11.3)
    probability = None
    if hasattr(model, "predict_proba"):
        proba = model.predict_proba(X)[0]
        classes = list(model.classes_)
        probability = round(float(proba[classes.index(pred)]), 4)

    best = metadata.get("model_terbaik", {})
    return {
        "input": text,
        "preprocessed": cleaned,
        "label": pred,
        "label_name": LABEL_MAP.get(pred, str(pred)),
        "probability": probability,
        "model_info": {
            "algorithm": best.get("algorithm_label", "-"),
            "method": best.get("method", "-"),
            "vectorizer": best.get("vectorizer", "-").upper(),
        },
    }


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    contoh = [
        "I really love this product! It makes me so happy :)",
        "This is the worst service ever, I hate it. Never coming back!",
        "Just bought new shoes today #shopping",
        "You are stupid and nobody likes you",
        "",
    ]
    print("=" * 95)
    for t in contoh:
        hasil = predict_text(t)
        prob = f"{hasil['probability']:.2%}" if hasil["probability"] is not None else "n/a (model tanpa probabilitas)"
        print(f"INPUT   : {t!r}")
        print(f"PREPROC : {hasil['preprocessed']!r}")
        print(f"PREDIKSI: {hasil['label_name']} (label {hasil['label']}) | confidence: {prob}")
        print(f"MODEL   : {hasil['model_info']}")
        print("-" * 95)
