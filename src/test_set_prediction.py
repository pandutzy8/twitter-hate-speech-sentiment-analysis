"""Prediksi testing set (testing_tweet.csv) + visualisasi distribusi sentimen.

PRD bagian 4.3: testing dataset Kaggle TANPA label dipakai untuk
"visualisasi distribusi sentimen dan demonstrasi sistem" — bukan untuk
menghitung accuracy/precision/recall/F1 (labelnya tidak ada).

Hasil:
    1. models/test_predictions.csv  - id, tweet, label, label_name, probability
    2. static/images/test_set_sentiment_dist.png - grafik distribusi hasil

Cara menjalankan (dari folder sentiment-analysis):
    venv\\Scripts\\python -m src.test_set_prediction
"""
from __future__ import annotations

import sys
import time

import joblib
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from .config import IMAGES_DIR, LABEL_MAP, MODELS_DIR, PROCESSED_DIR
from .preprocessing import preprocess_series

TEST_PRED_PATH = MODELS_DIR / "test_predictions.csv"


def load_test_processed() -> pd.DataFrame:
    """Memuat test_clean.csv lalu meng-preprocessing-nya (cache hasil)."""
    cache = PROCESSED_DIR / "test_preprocessed.csv"
    if cache.exists():
        return pd.read_csv(cache, encoding="utf-8").fillna("")

    df = pd.read_csv(PROCESSED_DIR / "test_clean.csv", encoding="utf-8").fillna("")
    print(f"[..] Preprocessing {len(df):,} tweet testing (NLTK) ...")
    t0 = time.time()
    df["clean_text"] = preprocess_series(df["tweet"])
    # teks kosong -> representasi aman "empty" (konsisten dengan training)
    df.loc[df["clean_text"] == "", "clean_text"] = "empty"
    print(f"[OK] Selesai dalam {time.time() - t0:.1f} s")
    df.to_csv(cache, index=False, encoding="utf-8")
    return df


def prediksi_testing_set() -> pd.DataFrame:
    """Memprediksi seluruh testing set dengan model terbaik."""
    model = joblib.load(MODELS_DIR / "best_model.pkl")
    vectorizer = joblib.load(MODELS_DIR / "vectorizer.pkl")

    df = load_test_processed()
    print(f"[..] Memprediksi {len(df):,} tweet ...")

    X = vectorizer.transform(df["clean_text"].tolist())
    pred = model.predict(X)

    # Probability asli saja - SVC tanpa probability terkalibrasi -> NaN
    proba = np.full(len(df), np.nan)
    if hasattr(model, "predict_proba"):
        raw = model.predict_proba(X)
        classes = list(model.classes_)
        proba = raw[:, classes.index(1)]  # prob kelas minoritas

    df["label"] = pred.astype(int)
    df["label_name"] = df["label"].map(LABEL_MAP)
    df["probability_hate"] = proba

    out = df[["id", "tweet", "label", "label_name", "probability_hate"]]
    out.to_csv(TEST_PRED_PATH, index=False, encoding="utf-8")
    print(f"[OK] Hasil tersimpan: {TEST_PRED_PATH}")
    return out


def plot_distribusi_test(result: pd.DataFrame) -> str:
    """Grafik distribusi sentimen hasil prediksi testing set (PRD 4.3)."""
    sns.set_style("whitegrid")
    counts = result["label"].value_counts().sort_index()
    total = counts.sum()
    palette = {0: "#4c72b0", 1: "#c44e52"}

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))

    names = [LABEL_MAP[i] for i in counts.index]
    bars = sns.barplot(
        x=names, y=counts.values, hue=names,
        palette={n: palette[i] for n, i in zip(names, counts.index)},
        ax=axes[0], legend=False,
    )
    for i, v in enumerate(counts.values):
        axes[0].text(i, v + counts.max() * 0.01,
                     f"{v:,} ({v / total * 100:.1f}%)",
                     ha="center", fontsize=11, fontweight="bold")
    axes[0].set_title("Distribusi Sentimen - Hasil Prediksi Testing Set",
                      fontsize=13, fontweight="bold")
    axes[0].set_xlabel("Kategori")
    axes[0].set_ylabel("Jumlah Tweet")
    axes[0].set_ylim(0, counts.max() * 1.15)

    axes[1].pie(
        counts.values, labels=names,
        colors=[palette[i] for i in counts.index],
        autopct="%1.1f%%", startangle=90,
        wedgeprops={"edgecolor": "white"},
    )
    axes[1].set_title("Proporsi Kelas", fontsize=13, fontweight="bold")

    fig.suptitle(
        f"Testing set Kaggle ({total:,} tweet tanpa label) - prediksi model "
        "terbaik (SVC linear + baseline + BoW)\n"
        "Distribusi hasil prediksi, BUKAN metrik evaluasi (label tidak tersedia)",
        fontsize=10, style="italic", y=1.03,
    )
    path = IMAGES_DIR / "test_set_sentiment_dist.png"
    fig.savefig(path, dpi=120, bbox_inches="tight")
    plt.close(fig)
    print(f"[OK] Grafik tersimpan: {path}")
    return str(path)


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    hasil = prediksi_testing_set()
    dist = hasil["label"].value_counts().sort_index()
    print("\n=== DISTRIBUSI PREDIKSI TESTING SET ===")
    for label, n in dist.items():
        print(f"  {LABEL_MAP[label]:<15}: {n:,} ({n / len(hasil) * 100:.1f}%)")
    plot_distribusi_test(hasil)


if __name__ == "__main__":
    main()
