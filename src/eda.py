"""Exploratory Data Analysis (PRD bagian 10).

Visualisasi yang dihasilkan (disimpan ke static/images/):
    1. Distribusi jumlah kelas + perbandingan mayoritas/minoritas
    2. WordCloud per kelas (terpisah)
    3. Grafik frekuensi kata (top-20 per kelas)
    4. Distribusi panjang tweet ( karakter & jumlah token )

Confusion matrix dan grafik perbandingan performa algoritma dihasilkan oleh
src/evaluate.py setelah proses training selesai.

Catatan interpretasi (PRD bagian 10): frekuensi kata TIDAK selalu menunjukkan
sentimen karena konteks/kalimat tetap berpengaruh - misalnya kata "good" bisa
muncul dalam kalimat negasi.

Cara menjalankan (dari folder sentiment-analysis):
    venv\\Scripts\\python -m src.eda
"""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")  # backend non-interaktif agar aman dijalankan dari CLI

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from wordcloud import WordCloud

from .config import IMAGES_DIR, LABEL_DESC, LABEL_MAP, PROCESSED_DIR
from .train import load_preprocessed

TOP_N = 20
PALETTE = {0: "#4c72b0", 1: "#c44e52"}  # biru navy / merah


def _simpan(fig, nama: str) -> str:
    path = IMAGES_DIR / nama
    fig.savefig(path, dpi=120, bbox_inches="tight")
    plt.close(fig)
    return str(path)


def plot_distribusi_kelas(df: pd.DataFrame) -> str:
    """Visualisasi 1 & 2: distribusi dan perbandingan kelas."""
    counts = df["label"].value_counts().sort_index()
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))

    names = [LABEL_MAP[i] for i in counts.index]
    colors = [PALETTE[i] for i in counts.index]
    sns.barplot(
        x=names, y=counts.values,
        hue=names, palette=dict(zip(names, colors)), ax=axes[0], legend=False,
    )
    axes[0].set_title("Distribusi Jumlah Kelas", fontsize=13, fontweight="bold")
    axes[0].set_xlabel("Kelas")
    axes[0].set_ylabel("Jumlah Tweet")
    for i, v in enumerate(counts.values):
        axes[0].text(i, v + counts.max() * 0.01, f"{v:,} ({v/counts.sum()*100:.1f}%)",
                     ha="center", fontsize=10)

    axes[1].pie(
        counts.values, labels=[LABEL_DESC[i].split(" - ")[0] for i in counts.index],
        colors=[PALETTE[i] for i in counts.index], autopct="%1.1f%%",
        startangle=90, wedgeprops={"edgecolor": "white"},
    )
    axes[1].set_title("Perbandingan Kelas Mayoritas vs Minoritas", fontsize=13,
                      fontweight="bold")

    ratio = counts.max() / counts.min()
    fig.suptitle(
        f"Rasio ketidakseimbangan ≈ {ratio:.1f} : 1 (imbalanced data - PRD bagian 8)",
        fontsize=11, y=1.02, style="italic",
    )
    return _simpan(fig, "class_distribution.png")


def plot_wordclouds(df: pd.DataFrame) -> list[str]:
    """Visualisasi 3: WordCloud terpisah untuk setiap kelas."""
    paths = []
    for label, teks in df.groupby("label")["clean_text"]:
        wc = WordCloud(
            width=1200, height=600, background_color="white",
            colormap="Blues" if label == 0 else "Reds",
            max_words=120, collocations=False, random_state=42,
        ).generate(" ".join(teks))
        fig, ax = plt.subplots(figsize=(11, 5.5))
        ax.imshow(wc, interpolation="bilinear")
        ax.axis("off")
        ax.set_title(f"WordCloud Kelas {label} - {LABEL_DESC[label]}",
                     fontsize=13, fontweight="bold")
        paths.append(_simpan(fig, f"wordcloud_class{label}.png"))
    return paths


def plot_frekuensi_kata(df: pd.DataFrame) -> str:
    """Visualisasi 4: top-20 kata paling sering muncul per kelas."""
    fig, axes = plt.subplots(1, 2, figsize=(15, 6))
    for label, ax in zip(sorted(df["label"].unique()), axes):
        teks = " ".join(df.loc[df["label"] == label, "clean_text"])
        vc = pd.Series(teks.split()).value_counts().head(TOP_N)
        sns.barplot(
            x=vc.values, y=vc.index, color=PALETTE[label], ax=ax,
        )
        ax.set_title(f"Top {TOP_N} Kata - Kelas {label} ({LABEL_MAP[label]})",
                     fontsize=12, fontweight="bold")
        ax.set_xlabel("Frekuensi")
        ax.set_ylabel("Kata")
    fig.suptitle(
        "Frekuensi kata TIDAK selalu menunjukkan sentimen - konteks kalimat "
        "(mis. negasi) tetap berpengaruh",
        fontsize=10, style="italic", y=1.02,
    )
    return _simpan(fig, "word_frequency.png")


def plot_panjang_tweet(df: pd.DataFrame) -> str:
    """Visualisasi 5: distribusi panjang tweet (karakter & token)."""
    df = df.copy()
    df["panjang_karakter"] = df["tweet"].str.len()
    df["jumlah_token"] = df["clean_text"].str.split().str.len()

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
    for label in sorted(df["label"].unique()):
        sub = df[df["label"] == label]
        sns.kdeplot(sub["panjang_karakter"], ax=axes[0], color=PALETTE[label],
                    label=LABEL_MAP[label], fill=True, alpha=0.25, linewidth=2)
        sns.kdeplot(sub["jumlah_token"], ax=axes[1], color=PALETTE[label],
                    label=LABEL_MAP[label], fill=True, alpha=0.25, linewidth=2)
    axes[0].set_title("Distribusi Panjang Tweet (Karakter)", fontsize=12,
                      fontweight="bold")
    axes[1].set_title("Distribusi Jumlah Token Setelah Preprocessing",
                      fontsize=12, fontweight="bold")
    for ax in axes:
        ax.set_xlabel("Panjang")
        ax.legend()
    return _simpan(fig, "tweet_length.png")


def main() -> None:
    sns.set_style("whitegrid")
    df = load_preprocessed()

    print(f"[OK] Jumlah data    : {len(df):,}")
    print(f"[OK] Distribusi     : {df['label'].value_counts().sort_index().to_dict()}")

    print("[..] Membuat visualisasi ...")
    hasil = [
        plot_distribusi_kelas(df),
        *plot_wordclouds(df),
        plot_frekuensi_kata(df),
        plot_panjang_tweet(df),
    ]
    for h in hasil:
        print(f"[OK] Gambar tersimpan: {h}")


if __name__ == "__main__":
    main()
