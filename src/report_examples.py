"""Ekstrak contoh aktual untuk laporan: before/after preprocessing & representasi BoW."""
from __future__ import annotations

import sys

import joblib
import pandas as pd

from .config import MODELS_DIR, PROCESSED_DIR
from .preprocessing import preprocess_text


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    df = pd.read_csv(PROCESSED_DIR / "train_clean.csv", encoding="utf-8").fillna("")
    print(f"dataset: {len(df):,} baris\n")

    # --- contoh preprocessing: cari kasus URL, mention, hashtag, angka, RT ---
    pola = [
        ("URL", "http", (40, 130)),
        ("mention", "@user", (40, 120)),
        ("hashtag", "#", (40, 120)),
        ("angka", " 1", (40, 120)),
        ("RT", "RT @", (30, 120)),
        ("tanda baca", "...", (30, 120)),
    ]
    print("=" * 78)
    print("CONTOH PREPROCESSING (tweet aktual dari dataset)")
    print("=" * 78)
    for nama, p, panjang in pola:
        kandidat = df[df["tweet"].str.contains(p, case=False, regex=False, na=False)]
        kandidat = kandidat[kandidat["tweet"].str.len().between(*panjang)]
        if len(kandidat) == 0:
            print(f"\n[{nama}] TIDAK ADA KANDIDAT")
            continue
        tweet = kandidat.iloc[0]["tweet"]
        print(f"\n[{nama}]")
        print(f"SEBELUM : {tweet}")
        print(f"SESUDAH : {preprocess_text(tweet)}")

    # --- representasi BoW aktual ---
    print()
    print("=" * 78)
    print("CONTOH REPRESENTASI BoW (vectorizer.pkl + best_model.pkl)")
    print("=" * 78)
    vec = joblib.load(MODELS_DIR / "vectorizer.pkl")
    print(f"vocab size: {len(vec.vocabulary_):,}")

    # tweet label 1 aktual yang mengandung kata kunci
    hate = df[(df["label"] == 1) & (df["tweet"].str.len().between(50, 90))]
    tweet = hate.iloc[3]["tweet"]
    bersih = preprocess_text(tweet)
    X = vec.transform([bersih])
    fitur = X.toarray()[0]
    nonzero = [(i, fitur[i]) for i in range(len(fitur)) if fitur[i] > 0]
    nonzero.sort(key=lambda t: -t[1])
    print(f"\ntweet   : {tweet}")
    print(f"bersih  : {bersih}")
    print(f"jumlah fitur non-nol: {len(nonzero)} dari {len(fitur):,}")
    print("fitur (indeks -> jumlah kemunculan):")
    inv = {v: k for k, v in vec.vocabulary_.items()}
    for i, c in nonzero[:12]:
        print(f"  [{i:>5}] {inv[i]:15s} = {int(c)}")

    # dimensi matriks pada eksperimen (split internal)
    print()
    print("=" * 78)
    print("DIMENSI PADA EKSPERIMEN (dari train_metadata.json)")
    print("=" * 78)
    print("train 23.536 x 9.563 | validation 5.884 x 9.563 (fit pada train saja)")
    print("model akhir di-fit ulang pada 29.420 data -> vocab 10.000")


if __name__ == "__main__":
    main()
