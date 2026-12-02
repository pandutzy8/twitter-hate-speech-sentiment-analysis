"""Ekstraksi angka pendukung untuk penyusunan laporan (sekali jalan).

Output dicetak ke stdout agar dapat dikutip langsung di Laporan.docx.
Semua angka berasal dari file aktual proyek - tanpa training ulang.
"""
from __future__ import annotations

import sys

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix

from .config import MODELS_DIR, PROCESSED_DIR, RANDOM_STATE, TEST_SIZE
from .train import ALGO_LABEL, load_preprocessed

PRED_DIR = MODELS_DIR / "preds"


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    df = load_preprocessed()
    df.loc[df["clean_text"] == "", "clean_text"] = "empty"
    y = df["label"].to_numpy()

    # split identik dengan training
    _, _, y_tr, y_val = train_test_split(
        df["clean_text"].tolist(), y, test_size=TEST_SIZE,
        stratify=y, random_state=RANDOM_STATE,
    )

    print("=" * 70)
    print("A. SPLITS")
    print("=" * 70)
    print(f"train      : {len(y_tr):,}  dist {dict(zip(*np.unique(y_tr, return_counts=True)))}")
    print(f"validation : {len(y_val):,}  dist {dict(zip(*np.unique(y_val, return_counts=True)))}")

    # konsistensi y_val tersimpan
    y_val_simpan = np.load(PRED_DIR / "y_val.npy")
    print(f"y_val tersimpan identik: {np.array_equal(y_val, y_val_simpan)}")

    print()
    print("=" * 70)
    print("B. EDA")
    print("=" * 70)
    print(f"panjang tweet (karakter)  : mean {df['tweet'].str.len().mean():.1f}, "
          f"median {df['tweet'].str.len().median():.0f}, "
          f"min {df['tweet'].str.len().min()}, max {df['tweet'].str.len().max()}")
    print(f"jumlah kata sebelum       : mean {df['tweet'].str.split().str.len().mean():.1f}, "
          f"median {df['tweet'].str.split().str.len().median():.0f}")
    print(f"jumlah kata sesudah       : mean {df['clean_text'].str.split().str.len().mean():.1f}, "
          f"median {df['clean_text'].str.split().str.len().median():.0f}")
    print(f"teks kosong setelah prep  : {(df['clean_text'] == 'empty').sum()}")

    for label in (0, 1):
        teks = " ".join(df.loc[df["label"] == label, "clean_text"])
        vc = pd.Series(teks.split()).value_counts().head(15)
        print(f"top-15 kelas {label}: {dict(vc)}")

    print()
    print("=" * 70)
    print("C. VOCABULARY / BoW")
    print("=" * 70)
    import joblib
    vec = joblib.load(MODELS_DIR / "vectorizer.pkl")
    print(f"vocab size : {len(vec.vocabulary_):,}")
    print(f"max_features {vec.max_features}, min_df {vec.min_df}")
    fitur = sorted(vec.vocabulary_.items(), key=lambda kv: kv[1])[:20]
    print(f"20 fitur pertama (urut index): {[f for f, _ in fitur]}")
    print(f"contoh kata 'hate' index: {vec.vocabulary_.get('hate')}")
    print(f"contoh kata 'love' index: {vec.vocabulary_.get('love')}")

    print()
    print("=" * 70)
    print("D. CONTOH SALAH KLASIFIKASI (model terbaik: svc baseline)")
    print("=" * 70)
    # rekonstruksi index validation secara identik
    idx = np.arange(len(df))
    _, idx_val = train_test_split(idx, test_size=TEST_SIZE, stratify=y,
                                  random_state=RANDOM_STATE)
    data_val = df.iloc[idx_val].reset_index(drop=True)
    y_pred = np.load(PRED_DIR / "bow_svc_baseline.npy")
    assert np.array_equal(data_val["label"].to_numpy(), y_val), "index tidak cocok"

    salah_fn = data_val[(y_val == 1) & (y_pred == 0)]
    salah_fp = data_val[(y_val == 0) & (y_pred == 1)]
    print(f"FN (hate terlewat) : {len(salah_fn)}")
    for t in salah_fn["tweet"].head(8):
        print(f"  - {str(t)[:150]}")
    print(f"FP (non-hate tertuduh): {len(salah_fp)}")
    for t in salah_fp["tweet"].head(8):
        print(f"  - {str(t)[:150]}")

    print()
    print("=" * 70)
    print("E. CLASSIFICATION REPORT (svc baseline, validation)")
    print("=" * 70)
    print(classification_report(y_val, y_pred, target_names=["Non-Hate", "Hate/Offensive"],
                                digits=4, zero_division=0))

    # metrik per model baseline untuk tabel BAB IV
    print("=" * 70)
    print("F. RINGKASAN BASELINE PER MODEL (dari results.csv)")
    print("=" * 70)
    res = pd.read_csv(MODELS_DIR / "results.csv")
    base = res[res["method"] == "baseline"]
    for _, r in base.iterrows():
        print(f"{r['algorithm_label']:24s} acc {r['accuracy']:.4f} "
              f"p1 {r['precision_1']:.4f} r1 {r['recall_1']:.4f} "
              f"f1_1 {r['f1_1']:.4f} macroF1 {r['macro_f1']:.4f} "
              f"weighted {r['weighted_f1']:.4f} time {r['train_time_sec']:.1f}s "
              f"CM tn{r['tn']} fp{r['fp']} fn{r['fn']} tp{r['tp']}")


if __name__ == "__main__":
    main()
