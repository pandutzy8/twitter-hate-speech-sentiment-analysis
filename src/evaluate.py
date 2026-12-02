"""Evaluasi, pemilihan, dan serialisasi model terbaik (PRD bagian 9).

Tugas:
    1. Membaca hasil seluruh eksperimen (models/results.csv + prediksi tersimpan).
    2. Membuat tabel perbandingan (format PRD bagian 9.7) dari hasil AKTUAL.
    3. Membuat visualisasi: confusion matrix model terbaik, grafik perbandingan
       performa algoritma & metode imbalance (PRD bagian 10 butir 6-7).
    4. Memilih model terbaik berdasar MACRO F1 (dengan pertimbangan recall
       kelas minoritas) - BUKAN accuracy (PRD bagian 9.6).
    5. Melatih ulang konfigurasi terbaik pada SELURUH data training lalu
       menyerialisasikannya:
           models/best_model.pkl
           models/vectorizer.pkl
           models/model_metadata.json

Catatan: metrik validasi yang dilaporkan berasal dari eksperimen split
stratified 80:20 (data training internal). Model akhir di-fit ulang pada
seluruh data training agar memanfaatkan semua data yang berlabel.

Cara menjalankan (setelah src.train selesai):
    venv\\Scripts\\python -m src.evaluate
"""
from __future__ import annotations

import json
import time
from datetime import datetime
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import confusion_matrix

from .config import (
    IMAGES_DIR,
    LABEL_DESC,
    LABEL_MAP,
    MAJORITY_LABEL,
    MINORITY_LABEL,
    MODELS_DIR,
    PROCESSED_DIR,
    RANDOM_STATE,
    REPORTS_DIR,
)
from .imbalance import METHODS, resample
from .preprocessing import preprocess_series
from .train import ALGO_LABEL, get_model, load_preprocessed
from .vectorization import build_vectorizer

RESULTS_PATH = MODELS_DIR / "results.csv"
PRED_DIR = MODELS_DIR / "preds"


def _simpan(fig, nama: str) -> str:
    path = IMAGES_DIR / nama
    fig.savefig(path, dpi=120, bbox_inches="tight")
    plt.close(fig)
    return str(path)


# ---------------------------------------------------------------------------
# Pemilihan model terbaik
# ---------------------------------------------------------------------------
def pilih_terbaik(results: pd.DataFrame) -> pd.Series:
    """Pemilihan berdasar macro F1 -> recall kelas minoritas -> accuracy.

    PRD bagian 9.6: jangan memilih model hanya berdasarkan accuracy karena
    dataset imbalanced.
    """
    urut = results.sort_values(
        ["macro_f1", "recall_1", "accuracy"], ascending=[False, False, False]
    )
    return urut.iloc[0]


# ---------------------------------------------------------------------------
# Tabel perbandingan (PRD bagian 9.7)
# ---------------------------------------------------------------------------
def buat_tabel_perbandingan(results: pd.DataFrame) -> str:
    # Sumbu eksperimen: seluruh 5 metode imbalance per algoritma (BoW)
    utama = results
    best = pilih_terbaik(results)

    # Macro F1 baseline (tanpa penanganan) per algoritma, untuk kolom delta
    baseline = utama[utama["method"] == "baseline"].set_index("algorithm")[
        "macro_f1"
    ]

    baris = [
        "| Model | Imbalance Method | Accuracy | Precision (1) | Recall (1) | "
        "Macro F1 | Δ Macro F1 vs Baseline | Weighted F1 | Waktu Training (s) |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for _, r in utama.iterrows():
        if r["method"] == "baseline":
            delta = "—"
        else:
            delta = f"{r['macro_f1'] - baseline[r['algorithm']]:+.4f}"
        baris.append(
            f"| {r['algorithm_label']} | {r['method']} | {r['accuracy']:.4f} | "
            f"{r['precision_1']:.4f} | {r['recall_1']:.4f} | {r['macro_f1']:.4f} | "
            f"{delta} | {r['weighted_f1']:.4f} | {r['train_time_sec']:.1f} |"
        )

    teks = [
        "# Tabel Perbandingan Hasil Eksperimen",
        "",
        "Seluruh nilai berasal dari hasil eksperimen aktual pada data validasi",
        "internal (stratified 80:20) - bukan angka ilustrasi (PRD bagian 9.7).",
        "",
        "## A. Sebelum vs Sesudah Penanganan Imbalanced Data (Vectorizer BoW)",
        "",
        "Kolom **Δ Macro F1 vs Baseline** menunjukkan perubahan macro F1 terhadap",
        "kondisi *baseline* (tanpa penanganan) pada algoritma yang sama -",
        "sehingga langsung terlihat metode mana yang benar-benar menolong.",
        "",
        *[f"{r}" for r in baris],
        "",
        "## B. Model Terbaik",
        "",
        f"**{best['algorithm_label']}** dengan metode **{best['method']}** "
        f"(vectorizer {best['vectorizer'].upper()})",
        "",
        "| Metrik | Nilai |",
        "|---|---:|",
        f"| Accuracy | {best['accuracy']:.4f} |",
        f"| Precision kelas 0 (Non-Hate) | {best['precision_0']:.4f} |",
        f"| Recall kelas 0 (Non-Hate) | {best['recall_0']:.4f} |",
        f"| Precision kelas 1 (Hate/Offensive) | {best['precision_1']:.4f} |",
        f"| Recall kelas 1 (Hate/Offensive) | {best['recall_1']:.4f} |",
        f"| **Macro F1** | **{best['macro_f1']:.4f}** |",
        f"| Weighted F1 | {best['weighted_f1']:.4f} |",
        f"| Confusion matrix | TN={best['tn']}, FP={best['fp']}, "
        f"FN={best['fn']}, TP={best['tp']} |",
        f"| Waktu training | {best['train_time_sec']:.1f} s |",
        "",
        "Kriteria pemilihan: **macro F1** (utama), diikuti recall kelas minoritas",
        "dan accuracy sebagai pertimbangan sekunder - sesuai PRD bagian 9.6 yang",
        "melarang pemilihan hanya berdasarkan accuracy pada data imbalanced.",
        "",
    ]
    path = REPORTS_DIR / "model_comparison.md"
    path.write_text("\n".join(teks), encoding="utf-8")
    return str(path)


# ---------------------------------------------------------------------------
# Visualisasi evaluasi
# ---------------------------------------------------------------------------
def plot_confusion_matrix_best(results: pd.DataFrame) -> str:
    best = pilih_terbaik(results)
    key = f"{best['vectorizer']}_{best['algorithm']}_{best['method']}"
    y_val = np.load(PRED_DIR / "y_val.npy")
    y_pred = np.load(PRED_DIR / f"{key}.npy")
    cm = confusion_matrix(y_val, y_pred, labels=[MAJORITY_LABEL, MINORITY_LABEL])

    fig, ax = plt.subplots(figsize=(6, 5))
    sns.heatmap(
        cm, annot=True, fmt="d", cmap="Blues", ax=ax,
        xticklabels=[f"{LABEL_MAP[0]}\n(TN/FP)", f"{LABEL_MAP[1]}\n(FN/TP)"],
        yticklabels=[LABEL_MAP[0], LABEL_MAP[1]],
    )
    ax.set_xlabel("Prediksi")
    ax.set_ylabel("Aktual")
    ax.set_title(
        f"Confusion Matrix - Model Terbaik\n"
        f"{best['algorithm_label']} | {best['method']} | {best['vectorizer'].upper()}",
        fontsize=12, fontweight="bold",
    )
    return _simpan(fig, "confusion_matrix_best.png")


def plot_perbandingan_algoritma(results: pd.DataFrame) -> str:
    """Grafik perbandingan 4 algoritma x 5 metode imbalance (PRD bagian 10 butir 7)."""
    pivot = results.pivot_table(
        index="algorithm_label", columns="method", values="macro_f1"
    ).reindex(columns=METHODS)

    fig, ax = plt.subplots(figsize=(13, 5.5))
    pivot.plot(kind="bar", ax=ax, colormap="viridis", width=0.82)
    ax.set_title("Perbandingan Macro F1: Algoritma x Metode Penanganan Imbalance "
                 "(BoW)", fontsize=13, fontweight="bold")
    ax.set_xlabel("Algoritma")
    ax.set_ylabel("Macro F1")
    ax.set_ylim(0, min(1.0, pivot.max().max() + 0.12))
    ax.legend(title="Metode", bbox_to_anchor=(1.02, 1), loc="upper left")
    ax.tick_params(axis="x", rotation=20)
    ax.grid(axis="x", visible=False)
    for c in ax.containers:
        ax.bar_label(c, fmt="%.3f", fontsize=7, padding=2, rotation=90)
    return _simpan(fig, "model_comparison.png")


# ---------------------------------------------------------------------------
# Pelatihan ulang & serialisasi model terbaik
# ---------------------------------------------------------------------------
def latih_ulang_dan_simpan(best: pd.Series) -> dict:
    """Melatih konfigurasi terbaik pada SELURUH data training lalu menyimpan."""
    df = load_preprocessed()
    df.loc[df["clean_text"] == "", "clean_text"] = "empty"
    X_all = df["clean_text"].tolist()
    y_all = df["label"].to_numpy()

    print(f"[..] Melatih ulang konfigurasi terbaik pada {len(X_all):,} data ...")

    vectorizer = build_vectorizer(best["vectorizer"])
    X_vec = vectorizer.fit_transform(X_all)  # fit pada seluruh data training

    X_res, y_res, info = resample(X_vec, y_all, best["method"])
    model = get_model(
        best["algorithm"], use_class_weight=(best["method"] == "class_weight")
    )
    t0 = time.time()
    model.fit(X_res, y_res)
    print(f"[..] Training selesai dalam {time.time() - t0:.1f} s "
          f"(setelah {best['method']}: {info['jumlah_akhir']:,} sampel)")

    model_path = MODELS_DIR / "best_model.pkl"
    vec_path = MODELS_DIR / "vectorizer.pkl"
    joblib.dump(model, model_path)
    joblib.dump(vectorizer, vec_path)
    print(f"[OK] Model tersimpan      : {model_path}")
    print(f"[OK] Vectorizer tersimpan : {vec_path}")
    return {"model_path": str(model_path), "vectorizer_path": str(vec_path)}


def tulis_metadata(best: pd.Series, paths: dict) -> str:
    df = load_preprocessed()
    dist = {int(k): int(v) for k, v in df["label"].value_counts().sort_index().items()}
    train_meta = json.loads((MODELS_DIR / "train_metadata.json").read_text("utf-8"))

    metadata = {
        "model_terbaik": {
            "vectorizer": best["vectorizer"],
            "algorithm": best["algorithm"],
            "algorithm_label": best["algorithm_label"],
            "method": best["method"],
        },
        "metrik_validasi_stratified_80_20": {
            "accuracy": float(best["accuracy"]),
            "precision_kelas_0": float(best["precision_0"]),
            "recall_kelas_0": float(best["recall_0"]),
            "precision_kelas_1": float(best["precision_1"]),
            "recall_kelas_1": float(best["recall_1"]),
            "macro_f1": float(best["macro_f1"]),
            "weighted_f1": float(best["weighted_f1"]),
            "confusion_matrix": {
                "tn": int(best["tn"]), "fp": int(best["fp"]),
                "fn": int(best["fn"]), "tp": int(best["tp"]),
            },
            "train_time_sec": float(best["train_time_sec"]),
        },
        "pemetaan_label": {
            "0": LABEL_DESC[0],
            "1": LABEL_DESC[1],
            "catatan": (
                "Dataset klasifikasi hate-speech (bukan positif/negatif murni). "
                "Pemetaan divalidasi - lihat reports/data_validation.md."
            ),
        },
        "dataset": {
            "jumlah_data_training_final": int(len(df)),
            "distribusi_label": dist,
            "jumlah_data_testing": 17197,
            "catatan": (
                "File mentah hanya berisi 31.950 baris (paper: 31.962); 12 baris "
                "hilang permanen akibat re-save Excel."
            ),
        },
        "cara_prediksi": [
            "preprocessing memakai src.preprocessing.preprocess_text (identik saat training)",
            "vectorizer.pkl (BoW/CountVectorizer terpilih) mengubah teks menjadi fitur",
            "best_model.pkl menghasilkan prediksi kelas 0/1",
        ],
        "kriteria_pemilihan": "macro F1 (utama), recall kelas minoritas, lalu accuracy",
        "catatan_svc": train_meta.get("catatan_svc", ""),
        "pencegahan_leakage": train_meta.get("pencegahan_leakage", []),
        "jumlah_konfigurasi_dieksperimen": train_meta.get("jumlah_konfigurasi"),
        "file": paths,
        "versi_library": train_meta.get("versi", {}),
        "timestamp": datetime.now().isoformat(timespec="seconds"),
    }
    path = MODELS_DIR / "model_metadata.json"
    path.write_text(json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8")
    return str(path)


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------
def main() -> None:
    sns.set_style("whitegrid")
    if not RESULTS_PATH.exists():
        raise SystemExit("models/results.csv belum ada - jalankan `python -m src.train` dulu.")

    results = pd.read_csv(RESULTS_PATH)
    print(f"[OK] Memuat {len(results)} hasil eksperimen dari {RESULTS_PATH}")

    laporan = buat_tabel_perbandingan(results)
    print(f"[OK] Tabel perbandingan  : {laporan}")

    gambar = [
        plot_confusion_matrix_best(results),
        plot_perbandingan_algoritma(results),
    ]
    for g in gambar:
        print(f"[OK] Gambar tersimpan    : {g}")

    best = pilih_terbaik(results)
    print("\n=== MODEL TERBAIK ===")
    print(f"  Algoritma : {best['algorithm_label']}")
    print(f"  Metode    : {best['method']}")
    print(f"  Vectorizer: {best['vectorizer'].upper()}")
    print(f"  Accuracy  : {best['accuracy']:.4f}")
    print(f"  Macro F1  : {best['macro_f1']:.4f}  (recall kelas 1: {best['recall_1']:.4f})")

    paths = latih_ulang_dan_simpan(best)
    meta_path = tulis_metadata(best, paths)
    print(f"[OK] Metadata model      : {meta_path}")


if __name__ == "__main__":
    main()
