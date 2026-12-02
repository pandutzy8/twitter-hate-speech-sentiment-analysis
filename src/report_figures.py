"""Pembuatan grafik untuk laporan implementasi (LAPORAN.md bagian 7-8).

Seluruh grafik dihitung dari hasil eksperimen/yang SUDAH tersimpan - tanpa
training ulang:

    * dataset/processed/train_preprocessed.csv  -> EDA (distribusi kelas,
      panjang tweet, top kata, wordcloud)
    * models/results.csv                        -> perbandingan model,
      imbalance before/after, performa sebelum-sesudah penanganan
    * models/preds/*.npy (+ y_val.npy)          -> confusion matrix 4 model

Output: results/figures/ (nama file sesuai LAPORAN.md bagian 8).

Cara menjalankan (dari folder sentiment-analysis):
    venv\\Scripts\\python -m src.report_figures
"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import confusion_matrix
from wordcloud import WordCloud

from .config import BASE_DIR, LABEL_DESC, LABEL_MAP, MODELS_DIR, PROCESSED_DIR
from .imbalance import METHODS
from .train import ALGO_LABEL

FIGURES_DIR = BASE_DIR / "results" / "figures"
PRED_DIR = MODELS_DIR / "preds"
RESULTS_PATH = MODELS_DIR / "results.csv"

TOP_N = 30
PALETTE = {0: "#4c72b0", 1: "#c44e52"}
METHOD_COLOR = {
    "baseline": "#4c72b0",
    "class_weight": "#55a868",
    "undersampling": "#c44e52",
    "oversampling": "#8172b2",
    "smote": "#ccb974",
}
# nama file confusion matrix per LAPORAN.md bagian 8
CM_NAME = {
    "rf": "confusion_matrix_random_forest.png",
    "logreg": "confusion_matrix_logistic_regression.png",
    "dt": "confusion_matrix_decision_tree.png",
    "svc": "confusion_matrix_svc.png",
}


def _simpan(fig, nama: str) -> str:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    path = FIGURES_DIR / nama
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"[OK] {path.relative_to(BASE_DIR)}")
    return str(path)


def fig_alur_implementasi() -> None:
    """3.2 Diagram alur implementasi (LAPORAN.md bagian 3.2)."""
    tahap = [
        "Dataset Kaggle\nTwitter Hate Speech\n(31.950 baris)",
        "Data Inspection\npembersihan & validasi\n(29.420 baris final)",
        "Exploratory Data Analysis\ndistribusi kelas, panjang tweet,\nfrekuensi kata, word cloud",
        "Text Preprocessing\ncase folding - cleaning - tokenisasi -\nstopword (negasi dipertahankan) - stemming",
        "Train-Validation Split\nstratified 80:20, random_state = 42\n(23.536 / 5.884)",
        "Feature Extraction\nBag of Words (CountVectorizer)\nvocabulary 9.563 fitur",
        "Imbalanced Data Handling\nHANYA pada data training\n(baseline, class weight, under/over, SMOTE)",
        "Model Training\nRandom Forest - Logistic Regression -\nDecision Tree - SVC (linear)",
        "Model Evaluation\naccuracy, precision, recall, F1,\nmacro F1, confusion matrix",
        "Comparison\nimplementasi vs jurnal,\nbaseline vs penanganan imbalance",
        "Conclusion",
    ]
    n = len(tahap)
    h_box, gap = 0.72, 0.16
    total_h = n * h_box + (n - 1) * gap

    fig, ax = plt.subplots(figsize=(9.5, total_h * 0.95 + 1.0))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, total_h + 0.8)
    ax.axis("off")

    warna = ["#4c72b0"] * 3 + ["#55a868"] * 2 + ["#8172b2"] + ["#c44e52"] + \
            ["#4c72b0"] * 2 + ["#55a868"] * 2
    for i, teks in enumerate(tahap):
        y = total_h - (i + 1) * h_box - i * gap
        kotak = plt.Rectangle((1.6, y), 6.8, h_box, facecolor=warna[i],
                              edgecolor="white", linewidth=1.5, alpha=0.92,
                              zorder=2, joinstyle="round")
        ax.add_patch(kotak)
        ax.text(5.0, y + h_box / 2, teks, ha="center", va="center",
                fontsize=9.5, color="white", fontweight="bold", zorder=3,
                linespacing=1.35)
        if i < n - 1:
            ax.annotate("", xy=(5.0, y - gap * 0.85),
                        xytext=(5.0, y - gap * 0.15),
                        arrowprops=dict(arrowstyle="-|>", color="#333333",
                                        linewidth=1.6), zorder=1)
    ax.set_title("Diagram Alur Implementasi", fontsize=14, fontweight="bold",
                 pad=12)
    _simpan(fig, "implementation_flow.png")


# ---------------------------------------------------------------------------
# EDA
# ---------------------------------------------------------------------------
def fig_distribusi_kelas(df: pd.DataFrame) -> None:
    """7.1 Bar chart jumlah kelas + 7.2 pie chart persentase kelas."""
    counts = df["label"].value_counts().sort_index()
    names = [LABEL_MAP[i] for i in counts.index]
    colors = [PALETTE[i] for i in counts.index]
    total = counts.sum()

    # --- 7.1 bar chart ---
    fig, ax = plt.subplots(figsize=(7, 5))
    sns.barplot(x=names, y=counts.values, hue=names, palette=dict(zip(names, colors)),
                ax=ax, legend=False)
    ax.set_title("Distribusi Jumlah Kelas Dataset Training", fontsize=13,
                 fontweight="bold")
    ax.set_xlabel("Kelas")
    ax.set_ylabel("Jumlah Tweet")
    for i, v in enumerate(counts.values):
        ax.text(i, v + total * 0.012, f"{v:,} ({v / total * 100:.2f}%)",
                ha="center", fontsize=11, fontweight="bold")
    ax.set_ylim(0, counts.max() * 1.18)
    ratio = counts.max() / counts.min()
    ax.set_xlabel(f"Rasio ketidakseimbangan ≈ {ratio:.1f} : 1", fontsize=10,
                  style="italic")
    _simpan(fig, "class_distribution.png")

    # --- 7.2 pie chart ---
    fig, ax = plt.subplots(figsize=(7, 5))
    wedges, texts, autotexts = ax.pie(
        counts.values,
        labels=[f"{LABEL_MAP[i]}\n({LABEL_DESC[i].split(' - ')[0]})"
                for i in counts.index],
        colors=colors, autopct="%1.2f%%", startangle=90,
        wedgeprops={"edgecolor": "white", "linewidth": 1.5},
        pctdistance=0.72, textprops={"fontsize": 11},
    )
    for t in autotexts:
        t.set_fontweight("bold")
        t.set_color("white")
    ax.set_title("Persentase Kelas Mayoritas vs Minoritas", fontsize=13,
                 fontweight="bold")
    _simpan(fig, "class_percentage.png")


def fig_panjang_tweet(df: pd.DataFrame) -> None:
    """7.3 Histogram panjang tweet sebelum & sesudah preprocessing."""
    sebelum = df["tweet"].astype(str).str.split().str.len()
    sesudah = df["clean_text"].astype(str).str.split().str.len()

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
    bins = np.arange(0, max(sebelum.max(), sesudah.max()) + 2, 2)

    axes[0].hist(sebelum, bins=bins, color="#4c72b0", edgecolor="white")
    axes[0].set_title("Sebelum Preprocessing", fontsize=12, fontweight="bold")
    axes[0].set_xlabel("Jumlah Kata per Tweet")
    axes[0].set_ylabel("Frekuensi Tweet")
    axes[0].axvline(sebelum.mean(), color="#c44e52", linestyle="--", linewidth=1.5,
                    label=f"Rata-rata = {sebelum.mean():.1f} kata")
    axes[0].legend()

    axes[1].hist(sesudah, bins=bins, color="#55a868", edgecolor="white")
    axes[1].set_title("Sesudah Preprocessing", fontsize=12, fontweight="bold")
    axes[1].set_xlabel("Jumlah Kata per Tweet (setelah cleaning/stopword/stemming)")
    axes[1].set_ylabel("Frekuensi Tweet")
    axes[1].axvline(sesudah.mean(), color="#c44e52", linestyle="--", linewidth=1.5,
                    label=f"Rata-rata = {sesudah.mean():.1f} kata")
    axes[1].legend()

    fig.suptitle("Distribusi Panjang Tweet Sebelum dan Sesudah Preprocessing",
                 fontsize=13, fontweight="bold", y=1.02)
    _simpan(fig, "tweet_length_distribution.png")


def fig_top_kata(df: pd.DataFrame) -> None:
    """7.4 Horizontal bar chart top kata paling sering muncul (gabungan kelas)."""
    teks = " ".join(df["clean_text"].astype(str))
    vc = pd.Series(teks.split()).value_counts().head(TOP_N)

    fig, ax = plt.subplots(figsize=(9, 9))
    sns.barplot(x=vc.values, y=vc.index, color="#4c72b0", ax=ax)
    ax.set_title(f"Top {TOP_N} Kata Paling Sering Muncul (Seluruh Dataset)",
                 fontsize=13, fontweight="bold")
    ax.set_xlabel("Frekuensi")
    ax.set_ylabel("Kata")
    for i, v in enumerate(vc.values):
        ax.text(v + vc.max() * 0.01, i, f"{v:,}", va="center", fontsize=8)
    ax.set_xlim(0, vc.max() * 1.14)
    _simpan(fig, "top_words.png")


def fig_wordclouds(df: pd.DataFrame) -> None:
    """7.5 Word cloud seluruh data + per kelas."""
    cfg = dict(width=1400, height=700, background_color="white",
               max_words=150, collocations=False, random_state=42)

    # seluruh dataset
    wc = WordCloud(**cfg, colormap="viridis").generate(
        " ".join(df["clean_text"].astype(str)))
    fig, ax = plt.subplots(figsize=(12, 6))
    ax.imshow(wc, interpolation="bilinear")
    ax.axis("off")
    ax.set_title("Word Cloud - Seluruh Dataset", fontsize=13, fontweight="bold")
    _simpan(fig, "wordcloud_all.png")

    # per kelas
    for label, teks in df.groupby("label")["clean_text"]:
        wc = WordCloud(**cfg, colormap="Blues" if label == 0 else "Reds").generate(
            " ".join(teks.astype(str)))
        fig, ax = plt.subplots(figsize=(12, 6))
        ax.imshow(wc, interpolation="bilinear")
        ax.axis("off")
        ax.set_title(f"Word Cloud - Kelas {label} ({LABEL_MAP[label]})",
                     fontsize=13, fontweight="bold")
        _simpan(fig, f"wordcloud_class_{label}.png")


# ---------------------------------------------------------------------------
# Hasil eksperimen
# ---------------------------------------------------------------------------
def fig_imbalance_before_after(results: pd.DataFrame) -> None:
    """7.6 Distribusi kelas training sebelum & sesudah tiap metode penanganan."""
    # baseline/class_weight tidak meresample -> distribusi sama
    sub = results[results["method"].isin(METHODS)].drop_duplicates(
        subset=["method"])[["method", "n_train_before_resample",
                            "class_0_train", "class_1_train"]]
    sub = sub.set_index("method").reindex(METHODS).reset_index()

    x = np.arange(len(METHODS))
    width = 0.38

    fig, ax = plt.subplots(figsize=(11, 5.5))
    b0 = ax.bar(x - width / 2, sub["class_0_train"], width,
                label=f"Kelas 0 ({LABEL_MAP[0]})", color=PALETTE[0])
    b1 = ax.bar(x + width / 2, sub["class_1_train"], width,
                label=f"Kelas 1 ({LABEL_MAP[1]})", color=PALETTE[1])

    for bars in (b0, b1):
        ax.bar_label(bars, fmt="{:,.0f}", fontsize=8, padding=2, rotation=90)

    ax.set_xticks(x)
    ax.set_xticklabels(["Baseline\n(tanpa resampling)", "Class Weight\n(balanced)",
                        "Random\nUndersampling", "Random\nOversampling", "SMOTE"],
                       fontsize=10)
    ax.set_ylabel("Jumlah Sampel Training")
    ax.set_title("Distribusi Kelas Training Sebelum dan Sesudah "
                 "Penanganan Imbalanced Data", fontsize=13, fontweight="bold")
    ax.legend(loc="upper right")
    ax.set_ylim(0, max(sub["class_0_train"].max(), sub["class_1_train"].max()) * 1.16)
    ax.grid(axis="x", visible=False)
    fig.text(0.5, -0.02,
             "Baseline & class weight tidak mengubah jumlah sampel; undersampling "
             "memangkas kelas mayoritas;\noversampling & SMOTE menambah kelas "
             "minoritas hingga seimbang.", ha="center", fontsize=9, style="italic")
    _simpan(fig, "imbalance_before_after.png")


def fig_perbandingan_model(results: pd.DataFrame) -> None:
    """7.7 Bar chart perbandingan 4 model (kondisi baseline) - 5 metrik."""
    base = (results[results["method"] == "baseline"]
            .set_index("algorithm")
            .reindex(["rf", "logreg", "dt", "svc"]))
    metrik = [("accuracy", "Accuracy"), ("precision_1", "Precision (kelas 1)"),
              ("recall_1", "Recall (kelas 1)"), ("f1_1", "F1-score (kelas 1)"),
              ("macro_f1", "Macro F1")]
    labels = [ALGO_LABEL[a] for a in base.index]

    x = np.arange(len(labels))
    width = 0.15
    colors = ["#4c72b0", "#55a868", "#c44e52", "#8172b2", "#ccb974"]

    fig, ax = plt.subplots(figsize=(13, 5.5))
    for i, (kol, nama) in enumerate(metrik):
        bars = ax.bar(x + (i - 2) * width, base[kol], width, label=nama,
                      color=colors[i])
        ax.bar_label(bars, fmt="%.3f", fontsize=6.5, padding=1, rotation=90)

    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=10)
    ax.set_ylabel("Skor")
    ax.set_ylim(0, 1.12)
    ax.set_title("Perbandingan Performa 4 Model - Kondisi Baseline (BoW, "
                 "tanpa penanganan imbalance)", fontsize=13, fontweight="bold")
    ax.legend(title="Metrik", bbox_to_anchor=(1.02, 1), loc="upper left",
              fontsize=9, title_fontsize=9)
    ax.grid(axis="x", visible=False)
    _simpan(fig, "model_comparison.png")


def fig_confusion_matrix(results: pd.DataFrame) -> None:
    """7.8 Heatmap confusion matrix untuk setiap model (kondisi baseline)."""
    y_val = np.load(PRED_DIR / "y_val.npy")
    base = results[results["method"] == "baseline"].set_index("algorithm")

    for algo, nama_file in CM_NAME.items():
        row = base.loc[algo]
        y_pred = np.load(PRED_DIR / f"bow_{algo}_baseline.npy")
        cm = np.array([[row["tn"], row["fp"]], [row["fn"], row["tp"]]],
                      dtype=int)
        # konsistensi dengan prediksi tersimpan
        assert cm.sum() == len(y_val), "jumlah confusion matrix tidak cocok"
        assert np.array_equal(
            cm, confusion_matrix(y_val, y_pred, labels=[0, 1])
        ), f"confusion matrix {algo} tidak cocok dengan prediksi tersimpan"

        fig, ax = plt.subplots(figsize=(6.2, 5))
        sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=ax, cbar=False,
                    xticklabels=[f"{LABEL_MAP[0]}\n(TN / FP)",
                                 f"{LABEL_MAP[1]}\n(FN / TP)"],
                    yticklabels=[LABEL_MAP[0], LABEL_MAP[1]],
                    annot_kws={"size": 13})
        ax.set_xlabel("Prediksi", fontsize=11)
        ax.set_ylabel("Aktual", fontsize=11)
        ax.set_title(f"Confusion Matrix - {ALGO_LABEL[algo]}\n"
                     f"(baseline, validation set 5.884 data)",
                     fontsize=12, fontweight="bold")
        _simpan(fig, nama_file)


def fig_imbalance_performance(results: pd.DataFrame) -> None:
    """7.9 Perbandingan performa: tanpa vs dengan penanganan imbalance."""
    pivot_f1 = results.pivot_table(index="algorithm_label", columns="method",
                                   values="macro_f1").reindex(columns=METHODS)
    pivot_rec = results.pivot_table(index="algorithm_label", columns="method",
                                    values="recall_1").reindex(columns=METHODS)
    # urutan algoritma konsisten
    urutan = [ALGO_LABEL[a] for a in ["rf", "logreg", "dt", "svc"]]
    pivot_f1 = pivot_f1.reindex(urutan)
    pivot_rec = pivot_rec.reindex(urutan)

    fig, axes = plt.subplots(1, 2, figsize=(15, 5.8))
    for ax, pivot, judul in (
        (axes[0], pivot_f1, "Macro F1"),
        (axes[1], pivot_rec, "Recall Kelas 1 (Hate/Offensive)"),
    ):
        pivot.plot(kind="bar", ax=ax, colormap="viridis", width=0.82)
        ax.set_title(judul, fontsize=12, fontweight="bold")
        ax.set_xlabel("")
        ax.set_ylabel(judul)
        ax.set_ylim(0, 1.14)
        ax.legend_.remove()  # legend bersama di level figure
        ax.tick_params(axis="x", rotation=18)
        ax.grid(axis="x", visible=False)
        for c in ax.containers:
            ax.bar_label(c, fmt="%.3f", fontsize=6, padding=1, rotation=90)
        # garis rata-rata baseline sebagai acuan
        ax.axhline(pivot["baseline"].mean(), color="#c44e52",
                   linestyle="--", linewidth=1)
    # legend tunggal di atas kedua panel
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, title="Metode penanganan", loc="upper center",
               bbox_to_anchor=(0.5, 1.04), ncol=5, fontsize=9,
               title_fontsize=9, frameon=False)
    fig.suptitle("Pengaruh Penanganan Imbalanced Data terhadap Performa Model "
                 "(BoW, validation set)", fontsize=13, fontweight="bold", y=1.10)
    _simpan(fig, "imbalance_performance_comparison.png")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------
def main() -> None:
    sns.set_style("whitegrid")
    plt.rcParams.update({"figure.dpi": 100, "font.size": 10})

    print("[..] Memuat dataset processed ...")
    df = pd.read_csv(PROCESSED_DIR / "train_preprocessed.csv",
                     encoding="utf-8").fillna("")
    results = pd.read_csv(RESULTS_PATH)
    print(f"[OK] {len(df):,} baris data | {len(results)} konfigurasi eksperimen")

    print("\n[1/4] Diagram alur implementasi ...")
    fig_alur_implementasi()

    print("\n[2/4] Grafik EDA ...")
    fig_distribusi_kelas(df)
    fig_panjang_tweet(df)
    fig_top_kata(df)
    fig_wordclouds(df)

    print("\n[3/4] Grafik penanganan imbalanced data ...")
    fig_imbalance_before_after(results)

    print("\n[4/4] Grafik evaluasi model ...")
    fig_perbandingan_model(results)
    fig_confusion_matrix(results)
    fig_imbalance_performance(results)

    print(f"\n[OK] Selesai - {len(list(FIGURES_DIR.glob('*.png')))} grafik "
          f"tersimpan di {FIGURES_DIR.relative_to(BASE_DIR)}")


if __name__ == "__main__":
    main()
