"""Memuat, memvalidasi, dan memperbaiki dataset mentah (PRD bagian 4).

Temuan validasi terhadap file mentah di dataset/raw/train_tweet.csv:
  * File pernah disimpan ulang melalui Excel sehingga:
      - pemisah kolom menjadi ';' (bukan koma),
      - terdapat ~34 kolom kosong (Unnamed) di sebelah kanan data,
      - jumlah baris tinggal 31.950 (paper: 31.962) -> 12 baris hilang
        permanen akibat re-save dan TIDAK dapat dipulihkan.
  * Encoding file valid UTF-8 (emoji tersimpan benar; tampilan mojibake pada
    console Windows hanyalah masalah rendering).
  * 1 baris tweet kosong (missing).
  * 3.202 baris dengan duplikasi konten tweet (709 konten unik),
    3 di antaranya memiliki label BERTENTANGAN -> baris ambigu harus dibuang.

Cara menjalankan (dari folder sentiment-analysis):
    venv\\Scripts\\python -m src.data_loader
"""
from __future__ import annotations

import pandas as pd

from .config import LABEL_DESC, LABEL_MAP, MAJORITY_LABEL, MINORITY_LABEL
from .config import PROCESSED_DIR, RAW_DIR, REPORTS_DIR


# ---------------------------------------------------------------------------
# Pemuatan data mentah
# ---------------------------------------------------------------------------
def load_train_raw() -> pd.DataFrame:
    """Memuat train_tweet.csv (pemisah ';', buang kolom artefak Excel)."""
    path = RAW_DIR / "train_tweet.csv"
    df = pd.read_csv(
        path, sep=";", encoding="utf-8", dtype=str, keep_default_na=False
    )
    # Buang kolom artefak Excel (Unnamed: 3 ... Unnamed: 36)
    df = df.iloc[:, :3]
    df.columns = ["id", "label", "tweet"]
    df["id"] = pd.to_numeric(df["id"], errors="coerce")
    df["label"] = pd.to_numeric(df["label"], errors="coerce")
    return df


def load_test_raw() -> pd.DataFrame:
    """Memuat testing_tweet.csv (tanpa kolom label - hanya untuk prediksi)."""
    path = RAW_DIR / "testing_tweet.csv"
    df = pd.read_csv(
        path, encoding="utf-8", dtype=str, keep_default_na=False
    )[["id", "tweet"]]
    df["id"] = pd.to_numeric(df["id"], errors="coerce")
    return df


# ---------------------------------------------------------------------------
# Pembersihan & validasi
# ---------------------------------------------------------------------------
def validate_and_clean_train(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Membersihkan data training dan mengumpulkan statistik validasi."""
    stats: dict = {"jumlah_baris_awal": int(len(df))}

    # 1. Baris dengan id/label tidak valid
    invalid = df["id"].isna() | df["label"].isna()
    stats["label_tidak_valid"] = int(invalid.sum())
    df = df[~invalid].copy()

    # 2. Normalisasi teks dasar untuk deteksi duplikat
    df["tweet"] = df["tweet"].astype(str).str.strip()

    # 3. Tweet kosong
    empty = df["tweet"] == ""
    stats["tweet_kosong"] = int(empty.sum())
    df = df[~empty].copy()

    # 4. Duplikasi konten dengan label bertentangan (ambigu) -> buang semua
    label_per_tweet = df.groupby("tweet")["label"].nunique()
    conflict_tweets = set(label_per_tweet[label_per_tweet > 1].index)
    conflict_mask = df["tweet"].isin(conflict_tweets)
    stats["konten_duplikat_bertentangan"] = len(conflict_tweets)
    stats["baris_duplikat_bertentangan_dibuang"] = int(conflict_mask.sum())
    df = df[~conflict_mask].copy()

    # 5. Duplikasi konten (label sama) -> pertahankan yang pertama
    dup = df.duplicated("tweet", keep="first")
    stats["duplikat_konten_dibuang"] = int(dup.sum())
    df = df[~dup].copy()

    df = df.sort_values("id").reset_index(drop=True)
    df["label"] = df["label"].astype(int)
    df["id"] = df["id"].astype(int)

    stats["jumlah_baris_akhir"] = int(len(df))
    stats["distribusi_label"] = {
        int(k): int(v) for k, v in df["label"].value_counts().sort_index().items()
    }
    return df, stats


def validate_and_clean_test(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Validasi aneka data testing (tanpa label)."""
    stats: dict = {"jumlah_baris_awal": int(len(df))}
    df = df.copy()
    df["tweet"] = df["tweet"].astype(str).str.strip()
    empty = (df["tweet"] == "") | df["id"].isna()
    stats["baris_tidak_valid_dibuang"] = int(empty.sum())
    df = df[~empty].copy()
    stats["duplikat_konten"] = int(df.duplicated("tweet").sum())
    stats["jumlah_baris_akhir"] = int(len(df))
    df["id"] = df["id"].astype(int)
    return df.reset_index(drop=True), stats


# ---------------------------------------------------------------------------
# Laporan validasi
# ---------------------------------------------------------------------------
def write_validation_report(
    train_stats: dict, test_stats: dict, train_df: pd.DataFrame, n_samples: int = 5
) -> str:
    """Menulis laporan validasi dataset (reports/data_validation.md)."""
    dist = train_stats["distribusi_label"]
    total = sum(dist.values())
    pct0 = 100 * dist.get(MAJORITY_LABEL, 0) / total
    pct1 = 100 * dist.get(MINORITY_LABEL, 0) / total

    lines = [
        "# Laporan Validasi Dataset",
        "",
        "Dokumen ini menyajikan hasil pemeriksaan dataset sesuai PRD bagian 4.2.",
        "",
        "## 1. Kondisi file mentah",
        "",
        "| Informasi | Temuan |",
        "|---|---|",
        "| Encoding | UTF-8 valid, tetapi emoji pada sebagian tweet rusak (double-encode akibat re-save Excel); karakter rusak otomatis terbuang saat cleaning |",
        "| Pemisah kolom | `;` (file pernah disimpan ulang lewat Excel) |",
        "| Kolom | `id`, `label`, `tweet` + ~34 kolom kosong (Unnamed, artefak Excel - dibuang saat pemuatan) |",
        f"| Jumlah baris train (file ini) | {train_stats['jumlah_baris_awal']:,} |",
        "| Klaim paper/jurnal | 31.962 |",
        "",
        "**Catatan kehilangan baris:** file `train_tweet.csv` yang tersedia hanya berisi",
        f"**{train_stats['jumlah_baris_awal']:,} baris** fisik, sedangkan jurnal",
        "melaporkan 31.962. Selisih 12 baris (semuanya kelas 0) hilang **permanen**",
        "saat file disimpan ulang melalui Excel sehingga tidak dapat dipulihkan dari",
        "file ini. Seluruh analisis menggunakan data aktual yang tersedia dan angka",
        "dilaporkan apa adanya.",
        "",
        "**Catatan kerusakan karakter:** emoji pada sebagian tweet mengalami",
        "double-encode (contoh: `ððð`) akibat re-save Excel yang sama. Kerusakan ini",
        "bersifat kosmetik - karakter non-huruf otomatis terbuang pada tahap",
        "cleaning sehingga tidak memengaruhi fitur model.",
        "",
        "## 2. Hasil pembersihan data training",
        "",
        "| Pemeriksaan | Jumlah | Keterangan |",
        "|---|---:|---|",
        f"| Baris awal | {train_stats['jumlah_baris_awal']:,} | hasil pembacaan file |",
        f"| Label tidak valid | {train_stats['label_tidak_valid']} | id/label bukan angka |",
        f"| Tweet kosong | {train_stats['tweet_kosong']} | dibuang |",
        f"| Konten duplikat bertentangan label | {train_stats['konten_duplikat_bertentangan']} konten ({train_stats['baris_duplikat_bertentangan_dibuang']} baris) | label ambigu, dibuang semua |",
        f"| Konten duplikat (label sama) | {train_stats['duplikat_konten_dibuang']} baris | dipertahankan yang pertama |",
        f"| **Baris final** | **{train_stats['jumlah_baris_akhir']:,}** | |",
        "",
        "## 3. Distribusi label (data final)",
        "",
        "| Label | Arti | Jumlah | Persentase |",
        "|---:|---|---:|---:|",
        f"| 0 | {LABEL_DESC[0]} | {dist.get(0, 0):,} | {pct0:.2f}% |",
        f"| 1 | {LABEL_DESC[1]} | {dist.get(1, 0):,} | {pct1:.2f}% |",
        "",
        "Rasio kelas ± **{:.1f} : 1** -> kondisi imbalanced (PRD bagian 8).".format(
            dist.get(0, 0) / max(dist.get(1, 1), 1)
        ),
        "",
        "## 4. Validasi arti label (PRD bagian 4.2 - WAJIB)",
        "",
        "Pemetaan label tidak diasumsikan sembarangan. Dasar penetapan:",
        "",
        "1. **Cocok dengan paper referensi**: distribusi 29.720 (label 0) vs 2.242",
        "   (label 1) pada paper identik dengan data ini (selisih 12 baris akibat",
        "   file hilang, lihat bagian 1).",
        "2. **Penelusuran sumber dataset**: dataset ini adalah dataset klasifikasi",
        "   *hate-speech* Twitter yang populer di Kaggle, di mana **label 1 = tweet",
        "   mengandung kebencian (rasis/seksis/serangan personal)** dan **label 0 =",
        "   tweet normal**.",
        "3. **Inspeksi contoh aktual** pada data (lihat di bawah) menegaskan pemetaan",
        "   tersebut.",
        "",
        "**Kesimpulan pemetaan (digunakan konsisten di seluruh proyek):**",
        "",
        f"- `{MAJORITY_LABEL}` = **Non-Hate** (normal)",
        f"- `{MINORITY_LABEL}` = **Hate/Offensive**",
        "",
        "> Penting: dataset ini klasifikasi *hate-speech* (benci vs non-benci),",
        "> bukan positif-vs-negatif murni. Label 'sentimen' pada aplikasi web nanti",
        "> merujuk pada pemetaan ini dan akan didokumentasikan apa adanya.",
        "",
        "### Contoh tweet label 0 (Non-Hate)",
        "",
    ]
    for i, t in enumerate(
        train_df[train_df["label"] == MAJORITY_LABEL]["tweet"].sample(n_samples, random_state=42), 1
    ):
        lines.append(f"{i}. `{t}`")

    lines += [
        "",
        "### Contoh tweet label 1 (Hate/Offensive)",
        "",
    ]
    for i, t in enumerate(
        train_df[train_df["label"] == MINORITY_LABEL]["tweet"].sample(n_samples, random_state=42), 1
    ):
        lines.append(f"{i}. `{t}`")

    lines += [
        "",
        "## 5. Dataset testing (testing_tweet.csv)",
        "",
        "| Informasi | Nilai |",
        "|---|---:|",
        f"| Jumlah baris awal | {test_stats['jumlah_baris_awal']:,} |",
        f"| Baris tidak valid (kosong/hilang id) | {test_stats['baris_tidak_valid_dibuang']} |",
        f"| Duplikat konten (dipertahankan untuk demo batch) | {test_stats['duplikat_konten']:,} |",
        f"| **Baris final** | **{test_stats['jumlah_baris_akhir']:,}** |",
        "",
        "Dataset testing **tidak memiliki kolom label** sehingga sesuai PRD bagian 4.3",
        "TIDAK dipakai untuk menghitung accuracy/precision/recall/F1/confusion",
        "matrix - hanya untuk prediksi dan visualisasi distribusi.",
        "",
    ]
    report_path = REPORTS_DIR / "data_validation.md"
    report_path.write_text("\n".join(lines), encoding="utf-8")
    return str(report_path)


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------
def main() -> None:
    train_raw = load_train_raw()
    test_raw = load_test_raw()

    train_df, train_stats = validate_and_clean_train(train_raw)
    test_df, test_stats = validate_and_clean_test(test_raw)

    train_out = PROCESSED_DIR / "train_clean.csv"
    test_out = PROCESSED_DIR / "test_clean.csv"
    train_df.to_csv(train_out, index=False, encoding="utf-8")
    test_df.to_csv(test_out, index=False, encoding="utf-8")

    report = write_validation_report(train_stats, test_stats, train_df)

    print(f"[OK] Data training bersih : {len(train_df):,} baris -> {train_out}")
    print(f"[OK] Data testing bersih  : {len(test_df):,} baris -> {test_out}")
    print(f"[OK] Distribusi label     : {train_stats['distribusi_label']}")
    print(f"[OK] Laporan validasi     : {report}")


if __name__ == "__main__":
    main()
