"""Konfigurasi bersama seluruh modul proyek (PRD bagian 4, 14)."""
from pathlib import Path

# ---------------------------------------------------------------------------
# Path direktori proyek
# ---------------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parents[1]
RAW_DIR = BASE_DIR / "dataset" / "raw"
PROCESSED_DIR = BASE_DIR / "dataset" / "processed"
MODELS_DIR = BASE_DIR / "models"
REPORTS_DIR = BASE_DIR / "reports"
IMAGES_DIR = BASE_DIR / "static" / "images"

for _d in (PROCESSED_DIR, MODELS_DIR, REPORTS_DIR, IMAGES_DIR):
    _d.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------------------
# Parameter eksperimen (harus konsisten agar hasil dapat direproduksi)
# ---------------------------------------------------------------------------
RANDOM_STATE = 42
TEST_SIZE = 0.2          # pembagian internal training:validation (stratified 80:20)
MAX_FEATURES = 10000     # batas fitur vectorizer agar eksperimen tetap terukur
MIN_DF = 2               # abaikan kata yang muncul di < 2 dokumen

# ---------------------------------------------------------------------------
# Pemetaan label (hasil validasi - lihat laporan reports/data_validation.md)
#
# Dataset ini adalah klasifikasi hate-speech, BUKAN positif/negatif murni:
#   0 = tweet tanpa unsur hate/offensive (normal)
#   1 = tweet dengan unsur hate/offensive (rasis/seksisme/serangan personal)
# ---------------------------------------------------------------------------
LABEL_MAP = {0: "Non-Hate", 1: "Hate/Offensive"}
LABEL_DESC = {
    0: "Non-Hate (normal) - tweet tanpa unsur kebencian",
    1: "Hate/Offensive - tweet mengandung unsur rasis, seksis, atau serangan personal",
}
MINORITY_LABEL = 1
MAJORITY_LABEL = 0
