"""Perapian akhir Laporan.docx yang SUDAH berisi (idempoten).

Menerapkan:
    1. Normalisasi lebar tabel agar tidak melebihi area teks A4 (6,2").
    2. Baris header tabel diulang otomatis saat tabel melewati halaman.
    3. Daftar Gambar & Daftar Tabel (field PAGEREF, terisi otomatis saat
       dokumen dibuka di Microsoft Word) disisipkan sebelum BAB I.

Aman dijalankan berulang: bila Daftar Gambar sudah ada, langkah 3 dilewati.

Cara menjalankan (dari folder sentiment-analysis):
    venv\\Scripts\\python -m src.report_polish
"""
from __future__ import annotations

import sys

import docx

from .build_report import DOCX_PATH, polish_document


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    if not DOCX_PATH.exists():
        raise SystemExit(f"{DOCX_PATH} tidak ditemukan")

    doc = docx.Document(str(DOCX_PATH))

    cover_awal = doc.paragraphs[0].text
    if not cover_awal.startswith("IMPLEMENTASI MACHINE LEARNING"):
        raise SystemExit(
            "Cover tidak dikenali - batal agar tidak merusak cover.")

    n_cap_g = sum(1 for p in doc.paragraphs
                  if p.text.strip().startswith("Gambar "))
    n_cap_t = sum(1 for p in doc.paragraphs
                  if p.text.strip().startswith("Tabel "))
    print(f"[OK] Caption ditemukan: {n_cap_g} gambar, {n_cap_t} tabel")

    polish_document(doc)

    doc.save(str(DOCX_PATH))
    print(f"[OK] Laporan.docx dipoles & disimpan: {DOCX_PATH}")

    ada = any(p.text.strip() == "DAFTAR GAMBAR" for p in doc.paragraphs)
    print(f"[OK] Daftar gambar/tabel: {'sudah ada' if ada else 'TIDAK ada'}")


if __name__ == "__main__":
    main()
