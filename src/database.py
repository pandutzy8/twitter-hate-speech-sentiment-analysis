"""Penyimpanan riwayat prediksi (PRD bagian 11.6 & 14).

SQLite database/app.db dengan tabel predictions:
    id, timestamp, mode ('single' | 'batch'), input_text, preprocessed,
    label, label_name, probability, model_name

Dipakai oleh aplikasi web (app.py) untuk fitur riwayat pengujian.
"""
from __future__ import annotations

import sqlite3
from datetime import datetime
from pathlib import Path

from .config import BASE_DIR

DB_PATH = BASE_DIR / "database" / "app.db"

_SCHEMA = """
CREATE TABLE IF NOT EXISTS predictions (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    timestamp   TEXT    NOT NULL,
    mode        TEXT    NOT NULL DEFAULT 'single',
    input_text  TEXT    NOT NULL,
    preprocessed TEXT   NOT NULL,
    label       INTEGER NOT NULL,
    label_name  TEXT    NOT NULL,
    probability REAL,
    model_name  TEXT    NOT NULL
);
"""


def get_connection() -> sqlite3.Connection:
    """Koneksi SQLite (row_factory sqlite3.Row agar bisa diakses per-kolom)."""
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    conn.execute(_SCHEMA)
    return conn


def simpan_prediksi(
    input_text: str,
    preprocessed: str,
    label: int,
    label_name: str,
    probability: float | None,
    model_name: str,
    mode: str = "single",
) -> int:
    """Menyimpan satu hasil prediksi. Mengembalikan id baris."""
    with get_connection() as conn:
        cur = conn.execute(
            "INSERT INTO predictions "
            "(timestamp, mode, input_text, preprocessed, label, label_name, "
            " probability, model_name) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            (
                datetime.now().isoformat(timespec="seconds"),
                mode,
                input_text,
                preprocessed,
                label,
                label_name,
                probability,
                model_name,
            ),
        )
        return int(cur.lastrowid)


def ambil_riwayat(limit: int = 200) -> list[dict]:
    """Mengambil riwayat terbaru (paling baru di atas)."""
    with get_connection() as conn:
        rows = conn.execute(
            "SELECT * FROM predictions ORDER BY id DESC LIMIT ?", (limit,)
        ).fetchall()
        return [dict(r) for r in rows]


def hitung_riwayat() -> int:
    with get_connection() as conn:
        return conn.execute("SELECT COUNT(*) FROM predictions").fetchone()[0]


def hapus_prediksi(pred_id: int) -> bool:
    """Menghapus satu riwayat. True jika ada baris yang terhapus."""
    with get_connection() as conn:
        cur = conn.execute("DELETE FROM predictions WHERE id = ?", (pred_id,))
        return cur.rowcount > 0


def hapus_semua_riwayat() -> int:
    """Menghapus seluruh riwayat. Mengembalikan jumlah baris terhapus."""
    with get_connection() as conn:
        cur = conn.execute("DELETE FROM predictions")
        return cur.rowcount
