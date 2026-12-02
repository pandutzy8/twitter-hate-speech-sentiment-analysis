"""Preprocessing teks media sosial (PRD bagian 5).

Urutan tahap:
    1. Case folding        -> seluruh huruf menjadi lowercase
    2. Cleaning            -> hapus URL, mention (@user), tanda #, emoji,
                              angka, tanda baca, spasi berlebih
    3. Tokenization        -> pecah menjadi token kata (NLTK word_tokenize)
    4. Stopword removal    -> HAPUS kata tanpa informasi, TETAPI pertahankan
                              kata negasi (not, no, never, don't, dst.)
    5. Stemming bahasa     -> Porter Stemmer (INGGRIS - bukan Sastrawi)
       Inggris

PENTING: satu fungsi `preprocess_text` dipakai identik untuk training maupun
prediksi pada aplikasi web (PRD bagian 5.6).

Cara menjalankan demo before/after (dari folder sentiment-analysis):
    venv\\Scripts\\python -m src.preprocessing
"""
from __future__ import annotations

import re

import nltk
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer
from nltk.tokenize import word_tokenize

# ---------------------------------------------------------------------------
# Pola regex cleaning
# ---------------------------------------------------------------------------
_URL_RE = re.compile(r"(https?://\S+|www\.\S+)", re.IGNORECASE)
_MENTION_RE = re.compile(r"@\w+")
_NON_ALPHA_RE = re.compile(r"[^a-z\s]")
_SPACE_RE = re.compile(r"\s+")

# Kata negasi yang TIDAK boleh dihapus (PRD bagian 5.4).
# Mencakup bentuk asli (not, don, isn, ...) maupun bentuk hasil cleaning
# tanpa apostrof (dont, isnt, ...). "don't" -> "dont" karena apostrof dibuang.
NEGATION_KEEP = {
    "not", "no", "nor", "never", "against", "without",
    "don", "dont", "doesn", "doesnt", "didn", "didnt",
    "isn", "isnt", "aren", "arent", "wasn", "wasnt", "weren", "werent",
    "won", "wouldn", "wouldnt", "shouldn", "shouldnt",
    "couldn", "couldnt", "havent", "hasnt", "hadnt",
    "ain", "mightn", "mustn", "needn",
}

# Token tambahan yang tidak bermakna sentimen
_DROP_TOKENS = {"rt"}  # penanda retweet

_nltk_ready = False
_stemmer = PorterStemmer()
_stopwords_kept: set | None = None


def ensure_nltk() -> None:
    """Mengunduh resource NLTK yang dibutuhkan (sekali saja)."""
    global _nltk_ready
    if _nltk_ready:
        return
    for pkg in ("punkt", "punkt_tab", "stopwords"):
        nltk.download(pkg, quiet=True)
    _nltk_ready = True


def get_stopwords() -> set:
    """Daftar stopword NLTK tanpa kata negasi (dihitung sekali)."""
    global _stopwords_kept
    if _stopwords_kept is None:
        ensure_nltk()
        _stopwords_kept = set(stopwords.words("english")) - NEGATION_KEEP
    return _stopwords_kept


# ---------------------------------------------------------------------------
# Fungsi utama preprocessing
# ---------------------------------------------------------------------------
def clean_text(text: str) -> str:
    """Tahap 1-2: case folding + cleaning (sebelum tokenisasi)."""
    if not isinstance(text, str):
        return ""
    text = text.lower()
    text = _URL_RE.sub(" ", text)          # buang URL
    text = _MENTION_RE.sub(" ", text)      # buang mention (@user pada dataset)
    text = text.replace("#", " ")          # buang tanda #, KATA hashtag dipertahankan
    text = _NON_ALPHA_RE.sub(" ", text)    # buang emoji, angka, tanda baca
    text = _SPACE_RE.sub(" ", text).strip()
    return text


def tokenize(text: str) -> list[str]:
    """Tahap 3: tokenisasi."""
    return word_tokenize(text)


def remove_stopwords(tokens: list[str]) -> list[str]:
    """Tahap 4: hapus stopword kecuali kata negasi dan token tunggal."""
    sw = get_stopwords()
    return [
        t for t in tokens
        if t not in sw and t not in _DROP_TOKENS and len(t) > 1
    ]


def stem(tokens: list[str]) -> list[str]:
    """Tahap 5: stemming bahasa Inggris (Porter Stemmer)."""
    return [_stemmer.stem(t) for t in tokens]


def preprocess_text(text: str) -> str:
    """Pipeline preprocessing lengkap: teks mentah -> teks bersih.

    Mengembalikan string hasil gabungan token (dipakai training & prediksi).
    """
    cleaned = clean_text(text)
    if not cleaned:
        return ""
    tokens = tokenize(cleaned)
    tokens = remove_stopwords(tokens)
    tokens = stem(tokens)
    return " ".join(tokens).strip()


def preprocess_series(texts) -> list[str]:
    """Preprocessing untuk kumpulan teks (list/pandas Series)."""
    return [preprocess_text(t) for t in texts]


# ---------------------------------------------------------------------------
# Demo before/after (PRD bagian 5.6)
# ---------------------------------------------------------------------------
_DEMO = [
    "I LOVE THIS PRODUCT! It's the best thing ever :) #happy https://example.com",
    "@user you are the worst, I hate everything about this #angry #fail",
    "RT @user: Don't believe those who say this isn't good, I never said it was bad",
    "just an ordinary day at the office #blessed",
    "can't sleep... won't stop thinking 😴😭",
]


def show_examples() -> None:
    import sys

    from .config import REPORTS_DIR

    # Console Windows (cp1252) tidak bisa mencetak emoji; paksa UTF-8 agar
    # contoh "sebelum" (berisi emoji) tetap dapat ditampilkan.
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    lines = [
        "# Contoh Perubahan Teks Sebelum & Sesudah Preprocessing",
        "",
        "PRD bagian 5.6 - bukti konsistensi tahapan preprocessing.",
        "",
    ]
    print("=" * 100)
    for i, raw in enumerate(_DEMO, 1):
        result = preprocess_text(raw)
        print(f"[{i}] SEBELUM : {raw}")
        print(f"    SESUDAH: {result}")
        print("-" * 100)
        lines += [f"## Contoh {i}", "", "```", f"SEBELUM : {raw}", f"SESUDAH: {result}", "```", ""]

    # Verifikasi kata negasi dipertahankan
    neg_check = preprocess_text("I do not like this, it is not good and never will be")
    assert "not" in neg_check.split(), "Kata negasi 'not' harus dipertahankan!"
    print(f"[VERIFIKASI NEGASI] '{neg_check}'")
    lines += [
        "## Verifikasi kata negasi",
        "",
        "```",
        f"Input : I do not like this, it is not good and never will be",
        f"Output: {neg_check}",
        "```",
        "",
        "Kata `not` dan `never` tetap ada setelah stopword removal,",
        "sehingga makna sentimen tidak terbalik (PRD bagian 5.4).",
        "",
    ]
    path = REPORTS_DIR / "preprocessing_examples.md"
    path.write_text("\n".join(lines), encoding="utf-8")
    print(f"[OK] Laporan contoh disimpan: {path}")


if __name__ == "__main__":
    show_examples()
