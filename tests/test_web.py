"""Pengujian end-to-end aplikasi web (PRD bagian 16).

Menguji:
    16.2 Web Testing  - semua route, form, CSV valid/tidak valid, riwayat
    16.3 Prediction   - 8 skenario contoh tweet

Dijalankan dengan server aktif di http://127.0.0.1:5000:
    venv\\Scripts\\python tests\\test_web.py
"""
from __future__ import annotations

import io
import sys
import time
import urllib.error
import urllib.request

BASE = "http://127.0.0.1:5000"
HASIL: list[tuple[str, bool, str]] = []


def _req(url: str, data: bytes | None = None, method: str = "GET",
         content_type: str | None = None) -> tuple[int, bytes]:
    headers = {}
    if content_type:
        headers["Content-Type"] = content_type
    req = urllib.request.Request(BASE + url, data=data, headers=headers,
                                 method=method)
    try:
        with urllib.request.urlopen(req, timeout=120) as resp:
            return resp.status, resp.read()
    except urllib.error.HTTPError as e:
        return e.code, e.read()


def cek(nama: str, kondisi: bool, detail: str = "") -> None:
    HASIL.append((nama, kondisi, detail))
    tanda = "PASS" if kondisi else "GAGAL"
    print(f"[{tanda}] {nama}" + (f" -- {detail}" if detail else ""))


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    # Tunggu server siap (maks 90 detik)
    for i in range(45):
        try:
            status, _ = _req("/")
            if status == 200:
                break
        except (urllib.error.URLError, ConnectionError, TimeoutError):
            time.sleep(2)
    else:
        raise SystemExit("Server tidak merespons di http://127.0.0.1:5000")

    print("=" * 80)
    print("PENGUJIAN WEB (PRD bagian 16.2 & 16.3)")
    print("=" * 80)

    # ---------- 16.2 Web Testing ----------
    status, body = _req("/")
    cek("Dashboard terbuka (GET /)", status == 200 and "Dashboard".encode() in body)

    status, body = _req("/predict")
    cek("Halaman prediksi terbuka (GET /predict)", status == 200 and b"Prediksi Sentimen" in body)

    status, body = _req("/batch")
    cek("Halaman batch terbuka (GET /batch)", status == 200 and b"Batch Prediction" in body)

    status, body = _req("/performance")
    cek("Halaman performa terbuka (GET /performance)", status == 200
        and b"Macro F1" in body)

    status, body = _req("/history")
    cek("Halaman riwayat terbuka (GET /history)", status == 200)

    status, body = _req("/tidak-ada-halaman")
    cek("Halaman 404 ditangani", status == 404)

    # Form prediksi tunggal (POST)
    import urllib.parse
    data = urllib.parse.urlencode(
        {"teks": "I really love this product! It makes me so happy :)"}).encode()
    status, body = _req("/predict", data=data, method="POST",
                        content_type="application/x-www-form-urlencoded")
    cek("Form prediksi tunggal diproses", status == 200
        and b"Non-Hate" in body)

    # API JSON prediksi
    import json
    payload = json.dumps({"teks": "You are stupid and nobody likes you"}).encode()
    status, body = _req("/api/predict", data=payload, method="POST",
                        content_type="application/json")
    hasil = json.loads(body) if status == 200 else {}
    cek("API /api/predict merespons JSON", status == 200
        and "label" in hasil, f"label={hasil.get('label_name')}")

    # API dengan teks kosong -> 400
    status, _ = _req("/api/predict", data=json.dumps({"teks": "  "}).encode(),
                     method="POST", content_type="application/json")
    cek("API menolak teks kosong (400)", status == 400)

    # CSV valid: kolom tweet
    csv_valid = "id,tweet\n1,I love this great day\n2,I hate this terrible service\n"
    boundary = "----testboundary123"
    body = (
        f"--{boundary}\r\n"
        'Content-Disposition: form-data; name="file"; filename="uji.csv"\r\n'
        "Content-Type: text/csv\r\n\r\n"
        f"{csv_valid}\r\n--{boundary}--\r\n"
    ).encode()
    status, resp = _req("/batch", data=body, method="POST",
                        content_type=f"multipart/form-data; boundary={boundary}")
    cek("CSV valid (kolom tweet) diproses", status == 200
        and b"Distribusi Hasil Prediksi" in resp)

    # CSV tidak valid: tanpa kolom teks
    csv_invalid = "foo,bar\n1,2\n"
    body = (
        f"--{boundary}\r\n"
        'Content-Disposition: form-data; name="file"; filename="salah.csv"\r\n'
        "Content-Type: text/csv\r\n\r\n"
        f"{csv_invalid}\r\n--{boundary}--\r\n"
    ).encode()
    status, resp = _req("/batch", data=body, method="POST",
                        content_type=f"multipart/form-data; boundary={boundary}")
    cek("CSV tanpa kolom teks -> pesan error jelas",
        status == 200 and b"tidak memiliki kolom teks" in resp)

    # Unduh hasil batch
    status, resp = _req("/batch/download")
    cek("Unduhan hasil batch tersedia", status == 200 and len(resp) > 10)

    # ---------- 16.3 Prediction Testing ----------
    print("-" * 80)
    print("PENGUJIAN PREDIKSI (PRD bagian 16.3)")
    print("-" * 80)
    kasus = [
        ("Positif jelas", "I really love this product! It makes me so happy :)"),
        ("Negatif jelas", "This is the worst service ever, I hate it. Never coming back!"),
        ("Kata negasi", "I do not like this, it is not good and never will be"),
        ("Tweet pendek", "good morning"),
        ("Tweet kosong", ""),
        ("Mengandung URL", "check this out https://example.com/news"),
        ("Mengandung emoji", "I am so happy 😀 love it"),
        ("Kata tak dikenal vocab", "blorf zgnax qwertyuiop"),
    ]
    for nama, teks in kasus:
        payload = json.dumps({"teks": teks}).encode()
        status, body = _req("/api/predict", data=payload, method="POST",
                            content_type="application/json")
        if status == 200:
            h = json.loads(body)
            prob = ("n/a" if h["probability"] is None
                    else f"{h['probability']:.2%}")
            cek(f"Prediksi: {nama}", True,
                f"-> {h['label_name']} | confidence={prob}")
        else:
            # tweet kosong ditolak oleh API (validasi) - dicatat sebagai perilaku
            if nama == "Tweet kosong":
                cek(f"Prediksi: {nama}", status == 400,
                    f"ditolak dengan benar (HTTP {status})")
            else:
                cek(f"Prediksi: {nama}", False, f"HTTP {status}")

    # ---------- Riwayat tersimpan ----------
    print("-" * 80)
    status, body = _req("/history")
    ada_total = b"prediksi tersimpan" in body
    jumlah_riwayat = 0
    if ada_total:
        try:
            jumlah_riwayat = int(body.split(b"Total ")[1].split(b" ")[0])
        except (IndexError, ValueError):
            jumlah_riwayat = 0
    cek("Riwayat tersimpan & ditampilkan", status == 200 and ada_total
        and jumlah_riwayat > 0, f"jumlah={jumlah_riwayat}")

    # ---------- Ringkasan ----------
    print("=" * 80)
    lolos = sum(1 for _, ok, _ in HASIL if ok)
    gagal = len(HASIL) - lolos
    print(f"HASIL: {lolos}/{len(HASIL)} lulus" + (f", {gagal} GAGAL" if gagal else " -- SEMUA LULUS"))
    if gagal:
        for nama, ok, detail in HASIL:
            if not ok:
                print(f"  GAGAL: {nama} {detail}")
    sys.exit(1 if gagal else 0)


if __name__ == "__main__":
    main()
