"""Aplikasi web Flask - Social Media Sentiment Analysis (PRD bagian 11-13).

Halaman:
    /                Dashboard (PRD 11.2)
    /predict         Prediksi satu teks (PRD 11.3)
    /batch           Prediksi massal CSV (PRD 11.4)
    /performance     Performa model (PRD 11.5)
    /history         Riwayat prediksi (PRD 11.6)

Aturan PRD bagian 13:
    * Model & vectorizer dimuat SEKALI saat aplikasi dimulai (bukan dilatih
      ulang setiap request).
    * Preprocessing identik dengan training: src.preprocessing.preprocess_text.
    * Confidence hanya ditampilkan jika model benar-benar menyediakan
      predict_proba (SVC -> None, tanpa nilai palsu - PRD 11.3).

Cara menjalankan (dari folder sentiment-analysis):
    venv\\Scripts\\python app.py
    lalu buka http://127.0.0.1:5000/
"""
from __future__ import annotations

import io
import json
from pathlib import Path

import pandas as pd
from flask import (
    Flask,
    Response,
    jsonify,
    redirect,
    render_template,
    request,
    send_file,
    url_for,
)

from src import database
from src.config import IMAGES_DIR, LABEL_DESC, LABEL_MAP, MODELS_DIR, REPORTS_DIR
from src.predict import load_artifacts, predict_text

app = Flask(__name__)

# ---------------------------------------------------------------------------
# Data eksperimen (dibaca sekali saat startup untuk dashboard & performa)
# ---------------------------------------------------------------------------
RESULTS_PATH = MODELS_DIR / "results.csv"
TEST_PRED_PATH = MODELS_DIR / "test_predictions.csv"

_model, _vectorizer, _metadata = load_artifacts()
_results: pd.DataFrame = pd.read_csv(RESULTS_PATH) if RESULTS_PATH.exists() else pd.DataFrame()

METHOD_LABEL = {
    "baseline": "Baseline",
    "class_weight": "Class Weight",
    "undersampling": "Undersampling",
    "oversampling": "Oversampling",
    "smote": "SMOTE",
}


def get_metadata() -> dict:
    """Metadata model terbaik (dibaca ulang agar selalu segar)."""
    return json.loads((MODELS_DIR / "model_metadata.json").read_text(encoding="utf-8"))


def best_row() -> pd.Series:
    """Baris konfigurasi terbaik dari results.csv."""
    return _results.sort_values(
        ["macro_f1", "recall_1", "accuracy"], ascending=False
    ).iloc[0]


# ---------------------------------------------------------------------------
# Dashboard (PRD bagian 11.2)
# ---------------------------------------------------------------------------
@app.route("/")
def dashboard():
    meta = get_metadata()
    best = best_row()
    ds = meta.get("dataset", {})
    dist = ds.get("distribusi_label", {})
    total_training = ds.get("jumlah_data_training_final", sum(dist.values()))
    majority = dist.get("0", 0)
    minority = dist.get("1", 0)

    # Data grafik Chart.js (hasil eksperimen AKTUAL - PRD 11.2)
    pivot = _results.pivot_table(
        index="algorithm_label", columns="method", values="macro_f1"
    )
    algo_labels = list(pivot.index)
    methods = [m for m in METHOD_LABEL if m in pivot.columns]
    chart_datasets = [
        {
            "label": METHOD_LABEL[m],
            "data": [round(float(pivot.loc[a, m]), 4) if m in pivot.columns else None
                     for a in algo_labels],
        }
        for m in methods
    ]

    # Distribusi sentimen testing set (hasil prediksi aktual, bila sudah ada)
    test_dist = None
    test_total = 0
    if TEST_PRED_PATH.exists():
        t = pd.read_csv(TEST_PRED_PATH)
        vc = t["label"].value_counts().sort_index()
        test_dist = {int(k): int(v) for k, v in vc.items()}
        test_total = int(len(t))

    metrics = meta.get("metrik_validasi_stratified_80_20", {})
    return render_template(
        "dashboard.html",
        active="dashboard",
        meta=meta,
        best=best,
        total_training=total_training,
        majority=majority,
        minority=minority,
        accuracy=metrics.get("accuracy"),
        macro_f1=metrics.get("macro_f1"),
        recall_1=metrics.get("recall_kelas_1"),
        chart_labels=json.dumps(algo_labels),
        chart_datasets=json.dumps(chart_datasets, ensure_ascii=False),
        test_dist=test_dist,
        test_total=test_total,
        label_desc=LABEL_DESC,
    )


# ---------------------------------------------------------------------------
# Prediksi satu teks (PRD bagian 11.3)
# ---------------------------------------------------------------------------
@app.route("/predict", methods=["GET", "POST"])
def predict():
    hasil = None
    teks = ""
    if request.method == "POST":
        teks = request.form.get("teks", "").strip()
        if teks:
            hasil = predict_text(teks)
            # Simpan ke riwayat (PRD 11.6)
            model_name = (
                f"{hasil['model_info']['algorithm']} + "
                f"{hasil['model_info']['method']} + {hasil['model_info']['vectorizer']}"
            )
            database.simpan_prediksi(
                input_text=hasil["input"],
                preprocessed=hasil["preprocessed"],
                label=hasil["label"],
                label_name=hasil["label_name"],
                probability=hasil["probability"],
                model_name=model_name,
                mode="single",
            )
    return render_template(
        "prediction.html",
        active="predict",
        hasil=hasil,
        teks=teks,
        label_desc=LABEL_DESC,
        meta=get_metadata(),
    )


@app.route("/api/predict", methods=["POST"])
def api_predict():
    """Endpoint JSON untuk prediksi (dipakai JS halaman prediksi)."""
    data = request.get_json(silent=True) or {}
    teks = (data.get("teks") or "").strip()
    if not teks:
        return jsonify({"error": "Teks kosong"}), 400
    return jsonify(predict_text(teks))


# ---------------------------------------------------------------------------
# Batch prediction CSV (PRD bagian 11.4)
# ---------------------------------------------------------------------------
def _prediksi_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """Preprocessing + prediksi seluruh baris DataFrame (kolom 'tweet')."""
    from src.preprocessing import preprocess_series

    teks = df["tweet"].astype(str).tolist()
    bersih = preprocess_series(teks)
    # teks kosong -> representasi aman "empty" (konsisten dengan training)
    bersih_vec = ["empty" if b == "" else b for b in bersih]

    X = _vectorizer.transform(bersih_vec)
    pred = _model.predict(X)

    proba = [None] * len(df)
    if hasattr(_model, "predict_proba"):
        raw = _model.predict_proba(X)
        classes = list(_model.classes_)
        proba = [round(float(raw[i][classes.index(p)]), 4) for i, p in enumerate(pred)]

    out = df.copy()
    out["clean_text"] = bersih
    out["label"] = [int(p) for p in pred]
    out["label_name"] = [LABEL_MAP[int(p)] for p in pred]
    out["probability"] = proba
    return out


@app.route("/batch", methods=["GET", "POST"])
def batch():
    hasil_tabel = None
    distribusi = None
    nama_file = None
    error = None

    if request.method == "POST":
        file = request.files.get("file")
        if file is None or file.filename == "":
            error = "Pilih file CSV terlebih dahulu."
        else:
            nama_file = file.filename
            try:
                df = pd.read_csv(file, encoding="utf-8").fillna("")
            except UnicodeDecodeError:
                file.stream.seek(0)
                df = pd.read_csv(file, encoding="latin-1").fillna("")

            # Validasi kolom teks (PRD 11.4)
            kolom_teks = None
            for k in ("tweet", "text", "teks", "Tweet", "Text"):
                if k in df.columns:
                    kolom_teks = k
                    break
            if kolom_teks is None:
                error = (
                    "CSV tidak memiliki kolom teks yang dikenali "
                    f"(butuh salah satu: tweet/text/teks). Kolom ditemukan: "
                    f"{', '.join(map(str, df.columns))}"
                )
            elif len(df) == 0:
                error = "CSV tidak berisi data."
            else:
                if kolom_teks != "tweet":
                    df = df.rename(columns={kolom_teks: "tweet"})
                hasil = _prediksi_dataframe(df)

                # Simpan ringkasan ke riwayat (max 100 baris agar ringan)
                model_name = (
                    f"{_metadata_cache()['model_terbaik']['algorithm_label']} + "
                    f"{_metadata_cache()['model_terbaik']['method']}"
                )
                for _, r in hasil.head(100).iterrows():
                    database.simpan_prediksi(
                        input_text=str(r["tweet"]),
                        preprocessed=str(r["clean_text"]),
                        label=int(r["label"]),
                        label_name=r["label_name"],
                        probability=r["probability"],
                        model_name=model_name,
                        mode="batch",
                    )

                distribusi = {
                    "labels": [LABEL_MAP[int(k)] for k in
                               sorted(hasil["label"].unique())],
                    "data": [int((hasil["label"] == k).sum()) for k in
                             sorted(hasil["label"].unique())],
                }
                # Tabel ditampilkan maks 200 baris (unduhan tetap lengkap)
                hasil_tabel = hasil.head(200)
                # Simpan hasil lengkap sementara untuk diunduh
                hasil.to_csv(
                    MODELS_DIR / "_last_batch_result.csv", index=False,
                    encoding="utf-8-sig",
                )

    return render_template(
        "batch_prediction.html",
        active="batch",
        hasil_tabel=hasil_tabel,
        distribusi=distribusi,
        nama_file=nama_file,
        error=error,
        label_desc=LABEL_DESC,
    )


def _metadata_cache() -> dict:
    return get_metadata()


@app.route("/batch/download")
def batch_download():
    """Mengunduh hasil prediksi batch terakhir sebagai CSV (PRD 11.4)."""
    path = MODELS_DIR / "_last_batch_result.csv"
    if not path.exists():
        return redirect(url_for("batch"))
    return send_file(
        path,
        mimetype="text/csv",
        as_attachment=True,
        download_name="hasil_prediksi_batch.csv",
    )


# ---------------------------------------------------------------------------
# Performa model (PRD bagian 11.5)
# ---------------------------------------------------------------------------
@app.route("/performance")
def performance():
    meta = get_metadata()
    best = best_row()

    tabel = _results[[
        "algorithm_label", "method", "accuracy", "precision_1", "recall_1",
        "macro_f1", "weighted_f1", "train_time_sec",
    ]].copy()
    tabel["method"] = tabel["method"].map(METHOD_LABEL).fillna(tabel["method"])
    tabel_rows = [
        {
            "algorithm": r["algorithm_label"],
            "method": r["method"],
            "accuracy": f"{r['accuracy']:.4f}",
            "precision_1": f"{r['precision_1']:.4f}",
            "recall_1": f"{r['recall_1']:.4f}",
            "macro_f1": f"{r['macro_f1']:.4f}",
            "weighted_f1": f"{r['weighted_f1']:.4f}",
            "train_time": f"{r['train_time_sec']:.1f}",
            "is_best": (
                r["algorithm_label"] == best["algorithm_label"]
                and r["method"] == METHOD_LABEL.get(best["method"], best["method"])
            ),
        }
        for _, r in tabel.iterrows()
    ]

    # Data grafik grouped bar macro F1
    pivot = _results.pivot_table(
        index="algorithm_label", columns="method", values="macro_f1"
    )
    algo_labels = list(pivot.index)
    methods = [m for m in METHOD_LABEL if m in pivot.columns]
    chart_datasets = [
        {
            "label": METHOD_LABEL[m],
            "data": [round(float(pivot.loc[a, m]), 4) for a in algo_labels],
        }
        for m in methods
    ]

    # Data grafik waktu training per algoritma (rata-rata seluruh metode)
    waktu = _results.groupby("algorithm_label")["train_time_sec"].mean()
    waktu_labels = list(waktu.index)
    waktu_values = [round(float(v), 2) for v in waktu.values]

    metrics = meta.get("metrik_validasi_stratified_80_20", {})
    cm = metrics.get("confusion_matrix", {})
    return render_template(
        "model_performance.html",
        active="performance",
        tabel_rows=tabel_rows,
        chart_labels=json.dumps(algo_labels),
        chart_datasets=json.dumps(chart_datasets, ensure_ascii=False),
        waktu_labels=json.dumps(waktu_labels),
        waktu_values=json.dumps(waktu_values),
        best=best,
        metrics=metrics,
        cm=cm,
        meta=meta,
    )


# ---------------------------------------------------------------------------
# Riwayat prediksi (PRD bagian 11.6)
# ---------------------------------------------------------------------------
@app.route("/history")
def history():
    rows = database.ambil_riwayat(limit=300)
    total = database.hitung_riwayat()
    return render_template(
        "history.html",
        active="history",
        rows=rows,
        total=total,
        kosong=(total == 0),
    )


@app.route("/history/delete/<int:pred_id>", methods=["POST"])
def history_delete(pred_id: int):
    database.hapus_prediksi(pred_id)
    return redirect(url_for("history"))


@app.route("/history/clear", methods=["POST"])
def history_clear():
    database.hapus_semua_riwayat()
    return redirect(url_for("history"))


# ---------------------------------------------------------------------------
# Error handler (PRD bagian 12 - empty & error state)
# ---------------------------------------------------------------------------
@app.errorhandler(404)
def not_found(_e):
    return render_template("base.html", active="", error_404=True), 404


# ---------------------------------------------------------------------------
if __name__ == "__main__":
    print("=" * 70)
    print("Social Media Sentiment Analysis - Flask App (PRD bagian 11-13)")
    print(f"Model terbaik : {_metadata['model_terbaik']['algorithm_label']}"
          f" + {_metadata['model_terbaik']['method']}"
          f" + {_metadata['model_terbaik']['vectorizer'].upper()}")
    print(f"Jumlah data   : {len(_results)} konfigurasi eksperimen")
    print("URL           : http://127.0.0.1:5000/")
    print("=" * 70)
    app.run(debug=True, host="127.0.0.1", port=5000)
