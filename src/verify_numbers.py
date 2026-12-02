"""Telusuri ulang angka tabel BAB IV di Laporan.docx ke results.csv."""
import sys
from pathlib import Path

import docx
import pandas as pd

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

res = pd.read_csv("models/results.csv")
d = docx.Document("Laporan.docx")

aktual = {}
for _, r in res.iterrows():
    aktual[f"{r['algorithm']}|{r['method']}"] = r

MODEL_MAP = {
    "Logistic Regression": "logreg",
    "Random Forest": "rf",
    "Decision Tree": "dt",
    "SVC (linear kernel)": "svc",
    "SVC (linear)": "svc",
}
METHOD_MAP = {
    "baseline": "baseline",
    "class weight": "class_weight",
    "class_weight": "class_weight",
    "undersampling": "undersampling",
    "oversampling": "oversampling",
    "SMOTE": "smote",
}


def angka(s):
    s = s.strip().replace("—", "").replace("−", "-").replace(",", ".")
    try:
        return float(s)
    except ValueError:
        return None


def tabel_setelah(doc, caption_prefix):
    # mulai pencarian dari BAB I agar entri daftar gambar/tabel tidak ikut
    start = next(i for i, p in enumerate(doc.paragraphs)
                 if p.text.strip() == "BAB I PENDAHULUAN")
    for p in doc.paragraphs[start:]:
        if p.text.strip().startswith(caption_prefix):
            el = p._p
            while el is not None:
                el = el.getnext()
                if el is None:
                    return None
                if el.tag.endswith("}tbl"):
                    for t in doc.tables:
                        if t._tbl is el:
                            return t
    return None


errs = []

# --- Tabel 12: evaluasi 4 model baseline ---
t12 = tabel_setelah(d, "Tabel 12.")
assert t12 is not None, "Tabel 12 tidak ditemukan"
for row in t12.rows[1:]:
    v = [c.text.strip() for c in row.cells]
    mk = MODEL_MAP[v[0]]
    s = aktual[f"{mk}|baseline"]
    cek = [("acc", angka(v[1]), round(s["accuracy"], 4)),
           ("p1", angka(v[2]), round(s["precision_1"], 4)),
           ("r1", angka(v[3]), round(s["recall_1"], 4)),
           ("f1_1", angka(v[4]), round(s["f1_1"], 4)),
           ("f1m", angka(v[5]), round(s["macro_f1"], 4))]
    for nm, dd, ds in cek:
        if dd is None or abs(dd - ds) > 5e-5:
            errs.append(f"T12 {v[0]} {nm}: dok={dd} sumber={ds}")
print("Tabel 12 (4 model x 5 metrik):",
      "SESUAI" if not errs else f"MISMATCH {errs}")

# --- Tabel 14: seluruh 20 konfigurasi ---
errs14 = []
t14 = tabel_setelah(d, "Tabel 14.")
assert t14 is not None, "Tabel 14 tidak ditemukan"
print("Tabel 14 baris data:", len(t14.rows) - 1)
for row in t14.rows[1:]:
    v = [c.text.strip() for c in row.cells]
    mk, mm = MODEL_MAP.get(v[0]), METHOD_MAP.get(v[1])
    if not mk or not mm:
        errs14.append(f"label tak dikenal: {v[0]}/{v[1]}")
        continue
    s = aktual[f"{mk}|{mm}"]
    cek = [("acc", angka(v[2]), round(s["accuracy"], 4)),
           ("p1", angka(v[3]), round(s["precision_1"], 4)),
           ("r1", angka(v[4]), round(s["recall_1"], 4)),
           ("f1m", angka(v[5]), round(s["macro_f1"], 4)),
           ("waktu", angka(v[7]), round(s["train_time_sec"], 1))]
    for nm, dd, ds in cek:
        if dd is None or abs(dd - ds) > 0.051:
            errs14.append(f"{v[0]}/{v[1]} {nm}: dok={dd} sumber={ds}")
    # delta macro F1 vs baseline
    delta = angka(v[6])
    base = round(aktual[f"{mk}|baseline"]["macro_f1"], 4)
    if delta is not None:
        if abs(delta - (round(s["macro_f1"], 4) - base)) > 5e-5:
            errs14.append(f"{v[0]}/{v[1]} delta: dok={delta} "
                          f"harusnya={round(s['macro_f1'], 4) - base}")
print("Tabel 14 (20 konfigurasi, 5 metrik + waktu + delta):",
      "SESUAI" if not errs14 else f"MISMATCH {errs14[:10]}")

# --- Tabel 13: confusion matrix (kolom tn/fp/fn/tp di results.csv) ---
errs13 = []
t13 = tabel_setelah(d, "Tabel 13.")
for row in t13.rows[1:]:
    v = [c.text.strip() for c in row.cells]
    mk = MODEL_MAP[v[0]]
    s = aktual[f"{mk}|baseline"]
    dok = tuple(int(x.replace(".", "")) for x in v[1:5])
    src = tuple(int(s[k]) for k in ("tn", "fp", "fn", "tp"))
    if dok != src:
        errs13.append(f"{v[0]}: dok={dok} sumber={src}")
print("Tabel 13 (confusion matrix 4 model):",
      "SESUAI" if not errs13 else f"MISMATCH {errs13}")

# --- Tabel 6 & 9: pembagian & distribusi label dari data processed ---
from src.config import PROCESSED_DIR
proc = pd.read_csv(Path(PROCESSED_DIR) / "train_preprocessed.csv",
                   encoding="utf-8")
n0, n1 = int((proc.label == 0).sum()), int((proc.label == 1).sum())
print(f"processed: total={len(proc)} kelas0={n0} kelas1={n1} "
      f"({n0/len(proc)*100:.2f}% / {n1/len(proc)*100:.2f}%)")

t9 = tabel_setelah(d, "Tabel 9.")
v9 = [[c.text.strip() for c in r.cells] for r in t9.rows[1:]]
ok9 = (v9[0][2] == f"{n0:,}".replace(",", ".")
       and v9[1][2] == f"{n1:,}".replace(",", ".")
       and v9[2][2] == f"{len(proc):,}".replace(",", "."))
print("Tabel 9 (distribusi label):", "SESUAI" if ok9 else f"MISMATCH {v9}")

# split stratified (Tabel 6) harus identik dengan hasil train_test_split
import numpy as np
from sklearn.model_selection import train_test_split
y = proc["label"].to_numpy()
idx = np.arange(len(y))
tr, va = train_test_split(idx, test_size=0.2, stratify=y, random_state=42)
exp = {"train": (len(tr), int(y[tr].sum())),
       "val": (len(va), int(y[va].sum()))}
print(f"split aktual: train={exp['train'][0]} (k1={exp['train'][1]}), "
      f"val={exp['val'][0]} (k1={exp['val'][1]})")
t6 = tabel_setelah(d, "Tabel 6.")
v6 = [[c.text.strip() for c in r.cells] for r in t6.rows[1:]]
ok6 = (v6[0][1] == f"{exp['train'][0]:,}".replace(",", ".")
       and v6[0][3] == f"{exp['train'][1]:,}".replace(",", ".")
       and v6[1][1] == f"{exp['val'][0]:,}".replace(",", ".")
       and v6[1][3] == f"{exp['val'][1]:,}".replace(",", "."))
print("Tabel 6 (pembagian split):", "SESUAI" if ok6 else f"MISMATCH {v6}")

print()
print("KESIMPULAN:", "SEMUA ANGKA TERTELUSUR"
      if not (errs or errs14 or errs13) else "ADA MISMATCH")
