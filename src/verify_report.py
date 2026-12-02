"""Verifikasi akhir Laporan.docx: field PAGEREF, lebar tabel, struktur."""
import re
import sys
import zipfile

import docx
from docx.oxml.ns import qn

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

# --- PAGEREF & bookmark dari XML ---
with zipfile.ZipFile("Laporan.docx") as z:
    xml = z.read("word/document.xml").decode("utf-8")
    settings = z.read("word/settings.xml").decode("utf-8")

pageref = re.findall(r"PAGEREF (_Lap[GT]\d+)", xml)
bms = re.findall(r'w:bookmarkStart[^>]*w:name="(_Lap[GT]\d+)"', xml)
print(f"PAGEREF: {len(pageref)} | bookmark: {len(bms)}")
print("referensi tanpa bookmark:",
      [x for x in pageref if x not in bms] or "tidak ada")
print("bookmark tanpa referensi:",
      [x for x in bms if x not in pageref] or "tidak ada")
print("updateFields:", "w:updateFields" in settings)

# --- struktur urutan ---
d = docx.Document("Laporan.docx")
paras = [p.text.strip() for p in d.paragraphs]
i_toc = next(i for i, t in enumerate(paras) if t == "DAFTAR ISI")
i_dg = next(i for i, t in enumerate(paras) if t == "DAFTAR GAMBAR")
i_dt = next(i for i, t in enumerate(paras) if t == "DAFTAR TABEL")
i_bab1 = next(i for i, t in enumerate(paras) if t == "BAB I PENDAHULUAN")
print(f"urutan: TOC@{i_toc} < DAFTAR GAMBAR@{i_dg} < "
      f"DAFTAR TABEL@{i_dt} < BAB I@{i_bab1}: "
      f"{i_toc < i_dg < i_dt < i_bab1}")

# isi daftar
n_dg = sum(1 for t in paras[i_dg:i_dt] if t.startswith("Gambar "))
n_dt = sum(1 for t in paras[i_dt:i_bab1] if t.startswith("Tabel "))
print(f"isi daftar: {n_dg} gambar, {n_dt} tabel")

# --- lebar tabel ---
max_w = 0.0
masalah = []
for i, tb in enumerate(d.tables, 1):
    w = sum((c.width.inches if c.width else 0) for c in tb.rows[0].cells)
    max_w = max(max_w, w)
    if w > 6.28:
        masalah.append((i, round(w, 2)))
print(f"lebar tabel terbesar: {max_w:.2f} in (maks area teks 6,27) | "
      f"melebihi: {masalah or 'tidak ada'}")

# --- header repeat ---
n_hdr = sum(
    1 for tb in d.tables
    if tb.rows[0]._tr.get_or_add_trPr().find(qn("w:tblHeader")) is not None)
print(f"header repeat: {n_hdr}/{len(d.tables)} tabel")

# --- cover & konten ---
print("cover paragraf 0:", repr(paras[0][:60]))
print(f"total paragraf: {len(paras)} | tabel: {len(d.tables)} | "
      f"gambar: {len(d.inline_shapes)}")

# --- section & footer ---
print("jumlah section:", len(d.sections))
for i, s in enumerate(d.sections):
    has_pgnum = s._sectPr.find(qn("w:pgNumType")) is not None
    print(f"  section {i}: pgNumType={has_pgnum}, "
          f"footer linked={s.footer.is_linked_to_previous}")
