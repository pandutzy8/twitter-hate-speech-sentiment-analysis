"""Penyusun isi Laporan.docx sesuai LAPORAN.md (bagian 6, 12).

Aturan:
    * Cover TIDAK disentuh (hanya menambah konten setelahnya).
    * Seluruh angka berasal dari hasil eksperimen aktual (results.csv,
      reports/*.md, dataset processed) - tidak ada angka fiktif.
    * Tanpa materi web application (keputusan pemilik laporan).

Cara menjalankan (dari folder sentiment-analysis):
    venv\\Scripts\\python -m src.build_report
"""
from __future__ import annotations

import sys
from pathlib import Path

import docx
from docx.enum.section import WD_SECTION
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_TAB_ALIGNMENT, WD_TAB_LEADER
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor

from .config import BASE_DIR

DOCX_PATH = BASE_DIR / "Laporan.docx"
FIG_DIR = BASE_DIR / "results" / "figures"

# lebar maksimum tabel/gambar pada area teks A4 margin 1" (8,27" - 2")
MAX_TABLE_WIDTH = 6.2

# penghitung caption gambar & tabel (oto mengikuti urutan dokumen)
_count = {"gambar": 0, "tabel": 0}


# ---------------------------------------------------------------------------
# Helper format
# ---------------------------------------------------------------------------
def _fmt(run, size=12, bold=False, italic=False, color="000000"):
    run.font.name = "Times New Roman"
    run.font.size = Pt(size)
    run.bold = bold
    run.italic = italic
    run.font.color.rgb = RGBColor.from_string(color)
    rpr = run._element.get_or_add_rPr()
    rfonts = rpr.get_or_add_rFonts()
    rfonts.set(qn("w:eastAsia"), "Times New Roman")
    rfonts.set(qn("w:cs"), "Times New Roman")
    return run


def _add_runs(p, text, size, bold, italic):
    """Tambahkan run; sintaks **tebal** didukung."""
    for i, bagian in enumerate(text.split("**")):
        if bagian == "":
            continue
        _fmt(p.add_run(bagian), size=size, bold=(bold or i % 2 == 1),
             italic=italic)


def para(doc, text, size=12, bold=False, italic=False, align="justify",
         line_spacing=1.5, space_after=6, indent=None, space_before=0):
    p = doc.add_paragraph()
    p.alignment = {
        "justify": WD_ALIGN_PARAGRAPH.JUSTIFY,
        "center": WD_ALIGN_PARAGRAPH.CENTER,
        "left": WD_ALIGN_PARAGRAPH.LEFT,
        "right": WD_ALIGN_PARAGRAPH.RIGHT,
    }[align]
    pf = p.paragraph_format
    pf.line_spacing = line_spacing
    pf.space_after = Pt(space_after)
    pf.space_before = Pt(space_before)
    if indent is not None:
        pf.left_indent = Inches(indent)
    _add_runs(p, text, size=size, bold=bold, italic=italic)
    return p


def h1(doc, text):
    """Judul BAB (Heading 1): rata tengah, 16 pt tebal."""
    p = doc.add_paragraph(style="Heading 1")
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    pf = p.paragraph_format
    pf.space_before = Pt(0)
    pf.space_after = Pt(12)
    pf.line_spacing = 1.0
    pf.keep_with_next = True
    _fmt(p.add_run(text), size=16, bold=True)
    return p


def h2(doc, text):
    """Sub-bab (Heading 2): 14 pt tebal."""
    p = doc.add_paragraph(style="Heading 2")
    p.alignment = WD_ALIGN_PARAGRAPH.LEFT
    pf = p.paragraph_format
    pf.space_before = Pt(14)
    pf.space_after = Pt(6)
    pf.line_spacing = 1.0
    pf.keep_with_next = True
    _fmt(p.add_run(text), size=14, bold=True)
    return p


def h3(doc, text):
    """Sub-sub-bab (Heading 3): 12 pt tebal."""
    p = doc.add_paragraph(style="Heading 3")
    p.alignment = WD_ALIGN_PARAGRAPH.LEFT
    pf = p.paragraph_format
    pf.space_before = Pt(10)
    pf.space_after = Pt(4)
    pf.line_spacing = 1.0
    pf.keep_with_next = True
    _fmt(p.add_run(text), size=12, bold=True)
    return p


def bullets(doc, items, indent=0.35):
    for it in items:
        p = para(doc, f"•   {it}", indent=indent, space_after=3)
        p.paragraph_format.first_line_indent = Inches(-0.25)


def numbered(doc, items, indent=0.35):
    for i, it in enumerate(items, 1):
        p = para(doc, f"{i}.   {it}", indent=indent, space_after=3)
        p.paragraph_format.first_line_indent = Inches(-0.3)


def page_break(doc):
    p = doc.add_paragraph()
    p.paragraph_format.space_after = Pt(0)
    p.add_run().add_break(docx.enum.text.WD_BREAK.PAGE)


def gambar(doc, nama, judul, lebar=6.0):
    """Sisipkan gambar dari results/figures + caption 'Gambar N.'."""
    _count["gambar"] += 1
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(8)
    p.paragraph_format.space_after = Pt(3)
    p.paragraph_format.line_spacing = 1.0
    p.add_run().add_picture(str(FIG_DIR / nama), width=Inches(lebar))

    cap = doc.add_paragraph()
    cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
    cap.paragraph_format.space_after = Pt(10)
    cap.paragraph_format.line_spacing = 1.0
    _fmt(cap.add_run(f"Gambar {_count['gambar']}. "), size=10, bold=True)
    _fmt(cap.add_run(judul), size=10)
    return _count["gambar"]


def tabel(doc, judul, headers, rows, lebar_kolom=None, ukuran=9,
          rata_tengah=False):
    """Tabel ber-'Tabel N.' di atas, gaya Table Grid, header disorot."""
    _count["tabel"] += 1
    cap = doc.add_paragraph()
    cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
    cap.paragraph_format.space_before = Pt(8)
    cap.paragraph_format.space_after = Pt(3)
    cap.paragraph_format.line_spacing = 1.0
    _fmt(cap.add_run(f"Tabel {_count['tabel']}. "), size=10, bold=True)
    _fmt(cap.add_run(judul), size=10)

    tbl = doc.add_table(rows=1 + len(rows), cols=len(headers))
    try:
        tbl.style = "Table Grid"
    except KeyError:
        tbl.style = "TableGrid"
    tbl.autofit = False

    def isi(cell, teks, bold=False, rata=None):
        cell.text = ""
        p = cell.paragraphs[0]
        p.alignment = rata or (
            WD_ALIGN_PARAGRAPH.CENTER if rata_tengah else
            WD_ALIGN_PARAGRAPH.LEFT
        )
        pf = p.paragraph_format
        pf.space_before = Pt(2)
        pf.space_after = Pt(2)
        pf.line_spacing = 1.0
        # dukung sintaks **tebal** di isi sel
        for k, bagian in enumerate(str(teks).split("**")):
            if bagian == "":
                continue
            _fmt(p.add_run(bagian), size=ukuran,
                 bold=(bold or k % 2 == 1))

    def shade(cell, fill):
        tcpr = cell._tc.get_or_add_tcPr()
        shd = OxmlElement("w:shd")
        shd.set(qn("w:val"), "clear")
        shd.set(qn("w:fill"), fill)
        tcpr.append(shd)

    for j, h in enumerate(headers):
        c = tbl.rows[0].cells[j]
        isi(c, h, bold=True, rata=WD_ALIGN_PARAGRAPH.CENTER)
        shade(c, "D9E2F3")

    for i, baris in enumerate(rows, 1):
        for j, v in enumerate(baris):
            c = tbl.rows[i].cells[j]
            rata = (WD_ALIGN_PARAGRAPH.LEFT if j == 0 and len(headers) > 1
                    else None)
            isi(c, v, rata=rata)

    if lebar_kolom:
        # jaga agar tabel tidak melebihi lebar area teks (6,27")
        total = sum(lebar_kolom)
        if total > MAX_TABLE_WIDTH:
            skala = MAX_TABLE_WIDTH / total
            lebar_kolom = [w * skala for w in lebar_kolom]
        for j, w in enumerate(lebar_kolom):
            for row in tbl.rows:
                row.cells[j].width = Inches(w)

    # baris header diulang otomatis saat tabel melewati halaman
    trpr = tbl.rows[0]._tr.get_or_add_trPr()
    tbl_header = OxmlElement("w:tblHeader")
    tbl_header.set(qn("w:val"), "true")
    trpr.append(tbl_header)

    doc.add_paragraph().paragraph_format.space_after = Pt(4)
    return _count["tabel"]


# ---------------------------------------------------------------------------
# Daftar isi (field TOC) & nomor halaman
# ---------------------------------------------------------------------------
def add_toc(doc):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_after = Pt(12)
    p.paragraph_format.line_spacing = 1.0
    _fmt(p.add_run("DAFTAR ISI"), size=16, bold=True)

    p = doc.add_paragraph()
    p.paragraph_format.line_spacing = 1.5

    r1 = p.add_run()
    fld = OxmlElement("w:fldChar")
    fld.set(qn("w:fldCharType"), "begin")
    fld.set(qn("w:dirty"), "true")
    r1._r.append(fld)

    r2 = p.add_run()
    instr = OxmlElement("w:instrText")
    instr.set(qn("xml:space"), "preserve")
    instr.text = 'TOC \\o "1-3" \\h \\z \\u'
    r2._r.append(instr)

    r3 = p.add_run()
    sep = OxmlElement("w:fldChar")
    sep.set(qn("w:fldCharType"), "separate")
    r3._r.append(sep)

    _fmt(p.add_run(
        "Daftar isi akan terisi otomatis saat dokumen dibuka di Microsoft "
        "Word. Bila belum, tekan Ctrl+A lalu F9 untuk memperbarui."),
        size=10, italic=True)

    r4 = p.add_run()
    end = OxmlElement("w:fldChar")
    end.set(qn("w:fldCharType"), "end")
    r4._r.append(end)

    # minta Word memperbarui field saat dokumen dibuka
    el = OxmlElement("w:updateFields")
    el.set(qn("w:val"), "true")
    doc.settings.element.append(el)


def set_page_numbers(section):
    """Nomor halaman di footer, mulai dari 1 (section baru setelah cover)."""
    section.footer.is_linked_to_previous = False
    footer = section.footer
    p = footer.paragraphs[0] if footer.paragraphs else footer.add_paragraph()
    p.text = ""
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER

    r = p.add_run()
    _fmt(r, size=10)
    fld_begin = OxmlElement("w:fldChar")
    fld_begin.set(qn("w:fldCharType"), "begin")
    instr = OxmlElement("w:instrText")
    instr.set(qn("xml:space"), "preserve")
    instr.text = " PAGE "
    fld_end = OxmlElement("w:fldChar")
    fld_end.set(qn("w:fldCharType"), "end")
    r._r.append(fld_begin)
    r._r.append(instr)
    r._r.append(fld_end)

    # nomor halaman mulai dari 1 pada section ini (cover = section terpisah)
    sectPr = section._sectPr
    pgnum = OxmlElement("w:pgNumType")
    pgnum.set(qn("w:start"), "1")
    cols = sectPr.find(qn("w:cols"))
    if cols is not None:
        cols.addprevious(pgnum)
    else:
        sectPr.append(pgnum)


# ---------------------------------------------------------------------------
# Polish: lebar tabel, header berulang, daftar gambar & daftar tabel
# ---------------------------------------------------------------------------
def _add_bookmark(paragraph, name, bid):
    """Beri bookmark pada paragraf caption agar bisa dirujuk PAGEREF."""
    start = OxmlElement("w:bookmarkStart")
    start.set(qn("w:id"), str(bid))
    start.set(qn("w:name"), name)
    end = OxmlElement("w:bookmarkEnd")
    end.set(qn("w:id"), str(bid))
    ppr = paragraph._p.pPr
    if ppr is not None:
        ppr.addnext(start)
    else:
        paragraph._p.insert(0, start)
    paragraph._p.append(end)


def _pageref_entry(doc, teks, bookmark_name):
    """Satu baris daftar: teks + titik-titik + field PAGEREF."""
    p = doc.add_paragraph()
    pf = p.paragraph_format
    pf.line_spacing = 1.0
    pf.space_before = Pt(0)
    pf.space_after = Pt(2)
    pf.left_indent = Inches(0.3)
    pf.first_line_indent = Inches(-0.3)
    pf.tab_stops.add_tab_stop(Inches(6.1), WD_TAB_ALIGNMENT.RIGHT,
                              WD_TAB_LEADER.DOTS)
    _fmt(p.add_run(teks), size=11)
    _fmt(p.add_run("\t"), size=11)

    fld = OxmlElement("w:fldSimple")
    fld.set(qn("w:instr"), f" PAGEREF {bookmark_name} \\h ")
    r = OxmlElement("w:r")
    t = OxmlElement("w:t")
    t.text = ""
    r.append(t)
    fld.append(r)
    p._p.append(fld)
    return p


def polish_document(doc) -> None:
    """Perapian akhir pada dokumen yang sudah berisi (idempoten)."""
    # 1) normalisasi lebar tabel agar tidak melebihi area teks
    for tbl in doc.tables:
        row0 = tbl.rows[0]
        lebar = [(c.width.inches if c.width else 0) for c in row0.cells]
        total = sum(lebar)
        if total > MAX_TABLE_WIDTH + 0.01:
            skala = MAX_TABLE_WIDTH / total
            for row in tbl.rows:
                for j, c in enumerate(row.cells):
                    if j < len(lebar) and lebar[j]:
                        c.width = Inches(lebar[j] * skala)

        # 2) baris header diulang saat tabel melewati halaman
        trpr = tbl.rows[0]._tr.get_or_add_trPr()
        if trpr.find(qn("w:tblHeader")) is None:
            th = OxmlElement("w:tblHeader")
            th.set(qn("w:val"), "true")
            trpr.append(th)

    # 3) kumpulkan caption + pasang bookmark (lewati bila sudah dipasang)
    if any(p.text.strip() == "DAFTAR GAMBAR" for p in doc.paragraphs):
        return  # daftar & bookmark sudah pernah dipasang

    cap_gambar, cap_tabel = [], []
    bid = 9000
    for p in doc.paragraphs:
        teks = p.text.strip()
        if teks.startswith("Gambar ") and ". " in teks[:12]:
            n = int(teks.split(".")[0].split()[1])
            _add_bookmark(p, f"_LapG{n}", bid)
            bid += 1
            cap_gambar.append((teks, f"_LapG{n}"))
        elif teks.startswith("Tabel ") and ". " in teks[:12]:
            n = int(teks.split(".")[0].split()[1])
            _add_bookmark(p, f"_LapT{n}", bid)
            bid += 1
            cap_tabel.append((teks, f"_LapT{n}"))
    cap_gambar.sort(key=lambda x: int(x[0].split(".")[0].split()[1]))
    cap_tabel.sort(key=lambda x: int(x[0].split(".")[0].split()[1]))

    # 4) sisipkan daftar gambar & daftar tabel tepat sebelum BAB I
    bab1_p = next((p for p in doc.paragraphs
                   if p.text.strip() == "BAB I PENDAHULUAN"), None)
    if bab1_p is None:
        return

    blok = []  # paragraf-paragraf yang akan dipindah sebelum BAB I

    judul = doc.add_paragraph()
    judul.alignment = WD_ALIGN_PARAGRAPH.CENTER
    judul.paragraph_format.space_before = Pt(0)
    judul.paragraph_format.space_after = Pt(10)
    _fmt(judul.add_run("DAFTAR GAMBAR"), size=16, bold=True)
    blok.append(judul)

    for teks, bm in cap_gambar:
        blok.append(_pageref_entry(doc, teks, bm))

    sp = doc.add_paragraph()
    sp.paragraph_format.space_after = Pt(6)
    blok.append(sp)

    judul2 = doc.add_paragraph()
    judul2.alignment = WD_ALIGN_PARAGRAPH.CENTER
    judul2.paragraph_format.space_before = Pt(6)
    judul2.paragraph_format.space_after = Pt(10)
    _fmt(judul2.add_run("DAFTAR TABEL"), size=16, bold=True)
    blok.append(judul2)

    for teks, bm in cap_tabel:
        blok.append(_pageref_entry(doc, teks, bm))

    # page break sebelum BAB I
    pb = doc.add_paragraph()
    pb.paragraph_format.space_after = Pt(0)
    pb.add_run().add_break(docx.enum.text.WD_BREAK.PAGE)
    blok.append(pb)

    for p in blok:
        bab1_p._p.addprevious(p._p)


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------
def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    if not DOCX_PATH.exists():
        raise SystemExit(f"{DOCX_PATH} tidak ditemukan")

    doc = docx.Document(str(DOCX_PATH))

    # --- jaminan: cover utuh ---
    cover_awal = doc.paragraphs[0].text
    if not cover_awal.startswith("IMPLEMENTASI MACHINE LEARNING"):
        raise SystemExit(
            "Cover tidak dikenali (judul berubah?) - batal agar tidak "
            f"merusak cover. Judul saat ini: {cover_awal[:60]!r}")
    n_cover = len(doc.paragraphs)
    print(f"[OK] Cover terverifikasi ({n_cover} paragraf cover)")

    # --- cegah penulisan ganda (script ini MENAMBAH, bukan mengganti) ---
    sudah_ada = any(p.text.strip() == "BAB I PENDAHULUAN"
                    for p in doc.paragraphs)
    if sudah_ada:
        raise SystemExit(
            "Isi laporan sudah ada di Laporan.docx (BAB I ditemukan). "
            "Batal agar konten tidak terduplikasi. Hapus isi laporan "
            "terlebih dahulu bila ingin menulis ulang.")

    # --- section baru setelah cover: nomor halaman mulai 1 ---
    section = doc.add_section(WD_SECTION.NEW_PAGE)
    set_page_numbers(section)
    print("[OK] Section baru + nomor halaman setelah cover")

    # --- gaya heading (hanya memengaruhi paragraf baru) ---
    for nama, ukuran in (("Heading 1", 16), ("Heading 2", 14), ("Heading 3", 12)):
        st = doc.styles[nama]
        st.font.name = "Times New Roman"
        st.font.size = Pt(ukuran)
        st.font.bold = True
        st.font.color.rgb = RGBColor(0, 0, 0)
        st.element.rPr.rFonts.set(qn("w:eastAsia"), "Times New Roman")

    add_toc(doc)
    page_break(doc)

    from .report_bab import (bab1, bab2, bab3, bab4, bab5, daftar_pustaka)
    bab1(doc)
    page_break(doc)
    bab2(doc)
    page_break(doc)
    bab3(doc)
    page_break(doc)
    bab4(doc)
    page_break(doc)
    bab5(doc)
    page_break(doc)
    daftar_pustaka(doc)

    polish_document(doc)

    doc.core_properties.title = (
        "Implementasi Machine Learning untuk Klasifikasi Hate Speech pada "
        "Data Twitter Menggunakan Bag of Words dan Penanganan Imbalanced Data"
    )
    doc.save(str(DOCX_PATH))

    print(f"[OK] Laporan.docx disimpan: {DOCX_PATH}")
    print(f"[OK] Total: {len(doc.inline_shapes)} gambar, "
          f"{len(doc.tables)} tabel")


if __name__ == "__main__":
    main()
