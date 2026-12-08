"""Membuat slide presentasi Quiz 3 Matdas - Kasus C (jalankan: python build_ppt.py)."""

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.util import Inches, Pt

BG = RGBColor(0x0D, 0x0C, 0x0B)
CARD = RGBColor(0x1C, 0x1A, 0x18)
LINE = RGBColor(0x3A, 0x36, 0x32)
TEXT = RGBColor(0xF2, 0xEF, 0xEA)
MUTED = RGBColor(0xA8, 0xA2, 0x9A)
BLUE = RGBColor(0x8A, 0xB4, 0xF8)
GREEN = RGBColor(0x34, 0xD3, 0x99)
RED = RGBColor(0xF8, 0x71, 0x71)

prs = Presentation()
prs.slide_width = Inches(13.333)
prs.slide_height = Inches(7.5)
BLANK = prs.slide_layouts[6]


def new_slide(title: str, subtitle: str | None = None):
    s = prs.slides.add_slide(BLANK)
    s.background.fill.solid()
    s.background.fill.fore_color.rgb = BG
    tb(s, 0.6, 0.4, 12, 0.8, title, 32, TEXT, bold=True)
    if subtitle:
        tb(s, 0.6, 1.1, 12, 0.5, subtitle, 16, MUTED)
    return s


def tb(s, x, y, w, h, text, size=18, color=TEXT, bold=False, align=PP_ALIGN.LEFT, font="Calibri"):
    box = s.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = box.text_frame
    tf.word_wrap = True
    lines = text.split("\n")
    for i, line in enumerate(lines):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = align
        r = p.add_run()
        r.text = line
        r.font.size = Pt(size)
        r.font.bold = bold
        r.font.color.rgb = color
        r.font.name = font
    return box


def card(s, x, y, w, h, accent=None):
    shp = s.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h))
    shp.adjustments[0] = 0.06
    shp.fill.solid()
    shp.fill.fore_color.rgb = CARD
    shp.line.color.rgb = accent or LINE
    shp.line.width = Pt(1.25)
    shp.shadow.inherit = False
    return shp


def bullets(s, x, y, w, h, items, size=18, color=TEXT):
    box = s.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = box.text_frame
    tf.word_wrap = True
    for i, item in enumerate(items):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.space_after = Pt(10)
        r = p.add_run()
        r.text = "•  " + item
        r.font.size = Pt(size)
        r.font.color.rgb = color
        r.font.name = "Calibri"
    return box


# 1. Judul
s = prs.slides.add_slide(BLANK)
s.background.fill.solid()
s.background.fill.fore_color.rgb = BG
tb(s, 0.9, 2.0, 11.5, 1.2, "Analisis Kekontinuan\nFungsi Potongan", 48, TEXT, bold=True)
tb(s, 0.9, 4.1, 11.5, 0.6, "Quiz 3 Matematika Dasar (RL118) — Kasus C", 22, BLUE)
tb(s, 0.9, 4.8, 11.5, 0.6, "Aplikasi web interaktif berbasis Python + Streamlit", 18, MUTED)
tb(s, 0.9, 6.0, 11.5, 0.8, "Kelompok / Nama: [isi nama & NIM anggota]", 16, MUTED)

# 2. Tujuan
s = new_slide("Tujuan", "Apa yang ingin dicapai aplikasi ini")
goals = [
    ("1", "Menentukan kekontinuan", "Memeriksa apakah fungsi potongan kontinu di titik sambung x = a."),
    ("2", "Menghitung secara akurat", "f(a), limit kiri, dan limit kanan dihitung otomatis dari rumus yang diketik."),
    ("3", "Memvisualisasikan", "Grafik dua cabang, tabel pendekatan, dan langkah substitusi mudah dipahami."),
]
for i, (n, h, d) in enumerate(goals):
    x = 0.6 + i * 4.1
    card(s, x, 2.0, 3.9, 3.6, BLUE if i == 0 else None)
    tb(s, x + 0.3, 2.2, 1, 0.8, n, 40, BLUE, bold=True)
    tb(s, x + 0.3, 3.1, 3.4, 0.6, h, 22, TEXT, bold=True)
    tb(s, x + 0.3, 3.8, 3.4, 1.7, d, 16, MUTED)

# 3. Rumus yang dipakai
s = new_slide("Rumus yang Dipakai", "Model fungsi potongan dan syarat kekontinuan di x = a")
card(s, 0.6, 1.8, 5.6, 2.3, BLUE)
tb(s, 0.9, 1.9, 5.0, 0.5, "Model fungsi", 16, MUTED)
tb(s, 0.9, 2.4, 5.0, 1.6,
   "f(x) = {  f₁(x),   x < a\n           f₂(x),   x ≥ a\n\nContoh: f₁ = px + q,  f₂ = rx² + sx + t  (r boleh 0)",
   17, TEXT, font="Consolas")
card(s, 6.5, 1.8, 6.2, 2.3, GREEN)
tb(s, 6.8, 1.9, 5.6, 0.5, "Nilai yang dihitung", 16, MUTED)
tb(s, 6.8, 2.4, 5.6, 1.7,
   "f(a) = f₂(a)          (aturan x ≥ a)\nlim x→a⁻ f(x) = f₁(a)\nlim x→a⁺ f(x) = f₂(a)\nLoncatan = |limit kanan − limit kiri|",
   17, TEXT, font="Consolas")
card(s, 0.6, 4.4, 12.1, 2.5)
tb(s, 0.9, 4.5, 11.5, 0.5, "Kontinu di x = a  jika dan hanya jika ketiganya terpenuhi:", 18, TEXT, bold=True)
bullets(s, 0.9, 5.1, 11.5, 1.8, [
    "f(a) terdefinisi (dihitung dengan cabang kanan)",
    "Limit kiri = limit kanan (limit ada)",
    "f(a) = nilai limit.   Perbandingan memakai math.isclose (toleransi 10⁻⁹) agar bebas galat floating-point",
], 17)

# 4. Fitur utama
s = new_slide("Fitur Utama", "Seluruh fitur wajib Kasus C + nilai tambah")
req = [
    "Input rumus cabang kiri, kanan, dan titik a",
    "Hitung f(a) dengan aturan x ≥ a",
    "Hitung limit kiri dan limit kanan",
    "Tabel nilai a ± 0.1, 0.01, 0.001",
    "Status kontinu / tidak kontinu + alasan",
    "Grafik dua cabang: ○ batas kiri, ● f(a)",
]
card(s, 0.6, 1.8, 6.4, 5.0, GREEN)
tb(s, 0.9, 1.9, 5.8, 0.5, "Fitur wajib", 20, GREEN, bold=True)
bullets(s, 0.9, 2.5, 5.9, 4.2, [f"{r}" for r in req], 17)
card(s, 7.3, 1.8, 5.4, 5.0, BLUE)
tb(s, 7.6, 1.9, 4.8, 0.5, "Nilai tambah", 20, BLUE, bold=True)
bullets(s, 7.6, 2.5, 4.9, 4.2, [
    "Input rumus bebas: 3x² + 16, (x + 5)³, |x − 1|, dll.",
    "Tombol √ Akar (pangkat 2–10), tampil simbolik",
    "Langkah substitusi otomatis (LaTeX)",
    "6 preset kasus uji satu klik",
    "Tampilan gelap, grafik Plotly bisa zoom/hover",
], 17)

# 5. Alur kerja
s = new_slide("Alur Kerja Program", "Dari rumus yang diketik sampai status kekontinuan")
steps = [
    ("Input", "Rumus kiri,\nkanan, titik a"),
    ("Parsing", "ast aman\n(tanpa eval)"),
    ("Hitung", "f(a), limit kiri,\nlimit kanan"),
    ("Uji", "3 syarat +\nmath.isclose"),
    ("Tampil", "Kartu, tabel,\ngrafik, langkah"),
]
for i, (h, d) in enumerate(steps):
    x = 0.6 + i * 2.5
    card(s, x, 2.3, 2.2, 2.4, BLUE if i == 3 else None)
    tb(s, x, 2.5, 2.2, 0.6, h, 22, BLUE, bold=True, align=PP_ALIGN.CENTER)
    tb(s, x + 0.1, 3.3, 2.0, 1.2, d, 15, MUTED, align=PP_ALIGN.CENTER)
    if i < len(steps) - 1:
        tb(s, x + 2.2, 3.1, 0.3, 0.6, "›", 28, MUTED, align=PP_ALIGN.CENTER)
card(s, 0.6, 5.1, 12.1, 1.8)
bullets(s, 0.9, 5.25, 11.5, 1.6, [
    "math_engine.py — logika matematika;  app.py — tampilan Streamlit;  styles.css — tema;  test_math.py — 15 uji otomatis",
    "Library: Streamlit (web), Plotly (grafik), NumPy (titik grafik), Pandas",
], 16)

# 6. Hasil pengujian
s = new_slide("Hasil Pengujian", "Hasil aplikasi sama dengan perhitungan manual (semua lulus)")
rows = [
    ("Kasus", "f₁(x)", "f₂(x)", "a", "Limit kiri", "Limit kanan", "f(a)", "Status"),
    ("1", "x + 1", "x² − 1", "2", "3", "3", "3", "Kontinu"),
    ("2 (a negatif)", "x + 1", "x² − 1", "−1", "0", "0", "0", "Kontinu"),
    ("3", "x", "x² + 2", "1", "1", "3", "3", "Tidak kontinu"),
    ("4 (r = 0)", "3x − 1", "2x + 1", "0", "−1", "1", "1", "Tidak kontinu"),
    ("5 (r = 0)", "2x + 1", "x + 3", "2", "5", "5", "5", "Kontinu"),
    ("6 (kubik)", "(x+4)³", "8", "−2", "8", "8", "8", "Kontinu"),
]
widths = [1.9, 1.5, 1.5, 0.8, 1.4, 1.5, 0.9, 2.6]
tbl = s.shapes.add_table(len(rows), len(rows[0]), Inches(0.6), Inches(1.9), Inches(sum(widths)), Inches(4.2)).table
for j, w in enumerate(widths):
    tbl.columns[j].width = Inches(w)
for i, row in enumerate(rows):
    for j, val in enumerate(row):
        c = tbl.cell(i, j)
        c.fill.solid()
        c.fill.fore_color.rgb = LINE if i == 0 else CARD
        c.vertical_anchor = MSO_ANCHOR.MIDDLE
        p = c.text_frame.paragraphs[0]
        p.alignment = PP_ALIGN.CENTER if j else PP_ALIGN.LEFT
        r = p.add_run()
        r.text = val
        r.font.size = Pt(16)
        r.font.name = "Calibri"
        r.font.bold = i == 0 or j == 7
        if i > 0 and j == 7:
            r.font.color.rgb = GREEN if val == "Kontinu" else RED
        else:
            r.font.color.rgb = TEXT
tb(s, 0.6, 6.4, 12, 0.6, "Kasus 1–4 adalah kasus uji wajib dari soal; kasus 5–6 tambahan. Semua dicek oleh 15 unit test otomatis.", 15, MUTED)

# 7. Contoh perhitungan manual vs aplikasi
s = new_slide("Contoh: Manual vs Aplikasi", "Kasus 3 — f₁(x) = x, f₂(x) = x² + 2, a = 1")
card(s, 0.6, 1.8, 6.0, 4.4)
tb(s, 0.9, 1.9, 5.4, 0.5, "Perhitungan manual", 20, BLUE, bold=True)
tb(s, 0.9, 2.5, 5.4, 3.6,
   "f(1) = 1² + 2 = 3        (x ≥ a)\nlim x→1⁻ f(x) = 1\nlim x→1⁺ f(x) = 1² + 2 = 3\n\n1 ≠ 3  →  limit tidak ada\nTidak kontinu, loncatan = |3 − 1| = 2",
   18, TEXT, font="Consolas")
card(s, 6.9, 1.8, 5.8, 4.4, GREEN)
tb(s, 7.2, 1.9, 5.2, 0.5, "Hasil aplikasi", 20, GREEN, bold=True)
bullets(s, 7.2, 2.5, 5.2, 3.6, [
    "Nilai f(1) = 3",
    "Limit kiri = 1, limit kanan = 3",
    "Status: Tidak Kontinu, loncatan 2",
    "Grafik: ○ di (1, 1) terpisah dari ● di (1, 3)",
    "Tabel pendekatan kiri → 1, kanan → 3",
], 18)

# 8. Kesimpulan
s = new_slide("Kesimpulan")
card(s, 0.6, 1.5, 12.1, 2.6, GREEN)
bullets(s, 0.9, 1.7, 11.5, 2.4, [
    "Aplikasi menghitung f(a), limit kiri/kanan, dan status kekontinuan secara akurat",
    "Input bebas diubah langsung dan hasilnya konsisten dengan hitungan manual, termasuk r = 0 dan a negatif",
    "Grafik, tabel pendekatan, dan langkah substitusi membantu memahami konsep",
], 19)
card(s, 0.6, 4.4, 12.1, 2.4)
tb(s, 0.9, 4.5, 11.5, 0.5, "Pernyataan penggunaan AI", 20, BLUE, bold=True)
tb(s, 0.9, 5.1, 11.5, 1.7,
   "AI digunakan untuk membantu menulis kode Python/Streamlit dan tampilan. "
   "Perancangan fitur, pemilihan kasus uji, serta verifikasi hasil dengan perhitungan manual dilakukan oleh kelompok.\n"
   "Pembagian peran: [isi nama anggota dan kontribusinya]",
   16, MUTED)

out = "Slide_Presentasi_Kasus_C.pptx"
prs.save(out)
print("saved", out)
