"""
Build a python-docx reference template with:
  - A4 page, 2 cm margins
  - Title page (1 column)
  - Section break → 2-column body
  - Custom styles for Title, Heading 1-3, Body, Caption
Pandoc consumes this via --reference-doc to clone styles + section properties.
"""
from docx import Document
from docx.shared import Cm, Pt, RGBColor
from docx.enum.section import WD_SECTION_START
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_LINE_SPACING
from docx.oxml.ns import qn
from docx.oxml import OxmlElement
from pathlib import Path

doc = Document()

# === Page geometry: A4 + tight margins ===
sec0 = doc.sections[0]
sec0.page_height = Cm(29.7)
sec0.page_width = Cm(21.0)
sec0.top_margin = Cm(2.0)
sec0.bottom_margin = Cm(2.0)
sec0.left_margin = Cm(2.0)
sec0.right_margin = Cm(2.0)

def set_cols(section, num=2, space_pt=24):
    """Set the column count for a docx section."""
    sectPr = section._sectPr
    cols = sectPr.find(qn("w:cols"))
    if cols is None:
        cols = OxmlElement("w:cols")
        sectPr.append(cols)
    cols.set(qn("w:num"), str(num))
    cols.set(qn("w:space"), str(int(space_pt * 20)))  # twentieths of a point
    cols.set(qn("w:equalWidth"), "1")

# Section 0 → 2 columns by default; pandoc body inherits this
set_cols(sec0, num=2, space_pt=22)

# === Custom styles ===
styles = doc.styles

def restyle(name, font="Source Sans Pro", size=10, bold=False,
            color=(0x1A, 0x1A, 0x1A), space_before=0, space_after=4,
            line=1.25, align=None):
    s = styles[name]
    f = s.font
    f.name = font
    f.size = Pt(size)
    f.bold = bold
    f.color.rgb = RGBColor(*color)
    pf = s.paragraph_format
    pf.space_before = Pt(space_before)
    pf.space_after = Pt(space_after)
    pf.line_spacing_rule = WD_LINE_SPACING.MULTIPLE
    pf.line_spacing = line
    if align is not None:
        pf.alignment = align
    return s

restyle("Normal",     font="Source Sans Pro", size=10, color=(0x1A,0x1A,0x1A),
        space_after=4, line=1.30, align=WD_ALIGN_PARAGRAPH.JUSTIFY)
restyle("Title",      font="Source Sans Pro", size=22, bold=True,
        color=(0x0A,0x0A,0x0A), space_after=12, line=1.10,
        align=WD_ALIGN_PARAGRAPH.LEFT)
restyle("Heading 1",  font="Source Sans Pro", size=14, bold=True,
        color=(0xB8,0x46,0x10), space_before=12, space_after=4, line=1.15)
restyle("Heading 2",  font="Source Sans Pro", size=12, bold=True,
        color=(0x1A,0x1A,0x1A), space_before=8, space_after=2, line=1.15)
restyle("Heading 3",  font="Source Sans Pro", size=11, bold=True,
        color=(0x44,0x44,0x44), space_before=6, space_after=2, line=1.15)
try:
    restyle("Caption", font="Source Sans Pro", size=9,
            color=(0x66,0x66,0x66), space_after=8, line=1.20,
            align=WD_ALIGN_PARAGRAPH.LEFT)
except KeyError:
    pass

# Code block style
try:
    cb = styles["Source Code"]
except KeyError:
    cb = styles.add_style("Source Code", 1)
cb.font.name = "Menlo"
cb.font.size = Pt(8.5)
cb.font.color.rgb = RGBColor(0x10, 0x10, 0x10)
cb.paragraph_format.line_spacing = 1.20
cb.paragraph_format.space_after = Pt(4)

# Pandoc inserts a quoted "First Paragraph" after each heading; ensure
# Normal handles continuation cleanly
sectPr = sec0._sectPr
docGrid = sectPr.find(qn("w:docGrid"))
if docGrid is not None:
    docGrid.set(qn("w:linePitch"), "312")

out = Path("scripts/reference_twocolumn.docx")
doc.save(out)
print(f"✓ wrote {out}  ({out.stat().st_size} bytes)")
