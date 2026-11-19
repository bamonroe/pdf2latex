"""Which text lines hold maths, from the fonts poppler reports for each run of text (pdftohtml -xml).

A line holds maths when a run in a maths font (TeX's math italic, symbol and extension fonts, AMS, Symbol,
and fonts named Math) overlaps it, or when its text has maths symbols or Greek letters. Its plain text is
then not the label to learn (a superscript reads as a digit beside the letter), so maths lines are kept
but flagged, to be labelled later with LaTeX.
"""
import re
import unicodedata

FONTSPEC = re.compile(r'<fontspec id="(\d+)"[^>]*family="([^"]*)"')
TEXT = re.compile(r'<text top="(-?\d+)" left="(-?\d+)" width="(\d+)" height="(\d+)" font="(\d+)"')
PAGE = re.compile(r'<page number="(\d+)"[^>]*height="(\d+)" width="(\d+)">(.*?)</page>', re.S)
MATH_FONT = re.compile(r"CMMI|CMSY|CMEX|CMBSY|MSAM|MSBM|EUFM|EUSM|EUEX|RSFS|LMMathItalic|LMMathSymbols|"
                       r"LMMathExtension|txmi|txsy|txex|pxmi|pxsy|rtxmi|rtxsy|MTMI|MTSY|MTEX|Symbol|Math|"
                       r"STIXGeneral-Italic|STIXSizes|Euclid|wasy|esint|MT ?Extra", re.I)


def math_char(c):
    o = ord(c)
    return (0x0391 <= o <= 0x03C9 or 0x2200 <= o <= 0x22FF or 0x2190 <= o <= 0x21FF or 0x27C0 <= o <= 0x27EF
            or 0x2980 <= o <= 0x2AFF or 0x1D400 <= o <= 0x1D7FF or unicodedata.category(c) == "Sm" and c not in "+=<>|~")


def math_runs(xml, widths):
    """{page: [box in points]} of each text run set in a maths font, from pdftohtml -xml output for a run of
    pages; widths maps each page to its width in points. Font ids are shared by every page of the output."""
    fonts = {i for i, family in FONTSPEC.findall(xml) if MATH_FONT.search(family)}
    out = {}
    for number, height, width, body in PAGE.findall(xml):
        page = int(number)
        if page in widths:
            scale = widths[page] / int(width)
            out[page] = [(int(left) * scale, int(top) * scale, (int(left) + int(w)) * scale,
                          (int(top) + int(h)) * scale) for top, left, w, h, font in TEXT.findall(body) if font in fonts]
    return out


def mark(lines, runs):
    """Flag lines with maths: unmapped glyphs, maths characters, or a run (a maths-font run or a display-formula region)
    holding the line's centre or with its own centre inside the line."""
    for line in lines:
        x0, y0, x1, y1 = line.box
        cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
        line.math = line.unmapped or any(math_char(c) for c in line.text) or any(
            x0 <= (r[0] + r[2]) / 2 <= x1 and y0 <= (r[1] + r[3]) / 2 <= y1 or r[0] <= cx <= r[2] and r[1] <= cy <= r[3]
            for r in runs)
