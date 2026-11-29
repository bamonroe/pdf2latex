"""Naming the maths symbols a page's text layer leaves unnamed or misreads, in the line data (glyphs/).

pdftotext gives some maths glyphs no Unicode (a control code, private use or U+FFFD) and writes others as the
bare code of a maths font's glyph (k for TeX's double bar ‖). typeset.source reads a page through the same
pdftotext lines and names those characters from each word's font (glyphs.decode, by the PDF's glyph names
or the font's fixed encoding). A line whose text that changes takes the named text when the result holds no
unnamed character and is about as long (the same line, not another read of it): an unmapped maths line becomes
a labelled maths line with exact Unicode, and a misread symbol in a line counted as plain text is corrected.
Only pages with a maths line or an unmapped one are read again (typeset.source costs about a second a page).
"""
from linedata import textlayer

SLACK = 0.15        # the named text may be this share of the old text's length longer or shorter


def key(box):
    return tuple(round(v, 1) for v in box)


def named(pdf, page, lines, read=None):
    """Name the glyphs of a page's lines (textlayer.Lines, maths already marked) in place; returns
    (lines named, lines still unmapped among those that were)."""
    if not any(line.unmapped or line.math for line in lines if not line.drop):
        return 0, 0
    if read is None:
        from typeset import source
        read = source.read
    found = {key(ln.box): ln for b in read(pdf, page).blocks for ln in b.lines}
    fixed = left = 0
    for line in lines:
        if line.drop or not (line.unmapped or line.math):
            continue
        src = found.get(key(line.box))
        new = textlayer.clean(" ".join(w.text for w in src.words)) if src else line.text
        if new != line.text and not textlayer.unmapped(new) and abs(len(new) - len(line.text)) <= max(
                2, SLACK * len(line.text)):
            line.text, line.unmapped, line.math = new, False, True
            fixed += 1
        elif line.unmapped:
            left += 1
    return fixed, left
