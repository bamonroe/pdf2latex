"""Text lines and their exact text from a born-digital page's text layer (pdftotext -bbox-layout).

Boxes are in PDF points of the page as pdftotext reports it, origin top left. A line is dropped, with a
reason, when its text or shape would make a bad training label: no text, vertical text, a box too small or
too large for a line, or a box overlapping another line (superscripts and stacked maths that pdftotext
split into separate lines). A line with characters its font did not map to Unicode (maths glyphs, mostly)
is kept but marked unmapped: its text is not its label, but the crop can be labelled with LaTeX later.
"""
import html
import re
import unicodedata
from dataclasses import dataclass, field

PAGE = re.compile(r'<page width="([\d.]+)" height="([\d.]+)">(.*?)</page>', re.S)
LINE = re.compile(r'<line xMin="([\d.]+)" yMin="([\d.]+)" xMax="([\d.]+)" yMax="([\d.]+)">(.*?)</line>', re.S)
WORD = re.compile(r'<word [^>]*>(.*?)</word>', re.S)
LIGATURES = {"ﬀ": "ff", "ﬁ": "fi", "ﬂ": "fl", "ﬃ": "ffi", "ﬄ": "ffl", "ﬅ": "st",
             "ﬆ": "st", "­": ""}
MIN_PT, MAX_PT = 3.0, 40.0   # line heights outside this are not single lines of body text
MAX_CHARS = 300


@dataclass
class Line:
    box: tuple                   # x0, y0, x1, y1 in points
    text: str
    drop: str = None             # why the line is not a usable label, if it is not
    math: bool = False
    unmapped: bool = False       # the text has characters without a real Unicode value
    extra: dict = field(default_factory=dict)


def clean(text):
    """Join a line's words, undo XML escapes and typographic ligatures; keep everything else as written."""
    text = html.unescape(text)
    return "".join(LIGATURES.get(c, c) for c in text).strip()


# Elsevier's maths fonts of the 2000s map ( ) = + to these Latin-1 letters ("Pðuð f ÞÞ" for P(u(f))); in the
# corpus's English-language papers they are never meant.
MISMAPPED = set("ðÞþ¼½¾")


def unmapped(text):
    """Whether the text holds characters a font left without a real Unicode value, or mapped to the wrong one."""
    return any(c == "\ufffd" or c in MISMAPPED or unicodedata.category(c) in ("Co", "Cc", "Cs") for c in text)


def reason(line):
    x0, y0, x1, y1 = line.box
    w, h = x1 - x0, y1 - y0
    if not line.text:
        return "empty"
    if len(line.text) > MAX_CHARS:
        return "long"
    if h > 2 * w and len(line.text) > 2:
        return "vertical"
    if not MIN_PT <= h <= MAX_PT:
        return "height"
    return None


def overlapping(lines):
    """Mark lines whose boxes overlap another's by more than a third of the shorter one's height."""
    for i, a in enumerate(lines):
        for b in lines[i + 1:]:
            dy = min(a.box[3], b.box[3]) - max(a.box[1], b.box[1])
            dx = min(a.box[2], b.box[2]) - max(a.box[0], b.box[0])
            short = min(a.box[3] - a.box[1], b.box[3] - b.box[1])
            if dx > 0 and dy > short / 3:
                for line in (a, b):
                    line.drop = line.drop or "overlap"


def pages(xml):
    """[(width_pt, height_pt, [Line])] for each page in pdftotext -bbox-layout output, in order."""
    out = []
    for w, h, body in PAGE.findall(xml):
        lines = [Line(tuple(float(v) for v in m[:4]), clean(" ".join(WORD.findall(m[4])))) for m in LINE.findall(body)]
        for line in lines:
            line.drop, line.unmapped = reason(line), unmapped(line.text)
        overlapping(lines)
        out.append((float(w), float(h), lines))
    return out
