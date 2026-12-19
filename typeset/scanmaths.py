r"""Inline maths on scanned pages: each line the line finder cut (typeset.scanned) read again by the equation reader
trained on scanned lines (run22 on, inline1's mix: linedata.inline), whose reading is one canonical LaTeX line,
its text in \text { ... } and its maths between.

The line recognizer reads plain text only, so a line of maths came out as nonsense ("k 5 15"); the reader reads
the maths as LaTeX but has seen far fewer lines of prose. So a line takes the reader's reading only when it
holds maths and its letters and digits are like enough to the recognizer's (LIKE; a reader lost on a line reads
something else entirely), else it keeps the recognizer's. Its maths becomes words of their own carrying their
LaTeX (source.Word.latex), set as $...$ (typeset.latex.text); its text, words as the recognizer's are.

A line is cut from the straightened page at the box the recognizer read, as the training crops were
(lineocr.regionlines), and read at the font size its height gives (line_points).
"""
import os
import re
from difflib import SequenceMatcher

from linedata.crop import PAD_Y
from linedata.inline import plain
from lineocr.pagelines import CROP_BOX, FONT_BOX, straighten
from typeset.readings import balanced

MODEL = os.environ.get("TYPESET_LINE_READER", "state/models/eqreader/run22/last.pt")  # --lines sets it
LIKE = 0.5              # least likeness of the reader's and the recognizer's readings' plain characters
TEXT = re.compile(r"\\text \{ (.*?) \}")
PUNCTUATION = {",", ".", ";", ":"}


def line_points(height, box_size):
    """A line crop's font size in points from its height in pixels at 300 dpi: the crop is CROP_BOX ink heights
    and PAD_Y of that above and below, the font box FONT_BOX ink heights and box_size font sizes."""
    h = height / (1 + 2 * PAD_Y) * FONT_BOX / CROP_BOX
    return round(h / box_size * 72 / 300, 2)


def parts(latex):
    """[(is maths, text)] of a reading: its \\text stretches and the maths between, a stretch of punctuation alone
    between two texts (", " read as symbols) given to the text before it."""
    out, at = [], 0
    for m in TEXT.finditer(latex + " "):
        add(out, latex[at:m.start()])
        out.append((False, m.group(1).strip()))
        at = m.end()
    add(out, latex[at:])
    return [(k, t) for k, t in out if t]


def add(out, maths):
    maths = maths.strip()
    if not maths:
        return
    if set(maths.split()) <= PUNCTUATION and out and not out[-1][0]:
        out[-1] = (False, out[-1][1] + maths.replace(" ", ""))
        return
    out.append((True, maths))


def trusted(latex, text):
    """The reading's parts when it holds maths and is like the recognizer's text, else None. A reading whose
    braces do not balance, or whose maths holds a tie (a SPACE token outside \\text: a \\text closed early, its
    words spelled out as maths, ") ~ p r o p o s e d ~ b y }"), or whose text holds a command ("0, 1,\\ldots, S"
    in \\text), or a formula the grammar does not take (parses) would not compile or would read wrong."""
    if not balanced(latex):
        return None
    got = parts(latex)
    if not any(k for k, _ in got) or any(k and "~" in t.split() or not k and "\\" in t for k, t in got):
        return None
    if any(k and not parses(t) for k, t in got):
        return None
    mine = plain(" ".join(t if not k else re.sub(r"\\[A-Za-z]+", "", t) for k, t in got))
    if SequenceMatcher(None, mine, plain(text), autojunk=False).ratio() < LIKE:
        return None
    return got


def parses(maths):
    """Whether a formula is one the equation grammar takes (equations.papers.canonical): a reading may set a
    script on nothing ("^ { c }") or one twice, which TeX refuses."""
    from equations.papers import canonical
    return canonical(maths, 1, 2000) is not None


def read_lines(drawn, got, read, box_size):
    """Each line of got (the recognizer's output for the page drawn, see typeset.scanned.recognize) given the
    reader's reading as "latex", read in one call of read ([(image, points)] -> [LaTeX])."""
    page = straighten(drawn.convert("L"), got["angle"])
    lines = [line for block in got["blocks"] for line in block]
    items = [(page.crop(tuple(int(v) for v in line["box"])), line_points(line["box"][3] - line["box"][1], box_size))
             for line in lines]
    for line, latex in zip(lines, read(items) if items else []):
        line["latex"] = latex
