"""A born-digital page's text as blocks, lines and words, each word with its font, from poppler:
pdftotext -bbox-layout for the blocks, lines and word boxes (in points, origin top left), and pdftohtml -xml
for the font of each run of text (its full name, size and colour), matched to the words by position.
"""
import html
import re
import subprocess
from dataclasses import dataclass, field

BLOCK = re.compile(r'<block xMin="([\d.]+)" yMin="([\d.]+)" xMax="([\d.]+)" yMax="([\d.]+)">(.*?)</block>', re.S)
LINE = re.compile(r'<line xMin="([\d.]+)" yMin="([\d.]+)" xMax="([\d.]+)" yMax="([\d.]+)">(.*?)</line>', re.S)
WORD = re.compile(r'<word xMin="([\d.]+)" yMin="([\d.]+)" xMax="([\d.]+)" yMax="([\d.]+)">(.*?)</word>', re.S)
PAGE_SIZE = re.compile(r'<page width="([\d.]+)" height="([\d.]+)">')
FONTSPEC = re.compile(r'<fontspec id="(\d+)" size="(-?[\d.]+)" family="([^"]*)" color="(#[0-9a-fA-F]{6})"')
RUN = re.compile(r'<text top="(-?\d+)" left="(-?\d+)" width="(\d+)" height="(\d+)" font="(\d+)">(.*?)</text>', re.S)
HTML_PAGE = re.compile(r'<page number="\d+"[^>]*height="(\d+)" width="(\d+)">(.*?)</page>', re.S)
LIGATURES = {"ﬀ": "ff", "ﬁ": "fi", "ﬂ": "fl", "ﬃ": "ffi", "ﬄ": "ffl", "­": ""}


@dataclass(frozen=True)
class Font:
    name: str           # the PDF's font name, subset prefix and all
    size: float         # points
    color: str          # #rrggbb


@dataclass
class Word:
    text: str
    box: tuple
    font: Font = None


@dataclass
class Line:
    box: tuple
    words: list


@dataclass
class Block:
    box: tuple
    lines: list


@dataclass
class Page:
    number: int
    width: float
    height: float
    blocks: list = field(default_factory=list)


def box(m):
    return tuple(float(v) for v in m[:4])


def clean(text):
    return "".join(LIGATURES.get(c, c) for c in html.unescape(text))


def text_layer(xml):
    """(width, height, [Block]) from pdftotext -bbox-layout output for one page."""
    w, h = (float(v) for v in PAGE_SIZE.search(xml).groups())
    blocks = []
    for b in BLOCK.findall(xml):
        lines = [Line(box(l), [Word(clean(t[4]), box(t)) for t in WORD.findall(l[4])]) for l in LINE.findall(b[4])]
        lines = [l for l in lines if l.words]
        if lines:
            blocks.append(Block(box(b), lines))
    return w, h, blocks


def font_runs(xml, width):
    """[(box in points, Font)] for each text run in pdftohtml -xml output for one page of the given width."""
    fonts = {i: (float(size), family, color) for i, size, family, color in FONTSPEC.findall(xml)}
    m = HTML_PAGE.search(xml)
    if not m:
        return []
    scale = width / int(m.group(2))
    out = []
    for top, left, w, h, font, _ in RUN.findall(m.group(3)):
        size, family, color = fonts[font]
        b = (int(left) * scale, int(top) * scale, (int(left) + int(w)) * scale, (int(top) + int(h)) * scale)
        out.append((b, Font(family, round(size * scale, 2), color.lower())))
    return out


def assign(blocks, runs):
    """Give each word the font of the run holding its centre (the nearest run's, if none holds it)."""
    for word in (w for b in blocks for l in b.lines for w in l.words):
        cx, cy = (word.box[0] + word.box[2]) / 2, (word.box[1] + word.box[3]) / 2
        best, far = None, float("inf")
        for b, font in runs:
            d = max(b[0] - cx, 0, cx - b[2]) + max(b[1] - cy, 0, cy - b[3])
            if d < far:
                best, far = font, d
            if d == 0:
                break
        word.font = best


def read(pdf, page):
    """The Page for one page of a born-digital PDF."""
    run = lambda cmd: subprocess.run(cmd, capture_output=True, text=True, errors="replace", timeout=300).stdout  # noqa: E731
    p = ["-f", str(page), "-l", str(page)]
    w, h, blocks = text_layer(run(["pdftotext", "-q", "-bbox-layout", *p, str(pdf), "-"]))
    assign(blocks, font_runs(run(["pdftohtml", "-q", "-xml", "-i", "-stdout", "-fontfullname", *p, str(pdf)]), w))
    return Page(page, w, h, blocks)
