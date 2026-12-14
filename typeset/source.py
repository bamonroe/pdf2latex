"""A born-digital page's text as blocks, lines and words, each word with its font, from poppler:
pdftotext -bbox-layout for the blocks, lines and word boxes (in points, origin top left), and pdftohtml -xml
for the font of each run of text (its full name, size and colour), matched to the words by position.
"""
import html
import re
import subprocess
import unicodedata
from dataclasses import dataclass, field

from glyphs import alphabets, decode, pdffonts
from typeset import fonts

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
    fonts: list = None          # each character's font, where the word mixes them (ϕ(F: maths italic, roman)
    starts: list = None         # ... and the left edge of the run each character is in
    latex: str = None           # a formula read as LaTeX (a scanned line's inline maths, typeset.scanmaths)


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
    """[(box in points, Font, text)] for each text run in pdftohtml -xml output for one page of the given width."""
    fonts = {i: (float(size), family, color) for i, size, family, color in FONTSPEC.findall(xml)}
    m = HTML_PAGE.search(xml)
    if not m:
        return []
    scale = width / int(m.group(2))
    out = []
    for top, left, w, h, font, text in RUN.findall(m.group(3)):
        size, family, color = fonts[font]
        b = (int(left) * scale, int(top) * scale, (int(left) + int(w)) * scale, (int(top) + int(h)) * scale)
        out.append((b, Font(family, round(size * scale, 2), color.lower()), clean(re.sub(r"<[^>]+>", "", text))))
    return out


def assign(blocks, runs):
    """Give each word the font of the run holding its centre (the nearest run's, if none holds it)."""
    for word in (w for b in blocks for l in b.lines for w in l.words):
        cx, cy = (word.box[0] + word.box[2]) / 2, (word.box[1] + word.box[3]) / 2
        best, far = None, float("inf")
        for b, font, _ in runs:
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
    runs = font_runs(run(["pdftohtml", "-q", "-xml", "-i", "-stdout", "-fontfullname", *p, str(pdf)]), w)
    assign(blocks, runs)
    char_fonts_by_run(blocks, runs)
    name_glyphs(blocks, runs, pdffonts.page_fonts(pdf, page), pdffonts.text_ops(pdf, page))
    undouble(blocks)
    return Page(page, w, h, blocks)


def maths_letter(c):
    return 0x1D400 <= ord(c) <= 0x1D7FF        # Mathematical Alphanumeric Symbols (𝑥, 𝑉, 𝛼, ...)


def letter_runs(text):
    """[(start, length)] of the runs of one repeated maths letter in text."""
    out, i = [], 0
    while i < len(text):
        j = i
        while j < len(text) and text[j] == text[i]:
            j += 1
        if maths_letter(text[i]):
            out.append((i, j - i))
        i = j
    return out


def undouble(blocks, least=3):
    """Halve every maths letter on a page whose PDF names each one twice (Word's Cambria Math: one 𝑉 drawn,
    "𝑉𝑉" in its text): when every run of a repeated maths letter on the page is of even length, and there
    are at least least of them, the page has the quirk."""
    words = [w for b in blocks for l in b.lines for w in l.words]
    runs = [n for w in words for _, n in letter_runs(w.text)]
    if len(runs) < least or any(n % 2 for n in runs):
        return
    for w in words:
        if not letter_runs(w.text):
            continue
        keep = [k for k, c in enumerate(w.text) if not maths_letter(c) or k == 0 or w.text[k - 1] != c
                or sum(1 for _ in _same_before(w.text, k)) % 2 == 0]
        w.fonts = [w.fonts[k] for k in keep] if w.fonts and len(w.fonts) == len(w.text) else w.fonts
        w.starts = [w.starts[k] for k in keep] if w.starts and len(w.starts) == len(w.text) else w.starts
        w.text = "".join(w.text[k] for k in keep)


def _same_before(text, k):
    """The run of characters equal to text[k] just before position k."""
    j = k - 1
    while j >= 0 and text[j] == text[k]:
        yield j
        j -= 1


def char_fonts_by_run(blocks, runs):
    """Give each word whose characters fall in runs of different fonts its per-character fonts: character
    i is taken to sit at its share of the word's width, in the run whose box holds that point."""
    for word in (w for b in blocks for l in b.lines for w in l.words):
        x0, y0, x1, y1 = word.box
        mine = [(b, font) for b, font, _ in runs if b[0] < x1 and b[2] > x0 and b[1] < y1 and b[3] > y0]
        if len({font for _, font in mine}) < 2:
            continue
        n = len(word.text)
        per = []
        for i in range(n):
            x = x0 + (x1 - x0) * (i + 0.5) / n
            per.append(next(((b, font) for b, font in mine if b[0] <= x <= b[2]),
                            min(mine, key=lambda m: min(abs(m[0][0] - x), abs(m[0][2] - x)))))
        if len({font for _, font in per}) > 1:
            word.fonts = [font for _, font in per]
            word.starts = [max(b[0], x0) for b, _ in per]


def char_fonts(c, word, runs, ops, i=0):
    """The fonts character c of a word may be in, likeliest first. A word can mix fonts (ε in maths italic,
    } in the symbol font), and poppler drops characters it cannot name from its runs, so: runs beside the
    word whose text holds c; then fonts the PDF draws text in inside the word's box, those no run there is
    in first (the dropped glyph's), nearest to where the character falls in the word first; then the
    word's own. Maths fonts come before text fonts."""
    x0, y0, x1, y1 = word.box
    near = [(b, font, text) for b, font, text in runs
            if b[0] < x1 + 1 and b[2] > x0 - 1 and b[1] < y1 + 1 and b[3] > y0 - 1]
    holding = [font.name for _, font, text in near if c in text]
    shown = {fonts_bare(font.name) for _, font, _ in near}
    at = x0 + (x1 - x0) * i / max(len(word.text), 1)      # where character i about starts
    inside = [name for name, x, y, _ in sorted(ops, key=lambda o: abs(o[1] - at))
              if x0 - 1.5 * (y1 - y0) <= x <= x1 + 1 and y0 - 2 <= y <= y1 + 2]   # a drawing may start a symbol early
    hidden = [name for name in inside if fonts_bare(name) not in shown]
    out = []
    for name in holding + hidden + inside + ([word.font.name] if word.font else []):
        if name not in out:
            out.append(name)
    # poppler names text fonts' glyphs (ligatures at these codes included), so an unnamed one is maths
    return sorted(out, key=lambda n: not fonts.math(n))


def name_char(c, word, runs, ops, i, font_names):
    """What unnamed character c (the ith of word) is. Each candidate font (char_fonts) reads its code; a
    reading confirmed by the PDF's drawing near the word (pypdf's text for a drawing in that font holds it)
    wins, else the first font that can read the code at all."""
    x0, y0, x1, y1 = word.box
    near = [(name, text) for name, x, y, text in ops
            if x0 - 3 * (y1 - y0) <= x <= x1 + 1 and y0 - 2 <= y <= y1 + 2]
    first = None
    for f in char_fonts(c, word, runs, ops, i):
        g = decode.char(c, f, font_names)
        if not g:
            continue
        if any(name == f and g in text for name, text in near):
            return g
        first = first or g
    return first


def remap(word, maths_runs, font_names):
    """Correct the characters of a word that poppler wrote as a maths font's bare codes (decode.misread),
    where a maths-font run beside the word holds that character; returns how many it corrected."""
    x0, y0, x1, y1 = word.box
    near = [(font, text) for b, font, text in maths_runs
            if b[0] < x1 + 1 and b[2] > x0 - 1 and b[1] < y1 + 1 and b[3] > y0 - 1]
    if not near:
        return 0
    out, n = [], 0
    for c in word.text:
        got = next((g for font, text in near if c in text for g in [decode.misread(c, font.name, font_names)] if g), None)
        out.append(got or c)
        n += bool(got)
    word.text = "".join(out)
    return n


def fonts_bare(name):
    return name.split("+", 1)[-1]


def name_glyphs(blocks, runs, font_names, ops=()):
    """Give unnamed characters their glyphs' Unicode (glyphs.decode), each read in its own run's font;
    returns (named, still unnamed)."""
    fixed = left = 0
    maths_runs = [r for r in runs if fonts.math(r[1].name)]
    for word in (w for b in blocks for l in b.lines for w in l.words):
        misread = maths_runs and remap(word, maths_runs, font_names)
        if not misread and not any(decode.unnamed(c) for c in word.text):
            continue
        out = []
        for i, c in enumerate(word.text):
            if decode.unnamed(c):
                got = name_char(c, word, runs, ops, i, font_names)
                fixed, left = fixed + bool(got), left + (not got)
                out.append(got or c)
            else:
                out.append(c)
        word.text = "".join(out)
    for line in (l for b in blocks for l in b.lines):
        join_negations(line)
        for word in line.words:
            letters_in_alphabet(word)
    return fixed, left


def letters_in_alphabet(word):
    """Letters set in Fraktur, blackboard or script fonts as those alphabets' letters (glyphs.alphabets)."""
    if word.fonts and len(word.fonts) == len(word.text):
        word.text = "".join(alphabets.convert(c, f.name if f else None) for c, f in zip(word.text, word.fonts))
    elif word.font:
        word.text = alphabets.convert(word.text, word.font.name)


def join_negations(line):
    """TeX draws ≠ and ∉ as a slash (U+0338) laid over = or ∈, which the text layer gives first and often
    as a word of its own; put it after its symbol and compose them."""
    ws = line.words
    for i in range(len(ws) - 1, -1, -1):
        if ws[i].text.endswith("\u0338") and (len(ws[i].text) > 1 or i + 1 < len(ws)):
            if len(ws[i].text) == 1:
                nxt = ws[i + 1]
                nxt.text = unicodedata.normalize("NFC", nxt.text[:1] + "\u0338" + nxt.text[1:])
                del ws[i]
            else:
                ws[i].text = unicodedata.normalize("NFC", ws[i].text)
