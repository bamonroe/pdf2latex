"""A block's lines as paragraphs to typeset: where each starts, how wide it is, its size and line spacing,
its shape (indented first line, hanging indent, ragged right, a last line that runs on into the next
block), and its words as runs of one style.

A block splits into paragraphs at a line set in from the block's usual left edge (an indented first line)
or out from it (the first line of a hanging indent, as in reference lists). A word broken across lines
("pos-" / "sible") is joined; LaTeX hyphenates afresh.
"""
import statistics
from dataclasses import dataclass, field

from typeset import fonts

DESCENT = 0.2       # share of a text-layer line box below the baseline (Times 0.20, Computer Modern 0.22)
SCRIPT = 0.85       # a word this much smaller than its line, raised or lowered, is a super- or subscript
RAISED = 0.2        # ... raised: its baseline this share of the line's size above the line's
LOWERED = 0.08      # ... lowered: its baseline this share below
GAP = 0.12          # words closer than this share of the size are one (maths set as many pieces)
TALL = 2.0          # a word box taller than this many times its font size is padded: Word PDFs give Cambria
                    # Math words their font's full extent, so its bottom says nothing of the baseline
PAD = 3.51          # ... Cambria Math's ascent plus descent in sizes: a padded box's height over its true size
ASCENT = 0.95       # ... and its ascent: the baseline lies this many sizes below the box's top


@dataclass
class Run:
    text: str
    bold: bool = False
    italic: bool = False
    color: str = "#000000"
    sup: bool = False
    sub: bool = False
    space: bool = True       # a space before it
    display: bool = False    # a display formula's large operator: set \displaystyle
    latex: bool = False      # the text is a formula's LaTeX (source.Word.latex), set as it is in $...$
    box: tuple = None        # a formula's word's box on its page, points
    picture: str = None      # LaTeX setting a formula as a picture, its reading refused by TeX (typeset.rescue)


@dataclass
class Paragraph:
    x: float                 # left edge of the box, points
    baseline: float          # first line's baseline, points from the top
    width: float
    lines: int               # lines in the original: the fit's target
    size: float
    skip: float              # baseline to baseline
    family: str
    indent: float = 0.0      # first line set in by this much
    hang: float = 0.0        # lines after the first set in by this much
    ragged: bool = False
    runs_on: bool = False    # the last line is full: the paragraph goes on in another block
    runs: list = field(default_factory=list)


def tall(word):
    return word.font is not None and word.box[3] - word.box[1] > TALL * word.font.size


def box_baseline(word):
    return word.box[3] - DESCENT * (word.box[3] - word.box[1])


def baseline(line):
    """The line's baseline: by its ordinary words when it has them, since one padded word (a maths symbol)
    stretches the line's box far below the text."""
    ws = [w for w in line.words if not tall(w)]
    if ws:
        return statistics.median(box_baseline(w) for w in ws)
    if line.words:
        return statistics.median(word_baseline(w) for w in line.words)
    return line.box[3] - DESCENT * (line.box[3] - line.box[1])


def word_size(word):
    """A word's size: its font's, or a padded word's from its box (poppler may give it the prose font's size,
    so a subscript would look full size)."""
    if tall(word):
        return (word.box[3] - word.box[1]) / PAD
    return word.font.size if word.font else word.box[3] - word.box[1]


def split(block, em):
    """The block's lines in groups, one per paragraph."""
    lines = block.lines
    if len(lines) < 3:
        return [lines]
    edges = [round(l.box[0]) for l in lines]
    left = min(set(edges), key=lambda e: (-edges.count(e), e))     # the commonest left edge, leftmost on ties
    groups = [[lines[0]]]
    for line in lines[1:]:
        if abs(line.box[0] - left) > em / 2:
            groups.append([line])
        else:
            groups[-1].append(line)
    return groups


def words(lines):
    """The paragraph's words in order, with words broken across lines joined (and their boxes kept)."""
    out = []
    for i, line in enumerate(lines):
        for j, w in enumerate(line.words):
            if j == 0 and out and out[-1][1] and w.text[:1].islower() and not w.latex:
                prev = out[-1][0]
                out[-1] = (type(prev)(prev.text[:-1] + w.text, prev.box, prev.font), False)
                continue
            hyphen = (j == len(line.words) - 1 and i < len(lines) - 1 and len(w.text) > 2 and w.text.endswith("-")
                      and not w.latex)
            out.append((w, hyphen))
    return [w for w, _ in out]


def segments(word):
    """[(text, font)] for the word: one segment, or one per run of characters in the same style when its
    characters' fonts differ (and still number one per character after glyph naming)."""
    if not word.fonts or len(word.fonts) != len(word.text):
        return [(word.text, word.font)]
    out = []
    for c, f in zip(word.text, word.fonts):
        if out and style_of(out[-1][1]) == style_of(f):
            out[-1] = (out[-1][0] + c, out[-1][1])
        else:
            out.append((c, f))
    return out


def style_of(font):
    return (fonts.style(font.name) if font else (False, False)), (font.color if font else "#000000")


def word_baseline(word):
    """A word's baseline; a padded word's from its top."""
    return word.box[1] + ASCENT * word_size(word) if tall(word) else box_baseline(word)


def placements(lines):
    """{id(word): (script, space before)} for the words of the paragraph's lines. script is "sup", "sub"
    or None, by the word's size and baseline against its line's full-size words; a word is joined to the
    one before it when the gap between them is under GAP of the size."""
    out = {}
    for line in lines:
        sizes = [word_size(w) for w in line.words]
        full = max(sizes)
        base = statistics.median(word_baseline(w) for w, z in zip(line.words, sizes) if z >= SCRIPT * full)
        prev = None
        for w, z in zip(line.words, sizes):
            script = None
            if z < SCRIPT * full:
                if word_baseline(w) < base - RAISED * full:
                    script = "sup"
                elif word_baseline(w) > base + LOWERED * full:
                    script = "sub"
            space = prev is None or w.box[0] - prev.box[2] > GAP * full
            out[id(w)] = (script, space)
            prev = w
    return out


def runs(ws, size, lines):
    """Words grouped into runs of one style; a run starts wherever bold, italic, colour or script change.
    Each word keeps whether a space came before it."""
    place = placements(lines)
    out = []
    for w in ws:
        script, space = place.get(id(w), (None, True))
        if w.latex:
            out.append(Run(w.latex, space=space and bool(out), latex=True, box=w.box))
            continue
        for k, (text, font) in enumerate(segments(w)):
            (bold, italic), color = style_of(font)
            gap = space and k == 0
            key = (bold, italic, color, script == "sup", script == "sub")
            if out and not out[-1].latex and (out[-1].bold, out[-1].italic, out[-1].color, out[-1].sup, out[-1].sub) == key:
                out[-1].text += (" " if gap else "") + text
            else:
                out.append(Run(text, bold, italic, color, script == "sup", script == "sub", gap and bool(out)))
    return out


def family(ws):
    """The family most of the paragraph's letters are set in."""
    count = {}
    for w in ws:
        key = fonts.family(w.font.name) if w.font else None
        if key:
            count[key] = count.get(key, 0) + len(w.text)
    return max(count, key=count.get) if count else "times"


def paragraph(lines, block_skip):
    ws = [w for l in lines for w in l.words]
    size = statistics.median(word_size(w) for w in ws)
    x0 = min(l.box[0] for l in lines)
    rest = lines[1:]
    body = min(l.box[0] for l in rest) if rest else x0
    x = min(x0, body)
    width = max(l.box[2] for l in lines) - x
    p = Paragraph(x, baseline(lines[0]), width, len(lines), size, block_skip or 1.2 * size, family(ws))
    p.indent, p.hang = max(0.0, lines[0].box[0] - x), max(0.0, body - lines[0].box[0])
    if len(lines) > 1:
        rights = [l.box[2] for l in lines[:-1]]
        p.ragged = max(rights) - min(rights) > size
        p.runs_on = lines[-1].box[2] > x + width - size / 2 and not ws[-1].text.endswith((".", ":", "!", "?"))
    p.runs = runs(words(lines), size, lines)
    return p


def paragraphs(block):
    """The block as paragraphs."""
    ws = [w for l in block.lines for w in l.words]
    em = statistics.median(word_size(w) for w in ws)
    pitch = [baseline(b) - baseline(a) for a, b in zip(block.lines, block.lines[1:])]
    skip = statistics.median(pitch) if pitch and min(pitch) > 0 else None
    return [paragraph(g, skip) for g in split(block, em)]
