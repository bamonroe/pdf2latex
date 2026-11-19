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
SUP = 0.8           # a word this much smaller than its paragraph, and raised, is a superscript


@dataclass
class Run:
    text: str
    bold: bool = False
    italic: bool = False
    color: str = "#000000"
    sup: bool = False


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


def baseline(line):
    return line.box[3] - DESCENT * (line.box[3] - line.box[1])


def word_size(word):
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
            if j == 0 and out and out[-1][1] and w.text[:1].islower():
                prev = out[-1][0]
                out[-1] = (type(prev)(prev.text[:-1] + w.text, prev.box, prev.font), False)
                continue
            hyphen = j == len(line.words) - 1 and i < len(lines) - 1 and len(w.text) > 2 and w.text.endswith("-")
            out.append((w, hyphen))
    return [w for w, _ in out]


def runs(ws, size, lines):
    """Words grouped into runs of one style; a run starts wherever bold, italic, colour or raising change."""
    centre = {id(w): (l.box[1] + l.box[3]) / 2 for l in lines for w in l.words}
    out = []
    for w in ws:
        bold, italic = fonts.style(w.font.name) if w.font else (False, False)
        raised = (w.box[1] + w.box[3]) / 2 < centre.get(id(w), w.box[3]) - 0.1 * size
        sup = word_size(w) < SUP * size and raised
        color = w.font.color if w.font else "#000000"
        key = (bold, italic, color, sup)
        if out and (out[-1].bold, out[-1].italic, out[-1].color, out[-1].sup) == key:
            out[-1].text += ("" if sup else " ") + w.text
        else:
            out.append(Run(w.text, bold, italic, color, sup))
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
