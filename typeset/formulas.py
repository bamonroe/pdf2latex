"""Display formulas, set piece by piece where they were rather than reflowed as paragraphs.

A formula stacks things a paragraph cannot: limits under an operator, the two halves of a fraction,
scripts the text layer splits into lines of their own. So a block that is a display formula has each of
its words placed at its own baseline, left edge and size, in its own style, with no fitting. A block is a
display formula when it lies mostly inside one of the layout detector's display-formula regions, or most
of its letters are in maths fonts. The result looks like the formula; its LaTeX is not yet semantic (that
needs a maths recognizer).
"""
import statistics
from dataclasses import dataclass

from typeset import fonts
from typeset.source import Block
from typeset.paragraphs import SCRIPT, Run, placements, segments, style_of, word_baseline, word_size

MATHS_SHARE = 0.5      # share of a block's letters in maths fonts that makes it a formula
BIG = 1.8             # a word this many times taller than its size is a display-size operator
INSIDE = 0.5           # share of a block's area inside a formula region that makes it one
SAME = 0.8             # share of two regions' union they overlap by when they are one region drawn twice
EMPTY = (0.0, 0.0, 0.0, 0.0)   # what distinct leaves in place of a region drawn twice


@dataclass
class Piece:
    x: float
    baseline: float
    size: float
    family: str
    run: Run


def maths_share(block):
    ws = [w for l in block.lines for w in l.words]
    total = sum(len(w.text) for w in ws)
    return sum(len(w.text) for w in ws if w.font and fonts.math(w.font.name)) / max(total, 1)


def inside(box, regions):
    """The largest share of box's area inside any one region (all in points)."""
    x0, y0, x1, y1 = box
    a = max((x1 - x0) * (y1 - y0), 1e-6)
    best = 0.0
    for r0, s0, r1, s1 in regions:
        w, h = min(x1, r1) - max(x0, r0), min(y1, s1) - max(y0, s0)
        if w > 0 and h > 0:
            best = max(best, w * h / a)
    return best


def region_of(box, regions):
    """The index of the region holding at least INSIDE of box's area (the most of it), or None."""
    shares = [inside(box, [r]) for r in regions]
    best = max(range(len(regions)), key=shares.__getitem__, default=None)
    return best if best is not None and shares[best] >= INSIDE else None


def union(boxes):
    """The box holding all of boxes."""
    xs0, ys0, xs1, ys1 = zip(*boxes)
    return min(xs0), min(ys0), max(xs1), max(ys1)


def same(a, b):
    """Whether two boxes are one region drawn twice: their overlap is SAME of their union."""
    w, h = min(a[2], b[2]) - max(a[0], b[0]), min(a[3], b[3]) - max(a[1], b[1])
    if w <= 0 or h <= 0:
        return False
    both = w * h
    return both / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - both) >= SAME


def distinct(regions):
    """The regions with any the layout detector drew twice kept once: a box the same as an earlier one becomes
    EMPTY, keeping every index (readings and review items are keyed by them). Both copies would otherwise
    overlap, go unread (typeset.readings.alone) and leave their pieces under a neighbouring display."""
    out = []
    for r in regions:
        out.append(EMPTY if any(same(r, q) for q in out if q != EMPTY) else tuple(r))
    return out


def lines_in(block, regions):
    """(the block without its lines inside a region, or None; {region index: a block of those lines}): the
    text layer sometimes runs a display into the paragraph above it, whose words would be set twice."""
    keep, held = [], {}
    for line in block.lines:
        k = region_of(line.box, regions)
        (keep if k is None else held.setdefault(k, [])).append(line)
    rest = Block(union([l.box for l in keep]), keep) if keep and held else (block if keep else None)
    return rest, {k: Block(union([l.box for l in ls]), ls) for k, ls in held.items()}


def is_formula(block, regions):
    return inside(block.box, regions) >= INSIDE or maths_share(block) >= MATHS_SHARE


def family_of(words):
    count = {}
    for w in words:
        key = fonts.family(w.font.name) if w.font else None
        if key:
            count[key] = count.get(key, 0) + len(w.text)
    return max(count, key=count.get) if count else "times"


def pieces(block):
    """The block's words as pieces, each in its own font's family (maths fonts take the block's). A word
    sits on its line's baseline unless it is a script: a word's own box gives a poor baseline for symbol
    fonts, whose boxes are taller or deeper than the text's."""
    ws = [w for l in block.lines for w in l.words]
    default = family_of(ws)
    place = placements(block.lines)
    out = []
    for line in block.lines:
        sizes = [word_size(w) for w in line.words]
        base = statistics.median(word_baseline(w) for w, z in zip(line.words, sizes) if z >= SCRIPT * max(sizes))
        for w, z in zip(line.words, sizes):
            script = place[id(w)][0] or (z < SCRIPT * max(sizes))
            y, done = (word_baseline(w) if script else base), 0
            for text, font in segments(w):
                (bold, italic), color = style_of(font)
                family = (fonts.family(font.name) if font else None) or default
                x = w.box[0] + (w.box[2] - w.box[0]) * done / max(len(w.text), 1)
                if w.starts and len(w.starts) == len(w.text) and done and w.starts[done] > w.starts[done - 1]:
                    x = w.starts[done]          # the segment opens a run of its own: start where it does
                big = (w.box[3] - w.box[1]) > BIG * z            # drawn much taller than its size: ∑, ∫ at display size
                out.append(Piece(x, y, z, family, Run(text, bold, italic, color, display=big)))
                done += len(text)
    return out
