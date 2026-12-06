"""Drawing equations as a 1950s-1970s typist did: an equation tree laid out in fixed-pitch cells and half-line
rolls by a Typist (equations/machine.py), with pen work where the keyboard falls short, then inked
(equations/ink.py). Each equation's habits (symbol element or hand lettering, how fraction bars are made,
ribbon wear) come from a generator seeded by the equation and its look, so a drawing is reproducible."""
import random

from equations import hand, pools
from equations.ink import Box, hbox, put, render as ink_render, space, strokes
from equations.latex import latex
from equations.machine import Typist, script_letter
from equations.tree import (Accent, BigOp, Binom, Brace, Cases, Fenced, Frac, Func, Lines, Matrix, Over, Root, Row,
                            Scripts, Space, Style, Substack, Sym, Text)

FONTS = {                                   # typewriter faces
    "courier": "Nimbus Mono PS",            # IBM Courier, the most common
    "liberation": "Liberation Mono",        # a lighter Courier-like face
    "gothic": "DejaVu Sans Mono",           # Letter Gothic-like sans
    "prestige": "LM Mono 10",               # a slab face like Prestige Elite
}
SIZES = (10, 12)                            # characters per inch: pica and elite
RELATIONS = {c for c, _ in pools.RELATIONS} | set(pools.rare_relations())
BINARY = {c for c, _ in pools.BINOPS}
TYPED_ACCENTS = {"hat": "^", "tilde": "~", "dot": ".", "ddot": '"', "bar": "_"}
UNDER_LIMITS = {"lim", "liminf", "limsup", "max", "min", "sup", "inf"}
NAMES = {"liminf": "lim inf", "limsup": "lim sup"}
CELLS = {"thin": 0, "medium": 1, "quad": 2, "qquad": 4}
# 1950s typists' habits (the owner's review of davidson-marschak-1958, 2026-11-23): words underlined for
# emphasis, a product dot typed as a small raised circle, a footnote mark typed after the equation ("*/"), which
# the label leaves out, and specks on the copy that read as periods
UNDERLINED = 0.25           # share of Text nodes underlined
CIRCLED_DOT = 0.4           # share of product dots typed as a small circle
NOTE_MARK = 0.08            # share of equations with a footnote mark typed after them
MARKS = ("*/", "**/", "1/", "2/")
SPECKS = 0.3                # share of equations with specks on the copy


def lay(t, node):
    return LAYOUTS[type(node)](t, node)


def small(t, node):
    """A script or limit: laid out the same size (a typewriter has one), but without spaced relations."""
    if node is None:
        return None
    t.depth += 1
    try:
        return lay(t, node)
    finally:
        t.depth -= 1


def word(t, text):
    return hbox([space(t.pitch) if c == " " else t.typed(c) for c in text])


def words(t, text):
    """Words in an equation, underlined for emphasis now and then (typed underscores under every cell)."""
    box = word(t, text)
    if t.rng.random() >= UNDERLINED:
        return box
    out = Box(box.w, box.up, box.down, list(box.items))
    for k in range(len(text)):
        put(out, t.typed("_"), k * t.pitch, 0)
    return out


def sym(t, n):
    if n.char == "⋅" and t.rng.random() < CIRCLED_DOT:
        box = Box(0, 0, 0)
        mark = t.typed("°")
        put(box, mark, 0, t.at_height("°", 0.3 * t.em))
        box.w, box.up, box.down = mark.w, 0.45 * t.em, 0
    else:
        box = t.key(n.char)
    if t.depth == 0 and (n.char in RELATIONS or (t.spaced and n.char in BINARY)):
        return hbox([space(t.pitch), box, space(t.pitch)])
    return box


def scripted(t, base, sub, sup, prime=None):
    """base with sub and sup after it on half-line rolls (and a prime typed before them)."""
    out = Box(0, 0, 0)
    put(out, base, 0, 0)
    x = base.w
    if prime is not None:
        put(out, prime, x, 0)
        x += prime.w
    if sup is not None:
        put(out, sup, x, t.q(max(t.half, base.up - 0.45 * t.em + sup.down)))
    if sub is not None:
        put(out, sub, x, -t.q(max(t.half, base.down + sub.up - 0.6 * t.em)))
    return out


def scripts(t, n):
    if n.sup == Sym("′"):
        return scripted(t, lay(t, n.base), small(t, n.sub), None, t.key("′"))
    return scripted(t, lay(t, n.base), small(t, n.sub), small(t, n.sup))


def stacked(t, middle, over, under, gap=0.1):
    """middle with over above it and under below it, centred in whole cells, on half-line rolls."""
    parts = [b for b in (middle, over, under) if b is not None]
    w = max(b.w for b in parts)
    out = Box(w, 0, 0)
    centre = lambda b: t.cells((w - b.w) / 2 - t.pitch / 2) if b.w < w else 0
    put(out, middle, centre(middle), 0)
    if over is not None:
        put(out, over, centre(over), t.q(middle.up + gap * t.em + over.down))
    if under is not None:
        put(out, under, centre(under), -t.q(middle.down + gap * t.em + under.up))
    return out


def frac(t, n):
    num, den = lay(t, n.num), lay(t, n.den)
    axis, gap = 0.3 * t.em, 0.12 * t.em
    up = t.q(max(t.half, axis + gap + num.down))
    down = t.q(max(t.half, den.up + gap - axis))
    w = t.cells(max(num.w, den.w)) + t.pitch * t.rng.choice((0, 0, 1))
    out = Box(w, 0, 0)
    put(out, num, t.cells((w - num.w) / 2 - t.pitch / 2), up)
    put(out, den, t.cells((w - den.w) / 2 - t.pitch / 2), -down)
    put(out, t.fraction_bar(w, ((up - num.down) + (den.up - down)) / 2), 0, 0)
    return out


def big_op(t, n):
    lower, upper = small(t, n.lower), small(t, n.upper)
    if t.ball and n.op in "∑∏" and t.rng.random() < 0.5:
        op = t.key(n.op)
    else:
        tall = 1.4 if n.op in "∫∬∮" else 1.0
        paths, width = hand.big_op(n.op, -tall * t.em, 0.4 * tall * t.em)
        op = t.drawn(paths, width)
    if n.op in "∫∬∮" or t.rng.random() < 0.3:
        out = scripted(t, op, lower, upper)
    else:
        out = stacked(t, op, upper, lower)
    return hbox([out, space(t.pitch)])


def func(t, n):
    name = word(t, NAMES.get(n.name, n.name))
    lower = small(t, n.lower)
    if lower is None:
        out = name
    elif n.name in UNDER_LIMITS and t.rng.random() < 0.6:
        out = stacked(t, name, None, lower)
    else:
        out = scripted(t, name, lower, None)
    return hbox([out, space(t.pitch)])


def root(t, n):
    body = lay(t, n.body)
    top, bottom = -(body.up + 0.15 * t.em), body.down + 0.05 * t.em
    tick = hand.radical(top, bottom, 0)[1]
    x = t.cells(tick + 0.1 * t.em)
    sign = strokes(hand.radical(top, bottom, x - tick + body.w)[0], t.pen, t.pen_ink, t.rng)
    out, shift = Box(0, 0, 0), 0
    index = small(t, n.index)
    if index is not None:
        put(out, index, 0, t.q(0.5 * body.up + index.down))
        shift = index.w
    put(out, sign, shift, 0)
    put(out, body, shift + x, 0)
    return out


def fence(t, ch, body, tall, left):
    if not ch:
        return space(0)
    if not tall:
        return t.key(ch)
    top, bottom = -(body.up + 0.1 * t.em), body.down + 0.1 * t.em
    drawn = hand.fence(ch, top, bottom, left)
    if drawn is None:                           # a fence the pen has no shape for: leave the equation out
        raise ValueError(f"no tall {ch!r} by hand")
    paths, width = drawn
    return t.drawn(paths, width)


def fenced(t, n):
    body = lay(t, n.body)
    tall = isinstance(n.body, Cases) or n.stretch and (body.up > 0.95 * t.em or body.down > 0.4 * t.em)
    return hbox([fence(t, n.left, body, tall, True), body, fence(t, n.right, body, tall, False)])


def underline(t, n, body):
    """Underscores struck in the body's cells (always under one letter), or a rule ruled under it by pen."""
    out = Box(body.w, body.up, body.down, list(body.items))
    if isinstance(n.body, Sym) or t.rng.random() < 0.6:
        for k in range(max(1, round(body.w / t.pitch))):
            put(out, t.typed("_"), k * t.pitch, 0)
        return out
    rule = strokes(hand.rule(body.w, body.down + 0.08 * t.em), t.pen, t.pen_ink, t.rng, smooth=False)
    put(out, Box(body.w, rule.up, rule.down, rule.items), 0, 0)
    return out


def accent(t, n):
    body = lay(t, n.body)
    if n.kind == "underline":
        return underline(t, n, body)
    out = Box(body.w, body.up, body.down, list(body.items))
    if isinstance(n.body, Sym) and n.kind in TYPED_ACCENTS and t.rng.random() < 0.7:
        ch = TYPED_ACCENTS[n.kind]
        bottom = t.font.getbbox(ch, anchor="ls")[3]
        put(out, t.typed(ch), (body.w - t.pitch) / 2, body.up + 0.08 * t.em + bottom)
        return out
    width = max(body.w - 0.2 * t.em, 0.5 * t.pitch)
    paths = hand.wide_accent(n.kind, width, -(body.up + 0.1 * t.em), 0.3 * t.em)
    marks = t.drawn(paths, width)
    put(out, marks, (body.w - marks.w) / 2, 0)
    return out


def styled(t, n):
    if n.kind == "calligraphic" and isinstance(n.body, Sym):
        return t.lettered(script_letter(n.body.char))
    if n.kind in ("fraktur", "sans", "mono"):
        raise ValueError(f"a typewriter has no {n.kind} letters")        # the label would name what is not drawn
    attr = {"bold": "bold", "blackboard": "double"}.get(n.kind)
    if attr is None:
        return lay(t, n.body)
    setattr(t, attr, getattr(t, attr) + 1)
    try:
        return lay(t, n.body)
    finally:
        setattr(t, attr, getattr(t, attr) - 1)


def over(t, n):
    return stacked(t, lay(t, n.body), small(t, n.over), small(t, n.under))


def brace(t, n):
    """A brace ruled by pen under (or over) the body, its label beyond it."""
    body = lay(t, n.body)
    rule = strokes(hand.rule(body.w, 0), t.pen, t.pen_ink, t.rng, smooth=False)
    mark, label = Box(body.w, rule.up, rule.down, rule.items), small(t, n.label)
    if n.under:
        return stacked(t, stacked(t, body, None, mark), None, label)
    return stacked(t, stacked(t, body, mark, None), label, None)


def binom(t, n):
    return tall_fences(t, grid(t, [[n.top], [n.bottom]]), "(", ")")


def grid(t, rows, align="centre"):
    """Rows of cells in columns, whole lines apart, centred on the maths axis. align: "centre" or "left" for
    every column, or "pairs" for a display's lines (right, left, right... with the pairs touching, so a
    line's left side and its "= b" meet at the relation, as a typist lines them up)."""
    rows = [[lay(t, c) for c in r] for r in rows]
    widths = [t.cells(max(r[j].w for r in rows if j < len(r))) for j in range(max(map(len, rows)))]
    gap = t.pitch * t.rng.choice((2, 3) if align != "pairs" else (4, 6))
    rises, rise = [], 0
    for k, r in enumerate(rows):
        if k:
            rise -= max(t.line, t.q(max(b.down for b in rows[k - 1]) + max(b.up for b in r) + 0.25 * t.em))
        rises.append(rise)
    middle = (rises[0] + max(b.up for b in rows[0]) + rises[-1] - max(b.down for b in rows[-1])) / 2
    lift = t.q(0.3 * t.em - middle) if middle < 0.3 * t.em else 0
    out = Box(0, 0, 0)
    for r, rise in zip(rows, rises):
        x = 0
        for j, b in enumerate(r):
            put(out, b, x + indent(t, widths[j] - b.w, align, j), rise + lift)
            x += widths[j] + (0 if align == "pairs" and j % 2 == 0 else gap)
    return out


def indent(t, room, align, column):
    """How far into its column a cell starts, room being the column's width less the cell's."""
    if align == "centre":
        return t.cells(room / 2 - t.pitch / 2)
    if align == "pairs" and column % 2 == 0:
        return int(room / t.pitch + 1e-6) * t.pitch          # whole cells: the typist spaces over
    return 0


def tall_fences(t, body, left, right):
    return hbox([fence(t, left, body, True, True), body, fence(t, right, body, True, False)])


def matrix(t, n):
    fences = {"(": ("(", ")"), "[": ("[", "]"), "|": ("|", "|")}.get(n.fence, ("", ""))
    return tall_fences(t, grid(t, n.rows), *fences)


def cases(t, n):
    return grid(t, n.rows, "left")              # the generator fences cases with a brace


def lines(t, n):
    """A display's lines: centred when none has an alignment point, else lined up at them."""
    return grid(t, n.rows, "centre" if all(len(r) == 1 for r in n.rows) else "pairs")


LAYOUTS = {
    Sym: sym,
    Row: lambda t, n: hbox([lay(t, i) for i in n.items]),
    Scripts: scripts,
    Frac: frac,
    Root: root,
    BigOp: big_op,
    Func: func,
    Fenced: fenced,
    Accent: accent,
    Style: styled,
    Text: lambda t, n: hbox([space(t.pitch), words(t, n.words), space(t.pitch)]),
    Over: over,
    Brace: brace,
    Binom: binom,
    Substack: lambda t, n: grid(t, [[r] for r in n.rows]),
    Space: lambda t, n: space(t.pitch * (t.rng.choice((0, 1)) if n.width == "thin" else CELLS[n.width])),
    Matrix: matrix,
    Cases: cases,
    Lines: lines,
}


def draw(tree, style, cpi, dpi):
    """One equation typed in a look: a greyscale image (with, now and then, a footnote mark after it and
    specks on the copy, neither in its label)."""
    rng = random.Random(f"{style}-{cpi}-{dpi}-{latex(tree)}")
    t = Typist(FONTS[style], cpi, dpi, rng)
    box = lay(t, tree)
    if rng.random() < NOTE_MARK:
        mark = word(t, rng.choice(MARKS))
        raised = Box(mark.w, 0, 0)
        put(raised, mark, 0, t.half)
        box = hbox([box, space(t.pitch), raised])
    img = ink_render(box)
    return specked(img, rng) if img is not None and rng.random() < SPECKS else img


def specked(img, rng):
    """A few specks of dust or toner on the copy, about a period's size."""
    from PIL import ImageDraw
    d = ImageDraw.Draw(img)
    for _ in range(rng.randint(1, 3)):
        x, y, r = rng.uniform(0, img.width), rng.uniform(0, img.height), rng.uniform(1.0, 2.5)
        d.ellipse((x - r, y - r, x + r, y + r), fill=rng.randint(0, 90))
    return img


def render(trees, style="courier", size=12, dpi=300):
    """[image or None] for each equation tree, typed in style at size characters per inch."""
    return [drawn(tree, style, size, dpi) for tree in trees]


def drawn(tree, style, cpi, dpi):
    """draw, or None for a tree with what a typewriter cannot type (fraktur, sans)."""
    try:
        return draw(tree, style, cpi, dpi)
    except ValueError:
        return None


def write(tree):
    """The typewriter draws the tree itself: there is no source language."""
    return tree
