"""An equation as a tree that says what it is, not how one typesetter spells it, so every renderer (LaTeX,
LibreOffice Math, typewriter) draws the same equation from it. Symbols are Unicode characters; letters are
maths italic unless upright is set."""
from dataclasses import dataclass
from typing import Optional


@dataclass(frozen=True)
class Sym:
    char: str                 # one Unicode character: letter, digit, Greek, operator or relation
    upright: bool = False     # an upright letter (roman d, e, a unit) rather than maths italic


@dataclass(frozen=True)
class Row:
    items: tuple              # nodes side by side


@dataclass(frozen=True)
class Scripts:
    base: object
    sub: Optional[object] = None
    sup: Optional[object] = None


@dataclass(frozen=True)
class Frac:
    num: object
    den: object


@dataclass(frozen=True)
class Root:
    body: object
    index: Optional[object] = None


@dataclass(frozen=True)
class BigOp:
    op: str                   # ∑ ∏ ∫ ∮ ⋃ ⋂
    lower: Optional[object] = None
    upper: Optional[object] = None


@dataclass(frozen=True)
class Func:
    name: str                 # log, exp, sin, max, lim, Pr, det ...
    lower: Optional[object] = None    # under the name in display (lim, max, min, sup, inf)


@dataclass(frozen=True)
class Fenced:
    left: str                 # ( [ { | ‖ ⟨ or "" for none
    right: str
    body: object
    stretch: bool = False     # grows with its contents (\left ... \right)


@dataclass(frozen=True)
class Accent:
    kind: str                 # hat bar tilde dot ddot vec, or underline (a bound, typed emphasis)
    body: object


@dataclass(frozen=True)
class Style:
    kind: str                 # bold (vectors, matrices), blackboard (ℝ), calligraphic, roman, fraktur (𝔤),
    body: object              # sans, mono


@dataclass(frozen=True)
class Over:
    body: object              # a symbol with something set over or under it (\overset, \underset, \stackrel)
    over: Optional[object] = None
    under: Optional[object] = None


@dataclass(frozen=True)
class Brace:
    body: object              # a horizontal brace under (or over) the body, with a label beyond it
    label: Optional[object] = None
    under: bool = True


@dataclass(frozen=True)
class Binom:
    top: object               # a binomial coefficient: top over bottom, no bar, in parentheses
    bottom: object


@dataclass(frozen=True)
class Substack:
    rows: tuple               # a limit's lines stacked (\substack): one node a line


@dataclass(frozen=True)
class Text:
    words: str                # words in an equation ("if", "otherwise", "for all")


@dataclass(frozen=True)
class Space:
    width: str                # thin, medium, quad, qquad


@dataclass(frozen=True)
class Matrix:
    rows: tuple               # tuple of tuples of nodes
    fence: str = "("          # ( [ | or ""


@dataclass(frozen=True)
class Cases:
    rows: tuple               # tuple of (value, condition) pairs


@dataclass(frozen=True)
class Lines:
    rows: tuple               # a display's lines, each a tuple of cells: an aligned display's columns go
                              # right-aligned, left-aligned, right, left... (amsmath's aligned), so "a" and
                              # "= b" line up at the relation; a line of one cell has no alignment point


def row(*items):
    """A Row of the given nodes, flattening nested Rows and dropping Nones."""
    out = []
    for item in items:
        if item is None:
            continue
        out.extend(item.items if isinstance(item, Row) else [item])
    return out[0] if len(out) == 1 else Row(tuple(out))
