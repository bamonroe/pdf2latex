"""An equation tree in LibreOffice Math's own language (StarMath), so LibreOffice draws it as Word and OpenOffice
equations look. The spelling here does not matter to the reader, which always learns the LaTeX; it only has
to draw the right equation. Symbols StarMath has no name for are written as the Unicode character itself,
which LibreOffice draws from its fonts. Names were checked against LibreOffice 25.2 (an unknown name draws
an inverted question mark, which the renderer rejects)."""
from functools import lru_cache

from equations.tree import (Accent, BigOp, Binom, Brace, Cases, Fenced, Frac, Func, Lines, Matrix, Over, Root, Row,
                            Scripts, Space, Style, Substack, Sym, Text)

GREEK = ("alpha beta gamma delta varepsilon zeta eta theta iota kappa lambda mu nu xi omicron pi rho varsigma "
         "sigma tau upsilon varphi chi psi omega").split()        # U+03B1.. in LibreOffice's names (φ is varphi)
GREEK_VARIANTS = {"ϵ": "epsilon", "ϑ": "vartheta", "ϕ": "phi", "ϱ": "varrho", "ϖ": "varpi"}
NAMED = {
    "<": "lt", ">": "gt", "≤": "<=", "≥": ">=", "≠": "<>", "≈": "approx", "∼": "sim", "≃": "simeq", "≡": "equiv",
    "∝": "prop", "∈": "in", "∉": "notin", "⊂": "subset", "⊆": "subseteq", "→": "toward", "⇒": "drarrow",
    "⇔": "dlrarrow", "≪": "ll", "≫": "gg", "≺": "prec", "≻": "succ", "≼": "preccurlyeq", "≽": "succcurlyeq",
    "⊥": "ortho", "∣": "divides", "±": "+-", "×": "times", "⋅": "cdot", "∘": "circ", "∪": "union",
    "∩": "intersection", "⊗": "otimes", "⊕": "oplus", "∧": "and", "∨": "or", "∖": "setminus", "∞": "infinity",
    "∂": "partial", "∇": "nabla", "∅": "emptyset", "∀": "forall", "∃": "exists", "¬": '"¬"', "…": "dotslow",
    "⋯": "dotsaxis", "{": "lbrace", "}": "rbrace", "%": '"%"', "#": '"#"', "&": '"&"', "^": '"^"', "_": '"_"',
    "~": '"~"', "`": '"`"', "*": "∗",
}
BIG_OPS = {"∑": "sum", "∏": "prod", "∫": "int", "∬": "iint", "∮": "lint"}         # others: oper <symbol>
LIMIT_UNDER = {"lim": "lim", "liminf": "liminf", "limsup": "limsup"}              # others: func name csub{...}
FUNCTIONS = {"sin", "cos", "tan", "ln", "log", "exp", "tanh"}                       # StarMath's own; others: func
FENCES = {"(": ("(", ")"), ")": ("(", ")"), "[": ("[", "]"), "]": ("[", "]"), "{": ("lbrace", "rbrace"),
          "}": ("lbrace", "rbrace"), "|": ("lline", "rline"), "‖": ("ldline", "rdline"),
          "⟨": ("langle", "rangle"), "⟩": ("langle", "rangle"), "⌊": ("lfloor", "rfloor"), "⌋": ("lfloor", "rfloor"),
          "⌈": ("lceil", "rceil"), "⌉": ("lceil", "rceil")}
ACCENTS = {"hat": "hat", "bar": "bar", "tilde": "tilde", "dot": "dot", "ddot": "ddot", "vec": "vec",
           "underline": "underline"}
WIDE = {"hat": "widehat", "tilde": "widetilde", "bar": "overline", "vec": "widevec"}
SPACES = {"thin": "`", "medium": "~", "quad": "~~~", "qquad": "~~~~~~"}
SETS = {"R": "setR", "N": "setN", "Z": "setZ", "Q": "setQ", "C": "setC"}
DOUBLE_STRUCK = {c: chr(0x1D538 + i) for i, c in enumerate("ABCDEFGHIJKLMNOPQRSTUVWXYZ")} | \
    {"C": "ℂ", "H": "ℍ", "N": "ℕ", "P": "ℙ", "Q": "ℚ", "R": "ℝ", "Z": "ℤ"}
SCRIPT = {c: chr(0x1D49C + i) for i, c in enumerate("ABCDEFGHIJKLMNOPQRSTUVWXYZ")} | \
    {"B": "ℬ", "E": "ℰ", "F": "ℱ", "H": "ℋ", "I": "ℐ", "L": "ℒ", "M": "ℳ", "R": "ℛ"}


def greek(c, italic):
    o = ord(c)
    if c in GREEK_VARIANTS:
        name = GREEK_VARIANTS[c]
    elif 0x3B1 <= o <= 0x3C9:
        name = GREEK[o - 0x3B1]
    elif 0x391 <= o <= 0x3A9 and o != 0x3A2:
        name = GREEK[o - 0x391].upper().replace("VAR", "")          # capitals sit 0x20 below their lower case
    else:
        return None
    return "%" + ("i" if italic else "") + name


LONE = {"(": "\\(", ")": "\\)", "[": "\\[", "]": "\\]", "{": "\\lbrace", "}": "\\rbrace", "|": "\\lline",
        "‖": "\\ldline", "⟨": "\\langle", "⟩": "\\rangle"}     # a bracket on its own (StarMath pairs plain ones)
AFTER_NOTHING = set("(,;:[{|")                  # a relation after these (or first) needs an empty left side


@lru_cache(maxsize=1)
def relations():
    from equations import pools
    return {c for c, _ in pools.RELATIONS} | set(pools.rare_relations()) | set("<>=")


def symbol(node):
    c = node.char
    if c in LONE:
        return LONE[c]
    if c.isascii() and c.isalnum():
        return f"nitalic {c}" if node.upright and c.isalpha() else c
    g = greek(c, italic=not node.upright)
    return g or NAMED.get(c, c)


def group(node):
    return "{" + write(node) + "}"


def scripts(node):
    out = group(node.base)
    if node.sub is not None:
        out += "_" + group(node.sub)
    if node.sup is not None:
        out += "^" + group(node.sup)
    return out


def big_op(node):
    head = BIG_OPS.get(node.op) or f"oper {node.op}"
    if node.lower is not None:
        head += " from" + group(node.lower)
    if node.upper is not None:
        head += " to" + group(node.upper)
    return head


def func(node):
    if node.name in LIMIT_UNDER:
        return LIMIT_UNDER[node.name] + (" from" + group(node.lower) if node.lower is not None else "")
    head = node.name if node.name in FUNCTIONS else f"func {node.name}"
    return head + (" csub" + group(node.lower) if node.lower is not None else "")


def fenced(node):
    left = FENCES[node.left][0] if node.left else "none"
    right = FENCES[node.right][1] if node.right else "none"
    if node.stretch or "none" in (left, right):
        return f"left {left} {write(node.body)} right {right}"
    return f"{left} {write(node.body)} {right}"


def accent(node):
    wide = isinstance(node.body, Row) and node.kind in WIDE
    return f"{WIDE[node.kind] if wide else ACCENTS[node.kind]} {group(node.body)}"


def style(node):
    body = node.body
    if isinstance(body, Sym) and body.char.isascii():
        if node.kind == "blackboard":
            return SETS.get(body.char) or DOUBLE_STRUCK[body.char.upper()]
        if node.kind == "calligraphic":
            return SCRIPT[body.char.upper()]
    if node.kind == "roman":
        return "nitalic " + group(body)
    if node.kind in FONT:
        return f"font {FONT[node.kind]} " + group(body)
    if node.kind == "fraktur":
        raise ValueError("LibreOffice Math has no fraktur")
    upright = isinstance(body, Sym) and body.char.isascii()          # \mathbf is upright, \boldsymbol not
    return ("bold nitalic " if upright else "bold ") + group(body)


FONT = {"sans": "sans", "mono": "fixed"}


def over(node):
    """The body with csup and csub: a symbol or function bare, since Math refuses a relation that starts a group
    ({= csup {d}}), and the whole unbraced, as Math draws lim csub {...} but not {lim csub {...}}."""
    body = node.body
    out = symbol(body) if isinstance(body, Sym) else write(body) if isinstance(body, Func) else group(body)
    if node.over is not None:
        out += " csup " + group(node.over)
    if node.under is not None:
        out += " csub " + group(node.under)
    return out


def brace(node):
    label = group(node.label) if node.label is not None else "{}"
    return f"{{{group(node.body)} {'underbrace' if node.under else 'overbrace'} {label}}}"


def table(rows, align=""):
    return "matrix{" + " ## ".join(" # ".join(align + group(cell) for cell in cells) for cells in rows) + "}"


def lines(rows):
    """A display's lines as a matrix whose columns go right-aligned, left-aligned... (Math has no alignment
    points), the rows padded to one width; a display without alignment points is a centred stack."""
    if all(len(cells) == 1 for cells in rows):
        return "stack{" + " # ".join(group(cells[0]) for cells in rows) + "}"
    width = max(map(len, rows))
    cells = [list(r) + [Row(())] * (width - len(r)) for r in rows]
    return "matrix{" + " ## ".join(" # ".join(("alignl " if j % 2 else "alignr ") + group(c)
                                              for j, c in enumerate(r)) for r in cells) + "}"


def text(words):
    return '"' + words.replace('"', "'") + '"'


def row(items):
    """Items side by side; a run of digits and points is one number (spaces between them would show)."""
    out, rel, prev = [], relations(), None
    for item in items:
        if isinstance(item, Sym) and item.char in rel and (prev is None or (isinstance(prev, Sym) and (
                prev.char in rel or prev.char in AFTER_NOTHING))):
            out.append((False, "{}"))
        prev = item
        digit = isinstance(item, Sym) and (item.char.isdigit() or item.char == ".")
        if digit and out and out[-1][0]:
            out[-1] = (True, out[-1][1] + item.char)
        else:
            out.append((digit, symbol(item) if isinstance(item, Sym) else write(item)))
    if isinstance(prev, Sym) and prev.char in rel:
        out.append((False, "{}"))                # a relation ending the line (it carries on below)
    return " ".join(text for _, text in out)


def write(node):
    """The StarMath source of a node."""
    kind = type(node)
    if kind is Sym:
        return ("{} " if node.char in relations() else "") + symbol(node)     # a relation alone
    if kind is Row:
        return row(node.items)
    if kind is Scripts:
        return scripts(node)
    if kind is Frac:
        return f"{{{group(node.num)} over {group(node.den)}}}"      # braced, so over takes nothing else
    if kind is Root:
        return f"nroot{group(node.index)}{group(node.body)}" if node.index is not None else f"sqrt{group(node.body)}"
    if kind is BigOp:
        return big_op(node)
    if kind is Func:
        return func(node)
    if kind is Fenced:
        return fenced(node)
    if kind is Accent:
        return accent(node)
    if kind is Style:
        return style(node)
    if kind is Text:
        return text(node.words)
    if kind is Binom:
        return f"left ( binom {group(node.top)} {group(node.bottom)} right )"
    if kind is Over:
        return over(node)
    if kind is Brace:
        return brace(node)
    if kind is Substack:
        return "stack{" + " # ".join(group(r) for r in node.rows) + "}"
    if kind is Space:
        return SPACES[node.width]
    if kind is Matrix:
        inner = table(node.rows)
        return f"left {FENCES[node.fence][0]} {inner} right {FENCES[node.fence][1]}" if node.fence else inner
    if kind is Cases:
        return table(node.rows, "alignl ")
    if kind is Lines:
        return lines(node.rows)
    raise TypeError(f"not an equation node: {node!r}")
