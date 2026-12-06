"""An equation tree as canonical LaTeX tokens: one spelling for each construct, so the reader learns a single
answer per equation. Scripts are always braced and written subscript first (a prime goes before both),
fractions are \\frac, several lines are one aligned environment, symbols are the amsmath/amssymb commands of typeset.mathcommands, and the tokens are
joined by single spaces. A \\text argument is one token (its words keep their spaces)."""
from equations.tree import (Accent, BigOp, Binom, Brace, Cases, Fenced, Frac, Func, Lines, Matrix, Over, Root, Row,
                            Scripts, Space, Style, Substack, Sym, Text)
from typeset.mathcommands import command

FENCES = {"(": "(", ")": ")", "[": "[", "]": "]", "{": "\\{", "}": "\\}", "|": "|", "‖": "\\|",
          "⟨": "\\langle", "⟩": "\\rangle", "⌊": "\\lfloor", "⌋": "\\rfloor", "⌈": "\\lceil", "⌉": "\\rceil",
          "": "."}
WIDE = {"hat": "\\widehat", "tilde": "\\widetilde", "bar": "\\overline", "vec": "\\overrightarrow"}
STYLES = {"bold": "\\mathbf", "blackboard": "\\mathbb", "calligraphic": "\\mathcal", "roman": "\\mathrm",
          "fraktur": "\\mathfrak", "sans": "\\mathsf", "mono": "\\mathtt"}
SPACES = {"thin": "\\,", "medium": "\\;", "quad": "\\quad", "qquad": "\\qquad"}
MATRICES = {"(": "pmatrix", "[": "bmatrix", "|": "vmatrix", "": "matrix"}
EXTRA = {"…": "\\ldots"}          # left out of typeset.mathcommands, where an ellipsis in prose is text
PRIMES = {"′": 1, "″": 2, "‴": 3}
ESCAPED = {"{": "\\{", "}": "\\}", "%": "\\%", "#": "\\#", "&": "\\&", "_": "\\_", "$": "\\$"}


def split(cmd):
    """A command string from the symbol table ('\\mathbb{R}') as tokens ('\\mathbb', '{', 'R', '}')."""
    out, i = [], 0
    while i < len(cmd):
        if cmd[i] == "\\":
            j = i + 1
            while j < len(cmd) and cmd[j].isalpha():
                j += 1
            j = max(j, i + 2)
            out.append(cmd[i:j])
            i = j
        elif cmd[i] == " ":
            i += 1
        else:
            out.append(cmd[i])
            i += 1
    return out


def symbol(node):
    c = node.char
    if c.isascii():
        if c.isalpha() and node.upright:
            return ["\\mathrm", "{", c, "}"]
        return [ESCAPED.get(c, c)]
    cmd = EXTRA.get(c) or command(c, italic=not node.upright)
    if cmd is None:
        raise ValueError(f"no LaTeX command for {c!r} (U+{ord(c):04X})")
    return split(cmd)


def braced(node):
    return ["{", *tokens(node), "}"]


def scripts(node):
    out = tokens(node.base)
    sup = node.sup
    if isinstance(sup, Sym) and sup.char in PRIMES:
        out += ["'"] * PRIMES[sup.char]
        sup = None
    if node.sub is not None:
        out += ["_", *braced(node.sub)]
    if sup is not None:
        out += ["^", *braced(sup)]
    return out


def limits(head, lower, upper=None):
    out = list(head)
    if lower is not None:
        out += ["_", *braced(lower)]
    if upper is not None:
        out += ["^", *braced(upper)]
    return out


def fenced(node):
    if isinstance(node.body, Cases) and node.left == "{" and not node.right:
        return tokens(node.body)                # cases draws its own brace
    if node.stretch:
        return ["\\left", FENCES[node.left], *tokens(node.body), "\\right", FENCES[node.right]]
    return [FENCES[node.left]] * bool(node.left) + tokens(node.body) + [FENCES[node.right]] * bool(node.right)


def accent(node):
    wide = isinstance(node.body, Row) and node.kind in WIDE
    return [WIDE[node.kind] if wide else "\\" + node.kind, *braced(node.body)]


def style(node):
    plain = all(c.isascii() for c in letters(node.body))
    name = "\\boldsymbol" if node.kind == "bold" and not plain else STYLES[node.kind]
    return [name, *braced(node.body)]


def letters(node):
    """The characters of a node's symbols, for deciding between \\mathbf and \\boldsymbol."""
    if isinstance(node, Sym):
        return node.char
    if isinstance(node, Row):
        return "".join(letters(n) for n in node.items)
    return "α"


def over(node):
    """\\overset{o}{b}, \\underset{u}{b}, or both as \\underset{u}{\\overset{o}{b}}."""
    out = tokens(node.body)
    if node.over is not None:
        out = ["\\overset", *braced(node.over), "{", *out, "}"]
    if node.under is not None:
        out = ["\\underset", *braced(node.under), "{", *out, "}"]
    return out


def brace(node):
    head = ["\\underbrace" if node.under else "\\overbrace", *braced(node.body)]
    return head + ([("_" if node.under else "^"), *braced(node.label)] if node.label is not None else [])


def substack(node):
    out = ["\\substack", "{"]
    for i, line in enumerate(node.rows):
        out += (["\\\\"] if i else []) + tokens(line)
    return out + ["}"]


def table(env, rows):
    out = ["\\begin{" + env + "}"]
    for i, cells in enumerate(rows):
        if i:
            out.append("\\\\")
        for j, cell in enumerate(cells):
            if j:
                out.append("&")
            out += tokens(cell)
    return out + ["\\end{" + env + "}"]


def tokens(node):
    """The canonical LaTeX tokens of a node."""
    kind = type(node)
    if kind is Sym:
        return symbol(node)
    if kind is Row:
        return [t for item in node.items for t in tokens(item)]
    if kind is Scripts:
        return scripts(node)
    if kind is Frac:
        return ["\\frac", *braced(node.num), *braced(node.den)]
    if kind is Root:
        index = ["[", *tokens(node.index), "]"] if node.index is not None else []
        return ["\\sqrt", *index, *braced(node.body)]
    if kind is BigOp:
        return limits(split(command(node.op)), node.lower, node.upper)
    if kind is Func:
        return limits(["\\" + node.name], node.lower)
    if kind is Fenced:
        return fenced(node)
    if kind is Accent:
        return accent(node)
    if kind is Style:
        return style(node)
    if kind is Text:
        return ["\\text", "{", node.words, "}"]
    if kind is Binom:
        return ["\\binom", *braced(node.top), *braced(node.bottom)]
    if kind is Over:
        return over(node)
    if kind is Brace:
        return brace(node)
    if kind is Substack:
        return substack(node)
    if kind is Space:
        return [SPACES[node.width]]
    if kind is Matrix:
        return table(MATRICES[node.fence], node.rows)
    if kind is Cases:
        return table("cases", [(v, c) for v, c in node.rows])
    if kind is Lines:
        return table("aligned", node.rows)
    raise TypeError(f"not an equation node: {node!r}")


def latex(node):
    """The canonical LaTeX string of an equation tree."""
    return " ".join(tokens(node))
