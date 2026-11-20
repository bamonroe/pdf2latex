"""Reading a person's LaTeX for one display line into an equation tree (equations/tree.py), so real equations
can be drawn by every renderer and labelled in the canonical spelling (equations/latex.py).

It reads the amsmath that papers write: symbols by their commands (and the usual aliases, \\le, \\to),
scripts and primes, \\frac, \\sqrt, big operators and their limits, named functions, \\left...\\right and
\\big fences, accents, \\mathbf and its kin (and old {\\bf x}), \\text, spacing, matrices (and arrays inside
\\left...\\right, as bare matrices; elsewhere an array lays out lines and is left out), cases and plain TeX's
\\over. What the
tree cannot say (author macros, \\binom, \\underbrace, arrays, colour) raises Unsupported, and the line is
left out rather than drawn wrong. Labels, tags and size commands are dropped."""
import re
from dataclasses import replace
from functools import lru_cache

from equations.tree import (Accent, BigOp, Cases, Fenced, Frac, Func, Lines, Matrix, Root, Row, Scripts, Space, Style,
                            Sym, Text, row)
from typeset.mathcommands import SPECIAL, VARIANTS, command, symbols


class Unsupported(ValueError):
    pass


TOKEN = re.compile(r"\\[a-zA-Z]+\*?|\\.|\s+|.", re.S)
ASCII = set("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789+-=<>()[]|/,.;:!?*")
ALIASES = {"\\neq": "≠", "\\prime": "′", "\\le": "≤", "\\ge": "≥", "\\ne": "≠", "\\to": "→", "\\gets": "←", "\\lbrace": "{", "\\rbrace": "}",
           "\\{": "{", "\\}": "}", "\\vert": "|", "\\Vert": "‖", "\\|": "‖", "\\lvert": "|", "\\rvert": "|",
           "\\lVert": "‖", "\\rVert": "‖", "\\ldots": "…", "\\dots": "…", "\\dotsc": "…", "\\dotsb": "⋯",
           "\\cdots": "⋯", "\\colon": ":", "\\lnot": "¬", "\\land": "∧", "\\lor": "∨", "\\iff": "⇔",
           "\\implies": "⇒", "\\%": "%", "\\#": "#", "\\&": "&", "\\_": "_", "\\mid": "∣", "\\ast": "∗"}
BIG_OPS = {"\\sum": "∑", "\\prod": "∏", "\\int": "∫", "\\iint": "∬", "\\oint": "∮", "\\bigcup": "⋃",
           "\\bigcap": "⋂", "\\bigoplus": "⨁", "\\bigotimes": "⨂"}
FUNCTIONS = set("sin cos tan cot sec csc sinh cosh tanh arcsin arccos arctan log ln lg exp det Pr arg dim ker deg "
                "gcd hom max min lim sup inf liminf limsup".split())
LIMITS = {"max", "min", "lim", "sup", "inf", "liminf", "limsup"}
FRACS = {"\\frac", "\\dfrac", "\\tfrac", "\\cfrac"}
ACCENTS = {"\\hat": "hat", "\\widehat": "hat", "\\bar": "bar", "\\overline": "bar", "\\tilde": "tilde",
           "\\widetilde": "tilde", "\\dot": "dot", "\\ddot": "ddot", "\\vec": "vec", "\\overrightarrow": "vec",
           "\\underline": "underline"}
STYLES = {"\\mathbf": "bold", "\\boldsymbol": "bold", "\\bm": "bold", "\\mathbb": "blackboard",
          "\\mathcal": "calligraphic", "\\mathscr": "calligraphic", "\\mathrm": "roman", "\\operatorname": "roman",
          "\\operatorname*": "roman", "\\textbf": "bold"}
OLD_STYLES = {"\\bf": "bold", "\\cal": "calligraphic", "\\rm": "roman", "\\it": None}
TEXTS = {"\\text", "\\textrm", "\\mbox", "\\textit", "\\textnormal"}
SPACES = {"\\,": "thin", "\\;": "medium", "\\:": "medium", "\\>": "medium", "\\quad": "quad", "\\qquad": "qquad"}
DROPPED = {"\\displaystyle", "\\textstyle", "\\limits", "\\nolimits", "\\nonumber", "\\notag", "\\!", "\\ ", "~",
           "\\mathit", "\\mathnormal"}
SKIPPED = {"\\label", "\\tag", "\\tag*", "\\hspace", "\\vspace", "\\phantom", "\\hphantom", "\\vphantom"}
SIZES = {s + v for s in ("\\big", "\\Big", "\\bigg", "\\Bigg") for v in ("", "l", "r", "m")}
FENCE = {"(": "(", ")": ")", "[": "[", "]": "]", "\\{": "{", "\\}": "}", "\\lbrace": "{", "\\rbrace": "}",
         "|": "|", "\\vert": "|", "\\lvert": "|", "\\rvert": "|", "\\|": "‖", "\\Vert": "‖", "\\lVert": "‖",
         "\\rVert": "‖", "\\langle": "⟨", "\\rangle": "⟩", ".": ""}
MATRICES = {"pmatrix": "(", "bmatrix": "[", "vmatrix": "|", "matrix": ""}
TEXT_CHARS = re.compile(r"[A-Za-z0-9][A-Za-z0-9 .,;:'()-]*")


@lru_cache(maxsize=1)
def commands():
    """{command: (character, upright)} for every single-command symbol and letter we can write back."""
    chars = list(symbols()) + list(SPECIAL) + list(VARIANTS) + [chr(o) for o in range(0x391, 0x3CA) if o != 0x3A2]
    out = {}
    for c in chars:
        for italic in (True, False):
            cmd = command(c, italic)
            if cmd and "{" not in cmd and cmd.startswith("\\") and cmd not in out:
                out[cmd] = (c, not italic)
    return out


def tokenize(latex):
    return [t for t in TOKEN.findall(latex) if t != "%"]


class Parser:
    def __init__(self, latex):
        self.tokens, self.pos = tokenize(latex), 0
        self.fences = 0                               # \left...\right pairs open around this point

    def peek(self, skip_space=True):
        while skip_space and self.pos < len(self.tokens) and self.tokens[self.pos].isspace():
            self.pos += 1
        return self.tokens[self.pos] if self.pos < len(self.tokens) else None

    def take(self):
        tok = self.peek()
        if tok is None:
            raise Unsupported("unexpected end")
        self.pos += 1
        return tok

    def expect(self, tok):
        if self.take() != tok:
            raise Unsupported(f"expected {tok}")

    def raw_group(self):
        """The text of a braced argument, spaces kept."""
        self.expect("{")
        depth, out = 1, []
        while self.pos < len(self.tokens):
            tok = self.tokens[self.pos]
            self.pos += 1
            depth += {"{": 1, "}": -1}.get(tok, 0)
            if depth == 0:
                return "".join(out)
            out.append(tok)
        raise Unsupported("unclosed group")

    def argument(self):
        """A command's argument: a braced group or a single token's node."""
        if self.peek() == "{":
            self.take()
            return self.expression({"}"}, closing=True)
        tok = self.take()
        node = self.atom(tok)
        if node is None:
            raise Unsupported(f"bad argument {tok}")
        return node

    def expression(self, stops, closing=False):
        """Nodes up to one of stops (consumed when closing), as a row."""
        items = []
        while True:
            tok = self.peek()
            if tok is None:
                if closing:
                    raise Unsupported("unclosed group")
                break
            if tok in stops:
                if closing:
                    self.take()
                break
            self.take()
            if tok in ("^", "_"):
                items.append(self.script(items.pop() if items else None, tok))
            elif tok == "'":
                items.append(self.primes(items.pop() if items else None))
            elif tok == "{":
                items.append(self.group())
            elif tok == "\\over":                   # plain TeX's {a \over b}
                den = self.expression(stops, closing)
                return Frac(row(*items) if items else Row(()), den)
            elif tok in OLD_STYLES:
                rest = self.expression(stops)
                items.append(styled(OLD_STYLES[tok], rest) if OLD_STYLES[tok] else rest)
            else:
                node = self.atom(tok)
                if node is not None:
                    items.append(node)
        return row(*items) if items else Row(())

    def group(self):
        old = OLD_STYLES.get(self.peek(), False)
        if old is not False:
            self.take()
            body = self.expression({"}"}, closing=True)
            return styled(old, body) if old else body
        return self.expression({"}"}, closing=True)

    def script(self, base, kind):
        if base is None:
            raise Unsupported("script without a base")
        arg = self.argument()
        return attach(base, sub=arg if kind == "_" else None, sup=arg if kind == "^" else None)

    def primes(self, base):
        n = 1
        while self.peek() == "'":
            self.take()
            n += 1
        if base is None or n > 3:
            raise Unsupported("bad prime")
        return attach(base, sup=Sym("′″‴"[n - 1]))

    def atom(self, tok):
        """The node a token starts, or None for one that draws nothing."""
        if tok in DROPPED or tok.isspace():
            return None
        if tok in SKIPPED:
            if self.peek() == "[":
                self.bracketed()
            self.raw_group()
            return None
        if not tok.startswith("\\"):
            if tok in ASCII:
                return Sym(tok)
            raise Unsupported(f"character {tok!r}")
        return self.command(tok)

    def bracketed(self):
        self.expect("[")
        return self.expression({"]"}, closing=True)

    def command(self, tok):
        if tok in commands():
            c, upright = commands()[tok]
            return Sym(c, upright=upright)
        if tok in ALIASES:
            return Sym(ALIASES[tok])
        if tok in SPACES:
            return Space(SPACES[tok])
        if tok in BIG_OPS:
            return BigOp(BIG_OPS[tok])
        if tok[1:] in FUNCTIONS:
            return Func(tok[1:])
        if tok in FRACS:
            return Frac(self.argument(), self.argument())
        if tok == "\\sqrt":
            index = self.bracketed() if self.peek() == "[" else None
            return Root(self.argument(), index)
        if tok in ACCENTS:
            return Accent(ACCENTS[tok], self.argument())
        if tok in STYLES:
            return styled(STYLES[tok], self.argument())
        if tok in ("\\ensuremath", "\\mathop"):
            return self.argument()
        if tok in TEXTS:
            return text(self.raw_group())
        if tok == "\\left":
            return self.stretched()
        if tok in SIZES:
            f = fence(self.take())
            return Sym(f) if f else None
        if tok == "\\begin":
            return self.environment(self.raw_group())
        raise Unsupported(f"command {tok}")

    def stretched(self):
        left = fence(self.take())
        self.fences += 1
        body = self.expression({"\\right"}, closing=True)
        self.fences -= 1
        right = fence(self.take())
        return Fenced(left, right, body, stretch=True)

    def environment(self, name):
        if name == "array":
            if not self.fences:                     # outside fences an array lays out lines, not a matrix
                raise Unsupported("environment array outside fences")
            self.raw_group()                        # the column spec
        elif name == "alignedat":
            self.raw_group()                        # the number of column pairs
        elif name not in MATRICES and name != "cases" and name not in LINES:
            raise Unsupported(f"environment {name}")
        rows, cells = [], []
        while True:
            cell = self.expression({"&", "\\\\", "\\end"})
            cells.append(cell)
            tok = self.take()
            if tok == "&":
                continue
            rows.append(tuple(cells))
            cells = []
            if tok == "\\end":
                if self.raw_group() != name:
                    raise Unsupported("mismatched environment")
                break
        rows = [r for r in rows if any(c != Row(()) for c in r)]
        if not rows:
            raise Unsupported("empty table")
        if name in LINES:
            return Lines(tuple(rows))
        if name == "cases":
            if any(len(r) != 2 for r in rows):
                raise Unsupported("cases rows need a value and a condition")
            return Fenced("{", "", Cases(tuple(rows)))
        if len({len(r) for r in rows}) != 1:
            raise Unsupported("ragged matrix")
        return Matrix(tuple(rows), MATRICES.get(name, ""))       # an array is a bare matrix


LINES = {"aligned", "alignedat", "split", "gathered"}


def fence(tok):
    if tok not in FENCE:
        raise Unsupported(f"fence {tok}")
    return FENCE[tok]


def attach(base, sub=None, sup=None):
    """base with a subscript or superscript added: a big operator's or limit function's limits, or scripts."""
    if isinstance(base, BigOp):
        if sub is not None and base.lower is None:
            return replace(base, lower=sub)
        if sup is not None and base.upper is None:
            return replace(base, upper=sup)
        raise Unsupported("double limit")
    if isinstance(base, Func) and sub is not None and base.name in LIMITS and base.lower is None:
        return replace(base, lower=sub)
    if isinstance(base, Scripts):
        if sub is not None and base.sub is None:
            return replace(base, sub=sub)
        if sup is not None and base.sup is None:
            return replace(base, sup=sup)
        if sup is not None and base.sup in (Sym("′"), Sym("″"), Sym("‴")):
            raise Unsupported("prime and superscript")
        raise Unsupported("double script")
    return Scripts(base, sub, sup)


def styled(kind, body):
    """A styled body: roman letters are upright symbols (one) or a roman row; blackboard and calligraphic
    take one capital, as papers use them."""
    if kind == "roman":
        if isinstance(body, Sym):
            return Sym(body.char, upright=True) if body.char.isalpha() else body
        return Style("roman", body)
    if kind in ("blackboard", "calligraphic") and not (isinstance(body, Sym) and body.char.isupper()
                                                      and body.char.isascii()):
        raise Unsupported(f"{kind} of more than a capital")
    return Style(kind, body)


def text(raw):
    words = " ".join(raw.split())
    if not TEXT_CHARS.fullmatch(words):
        raise Unsupported("text with maths or symbols")
    return Text(words)


def parse(latex):
    """The tree of one display line's LaTeX; raises Unsupported for what the tree cannot say."""
    p = Parser(latex)
    tree = p.expression(set())
    if p.peek() is not None:
        raise Unsupported(f"stray {p.peek()}")
    if tree == Row(()):
        raise Unsupported("empty")
    return tree
