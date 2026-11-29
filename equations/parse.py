"""Reading a person's LaTeX for one display line into an equation tree (equations/tree.py), so real equations
can be drawn by every renderer and labelled in the canonical spelling (equations/latex.py).

It reads the amsmath that papers write: symbols by their commands (and the usual aliases, \\le, \\to),
scripts and primes, \\frac, \\sqrt, big operators and their limits, named functions, \\left...\\right and
\\big fences, accents, \\mathbf and its kin (and old {\\bf x}), \\text, spacing, matrices (and arrays inside
\\left...\\right, as bare matrices; elsewhere an array lays out lines and is left out), cases and plain TeX's
\\over, \\binom and \\choose, \\overset, \\underset and \\stackrel, \\underbrace and \\overbrace, \\substack,
\\mathfrak, \\mathsf and \\mathtt, words with maths inside them (\\text{if $x > 0$}), and the commonest author
macros for norms and absolute values (\\norm, \\abs). What the tree cannot say (other author macros, arrays,
colour) raises Unsupported, and the line is left out rather than drawn wrong. Labels, tags and size commands are dropped."""
import re
from dataclasses import replace
from functools import lru_cache

from equations.tree import (Accent, BigOp, Binom, Brace, Cases, Fenced, Frac, Func, Lines, Matrix, Over, Root, Row,
                            Scripts, Space, Style, Substack, Sym, Text, row)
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
          "\\operatorname*": "roman", "\\textbf": "bold", "\\pmb": "bold", "\\mathbbm": "blackboard",
          "\\mathds": "blackboard", "\\mathfrak": "fraktur", "\\mathsf": "sans", "\\mathtt": "mono"}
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
BINOMS = {"\\binom", "\\dbinom", "\\tbinom"}
OVERS = {"\\overset": "over", "\\stackrel": "over", "\\underset": "under"}
BRACES = {"\\underbrace": True, "\\overbrace": False}
PAIRS = {"\\coloneqq": ":=", "\\eqqcolon": "=:", "\\coloneq": ":="}       # two symbols, as they draw
MACROS = {"\\norm": "‖", "\\abs": "|"}       # papers' own macros, near always for these fences
IN_TEXT = {"\\rm", "\\it", "\\bf", "\\sl", "\\em", "\\tiny", "\\small", "\\footnotesize", "\\scriptsize",
           "\\normalsize", "\\upshape", "\\itshape"}      # dropped inside \\text: the words are what count
TEXT_CHARS = re.compile(r"[A-Za-z0-9()][A-Za-z0-9 .,;:'()/-]*")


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
            elif tok in ("\\over", "\\choose"):    # plain TeX's {a \over b}, {n \choose k}
                den = self.expression(stops, closing)
                top = row(*items) if items else Row(())
                return Frac(top, den) if tok == "\\over" else Binom(top, den)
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
        return self.structure(tok)

    def structure(self, tok):
        """The newer constructs (2026-11-29): binomials, over- and under-sets, braces, substacks, pairs."""
        if tok in BINOMS:
            return Binom(self.argument(), self.argument())
        if tok in OVERS:
            mark, body = self.argument(), self.argument()
            if isinstance(body, Over) and getattr(body, OVERS[tok]) is None:
                return replace(body, **{OVERS[tok]: mark})
            return Over(body, **{OVERS[tok]: mark})
        if tok in BRACES:
            return Brace(self.argument(), None, BRACES[tok])
        if tok == "\\substack":
            self.expect("{")
            lines = []
            while True:
                lines.append(self.expression({"\\\\", "}"}))
                if self.take() == "}":
                    break
            lines = [x for x in lines if x != Row(())]
            if not lines:
                raise Unsupported("empty substack")
            return Substack(tuple(lines)) if len(lines) > 1 else lines[0]
        if tok in PAIRS:
            return Row(tuple(Sym(c) for c in PAIRS[tok]))
        if tok in MACROS:
            return Fenced(MACROS[tok], MACROS[tok], self.argument())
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
    if isinstance(base, Brace) and base.label is None and (sub if base.under else sup) is not None:
        return replace(base, label=sub if base.under else sup)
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
    if kind == "fraktur" and not all(isinstance(n, Sym) and n.char.isascii() and n.char.isalpha()
                                     for n in (body.items if isinstance(body, Row) else (body,))):
        raise Unsupported("fraktur of more than letters")
    return Style(kind, body)


def text(raw):
    """\\text's words, with any $...$ maths in them read as maths between them; a style or size command in
    the words is dropped, \\, and \\ are spaces, and text of only punctuation is those symbols."""
    parts = re.split(r"(?<!\\)\$", raw)
    if len(parts) % 2 == 0:
        raise Unsupported("text with unclosed maths")
    items = []
    for k, part in enumerate(parts):
        if k % 2:
            items.append(parse(part))
            continue
        words = re.sub(r"\\(?:[,;: ]|q?quad\b|thinspace\b)|~", " ", part)
        words = re.sub(r"\\[a-zA-Z]+", lambda m: " " if m.group(0) in IN_TEXT else m.group(0), words)
        words = " ".join(words.split())
        if not words:
            continue
        if all(c in ",.;:" for c in words.replace(" ", "")):
            items += [Sym(c) for c in words.replace(" ", "")]
        elif TEXT_CHARS.fullmatch(words):
            items.append(Text(words))
        else:
            raise Unsupported("text with maths or symbols")
    return row(*items)


def parse(latex):
    """The tree of one display line's LaTeX; raises Unsupported for what the tree cannot say."""
    p = Parser(latex)
    tree = p.expression(set())
    if p.peek() is not None:
        raise Unsupported(f"stray {p.peek()}")
    if tree == Row(()):
        raise Unsupported("empty")
    return tree
