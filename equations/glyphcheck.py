r"""Checking a reading of a born-digital display equation against the symbols the page's text layer has in its box.

A born-digital page names every character it draws (typeset.source, with glyphs naming the maths symbols
poppler leaves unnamed), so the symbols of a display formula are known exactly, though not its structure. The
teacher's LaTeX for the formula is turned into the same kind of symbol list (letters, digits, Greek, operators;
structure such as \frac, scripts, braces and spacing dropped), and the two are compared as multisets: a reading
with a symbol missing, extra or wrong is caught without a judge, which is then left to check the structure only.

Both sides are normalised to the same tokens: maths alphabets to their base letters (𝑥 x, ℝ R), Greek variants
to one letter (ϕ φ, ϵ ε, ϑ θ), dots to one ellipsis, primes to '. Delimiters and punctuation are compared
separately (the "core" score leaves them out), since large delimiters are drawn from pieces and a display's
closing comma or full stop is sometimes outside the teacher's box; so are big operators (∑ ∏ ∫), which some
books draw as paths or from extension-font pieces that never reach the text layer. Fonts whose letters stand
for other symbols (TeX's extension fonts' big operators, Symbol-layout Greek) are read per character.

A book's text layer is trusted only when most of its checkable readings match exactly (scripts/glyph-check.py
verdicts); in the others a mismatch says more about the text layer than the reading.
"""
import re
import unicodedata
from collections import Counter
from functools import lru_cache

from typeset import mathcommands

DELIMITERS = set("()[]{}|‖⟨⟩⌊⌋⌈⌉⎛⎜⎝⎞⎟⎠⎡⎢⎣⎤⎥⎦⎧⎨⎩⎪⎫⎬⎭")
PUNCTUATION = set(",.;:!")
BIG = set("∑∏∫∮")     # big operators: drawn from pieces or as paths in some books, so absent from their text
ACCENTS = set("ˆ˜¯˙¨´`ˇ˘°⃗^~→") - {"→"}     # spacing accents a text layer gives beside their letter
DROP_PDF = ACCENTS | {"√", "\u200b"}            # a radical sign's glyph: \sqrt is structure here
SAME = {"ϕ": "φ", "ϵ": "ε", "ϑ": "θ", "ϱ": "ρ", "ϖ": "π", "ς": "σ", "ϰ": "κ", "−": "-", "∣": "|", "∥": "‖",
        "µ": "μ", "Ø": "∅", "◦": "∘", "Σ": "∑", "Π": "∏", "≠": "=/", "\u0338": "/",     # Σ and ∑ alike: both mean sums
        "′": "'", "″": "''", "‴": "'''", "⋯": "…", "⋮": "…", "⋱": "…", "·": "⋅", "∗": "*", "〈": "⟨", "〉": "⟩",
        "×": "×", "≦": "≤", "≧": "≥", "ℓ": "l", "∶": ":", "＝": "=", "‐": "-", "–": "-", "—": "-", "∖": "\\setminus"}
ALIASES = {"le": "≤", "ge": "≥", "ne": "≠", "neq": "≠", "to": "→", "gets": "←", "mid": "|", "vert": "|",
           "lvert": "|", "rvert": "|", "Vert": "‖", "lVert": "‖", "rVert": "‖", "|": "‖", "lbrace": "{", "rbrace": "}",
           "{": "{", "}": "}", "langle": "⟨", "rangle": "⟩", "lfloor": "⌊", "rfloor": "⌋", "lceil": "⌈",
           "rceil": "⌉", "ldots": "…", "cdots": "…", "dots": "…", "dotsc": "…", "dotsb": "…", "vdots": "…",
           "ddots": "…", "prime": "'", "lbrack": "[", "rbrack": "]", "colon": ":", "%": "%", "$": "$", "#": "#",
           "&": "&", "_": "_", "land": "∧", "lor": "∨", "lnot": "¬", "owns": "∋",
           "Rightarrow": "⇒", "Leftrightarrow": "⇔", "Leftarrow": "⇐", "rightarrow": "→", "leftarrow": "←",
           "leftrightarrow": "↔", "longrightarrow": "→", "iff": "⟺", "Longleftrightarrow": "⟺", "implies": "⟹",
           "Longrightarrow": "⟹", "Longleftarrow": "⟸", "impliedby": "⟸", "mapsto": "↦", "cdot": "⋅", "times": "×", "ast": "*",
           "star": "⋆", "bullet": "∙", "setminus": "\\setminus", "backslash": "\\setminus", "emptyset": "∅",
           "varnothing": "∅", "aleph": "ℵ", "imath": "ı", "jmath": "ȷ", "hbar": "ℏ", "ell": "l", "infty": "∞",
           "partial": "∂", "nabla": "∇", "surd": "√", "circ": "∘", "degree": "°"}
STRUCTURE = set("""frac dfrac tfrac cfrac sqrt left right middle big Big bigg Bigg bigl bigr Bigl Bigr biggl biggr
    Biggl Biggr bigm Bigm limits nolimits displaystyle textstyle scriptstyle scriptscriptstyle hat widehat bar
    overline underline tilde widetilde vec dot ddot dddot check breve acute grave mathring overrightarrow
    overleftarrow underbrace overbrace stackrel overset underset substack atop choose binom dbinom tbinom
    nonumber notag label mathrm mathit mathbf mathsf mathtt mathcal mathbb mathfrak mathscr boldsymbol bm
    operatorname operatorname* text textrm textit textbf textup mbox hbox rm it bf cal mathnormal pmb
    quad qquad enspace thinspace medspace thickspace negthinspace hspace vspace phantom hphantom vphantom
    smash cr hline cline arraystretch begin end lefteqn xrightarrow xleftarrow""".split())
NAMED = set("""Pr log ln lg exp sin cos tan cot sec csc sinh cosh tanh coth arcsin arccos arctan max min sup inf
    lim liminf limsup det dim ker deg arg gcd hom mod bmod pmod plim var cov Var Cov tr""".split())
COMMAND = re.compile(r"\\([A-Za-z]+\*?|.)")
JOINED = {"⇐⇒": "⟺", "⇔": "⟺", "=⇒": "⟹", "⇐=": "⟸"}     # long arrows a text layer builds from two glyphs
UNDECODED = set("ðÞþ¼½Š„")
EXTENSION = re.compile(r"CMEX|MTEX|MT2EXA|EUEX|txex|pxex", re.I)    # TeX's extension fonts: big operators at
EXTENDED = {"P": "∑", "X": "∑", "Q": "∏", "Y": "∏", "R": "∫", "Z": "∫", "H": "∮", "I": "∮"}  # letter codes
SYMBOLIC = re.compile(r"(^|\+)(Symbol|MathematicalPi|MathPi|PearsonMATHPRO|UniversalGreek)", re.I)
SYMBOL_GREEK = dict(zip("abgdezhqiklmnxoprstufcywjvJ", "αβγδεζηθικλμνξοπρστυφχψωϕϖϑ"))
SYMBOL_GREEK.update(zip("GDQLXPSUFYW", "ΓΔΘΛΞΠΣΥΦΨΩ"))     # Adobe Symbol's layout: Greek on the Latin keys      # Elsevier's Advent maths fonts' ( ) + = [ ] as Latin-1 (glyphs.decode)


def greek(name, case):
    """The Greek letter named name (Unicode spells lambda "LAMDA")."""
    return unicodedata.lookup(f"GREEK {case} LETTER {name.upper().replace('LAMBDA', 'LAMDA')}")


@lru_cache(maxsize=1)
def commands():
    """{command name: symbol} from the maths symbol table, the Greek letters and the aliases above."""
    out = {cmd.lstrip("\\"): ch for ch, cmd in mathcommands.symbols().items() if cmd.startswith("\\")}
    for ch, cmd in mathcommands.SPECIAL.items():
        out.setdefault(cmd.lstrip("\\"), ch)
    for name in mathcommands.GREEK + ["epsilon", "phi", "theta", "rho", "pi", "kappa", "sigma", "omicron"]:
        base = name[3:] if name.startswith("var") else name
        try:
            out[name] = greek(base, "SMALL")
        except KeyError:
            pass
    for name in mathcommands.CAPITALS:
        out[name] = out["var" + name] = out["up" + name] = greek(name, "CAPITAL")
    for name in list(out):
        if name.islower() and unicodedata.name(out[name], "").startswith("GREEK"):
            out["up" + name] = out[name]
    out.update(ALIASES)
    return out


def font_char(c, font_name):
    """What c is in its font, for the maths fonts whose letters stand for other symbols."""
    bare = (font_name or "").split("+", 1)[-1]
    if c.isascii() and c.isalpha():
        if EXTENSION.search(bare):
            return EXTENDED.get(c, "")              # other extension glyphs are delimiter pieces
        if SYMBOLIC.search(bare):
            return SYMBOL_GREEK.get(c, c)
    return c


def expand(t):
    return [t] if t == "\\setminus" else list(t)     # a double prime is two primes, ≠ is = and /, as in LaTeX


def token(c):
    """One character as the token both sides compare: base letters, one Greek variant, one ellipsis."""
    c = SAME.get(c, c)
    if len(c) == 1 and unicodedata.name(c, "").startswith(("MATHEMATICAL", "DOUBLE-STRUCK", "SCRIPT", "BLACK-LETTER")):
        c = unicodedata.normalize("NFKC", c)
    return SAME.get(c, c)


def pdf_tokens(text):
    """The symbols of a text-layer string: no spaces, accents, radical signs or combining marks."""
    text = "".join(c for c in unicodedata.normalize("NFD", text) if not c.isspace()).replace("...", "…")
    text = re.sub(r"[-−–—]{2,}", "", text)     # a run of dashes is a radical's or an overline's bar
    text = re.sub(r"[·⋅]{3}", "…", text)
    for joined, arrow in JOINED.items():
        text = text.replace(joined, arrow)
    out = []
    for c in text:
        if c in DROP_PDF or (unicodedata.category(c) == "Mn" and c != "\u0338"):
            continue
        out.extend(expand(token(c)))
    return out


def skip_group(latex, i):
    """The index after a braced group starting at i (or i itself when there is none)."""
    if i < len(latex) and latex[i] == "{":
        depth = 0
        for j in range(i, len(latex)):
            depth += {"{": 1, "}": -1}.get(latex[j], 0)
            if depth == 0:
                return j + 1
    return i


def command_tokens(name, latex, i, unknown):
    """(tokens, next index) for the command \\name whose text ends at i."""
    if name in ("begin", "end"):
        j = skip_group(latex, i)
        if name == "begin" and latex[i:j] in ("{array}", "{tabular}"):
            j = skip_group(latex, j)                    # the column spec {cc}
        return [], j
    if name in ("tag", "label", "hspace", "vspace") or name.rstrip("*") in ("tag",):
        return [], skip_group(latex, i)
    if name in STRUCTURE or name in (",", ";", ":", "!", " ", "\\", ">", "<"):
        return [], i
    if name in NAMED:
        return list(name), i
    got = commands().get(name)
    if got is None:
        unknown[name] += 1
        return [f"\\{name}"], i
    return expand(token(got) if got != "\\setminus" else got), i


def latex_tokens(latex, unknown=None):
    """The symbols a LaTeX reading draws, in the same tokens as pdf_tokens; unknown commands are counted
    in unknown (a Counter) and kept as tokens, so they show as mismatches."""
    unknown = Counter() if unknown is None else unknown
    latex = latex.strip().strip("$").replace("\\[", "").replace("\\]", "")
    out, i = [], 0
    while i < len(latex):
        c = latex[i]
        if c == "\\":
            m = COMMAND.match(latex, i)
            if m is None:                           # a reading that ends in a lone backslash
                break
            got, i = command_tokens(m.group(1), latex, m.end(), unknown)
            out.extend(got)
            continue
        i += 1
        if c.isspace() or c in "{}^_&~":
            continue
        out.extend(expand(token(c)))
    return out


def checkable(pdf_text):
    """Whether a box's text layer can be trusted to name its symbols: no characters left unnamed (control,
    private use, U+FFFD) and none of the Latin-1 stand-ins of fonts known to be mis-mapped."""
    return bool(pdf_text.strip()) and not any(
        c in UNDECODED or c == "\ufffd" or unicodedata.category(c) in ("Cc", "Co") for c in pdf_text)


def score(a, b):
    """Dice overlap of two token multisets: 1 when they hold the same symbols the same number of times."""
    if not a and not b:
        return 1.0
    common = sum((Counter(a) & Counter(b)).values())
    return 2 * common / (len(a) + len(b))


def core(tokens):
    return [t for t in tokens if t not in DELIMITERS and t not in PUNCTUATION and t not in BIG]


def compare(pdf_text, latex, unknown=None):
    """{full, core, exact, missing, extra}: how the reading's symbols match the text layer's (missing: in the
    page but not the reading; extra: in the reading but not the page; both of the core tokens)."""
    a, b = pdf_tokens(pdf_text), latex_tokens(latex, unknown)
    ca, cb = Counter(core(a)), Counter(core(b))
    return {"checkable": checkable(pdf_text), "full": round(score(a, b), 3), "core": round(score(list(ca.elements()), list(cb.elements())), 3),
            "exact": ca == cb, "missing": "".join(sorted((ca - cb).elements())),
            "extra": "".join(sorted((cb - ca).elements()))}


def letter(t):
    return len(t) == 1 and unicodedata.category(t)[0] in "LN"


def verdict(pdf_text, latex):
    """"pass" when the reading's core symbols are the text layer's, "fail" when a letter or digit differs (a
    font seldom turns one letter into another, so the reading is wrong), else "unclear": only symbols differ,
    which a text layer's own mis-mapped fonts also explain. A big operator's extension-font letter (X for ∑)
    in the text layer is not counted against a reading that has big operators."""
    a, b = pdf_tokens(pdf_text), latex_tokens(latex)
    ca, cb = Counter(core(a)), Counter(core(b))
    if ca == cb:
        return "pass"
    missing = ca - cb
    if any(t in BIG for t in b):
        for k in EXTENDED:
            missing.pop(k, None)
    differ = list((missing + (cb - ca)).elements())
    return "pass" if not differ else "fail" if any(letter(t) for t in differ) else "unclear"


def words_in(page, box):
    """The text of the page's words whose centres lie in box (thousandths of the page), in reading order, each
    character read in its own font (font_char)."""
    x0, y0, x1, y1 = (box[0] * page.width / 1000, box[1] * page.height / 1000,
                      box[2] * page.width / 1000, box[3] * page.height / 1000)
    words = [w for b in page.blocks for l in b.lines for w in l.words
             if x0 <= (w.box[0] + w.box[2]) / 2 <= x1 and y0 <= (w.box[1] + w.box[3]) / 2 <= y1]
    return " ".join(word_text(w) for w in words)


def word_text(w):
    fonts = w.fonts if w.fonts and len(w.fonts) == len(w.text) else [w.font] * len(w.text)
    return "".join(font_char(c, f.name if f else None) for c, f in zip(w.text, fonts))
