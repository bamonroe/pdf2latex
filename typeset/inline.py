r"""Maths inside prose set as maths: a paragraph's runs split into words, the stretches of words that are maths
(maths characters, operators, single italic letters, and the scripts and numbers beside them) joined into one
$...$, so "V", "0" (a subscript), ">", "0" is $V_{0} > 0$, not $V$\textsubscript{0} > 0.

A word is strong (surely maths) when it holds a maths character or an operator, or is a single italic letter
(with digits or primes), or is a script beside a strong word. A neutral word (digits, brackets, a single letter
set upright) joins a stretch it touches; on its own it stays text. Words with three letters in a row set
upright, or in colour, are text. Trailing punctuation (, . ; :) goes back to the text after the formula.
"""
import re
import unicodedata
from dataclasses import dataclass

from typeset import mathcommands

OPERATORS = set("=<>+")
TRAILING = ",.;:"
WORDLIKE = re.compile(r"[A-Za-z]{3,}")
NEUTRAL = re.compile(r"^(?=.*[0-9()\[\]|])[0-9.()\[\]|/'-]+$|^[A-Za-z]$")   # 3, (2), [1]; not "." alone
ITALIC_LETTER = re.compile(r"^[A-Za-z][0-9']*$")
ITALIC_MATHS = re.compile(r"^[0-9()\[\],'+=<>-]*([A-Za-z][0-9()\[\],'+=<>-]+)*[A-Za-z]?[0-9()\[\]'+=<>-]*$")  # f(x), g'(t): no two letters in a row
TEX_SPECIAL = {"{": r"\{", "}": r"\}", "%": r"\%", "#": r"\#", "&": r"\&", "_": r"\_", "^": r"\^{}", "$": r"\$",
               "~": r"\sim "}


@dataclass
class Word:
    text: str
    run: object          # the paragraph.Run it came from: style and script
    space: bool          # a space before it
    kind: str = "text"   # "strong", "neutral" or "text"


def words(runs):
    """The runs split at their spaces into Words, each keeping its run."""
    out = []
    for r in runs:
        if r.latex:                                 # a formula read as LaTeX: one word, kept whole
            out.append(Word(r.text, r, r.space, "latex"))
            continue
        for k, t in enumerate(r.text.split(" ")):
            if t:
                out.append(Word(t, r, r.space if k == 0 else True))
    return out


def has_maths(text, italic):
    return any(is_maths for is_maths, _ in mathcommands.maths(text, italic)) or any(c in OPERATORS for c in text)


def kind(w):
    """A word's kind, on its own."""
    r, t = w.run, w.text.rstrip(TRAILING) or w.text
    if r.color != "#000000":
        return "text"
    if WORDLIKE.search(t):
        return "text"
    if has_maths(t, r.italic) or (r.italic and any(c.isalpha() for c in t) and ITALIC_MATHS.match(t)):
        return "strong"
    if NEUTRAL.match(t) or r.sup or r.sub:
        return "neutral"
    return "text"


def mark(ws):
    """Set each word's kind: strong words alone, then neutral ones (and scripts) next to a stretch are maths."""
    for w in ws:
        w.kind = w.kind if w.kind == "latex" else kind(w)
    changed = True
    while changed:
        changed = False
        for i, w in enumerate(ws):
            if w.kind != "neutral":
                continue
            left = i > 0 and ws[i - 1].kind == "strong"
            right = i + 1 < len(ws) and ws[i + 1].kind == "strong" and w.text[-1:] not in TRAILING
            if left or right:
                w.kind, changed = "strong", True
    for w in ws:
        if w.kind == "neutral":
            w.kind = "text"
    return ws


def stretches(ws):
    """[(is maths, [Word])]: the words in maximal stretches of maths and of text, a formula read as LaTeX a
    stretch of its own ("latex"). A maths stretch ends after a
    word with trailing punctuation, unless it is a comma or semicolon and maths follows: V(S, R)."""
    out = []
    for w in ws:
        maths = w.kind == "strong"
        if w.kind == "latex":
            out.append(("latex", [w]))
            continue
        if out and out[-1][0] == maths and not (maths and ends(out[-1][1][-1])):
            out[-1][1].append(w)
        else:
            out.append((maths, [w]))
    return out


def given(w):
    """(A formula read as LaTeX as one $...$, the punctuation it ends with (", then" read as symbols) left out)."""
    tokens, tail = w.text.split(), ""
    while len(tokens) > 1 and tokens[-1] in TRAILING:
        tail = tokens.pop() + tail
    return f"${' '.join(tokens)}$", tail


def ends(w):
    """Whether a maths stretch ends after w: its trailing punctuation closes it, but for a comma or semicolon."""
    return w.text[-1:] in TRAILING and w.text[-1:] not in ",;"


def letters(text, bold, italic):
    """Plain (non-maths-character) text in maths mode: letters italic or upright, TeX's specials escaped."""
    out, upright = "", ""
    for c in text:
        if unicodedata.category(c) in ("Cc", "Cs", "Co"):      # a glyph left without a character: dropped
            continue
        if c.isalpha() and not italic:
            upright += c
            continue
        if upright:
            out += (rf"\mathbf{{{upright}}}" if bold else rf"\mathrm{{{upright}}}")
            upright = ""
        out += TEX_SPECIAL.get(c, c)
    if upright:
        out += rf"\mathbf{{{upright}}}" if bold else rf"\mathrm{{{upright}}}"
    return out


def body(text, run):
    """One word's maths-mode LaTeX; bold maths characters and bold italic letters in \\boldsymbol."""
    out = ""
    for is_maths, part in mathcommands.maths(text, run.italic):
        if not is_maths:
            part = letters(part, run.bold and not run.italic, run.italic)
        out += (rf"\boldsymbol{{{part}}}" if run.bold and (is_maths or run.italic) else part) + " "
    return out.strip()


def formula(ws):
    """(LaTeX of the stretch as one $...$, trailing punctuation left out of it)."""
    tail = ""
    last = ws[-1].text
    if last[-1:] in TRAILING and len(last) > 1:
        tail, ws = last[-1], ws[:-1] + [Word(last[:-1], ws[-1].run, ws[-1].space, ws[-1].kind)]
    out, used, script = "", set(), None
    for w in ws:
        s = "^" if w.run.sup else "_" if w.run.sub else None
        b = body(w.text, w.run)
        if s and s == script:
            out = out[:-1] + " " + b + "}"          # the same script goes on: one group
        elif s:
            if not out or s in used:                # no base, or the base has this script already
                out, used = out + "{}", set()
            out += f"{s}{{{b}}}"
            used.add(s)
        else:
            out, used = out + (" " if out else "") + b, set()
        script = s
    return f"${out}$", tail
