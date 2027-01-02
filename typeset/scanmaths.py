r"""Inline maths on scanned pages: each line the line finder cut (typeset.scanned) read again by the equation reader
trained on scanned lines (run23, inline1's mix: linedata.inline), whose reading is one canonical LaTeX line,
its text in \text { ... } and its maths between.

The line recognizer reads plain text only, so a line of maths came out as nonsense ("k 5 15"); the reader reads
the maths as LaTeX but has seen far fewer lines of prose. So a line takes the reader's reading only when it
holds maths and its letters and digits are like enough to the recognizer's (LIKE; a reader lost on a line reads
something else entirely), else it keeps the recognizer's. An ordinary word the reader spelled out as maths
("I n s t r u c t i o n s") is made text again (unspelled). Its maths becomes words of their own carrying their
LaTeX (source.Word.latex), set as $...$ (typeset.latex.text); its text, words as the recognizer's are.

A line is cut from the straightened page at the box the recognizer read, as the training crops were
(lineocr.regionlines), and read at the font size its height gives (line_points).
"""
import os
import re
from difflib import SequenceMatcher

from linedata.crop import PAD_Y
from linedata.inline import plain
from lineocr.pagelines import CROP_BOX, FONT_BOX, straighten
from typeset.readings import balanced

MODEL = os.environ.get("TYPESET_LINE_READER", "state/models/eqreader/run23/last.pt")  # --lines sets it
LIKE = 0.5              # least likeness of the reader's and the recognizer's readings' plain characters
TEXT = re.compile(r"\\text \{ (.*?) \}")
PUNCTUATION = {",", ".", ";", ":"}
SPACING = {"\\,", "\\:", "\\;", "\\!", "\\quad", "\\qquad"}
MARK = "mark"           # the kind of a part that is a footnote mark, where others are True (maths) or False (text)
MARKED = re.compile(r"\^ \{ ((?:\d ?)+(?:[-,] (?:\d ?)+)*|\*(?: \*)*|\\ast|\\dagger|\\ddagger) \}((?: [,.;:])*)")
SIGNS = {"\\ast": "*", "\\dagger": "†", "\\ddagger": "‡"}
BASE = re.compile(r"(?:^|(?<= ))([A-Za-z]|\d+)$")
WORD = 4                # letters in a row that make a word; fewer may be a product or a name (z y x, B d D, s g n)
SHORT = set("a and any are as at but by can for get has if in is it let not of on or set so that the then to we".split())

NUMERALS = re.compile(r"(?=.*\d)[\d\[(][\d\[\](),. \-]*(?:(?<=\d) [a-z](?: [\[\](),.\-\d]+)*)?(?: [\d\[\](),. \-]+)*")
UPRIGHT = re.compile(r"\\mathrm \{ ((?:[A-Za-z] )+(?:- )?)\}(?: \^ \{ (?:\\infty|\\prime|'') \})?")
MONTHS = "January|February|March|April|May|June|July|August|September|October|November|December"
CITED = re.compile(rf"\bpp?\.\s*\d+\s*[-–]|\b(?:{MONTHS})\s+(?:1[89]|20)\d\d\w?\s*,")       # a reference's pages, its issue

ASKED = re.compile(r"[A-Za-z]{2,}\?(?=[\s\"”’')]|$)")     # a question, not the "?" the recognizer puts for a symbol


def line_points(height, box_size):
    """A line crop's font size in points from its height in pixels at 300 dpi: the crop is CROP_BOX ink heights
    and PAD_Y of that above and below, the font box FONT_BOX ink heights and box_size font sizes."""
    h = height / (1 + 2 * PAD_Y) * FONT_BOX / CROP_BOX
    return round(h / box_size * 72 / 300, 2)


def parts(latex):
    """[(is maths, text)] of a reading: its \\text stretches and the maths between, a stretch of punctuation alone
    between two texts (", " read as symbols) given to the text before it."""
    out, at = [], 0
    for m in TEXT.finditer(latex + " "):
        add(out, latex[at:m.start()])
        out.append((False, m.group(1).strip()))
        at = m.end()
    add(out, latex[at:])
    return [(k, t) for k, t in out if t]


def add(out, maths):
    maths = maths.strip()
    if set(maths.split()) <= SPACING:
        return
    if set(maths.split()) <= PUNCTUATION and out and not out[-1][0]:
        out[-1] = (False, out[-1][1] + maths.replace(" ", ""))
        return
    out.append((True, maths))


def spelled(run, words):
    """The recognizer's words that a run of single letters spells ("Writek" -> ["Write", "k"]), or None."""
    for a in range(len(words)):
        b, got = a, ""
        while b < len(words) and len(got) < len(run):
            got += words[b]
            b += 1
        if got == run:
            return words[a:b]
    return None


def ordinary(word):
    """Whether a run of letters the recognizer read as one word is a word and not maths."""
    return len(word) >= WORD and not word.isupper() or word.lower() in SHORT and len(word) > 1


def unspelled(maths, text):
    """A formula as parts, the ordinary words in it that the recognizer read as words made text: runs of three or
    more single letters outside any braces. A word with a script stays, being a name (a n n _ { K }); a hyphen
    before a word goes with it (R - m o d u l e), as does the punctuation after it."""
    tokens, words = maths.split(), re.findall(r"[A-Za-z]+", text)
    out, start, k, depth = [], 0, 0, 0
    while k < len(tokens):
        depth += (tokens[k] == "{") - (tokens[k] == "}")
        end = k
        while not depth and end < len(tokens) and re.fullmatch("[A-Za-z]", tokens[end]):
            end += 1
        if end - k < 3:
            k = max(end, k + 1)
            continue
        for word in spelled("".join(tokens[k:end]), words) or []:
            after = k + len(word)
            if ordinary(word) and tokens[after:after + 1] not in (["^"], ["_"], ["'"]):
                hyphen = k - 1 > start and tokens[k - 1] == "-" and "-" + word in text
                add(out, " ".join(tokens[start:k - hyphen]))
                tail = after
                while tail < len(tokens) and (tokens[tail] in PUNCTUATION or tokens[tail] == "-" and word + "-" in text):
                    tail += 1
                out.append((False, "-" * hyphen + word + "".join(tokens[after:tail])))
                start = tail
            k = after
        k = end
    add(out, " ".join(tokens[start:]))
    return out


def numerals(maths, text):
    """A formula of digits, brackets and commas alone ("[ 1 9 9 3 ]", "1 9 8 8 b , 3 7 ( 3 )", "7 - 1 0") as the
    recognizer's text has it, when it has it (but for a full stop at its end): a year, a citation or a page range,
    not maths. Else None."""
    if re.search(r"\d \.$", maths) and (said := numerals(maths[:-2], text)):
        return said + "."
    if not NUMERALS.fullmatch(" ".join(t for t in maths.split() if t not in SPACING)):
        return None
    tokens = [t for t in maths.split() if t not in SPACING]
    m = re.search(r"(?<![\d.])" + r"\s*".join("[-–—]" if t == "-" else re.escape(c) for t in tokens for c in t)
                  + r"(?!\d)", text)
    return m.group(0) if m else None


def upright(maths, text):
    """A formula that is one ordinary word in \\mathrm, its closing quote perhaps read as a script ("\\mathrm
    { E v i d e n c e } ^ { \\infty }"), as the recognizer's text has it with its marks (Evidence.”). Else None."""
    m = UPRIGHT.fullmatch(maths)
    word = m and m.group(1).replace(" ", "")
    if not word or not ordinary(word.rstrip("-")):
        return None
    found = re.search(r"(?<![A-Za-z])" + re.escape(word) + r"(?![A-Za-z])[^\sA-Za-z]*", text)
    return found.group(0) if found else None


def tight(maths):
    """A formula with its numbers' digits together: "z = 3 . 7 7 2" is "z = 3.772"; and its primes with the prime or
    power after them, which TeX takes for a second superscript when a space stands between ("8 ' '")."""
    maths = re.sub(r"' (?=['^])", "'", maths)
    return re.sub(r"(?<![\\\w])\d(?: \d)*(?: \.(?: \d)+)?(?!\w)", lambda m: m.group(0).replace(" ", ""), maths)


def based(got):
    """Parts with each script that stands on nothing put right: a raised number or note sign alone beside text is a
    footnote mark (a part of kind MARK, its plain characters); any other takes the lone letter or number the text
    before it ends with as its base ("risk z" and "_ { 1 }"). One with neither stays, for parses to refuse."""
    out = []
    for n, (k, t) in enumerate(got):
        text = out and out[-1][0] is False
        if k and (m := MARKED.fullmatch(t)) and (text or not out and got[n + 1:n + 2] and not got[n + 1][0]):
            out.append((MARK, SIGNS.get(m.group(1), m.group(1).replace(" ", ""))))
            if m.group(2):
                out.append((False, m.group(2).replace(" ", "")))
            continue
        if k and t[0] in "^_" and text and (m := BASE.search(out[-1][1])):
            before = out.pop()[1][:m.start()].strip()
            out += [(False, before)] if before else []
            t = " ".join(m.group(1)) + " " + t
        out.append((k, t))
    return out


def joined(got):
    """Parts as one reading again, texts side by side run together."""
    signs = {sign: command for command, sign in SIGNS.items() if sign != "*"}
    got = [(True, f"^ {{ {signs.get(t) or ' '.join(t)} }}") if k == MARK else (k, t) for k, t in got]
    out = []
    for k, t in got:
        if out and not k and not out[-1][0]:
            out[-1] = (k, out[-1][1] + " " + t)
        else:
            out.append((k, t))
    return " ".join(t if k else rf"\text {{ {t} }}" for k, t in out)


def trusted(latex, text):
    """The reading's parts, its spelled-out words made text (unspelled), its plain numbers and
    upright words too (numerals, upright) and its bare scripts put right (based), when it holds maths and is like the recognizer's text, else
    None. A line of a list of references (CITED), or with a question (ASKED), whose mark the reader has no symbol for
    and reads as some letter, stays the recognizer's. A reading whose
    braces do not balance, or whose maths holds a tie (a SPACE token outside \\text: a \\text closed early, its
    words spelled out as maths, ") ~ p r o p o s e d ~ b y }"), or whose text holds a command ("0, 1,\\ldots, S"
    in \\text), or a formula the grammar does not take (parses) would not compile or would read wrong."""
    if not balanced(latex) or CITED.search(text) or ASKED.search(text) and "?" not in latex:
        return None
    got = [p for k, t in parts(latex) for p in (unspelled(t, text) if k else [(k, t)])]
    got = [(False, said) if k and (said := numerals(t, text) or upright(t, text)) else (k, t) for k, t in got]
    got = based(got)
    if not any(k for k, _ in got) or any(k and "~" in t.split() or not k and "\\" in t for k, t in got):
        return None
    if any(k is True and not parses(t) for k, t in got):
        return None
    mine = plain(" ".join(t if not k else re.sub(r"\\[A-Za-z]+", "", t) for k, t in got))
    if SequenceMatcher(None, mine, plain(text), autojunk=False).ratio() < LIKE:
        return None
    return got


def parses(maths):
    """Whether a formula is one the equation grammar takes (equations.papers.canonical): a reading may set a
    script on nothing ("^ { c }") or one twice, which TeX refuses."""
    from equations.papers import canonical
    return canonical(maths, 1, 2000) is not None


def read_lines(drawn, got, read, box_size):
    """Each line of got (the recognizer's output for the page drawn, see typeset.scanned.recognize) given the
    reader's reading as "latex", read in one call of read ([(image, points)] -> [LaTeX])."""
    page = straighten(drawn.convert("L"), got["angle"])
    lines = [line for block in got["blocks"] for line in block]
    items = [(page.crop(tuple(int(v) for v in line["box"])), line_points(line["box"][3] - line["box"][1], box_size))
             for line in lines]
    for line, latex in zip(lines, read(items) if items else []):
        line["latex"] = latex
