r"""The teacher's paragraph readings (PaddleOCR-VL's text blocks, inline maths as $...$) split into our lines: the
targets for reading a scanned line with its inline maths.

The teacher reads a paragraph whole, rejoining words hyphenated at a line's end; the line finder cuts the same
region into lines (lineocr.regionlines) and the recognizer reads each as plain text. The two are lined up by
their letters and digits alone (maths reduced to its letters, digits and symbols, see plain), each line's end
in the recognizer's reading put at its place in the teacher's, and the teacher's paragraph cut there:
- between words, the cut is clean;
- inside a word (one hyphenated at the line's end), the word is cut there and the first part given the hyphen;
- inside a formula, the lines on both sides are dropped (a formula broken over two lines cannot be cut in its
  LaTeX);
- lines past the teacher's reading's end (it left them out) are dropped;
- a line whose piece of the teacher's reading is too unlike its own (SIMILAR) is dropped, the alignment or
  one of the readings having gone wrong there.
"""
import re
from difflib import SequenceMatcher

SIMILAR = 0.7           # least likeness of a line's reading and its piece of the teacher's, as plain characters
MATHS = re.compile(r"\$[^$]+\$")
COMMAND = re.compile(r"\\[A-Za-z]+")
KEEP = re.compile(r"[^\w()\[\]=<>+\-/,.]")


def units(text):
    """[(text, is maths, where it starts in the paragraph)]: the teacher's paragraph as words and formulas."""
    out, at = [], 0
    for m in MATHS.finditer(text):
        out += words(text, at, m.start())
        out.append((m.group(0), True, m.start()))
        at = m.end()
    return out + words(text, at, len(text))


def words(text, a, b):
    return [(m.group(0), False, a + m.start()) for m in re.finditer(r"\S+", text[a:b])]


def plain(text, maths=False):
    """The characters of a reading that line it up: letters, digits and a few symbols, LaTeX commands and
    script marks taken out of maths, lowercased."""
    if maths:
        text = COMMAND.sub("", text.strip("$"))
    return KEEP.sub("", text).replace("_", "").lower()


def keys(seq):
    """(the plain characters of [(text, is maths)], for each one the unit it came from and its place in it)."""
    chars, owner = [], []
    for k, (t, m, _) in enumerate(seq):
        p = plain(t, m)
        chars.append(p)
        owner += [(k, i) for i in range(len(p))]
    return "".join(chars), owner


def line_ends(lines):
    """(the lines' plain characters run together, a line's end hyphen dropped; where each line ends in them)."""
    run, ends = "", []
    for t in lines:
        t = t.rstrip()
        run += plain(t[:-1] if t.endswith("-") else t)
        ends.append(len(run))
    return run, ends


def place(blocks, at):
    """Where in the teacher's characters the recognizer's character at sits, by the matching blocks
    (a, b, size); between two blocks, the end of the one before."""
    best = 0
    for a, b, size in blocks:
        if a <= at < a + size:
            return b + at - a
        if a + size <= at:
            best = b + size
    return best


def split(teacher, lines):
    """[(line text as read, its piece of the teacher's reading) or None for a dropped line], or None when
    nothing lines up."""
    seq = units(teacher)
    tchars, owner = keys(seq)
    run, ends = line_ends(lines)
    if not tchars or not run:
        return None
    blocks = SequenceMatcher(None, run, tchars, autojunk=False).get_matching_blocks()
    cuts, broken = [0], set()
    for e in ends[:-1]:
        p = place(blocks, e)
        if p >= len(owner):                                   # past the teacher's end: lines it left out
            cuts.append(len(teacher))
            continue
        k, i = owner[p]
        if i and seq[k][1]:                                   # inside a formula: both its lines are dropped
            broken |= {len(cuts) - 1, len(cuts)}
            i = 0
        cuts.append(offset(seq, k, i))
    cuts.append(len(teacher))
    return [None if n in broken else judged(line, piece(teacher, cuts[n], cuts[n + 1], line))
            for n, line in enumerate(lines)]


def offset(seq, k, i):
    """Where in the paragraph the k-th unit's i-th plain character is: the unit's start for its first."""
    t, _, start = seq[k]
    return start + cut_at(t, i) if i else start


def piece(teacher, a, b, line):
    """The teacher's paragraph from a to b, a word cut in two given its hyphen."""
    text = MATHS.sub(lambda m: "$" + m.group(0)[1:-1].strip() + "$", " ".join(teacher[a:b].split()))
    cut = b < len(teacher) and not teacher[b - 1].isspace() and not teacher[b].isspace()
    return text + "-" if cut and line.rstrip().endswith("-") and not text.endswith("-") else text


def cut_at(word, i):
    """The place in word of its i-th plain character."""
    n = 0
    for at, ch in enumerate(word):
        if plain(ch):
            if n == i:
                return at
            n += 1
    return len(word)


def judged(line, target):
    """(line, target) when they are alike enough, else None."""
    a, b = plain(line), plain(target.replace("$", ""), True)
    if not b or SequenceMatcher(None, a, b, autojunk=False).ratio() < SIMILAR:
        return None
    return line, target


LEAD = re.compile(r"[,.;:)\]!?\s]*")
TEXT_UNSAFE = re.compile(r"[\\{}&%#^_~]")


def as_latex(line):
    """A line's reading (text and $...$ maths) as one canonical LaTeX line for the equation reader, its text
    in \\text{...}; None when its maths is beyond the grammar or its text holds a character LaTeX's text
    would need escaped."""
    from equations.papers import canonical
    parts, at = [], 0
    for m in MATHS.finditer(line):
        parts += [text_part(line[at:m.start()])]
        parts.append(m.group(0)[1:-1])
        at = m.end()
    parts.append(text_part(line[at:]))
    if any(p is None for p in parts):
        return None
    source = " ".join(p for p in parts if p.strip())
    return canonical(source, 1, 2000) if source else None


def text_part(text):
    """A stretch of text as \\text{...}, its leading punctuation (", the" after a formula) set before it as
    symbols: the grammar takes no \\text that starts with one."""
    text = " ".join(text.split())
    if TEXT_UNSAFE.search(text):
        return None
    lead = LEAD.match(text).group(0)
    rest = text[len(lead):].strip()
    return " ".join(list(lead.replace(" ", "")) + (["\\text{" + rest + "}"] if rest else []))
