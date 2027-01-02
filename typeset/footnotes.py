r"""Footnotes for the reflowing mode (typeset.reflow): the layout detector labels a page's footnotes **abandon**,
as it does its running heads and page numbers, so a footnote is told from them by its place, size and mark:
- it starts in the page's lower part (below LOW of its height) and is set smaller than the page's text (the
  median size of its letters), or its mark is raised in that text;
- it starts with its mark: a superscript run, or a number or note symbol before its first word, or a block
  of just the mark (the text layer often gives a raised mark a block of its own) before it;
- an unmarked paragraph like it is the one before it going on (a footnote the text layer cut into blocks), or,
  the first on its page, the last page's last footnote going on over the page break.

The detector labels many footnotes of scanned pages plain text. Such a one (among) is told by the same place and
mark, by standing at the foot of its column, and by being set smaller than the page's text or having its mark
raised in that text; an unmarked small paragraph under it goes on with it. A list of references ends a column too,
numbered and small, so one whose mark has a full stop ("2. Smith") is left, as are those under a heading or under
another small numbered paragraph higher up the page.

Each footnote is set at its mark in the text, \textsuperscript{8} becoming \fn{8}{...} (the original's mark
kept, not renumbered: a page range rarely starts at footnote 1), searched for on the footnote's page and then
back over the pages before it. A footnote whose mark is not found (read into a formula, say) is set with
\fntext at the end of its page's last paragraph.
"""
import dataclasses
import re
from dataclasses import dataclass

from typeset import latex

LOW = 0.5           # a footnote starts below this share of the page's height
CLOSER = 0.92       # or its lines at most this share of the page's commonest line spacing apart (a scan's letter
                    # sizes are measured from ink, so its spacing tells more)
SMALLER = 0.97      # and is set at most this share of the page's commonest text size
WORDS = 3           # an unmarked one, at least this many words (a page number or running foot has fewer)
MARK = re.compile(r"^\s*(\d{1,3}|[*†‡§¶]{1,3})(\.?)(?=\s*[^\s\d.,)%])")
DOTTED = re.compile(r"\s*\d{1,3}\.")
SPECK = re.compile(r"\s*['‘’`|lI!]\s+(?=[A-Z])")          # a raised 1 as the line recognizer may read it
ALONE = re.compile(r"\s*(\d{1,3}|[*†‡§¶]{1,3})\s*")
SIGN = re.compile(r"\s*[*†‡§¶]{1,3}\s*")
MACROS = (r"\newcommand\fn[2]{{\renewcommand\thefootnote{#1}\footnote{#2}}}" "\n"
          r"\newcommand\fntext[2]{{\renewcommand\thefootnote{#1}\footnotetext{#2}}}" "\n")


@dataclass
class Note:
    page: int
    mark: str           # "" when it goes on from the footnote before it
    body: str           # LaTeX text


def marked(p):
    """(mark, the paragraph without it) when p starts with a footnote mark, else None."""
    if not p.runs:
        return None
    first = p.runs[0]
    if (first.sup or SIGN.fullmatch(first.text)) and ALONE.fullmatch(first.text) and len(p.runs) > 1:
        return first.text.strip(), dataclasses.replace(p, runs=p.runs[1:])
    m = MARK.match(first.text)
    if not m:
        return None
    rest = first.text[m.end():].lstrip()
    runs = ([dataclasses.replace(first, text=rest)] if rest else []) + p.runs[1:]
    return (m.group(1), dataclasses.replace(p, runs=runs)) if runs else None


def first_marked(texts):
    """A scanned page's paragraphs (Items) whose first line starts with a speck, with 1 in its place, where the
    text has a raised 1 and no paragraph starts with it. In place."""
    if any((got := marked(t.para)) and got[0] == "1" for t in texts) or \
            not any(anchored(t.body, "1", "") is not None for t in texts):
        return
    for t in texts:
        if t.para.runs and not t.para.runs[0].latex and SPECK.match(t.para.runs[0].text):
            runs = [dataclasses.replace(t.para.runs[0], text=SPECK.sub("1 ", t.para.runs[0].text, count=1)), *t.para.runs[1:]]
            t.para = dataclasses.replace(t.para, runs=runs)
            t.body = latex.text(t.para)
            return


def usual(values):
    """The median of [(value, weight)] by weight: a page's text, not its scraps."""
    values = sorted(values)
    half = sum(n for _, n in values) / 2
    for v, n in values:
        half -= n
        if half <= 0:
            return v
    return values[-1][0]


def among(texts, others, page_height):
    """The Items of texts (a page's paragraphs, none of them dropped) that are footnotes, in their order; others
    are its floats and displays."""
    paras = [t for t in texts if t.kind == "para"]
    if not paras:
        return []
    length = lambda t: sum(len(r.text) for r in t.para.runs)  # noqa: E731
    size = usual([(t.para.size, length(t)) for t in paras])
    skip = usual([(t.para.skip, length(t)) for t in paras if t.para.lines > 1] or [(0, 1)])
    def small(t):
        return t.para.size <= SMALLER * size or t.para.lines > 1 and t.para.skip <= CLOSER * skip
    found, under = [], {}                     # under: a footnote's column's unmarked small paragraphs below it
    for t in sorted(paras, key=lambda t: -t.box[1]):
        below = [u for u in texts + others if u is not t and u.box[1] > t.box[1]
                 and min(u.box[2], t.box[2]) + 2 * size > max(u.box[0], t.box[0])]     # a mark's own block is beside
        loose = [u for u in below if not any(u is f for f in found)]
        if t.box[1] < LOW * page_height or any(id(u) not in under for u in loose):
            continue
        got = None if DOTTED.match(t.para.runs[0].text if t.para.runs else "") else marked(t.para)
        raised = got and any(anchored(u.body, got[0], "") is not None for u in paras if u is not t)
        alone = ALONE.fullmatch(" ".join(r.text for r in t.para.runs))
        if got and (small(t) or raised) or alone and small(t) and loose:
            found += [t] + loose
        elif not got and small(t):
            under[id(t)] = t
    def listed(t):
        above = [u for u in texts if u.box[1] < t.box[1] and min(u.box[2], t.box[2]) > max(u.box[0], t.box[0])
                 and not any(u is f for f in found)]
        last = max(above, key=lambda u: u.box[1], default=None)
        return last is not None and (last.kind == "heading" or bool(marked(last.para)) and small(last))
    return [t for t in texts if any(t is f for f in found) and not listed(t)]


def notes(page, dropped, kept, page_height, sure=()):
    """[Note] among a page's dropped paragraphs (Items, in reading order); kept are its other paragraphs, sure
    those of the dropped known to be footnotes (among)."""
    sizes = [(t.para.size, sum(len(r.text) for r in t.para.runs)) for t in kept if t.para is not None]
    if not sizes:
        return []
    size = usual(sizes)
    out, mark = [], ""
    for it in dropped:
        p = it.para
        got = marked(p)
        raised = got and any(anchored(t.body, got[0], "") is not None for t in kept)
        if not any(it is s for s in sure) and (it.box[1] < LOW * page_height
                                               or p.size > SMALLER * size and not raised):
            continue
        words = " ".join(r.text for r in p.runs)
        if alone := ALONE.fullmatch(words):          # a mark the text layer gave as a block of its own
            mark = alone.group(1)
            continue
        if got and re.search("[A-Za-z]{2}", words):   # not a page number read as "89 I"
            out.append(Note(page, got[0], latex.text(got[1])))
        elif mark or len(words.split()) >= WORDS:
            out.append(Note(page, mark, it.body))
        mark = ""
    return out


def gathered(found):
    """found with each unmarked note joined to the note before it; an unmarked first note is dropped."""
    out = []
    for n in found:
        if n.mark:
            out.append(n)
        elif out:
            out[-1].body += " " + n.body
    return out


def anchored(body, mark, note):
    """body with its first superscript mark (perhaps coloured, as a link is) made the footnote, or None."""
    sup = re.compile(r"(\\textcolor\[HTML\]\{\w+\}\{)?\\textsuperscript\{" + re.escape(latex.escape(mark))
                     + r"\}(?(1)\})")
    m = sup.search(body)
    if not m:
        return None
    return body[:m.start()] + rf"\fn{{{latex.escape(mark)}}}{{{note}}}" + body[m.end():]


def bare(body, mark, note):
    """body with its footnote mark, read as a plain number after a sentence or clause ("the public good. 3 If",
    "$5$"), made the footnote, or None where no number or more than one could be it."""
    if not mark.isdigit():
        return None
    hits = list(re.finditer(r"(?<=[A-Za-z)”’][.,;:?!)”’]) (?:%s|\$ ?%s ?\$)(?= [A-Z“‘(]|\s*$)" % (mark, mark), body))
    if len(hits) != 1:
        return None
    return body[:hits[0].start()] + rf"\fn{{{mark}}}{{{note}}}" + body[hits[0].end():]


def at_end(body, tex):
    """body with tex after it, or before its last word when that is cut at a hyphen (its other half is to come)."""
    cut = re.search(r"\s\S*[a-z]-$", body)
    return body[:cut.start()] + tex + body[cut.start():] if cut else body + tex


def place(items, found):
    """Set each note (gathered) in items (reflow.Items with .page): at its mark on its page or before it, else
    after its page's last paragraph. Returns the notes that had no page paragraph to go in."""
    lost = []
    for n in gathered(found):
        texts = [t for t in items if t.kind == "para" and t.page <= n.page]
        for t in sorted(texts, key=lambda t: (t.page != n.page, -t.page)):      # its page first, then the pages before
            if (made := anchored(t.body, n.mark, n.body)) is not None:
                t.body = made
                break
        else:
            read = [(t, made) for t in texts if t.page == n.page and (made := bare(t.body, n.mark, n.body)) is not None]
            if len(read) == 1:
                read[0][0].body = read[0][1]
                continue
            last = [t for t in texts if t.page == n.page]
            if last:
                last[-1].body = at_end(last[-1].body, rf"\fntext{{{latex.escape(n.mark)}}}{{{n.body}}}")
            else:
                lost.append(n)
    return lost
