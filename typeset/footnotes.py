r"""Footnotes for the reflowing mode (typeset.reflow): the layout detector labels a page's footnotes **abandon**,
as it does its running heads and page numbers, so a footnote is told from them by its place, size and mark:
- it starts in the page's lower part (below LOW of its height) and is set smaller than the page's text (the
  median size of its letters);
- it starts with its mark: a superscript run, or a number or note symbol before its first word, or a block
  of just the mark (the text layer often gives a raised mark a block of its own) before it;
- an unmarked paragraph like it is the one before it going on (a footnote the text layer cut into blocks), or,
  the first on its page, the last page's last footnote going on over the page break.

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
SMALLER = 0.97      # and is set at most this share of the page's commonest text size
WORDS = 3           # an unmarked one, at least this many words (a page number or running foot has fewer)
MARK = re.compile(r"^\s*(\d{1,3}|[*†‡§¶]{1,3})(?=\s*\S)")
ALONE = re.compile(r"\s*(\d{1,3}|[*†‡§¶]{1,3})\s*")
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
    if first.sup and ALONE.fullmatch(first.text) and len(p.runs) > 1:
        return first.text.strip(), dataclasses.replace(p, runs=p.runs[1:])
    m = MARK.match(first.text)
    if not m:
        return None
    rest = first.text[m.end():].lstrip()
    runs = ([dataclasses.replace(first, text=rest)] if rest else []) + p.runs[1:]
    return (m.group(1), dataclasses.replace(p, runs=runs)) if runs else None


def notes(page, dropped, kept, page_height):
    """[Note] among a page's dropped paragraphs (Items, in reading order); kept are its other paragraphs."""
    sizes = sorted((t.para.size, sum(len(r.text) for r in t.para.runs)) for t in kept if t.para is not None)
    if not sizes:
        return []
    half, size = sum(n for _, n in sizes) / 2, sizes[-1][0]
    for sz, n in sizes:                     # the median size by characters: a page's text, not its scraps
        half -= n
        if half <= 0:
            size = sz
            break
    out, mark = [], ""
    for it in dropped:
        p = it.para
        if it.box[1] < LOW * page_height or p.size > SMALLER * size:
            continue
        words = " ".join(r.text for r in p.runs)
        if alone := ALONE.fullmatch(words):          # a mark the text layer gave as a block of its own
            mark = alone.group(1)
            continue
        got = marked(p)
        if got:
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
            last = [t for t in texts if t.page == n.page]
            if last:
                last[-1].body += rf"\fntext{{{latex.escape(n.mark)}}}{{{n.body}}}"
            else:
                lost.append(n)
    return lost
