"""Running heads and feet for the reflowing mode (typeset.reflow): the journal line, title or author's name and
page number at a page's top or bottom edge, which the layout detector labels **abandon** most of the time but
plain text now and then ("168 The American Statistician, August 1992, Vol. 46, No. 3" on Casella & George
1992), when it would be read into the paragraph it sits under.

A one-line paragraph within EDGE of the page's height from its top or bottom is a running line when it is a bare
page number or reads, by its letters alone, like such a line of another page (SAME): running lines repeat, odd
and even pages' alike, while a heading or a paragraph's last line does not. Lines the detector labelled abandon
count too, so that a running foot it did label is left out of the footnotes (typeset.footnotes), and one it
didn't is matched against the others.
"""
import re
from difflib import SequenceMatcher

EDGE = 0.12         # share of the page's height from its top or bottom an edge line starts within
SAME = 0.8          # least likeness of two pages' edge lines' letters for both to be running lines
NUMBER = re.compile(r"\W*\d{1,4}\W*")
LEAST = 6           # letters an edge line needs to be compared (fewer: a page number, or too little to tell)


def text_of(p):
    return " ".join(r.text for r in p.runs)


def letters(text):
    return re.sub(r"[^a-z]", "", text.lower())


def edges(ps, box_of, height):
    """The page's edge lines: its one-line paragraphs ps that lie within EDGE of its top or bottom."""
    return [p for p in ps if p.lines == 1 and (box_of(p)[1] < EDGE * height or box_of(p)[3] > (1 - EDGE) * height)]


def running(pages):
    """The ids of the running lines among pages: [[edge Paragraphs] per page] (see edges)."""
    keys = [[(id(p), letters(text_of(p)), text_of(p)) for p in ps] for ps in pages]
    out = set()
    for n, page in enumerate(keys):
        for pid, key, text in page:
            if NUMBER.fullmatch(text):
                out.add(pid)
                continue
            if len(key) < LEAST:
                continue
            if any(len(k) >= LEAST and SequenceMatcher(None, key, k, autojunk=False).ratio() >= SAME
                   for m, other in enumerate(keys) if m != n for _, k, _ in other):
                out.add(pid)
    return out

