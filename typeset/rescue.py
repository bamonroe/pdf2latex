r"""A document that does not compile, made to: the formulas and tables TeX refuses are set as pictures of the original.

One misread formula stops a whole reflowed paper. So when the document fails (and only then):
- **Finding them** (refused): every formula, display and table is set alone in a box, one after another in one run
  that stops at its first error. The last one announced in the log is the one refused; the run is repeated from the
  one after it, so it takes one run more than there are bad ones.
- **Pictures:** an inline formula is cut from its line (cut) and set in a red frame by \unread; a display or a table
  falls back to the cut the reflowing mode has for one that was never read.
- **Flags:** the document opens with a comment for each, its page and the reading refused (header, flags).
"""
import re
from pathlib import Path

import numpy as np

from eqbench.crops import DPI
from typeset import graphics

FLAG = "% PICTURE "
MACRO = ("% a formula whose reading does not compile, as a picture: file, depth under the baseline\n"
         r"\newcommand\unread[2]{{\fboxsep=0pt\fboxrule=0.4pt\raisebox{-#2}{\fcolorbox{red}{white}{\includegraphics{#1}}}}}" "\n")
DARK = 128              # a pixel darker than this is ink
BAND = (0.3, 0.78)      # the part of a line's font box looked at for spaces: its small letters, clear of the lines around
GAP = 0.15              # a blank stretch this wide, in line heights, may be a space between words
REACH = 1.5             # how far from its estimated place a formula's edge is looked for, in line heights
INSIDE = 3              # an edge moved into the formula counts as this many times as far as one moved out of it
DEPTH = 0.25            # the part of a line's font box under its baseline


def trial(preamble, pieces, start):
    """A document setting pieces[start:] each in a box of its own, announced in the log before it is set."""
    body = "\n\n".join(f"\\typeout{{PIECE {n}}}\n\\setbox0\\vbox{{{pieces[n]}\\par}}" for n in range(start, len(pieces)))
    return f"{preamble}\\begin{{document}}\n{body}\n\n\\typeout{{PIECE {len(pieces)}}}\n\\end{{document}}\n"


def refused(tex, pieces, compile_tex):
    """Those of pieces (LaTeX) that do not compile in the document tex's preamble; compile_tex gives a log."""
    preamble = tex[:tex.index(r"\begin{document}")]
    pieces, bad, start = list(dict.fromkeys(pieces)), set(), 0
    while start < len(pieces):
        seen = re.findall(r"^PIECE (\d+)", compile_tex(trial(preamble, pieces, start)), re.M)
        if not seen:
            break                               # the preamble itself fails: no piece is to blame
        last = int(seen[-1])
        if last < len(pieces):
            bad.add(pieces[last])
        start = last + 1
    return bad


def edges(blank, at, size, side):
    """[(cost, pixel)] of where a formula may end near at (side -1 its left edge, 1 its right): the borders of the
    blank stretches there, dearer the further off, and at itself, dearer than any of them."""
    found = [(INSIDE * REACH * size, at)]
    for a, b in blank:
        x = b if side < 0 else a
        off = (x - at) * side
        if b - a >= GAP * size and abs(off) <= REACH * size:
            found.append((off if off >= 0 else -INSIDE * off, x))
    return found


def snug(img, box):
    """An inline formula's box (points) with its sides moved to the spaces around it on the page's image: its place
    in the line is only worked out from the characters before it (typeset.scanned.words)."""
    x0, y0, x1, y1 = (v * DPI / 72 for v in box)
    size = y1 - y0
    a, b = max(0, int(x0 - 2 * size)), min(img.width, int(x1 + 2 * size))
    top, bottom = (max(0, int(y0 + share * size)) for share in BAND)
    strip = np.asarray(img.convert("L"))[top:bottom, a:b]
    ink = np.concatenate([[True], (strip < DARK).any(axis=0), [True]])
    turns = np.flatnonzero(np.diff(ink.astype(int)))
    blank = [(a + s, a + e) for s, e in zip(turns[::2], turns[1::2])]
    _, left, right = min((p + q, l, r) for p, l in edges(blank, x0, size, -1) for q, r in edges(blank, x1, size, 1)
                         if r > l)
    return tuple(v * 72 / DPI for v in (left - 2, y0, right + 2, y1))


def cut(pdf, page, page_height, img, box, out):
    r"""The \unread setting the inline formula at box (points) as a picture, written to out; None when none is made."""
    made = graphics.figure(pdf, page, snug(img, box), page_height, Path(out))
    return rf"\unread{{{made.name}}}{{{DEPTH * (box[3] - box[1]):.1f}bp}}" if made else None


def flag(page, kind, reading):
    return f"{FLAG}page {page}, {kind}, refused: {' '.join(reading.split())}"


def header(tex, flags):
    """tex opening with its flags, and with \\unread defined."""
    if not flags:
        return tex
    return "\n".join(flags) + "\n" + tex.replace(r"\begin{document}", MACRO + r"\begin{document}", 1)


def flags(tex):
    """A document's flags: what was set as a picture, where."""
    return [line[len(FLAG):] for line in tex.splitlines() if line.startswith(FLAG)]
