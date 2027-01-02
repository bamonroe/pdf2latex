"""Scanned pages as a typesetter's source: lines found and read by our line recognizer (lineocr), turned into the
same blocks, lines and words the text layer gives for a born-digital page (typeset.source).

The page is drawn at 300 dpi and read by `scripts/line-ocr.py read-pages` in /opt/doclayout-yolo's Python
(torch), given DocLayout-YOLO's regions from the corpus database. Each text region becomes a block. The line
finder straightens the page and pads each line as a training crop was, so a line's box here is that crop's
font box (lineocr.pagelines.FONT_BOX ink heights; the crop itself is framed at CROP_BOX), moved back by the page's tilt.

What a scan cannot give yet:
- **Fonts.** Every word is set in the default family, roman, black: the recognizer reads no bold or italic.
- **Word places.** A line's words share its width by their number of characters; CTC's frames would place
  them, but the recognizer does not report them.
- **False lines.** A line much thinner than its block's others is dropped (typeset.scanned.thin).
- **Sideways text.** A region much taller than wide (a margin stamp) is left out, unread.
- **Maths.** The recognizer reads plain text; each line is read again by the equation reader for its inline
  maths (typeset.scanmaths), and display formulas are left to the teacher or the equation reader.
"""
import json
import os
import re
import subprocess
import tempfile
from pathlib import Path

from corpus.db import ROOT
from eqbench.crops import DPI, page_image
from layoutbench.degrade import rotate_point
from linedata.crop import PAD_X, PAD_Y
from lineocr.pagelines import CROP_BOX, FONT_BOX
from typeset import remember, scanmaths
from typeset.source import Block, Font, Line, Page, Word

MODEL = os.environ.get("TYPESET_LINE_OCR", "state/models/lineocr/run1/best.pt")
PYTHON = "/opt/doclayout-yolo/bin/python"
BOX_SIZE = 1.48          # the line finder's font box over the font size (median of 11 born-digital pages, 0.92-1.6)
MARK_SIZE = 0.7          # a footnote mark's size over its line's
FONT = "Times-Roman"
SAME = (0.7, 1.4)        # line heights, against the block's median, taken to be the median (snapped)
THIN = 0.45             # a line under this share of its block's usual height is a false one (see thin)
UPRIGHT = 3              # a region this many times taller than wide holds sideways text (a margin stamp)


def recognize(items, model=MODEL, threads=4):
    """[{angle, width, height, blocks}] for [(page image path, [(label, 0-1000 box)])], one recognizer call."""
    with tempfile.TemporaryDirectory(prefix="scanned-") as tmp:
        manifest = Path(tmp) / "manifest.jsonl"
        manifest.write_text("".join(json.dumps({"image": str(img), "regions": [list(r) for r in regions]}) + "\n"
                                    for img, regions in items))
        env = {**os.environ, "OMP_NUM_THREADS": str(threads), "PYTHONPATH": str(ROOT)}
        out = subprocess.run([PYTHON, str(ROOT / "scripts" / "line-ocr.py"), "read-pages", "--model",
                              str(ROOT / model), "--manifest", str(manifest)],
                             capture_output=True, text=True, env=env, timeout=1800, check=True).stdout
    return [json.loads(line) for line in out.splitlines() if line.strip()]


def font_box(padded):
    """The font box of a padded crop box (pixels): the crop was framed as CROP_BOX ink heights plus PAD_Y of
    that above and below and PAD_X to each side; the font box is FONT_BOX ink heights, about the same middle."""
    x0, y0, x1, y1 = padded
    h = (y1 - y0) / (1 + 2 * PAD_Y)
    font, mid = h * FONT_BOX / CROP_BOX, (y0 + y1) / 2
    return x0 + PAD_X * h, mid - font / 2, x1 - PAD_X * h, mid + font / 2


def unstraighten(box, got, scale):
    """A box on the straightened page (pixels) on the page as scanned, in points (scale points per pixel): its
    centre turned back by the tilt, its size kept (the enclosing box of a long turned line would be far taller)."""
    cx, cy = rotate_point((box[0] + box[2]) / 2, (box[1] + box[3]) / 2, got["width"], got["height"], got["angle"])
    hw, hh = (box[2] - box[0]) / 2, (box[3] - box[1]) / 2
    return ((cx - hw) * scale, (cy - hh) * scale, (cx + hw) * scale, (cy + hh) * scale)


def words(text, box, maths=None):
    """The line's words, each given the share of its width its characters (and a space each) take: text's, or,
    given maths (typeset.scanmaths.parts: [(is maths, text)]), its text's words and each formula one word
    carrying its LaTeX, as wide as its plain characters. A footnote mark is a small raised word, as the text layer
    of a born-digital page gives one, against the word before it; so is a hyphen's word against a formula
    ("$R$-module")."""
    pieces = []                 # (characters it is as wide as, its LaTeX if a formula, a space before it, raised)
    for k, t in maths or [(False, text)]:
        if k == scanmaths.MARK:
            pieces.append((t, None, False, True))
        elif k:
            pieces.append((scanmaths.plain(t, True) or t, scanmaths.tight(t), True, False))
        else:
            after = pieces and (pieces[-1][1] and re.match("-[A-Za-z]", t) or pieces[-1][3] and t[0] in ",.;:")
            pieces += [(w, None, n > 0 or not after, False) for n, w in enumerate(t.split())]
    if not pieces:
        return []
    x0, y0, x1, y1 = box
    per = (x1 - x0) / max(sum(len(p) for p, *_ in pieces) + len(pieces) - 1, 1)
    size = (y1 - y0) / BOX_SIZE
    out, at = [], x0
    for p, latex, space, raised in pieces:
        at += per if out and space else 0
        small = MARK_SIZE if raised else 1
        out.append(Word(latex or p, (at, y0, at + len(p) * per, y0 + small * (y1 - y0)),
                        Font(FONT, small * size, "#000000"), latex=latex))
        at += len(p) * per
    return out


def snapped(boxes):
    """The block's line boxes with the heights near the block's median set to it, about their middles: a line's
    height is measured from its ink, which varies with its letters (a line of x-height letters is short, one
    with two lines run together tall), and a paragraph takes its size from its lines'."""
    hs = sorted(b[3] - b[1] for b in boxes)
    mid = hs[len(hs) // 2] if hs else 0
    out = []
    for b in boxes:
        h, c = b[3] - b[1], (b[1] + b[3]) / 2
        out.append((b[0], c - mid / 2, b[2], c + mid / 2) if mid and SAME[0] <= h / mid <= SAME[1] else b)
    return out


def thin(boxes):
    """Which of a block's line boxes are false lines: the line finder sometimes finds a band a third of a line
    tall between two real lines (show-through, or the descenders of one and ascenders of the next), and the
    recognizer reads it as nonsense ("1 A 1p_A1__p -opp_ LD___"). A line's usual height is the upper quartile's:
    a block with a false line between each pair of real ones has a false median."""
    hs = sorted(b[3] - b[1] for b in boxes)
    usual = hs[3 * len(hs) // 4] if hs else 0
    return [b[3] - b[1] < THIN * usual for b in boxes]


def to_page(number, width, height, got):
    """The Page (points) for one page's recognizer output."""
    scale = width / got["width"]
    blocks = []
    for lines in got["blocks"]:
        made = []
        boxes = [unstraighten(font_box(line["box"]), got, scale) for line in lines]
        lines, boxes = zip(*[(l, b) for l, b, t in zip(lines, boxes, thin(boxes)) if not t]) if boxes else ((), ())
        boxes = snapped(list(boxes))
        for line, box in zip(lines, boxes):
            ws = words(line["text"], box, line.get("latex") and scanmaths.trusted(line["latex"], line["text"]))
            made += [Line(box, ws)] if ws else []
        if made:
            blocks.append(Block((min(l.box[0] for l in made), min(l.box[1] for l in made),
                                 max(l.box[2] for l in made), max(l.box[3] for l in made)), made))
    return Page(number, width, height, blocks)


def sideways(box, width, height):
    """Whether a region (0-1000 box) on a page of width by height is tall and narrow: text running up or down
    the page, like a "Downloaded from ..." stamp in the margin, which the line recognizer reads as nonsense."""
    w, h = (box[2] - box[0]) * width, (box[3] - box[1]) * height
    return h > UPRIGHT * w


def read(pdf, page, regions, model=MODEL, maths=None):
    """The Page for one scanned page, its lines read in DocLayout-YOLO's regions [(label, 0-1000 box)], leaving
    out sideways ones; maths, a reader ([(image, points)] -> [LaTeX], typeset.readings.reader), reads each line
    again for its inline maths (typeset.scanmaths)."""
    with tempfile.TemporaryDirectory(prefix="scan-page-") as tmp:
        img = Path(tmp) / "page.png"
        drawn = page_image(pdf, page)
        drawn.save(img)
        kept = [r for r in regions if not sideways(r[1], *drawn.size)]
        got = remember.answers("lines", ROOT / model, [remember.key(drawn, kept)],
                               lambda _: recognize([(img, kept)], model))[0]
    if maths:
        scanmaths.read_lines(drawn, got, maths, BOX_SIZE)
    # the page's size as displayed (after /Rotate), as its regions are; pdftotext gives the unrotated size
    return to_page(page, drawn.size[0] * 72 / DPI, drawn.size[1] * 72 / DPI, got)


assert DPI == 300, "the line finder's crops are framed for 300 dpi pages"
