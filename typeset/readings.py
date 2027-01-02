"""Display formulas read as LaTeX by the equation reader (eqreader), set in place of their placed pieces.

Each display-formula region is cut from the page drawn at 300 dpi, as the reader's test crops are
(eqbench.crops), and read at its pieces' size. The reader runs in /opt/doclayout-yolo's Python, which has
torch, as `scripts/equation-reader.py read --manifest`, once a page. A reading is set as a display scaled to
the width of the region's ink and centred on it, since the original's maths font and spacing are not ours;
the typesetter keeps it where its ink matches the original's (typeset.build).
"""
import json
import os
import statistics
import subprocess
import tempfile
from pathlib import Path

from corpus.db import ROOT
from eqbench.crops import crop, page_image
from typeset import remember

MODEL = "state/models/eqreader/run21/last.pt"
PYTHON = "/opt/doclayout-yolo/bin/python"
INK = 128                    # grey level below which a pixel of the page is ink
OVERLAP = 0.3                # regions sharing more of their area than this are not read (alone)


def points(pieces):
    """The body size a region's pieces are set at: the median of their sizes (scripts are smaller)."""
    return statistics.median(p.size for p in pieces)


def reader(model=MODEL, threads=2):
    """A function from [(PIL image, points)] to [LaTeX], calling the reader's command once per call."""
    def ask(items):
        with tempfile.TemporaryDirectory(prefix="readings-") as tmp:
            manifest = Path(tmp) / "manifest.jsonl"
            with manifest.open("w") as f:
                for i, (img, size) in enumerate(items):
                    img.save(Path(tmp) / f"{i}.png")
                    f.write(json.dumps({"image": str(Path(tmp) / f"{i}.png"), "points": size}) + "\n")
            env = {**os.environ, "OMP_NUM_THREADS": str(threads), "PYTHONPATH": str(ROOT)}
            got = subprocess.run([PYTHON, str(ROOT / "scripts" / "equation-reader.py"), "read", "--cpu",
                                  "--model", str(ROOT / model), "--manifest", str(manifest)],
                                 capture_output=True, text=True, env=env, timeout=300 + 60 * len(items),
                                 check=True).stdout   # a minute an equation on two threads, at most
            out = {r["image"]: r["latex"] for r in map(json.loads, got.splitlines())}
            return [out[str(Path(tmp) / f"{i}.png")] for i in range(len(items))]

    def read(items):
        if not items:
            return []
        keys = [remember.key(img, size) for img, size in items]
        return remember.answers("equations", ROOT / model, keys, lambda some: ask([items[i] for i in some]))
    return read


def crops(pdf, page, regions):
    """[(crop, ink box)] per region (0-1000 page units): the region cut from the page drawn at 300 dpi, padded
    as the test crops are, and the box of the ink inside the region itself (0-1000 units; the region when
    it holds none)."""
    img = page_image(pdf, page)
    return [(crop(img, box), ink_box(img, box)) for box in regions]


def ink_box(img, box):
    """The bounding box of the dark pixels of img (a page) inside box, both in 0-1000 page units."""
    w, h = img.size
    x0, y0 = int(box[0] * w / 1000), int(box[1] * h / 1000)
    region = img.crop((x0, y0, int(box[2] * w / 1000), int(box[3] * h / 1000)))
    found = region.point(lambda v: 255 * (v < INK)).getbbox()
    if not found:
        return tuple(box)
    return ((x0 + found[0]) * 1000 / w, (y0 + found[1]) * 1000 / h, (x0 + found[2]) * 1000 / w, (y0 + found[3]) * 1000 / h)


def alone(regions, share=OVERLAP):
    """Indices of the regions that share at most share of the smaller one's area with any other: the layout
    detector sometimes draws a box over two displays and another over one of them, and a reading of the
    larger would set the smaller twice."""
    def area(r):
        return max((r[2] - r[0]) * (r[3] - r[1]), 1e-9)
    out = []
    for i, a in enumerate(regions):
        if all(max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(0, min(a[3], b[3]) - max(a[1], b[1]))
               <= share * min(area(a), area(b)) for j, b in enumerate(regions) if j != i):
            out.append(i)
    return out


def balanced(latex):
    """Whether a reading's braces, \\left...\\right pairs and environments close in order (one that does not
    cannot compile)."""
    stack = []
    for t in latex.split(" "):
        if t in ("{", "\\left") or t.startswith("\\begin{"):
            stack.append(t[7:] if t.startswith("\\begin{") else t)
        elif t in ("}", "\\right") or t.startswith("\\end{"):
            want = t[5:] if t.startswith("\\end{") else {"}": "{", "\\right": "\\left"}[t]
            if not stack or stack.pop() != want:
                return False
    return not stack


def display(latex, box, size, page_height):
    r"""A reading's \put: the display at size, scaled so its width is the ink box's (points, top-left origin;
    within SCALE), centred on it (\eqdisplay, typeset.latex.PREAMBLE)."""
    x0, y0, x1, y1 = box
    return (rf"\put({(x0 + x1) / 2:.2f},{page_height - (y0 + y1) / 2:.2f}){{\eqdisplay{{{x1 - x0:.2f}}}"
            rf"{{\fontsize{{{size:.2f}bp}}{{{size:.2f}bp}}\selectfont$\displaystyle {latex}$}}}}")
