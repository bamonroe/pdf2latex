"""Whole pages of a paper's headings, prose and display equations (equations/papers.py), set in our own
template, so the layout detector can box their equations as it boxes a real page's.

A page is set twice from one source, identical but for colour: once in black, for the detector and the
crops, and once with display k's maths in the exact colour (k, 0, 200), drawn without antialiasing, which
tells which pixels are whose (equation numbers stay black: they are not part of the label). The look varies
by maths font, point size, columns, margins and line spacing (manuscripts were double-spaced).
"""
import random
import subprocess
from pathlib import Path

import numpy as np
from PIL import Image

from equations.render import STYLES

SIZES = (10, 11, 12)
DETECT_DPI = 150         # as the corpus's pages are drawn for the detector (corpus/layout_tools.py)
COLOUR_DPI = 150
CROP_DPI = 300           # as typeset.readings and eqbench.crops cut formula regions
MAX_DISPLAYS = 250       # one colour each, red channel 1-250
MAX_CHARS = 24000        # of prose and maths a document holds (a few pages)
BLUE = 200
PREAMBLE = r"""\documentclass[%(size)dpt%(columns)s]{article}
\usepackage{amsmath,amssymb,upgreek,xcolor,setspace}
\usepackage[margin=%(margin).2fin]{geometry}
%(font)s
\setstretch{%(stretch).2f}
\pagestyle{%(style)s}
%(colours)s
\begin{document}
"""


def look(seed):
    """A page look, chosen from the seed."""
    rng = random.Random(seed)
    return {"font": rng.choice(sorted(STYLES)), "size": rng.choice(SIZES),
            "columns": ",twocolumn" if rng.random() < 0.25 else "",
            "margin": rng.uniform(0.75, 1.5), "stretch": rng.choice((1.0, 1.0, 1.0, 1.25, 1.5, 1.9)),
            "numbered": rng.random() < 0.7, "style": rng.choice(("plain", "empty"))}


def chosen(items, limit=MAX_CHARS):
    """The leading items a document holds: up to limit characters and MAX_DISPLAYS displays."""
    out, used, shown = [], 0, 0
    for kind, text in items:
        if used + len(text) > limit or (kind == "display" and shown == MAX_DISPLAYS):
            break
        out.append((kind, text))
        used += len(text)
        shown += kind == "display"
    return out


def body(items, numbered):
    """The document body: display k (from 1) coloured eqK."""
    out, k = [], 0
    for i, (kind, text) in enumerate(items):
        if kind == "heading":
            out.append(f"\\section{{{text}}}\n")
        elif kind == "text":       # a display after text is part of its paragraph, as papers set them
            follows = i + 1 < len(items) and items[i + 1][0] == "display"
            out.append(text + ("\n" if follows else "\n\n"))
        else:
            k += 1
            env = "equation" if numbered else "equation*"
            out.append(f"\\begin{{{env}}}{{\\color{{eq{k}}}{text}}}\\end{{{env}}}\n")
    return "".join(out)


def source(items, style, coloured):
    """A document's LaTeX: displays in their colours, or all black."""
    n = sum(kind == "display" for kind, _ in items)
    colours = "\n".join(f"\\definecolor{{eq{k}}}{{RGB}}{{{k if coloured else 0},0,{BLUE if coloured else 0}}}"
                        for k in range(1, n + 1))
    head = PREAMBLE % {**style, "font": STYLES[style["font"]], "colours": colours}
    return head + body(items, style["numbered"]) + "\\end{document}\n"


def compile_tex(tex, path):
    """Compile tex to path (a .pdf); whether it worked."""
    path = Path(path)
    path.with_suffix(".tex").write_text(tex)
    done = subprocess.run(["pdflatex", "-interaction=nonstopmode", "-halt-on-error", path.with_suffix(".tex").name],
                          cwd=path.parent, capture_output=True, timeout=300)
    return done.returncode == 0 and path.exists()


def draw(pdf, dpi, prefix, colour=False):
    """Draw every page of pdf to prefix-N.png (grey, or colour without antialiasing); the paths in order."""
    args = ["-r", str(dpi), "-png"] + (["-aa", "no", "-aaVector", "no"] if colour else ["-gray"])
    subprocess.run(["pdftoppm", *args, str(pdf), str(prefix)], check=True, timeout=600)
    found = Path(prefix).parent.glob(Path(prefix).name + "-*.png")
    return sorted(found, key=lambda p: int(p.stem.rsplit("-", 1)[1]))


def displays_on(img):
    """{display k: (box in 0-1000 page units, pixels)} of a coloured page."""
    a = np.asarray(img.convert("RGB"))
    mask = (a[:, :, 1] == 0) & (a[:, :, 2] == BLUE) & (a[:, :, 0] > 0)
    h, w = mask.shape
    out = {}
    ys, xs = np.nonzero(mask)
    ks = a[ys, xs, 0]
    for k in np.unique(ks):
        sel = ks == k
        y, x = ys[sel], xs[sel]
        box = (x.min() * 1000 / w, y.min() * 1000 / h, (x.max() + 1) * 1000 / w, (y.max() + 1) * 1000 / h)
        out[int(k)] = (box, int(sel.sum()))
    return out


def set_paper(items, seed, work):
    """Set a paper's items in a look; returns {"look", "displays": [LaTeX], "pages": [{"detect": png path,
    "displays": {k: [box, pixels]}}], "pdf"} or None when it does not compile."""
    work = Path(work)
    work.mkdir(parents=True, exist_ok=True)
    items, style = chosen(items), look(seed)
    if not any(kind == "display" for kind, _ in items):
        return None
    if not (compile_tex(source(items, style, True), work / "colour.pdf")
            and compile_tex(source(items, style, False), work / "black.pdf")):
        return None
    pages = []
    for grey, colour in zip(draw(work / "black.pdf", DETECT_DPI, work / "detect"),
                            draw(work / "colour.pdf", COLOUR_DPI, work / "colour", colour=True)):
        found = displays_on(Image.open(colour))
        colour.unlink()
        pages.append({"detect": str(grey), "displays": {k: [list(b), n] for k, (b, n) in found.items()}})
    (work / "colour.pdf").unlink()
    for junk in work.glob("*.[la][ou][gx]"):
        junk.unlink()
    return {"look": style, "displays": [text for kind, text in items if kind == "display"],
            "pages": pages, "pdf": str(work / "black.pdf")}
