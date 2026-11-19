"""Typeset pages: write the LaTeX, compile it with LuaLaTeX, and read back how far each paragraph shrank.

LuaLaTeX's font cache goes under state/cache/texmf-var, so a fresh container does not rebuild its font
index (a minute) on every run.
"""
import os
import re
import shutil
import subprocess
import tempfile
from pathlib import Path

from corpus.db import ROOT
from typeset import formulas as formula_blocks
from typeset import latex, paragraphs, source

CACHE = ROOT / "state" / "cache" / "texmf-var"
FIT = re.compile(r"FIT (\d+) (\d+) (\d+) (\d+) (\d+) ([\d.]+)pt")


def split(page, formulas=()):
    """(paragraphs, formula pieces) for a page; formulas are display-formula boxes in 0-1000 units."""
    regions = [(x0 * page.width / 1000, y0 * page.height / 1000, x1 * page.width / 1000, y1 * page.height / 1000)
               for x0, y0, x1, y1 in formulas]
    paras, pieces = [], []
    for b in page.blocks:
        if formula_blocks.is_formula(b, regions):
            pieces += formula_blocks.pieces(b)
        else:
            paras += paragraphs.paragraphs(b)
    return paras, pieces


def compile_tex(tex, out):
    """Compile tex to out (a .pdf path); returns the log."""
    CACHE.mkdir(parents=True, exist_ok=True)
    env = {**os.environ, "TEXMFVAR": str(CACHE)}
    with tempfile.TemporaryDirectory(prefix="typeset-") as tmp:
        (Path(tmp) / "page.tex").write_text(tex)
        subprocess.run(["lualatex", "-interaction=nonstopmode", "-halt-on-error", "page.tex"], cwd=tmp, env=env,
                       capture_output=True, timeout=600)
        log = (Path(tmp) / "page.log").read_text(errors="replace")
        if (Path(tmp) / "page.pdf").exists():
            shutil.copy(Path(tmp) / "page.pdf", out)
    return log


def fits(log, ps):
    """[{width, shrink, lines, target}] per paragraph from the FIT lines of the log: the letter width it
    was set at (1 is the font's own) and how far its size shrank (0 when it did not)."""
    flat = log.replace("\n", "")                # TeX wraps long log lines at 79 characters
    got = {int(m[0]): m[1:] for m in FIT.findall(flat)}
    out = []
    for i, p in enumerate(ps):
        if i not in got:
            out.append({"width": None, "shrink": None, "lines": None, "target": p.lines})
            continue
        _, lines, target, extend, size = got[i]
        out.append({"width": int(extend) / 1000, "shrink": round(1 - float(size) * 72 / 72.27 / p.size, 3),
                    "lines": int(lines), "target": int(target)})
    return out


MISSING = re.compile(r"Missing character: There is no (.)")


def missing(log):
    """The characters no font (fallback included) could draw, from LuaLaTeX's log."""
    return sorted(set(MISSING.findall(log)))


def typeset_page(pdf, page, out_dir, formulas=()):
    """Typeset one page into out_dir (page-NNN.tex and .pdf); returns (pdf path or None, fits, log).
    formulas are the page's display-formula boxes (0-1000 units), when the layout detector found them."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    pg = source.read(pdf, page)
    ps, pieces = split(pg, formulas)
    tex = latex.document(pg, ps, pieces)
    stem = out_dir / f"page-{page:03d}"
    stem.with_suffix(".tex").write_text(tex)
    stem.with_suffix(".pdf").unlink(missing_ok=True)       # a failed compile must not leave the last one's
    log = compile_tex(tex, stem.with_suffix(".pdf"))
    made = stem.with_suffix(".pdf")
    return (made if made.exists() else None), fits(log, ps), log
