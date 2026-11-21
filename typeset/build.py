"""Typeset pages: write the LaTeX, compile it with LuaLaTeX, and read back how far each paragraph shrank.

Given the equation reader, each display-formula region's reading is set in place of its placed pieces
whenever it compiles (typeset.readings); readings whose ink overlaps the original's little are flagged to
review, not dropped.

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
from typeset import compare, latex, paragraphs, readings, source

CACHE = ROOT / "state" / "cache" / "texmf-var"
FIT = re.compile(r"FIT (\d+) (\d+) (\d+) (\d+) (\d+) ([\d.]+)pt")
REVIEW = 0.85            # a reading whose ink overlaps the original's less than this is flagged to review


def points_boxes(page, formulas):
    """Display-formula boxes (0-1000 units) in points, top-left origin."""
    return [(x0 * page.width / 1000, y0 * page.height / 1000, x1 * page.width / 1000, y1 * page.height / 1000)
            for x0, y0, x1, y1 in formulas]


def split(page, formulas=()):
    """(paragraphs, loose formula pieces, {region index: its pieces}) for a page; formulas are display-formula
    boxes in 0-1000 units. A block of mostly maths fonts outside every region gives loose pieces; a text block's
    lines inside a region go with the region (formula_blocks.lines_in)."""
    regions = points_boxes(page, formulas)
    paras, loose, groups = [], [], {}
    for b in page.blocks:
        if formula_blocks.is_formula(b, regions):
            k = formula_blocks.region_of(b.box, regions)
            (loose if k is None else groups.setdefault(k, [])).extend(formula_blocks.pieces(b))
        else:
            rest, held = formula_blocks.lines_in(b, regions)
            for k, part in held.items():
                groups.setdefault(k, []).extend(formula_blocks.pieces(part))
            paras += paragraphs.paragraphs(rest) if rest else []
    return paras, loose, groups


def page_tex(page, paras, loose, groups, shown, places):
    """The page's LaTeX with the regions in shown ({index: reading}) set as displays on their places ({index:
    ink box in points}), the rest as pieces."""
    pieces = loose + [q for k, g in sorted(groups.items()) if k not in shown for q in g]
    displays = [readings.display(shown[k], places[k], readings.points(groups[k]), page.height) for k in sorted(shown)]
    return latex.document(page, paras, pieces, displays)


def compiles(tex, out):
    compile_tex(tex, out)
    return Path(out).exists()


def compilable(shown, tex_of, tmp):
    """The readings of shown that compile together, found by halving when they do not."""
    out = Path(tmp) / f"try-{len(list(Path(tmp).glob('try-*')))}.pdf"
    if not shown or compiles(tex_of(shown), out):
        return shown
    if len(shown) == 1:
        return {}
    keys = sorted(shown)
    half = len(keys) // 2
    return {**compilable({k: shown[k] for k in keys[:half]}, tex_of, tmp),
            **compilable({k: shown[k] for k in keys[half:]}, tex_of, tmp)}


def region_ink(pdf, page, ours, formulas):
    """Ink overlap (F1) of our one-page PDF with the original inside each formula box."""
    a, b = compare.render(pdf, page), compare.render(ours, 1)
    b = b.resize(a.size) if a.size != b.size else b
    ma, mb = compare.ink(a), compare.ink(b)
    return [compare.overlap(ma, mb, compare.area(ma.shape, [box]))[2] for box in formulas]


def choose(pdf, page, pg, paras, loose, groups, formulas, read):
    """({region index: reading} to set as displays, {their ink boxes}, {regions, read, ink, readings, review}): every region's
    reading where the region stands alone (readings.alone) and the reading is balanced and compiles. The
    maths being right matters more than its ink matching the original's (our maths font is not the
    paper's), so ink only flags readings to review ({index: overlap}); the placed pieces are kept only for
    a region with no usable reading."""
    keys = [k for k in readings.alone(formulas) if k in groups]
    cut = readings.crops(pdf, page, [formulas[k] for k in keys])
    got = read([(img, readings.points(groups[k])) for k, (img, _) in zip(keys, cut)])
    places = dict(zip(keys, points_boxes(pg, [ink for _, ink in cut])))
    tried = {k: r for k, r in zip(keys, got) if r and readings.balanced(r)}
    with tempfile.TemporaryDirectory(prefix="choose-") as tmp:
        shown = compilable(tried, lambda shown: page_tex(pg, paras, loose, groups, shown, places), tmp)
        made = Path(tmp) / "read.pdf"
        if shown and compiles(page_tex(pg, paras, loose, groups, shown, places), made):
            after = region_ink(pdf, page, made, formulas)
            ink = {k: round(after[k], 3) for k in shown}
        else:
            ink = {}
    return shown, places, {"regions": len(groups), "read": len(shown), "ink": ink,
                           "readings": shown,
                           "review": {k: shown[k] for k in shown if ink.get(k, 1) < REVIEW}}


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


def typeset_page(pdf, page, out_dir, formulas=(), read=None):
    """Typeset one page into out_dir (page-NNN.tex and .pdf); returns (pdf path or None, fits, log, equations).
    formulas are the page's display-formula boxes (0-1000 units), when the layout detector found them; read
    (typeset.readings.reader) reads them as LaTeX, and equations counts {regions, read, ink, readings, review} (build.choose)."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    pg = source.read(pdf, page)
    formulas = formula_blocks.distinct(formulas)
    ps, loose, groups = split(pg, formulas)
    shown, places, equations = choose(pdf, page, pg, ps, loose, groups, formulas, read) if read and groups \
        else ({}, {}, {})
    tex = page_tex(pg, ps, loose, groups, shown, places)
    stem = out_dir / f"page-{page:03d}"
    stem.with_suffix(".tex").write_text(tex)
    stem.with_suffix(".pdf").unlink(missing_ok=True)       # a failed compile must not leave the last one's
    log = compile_tex(tex, stem.with_suffix(".pdf"))
    made = stem.with_suffix(".pdf")
    return (made if made.exists() else None), fits(log, ps), log, equations
