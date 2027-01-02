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
from dataclasses import dataclass, field
from pathlib import Path

from corpus.db import ROOT
from typeset import formulas as formula_blocks
from typeset import compare, graphics, latex, paragraphs, readings, scanmaths, scanned, source
from typeset import teacher as taught_readings

CACHE = ROOT / "state" / "cache" / "texmf-var"
FIT = re.compile(r"FIT (\d+) (\d+) (\d+) (\d+) (\d+) ([\d.]+)pt")
REVIEW = 0.85            # a reading whose ink overlaps the original's less than this is flagged to review


def points_boxes(page, formulas):
    """Display-formula boxes (0-1000 units) in points, top-left origin."""
    return [(x0 * page.width / 1000, y0 * page.height / 1000, x1 * page.width / 1000, y1 * page.height / 1000)
            for x0, y0, x1, y1 in formulas]


def outside(blocks, boxes):
    """The blocks without their lines inside any of boxes (points): a figure's own text comes with its crop."""
    out = []
    for b in blocks:
        rest, _ = formula_blocks.lines_in(b, boxes)
        out += [rest] if rest else []
    return out


def split(page, formulas=(), figures=()):
    """(paragraphs, loose formula pieces, {region index: its pieces}) for a page; formulas are display-formula
    boxes and figures figure boxes, in 0-1000 units. Lines inside a figure are left out (its crop has them). A
    block of mostly maths fonts outside every region gives loose pieces; a text block's lines inside a region go
    with the region (formula_blocks.lines_in)."""
    regions = points_boxes(page, formulas)
    paras, loose, groups = [], [], {}
    for b in outside(page.blocks, points_boxes(page, figures)):
        if formula_blocks.is_formula(b, regions):
            k = formula_blocks.region_of(b.box, regions)
            (loose if k is None else groups.setdefault(k, [])).extend(formula_blocks.pieces(b))
        else:
            rest, held = formula_blocks.lines_in(b, regions)
            for k, part in held.items():
                groups.setdefault(k, []).extend(formula_blocks.pieces(part))
            paras += paragraphs.paragraphs(rest) if rest else []
    return paras, loose, groups


@dataclass
class Art:
    """A page's graphics (typeset.graphics): its drawings' file name (or None), its figures [(file name, box in
    points)] and its display-formula boxes in points (masked where a reading is set)."""
    drawn: str = None
    figures: list = field(default_factory=list)
    formulas: list = field(default_factory=list)


def page_tex(page, paras, loose, groups, shown, places, art=None):
    """The page's LaTeX with the regions in shown ({index: reading}) set as displays on their places ({index:
    ink box in points}), the rest as pieces, over the page's graphics (art)."""
    art = art or Art()
    pieces = loose + [q for k, g in sorted(groups.items()) if k not in shown for q in g]
    displays = [readings.display(shown[k], places[k], readings.points(groups[k]), page.height) for k in sorted(shown)]
    masks = [box for _, box in art.figures] + [art.formulas[k] for k in sorted(shown) if k < len(art.formulas)]
    under = graphics.layer(page, art.drawn, art.figures, masks)
    return latex.document(page, paras, pieces, displays, under)


def compiles(tex, out, inputs=None):
    compile_tex(tex, out, inputs)
    return Path(out).exists()


def compilable(shown, tex_of, tmp, inputs=None):
    """The readings of shown that compile together, found by halving when they do not; inputs is where the
    page's graphics are."""
    out = Path(tmp) / f"try-{len(list(Path(tmp).glob('try-*')))}.pdf"
    if not shown or compiles(tex_of(shown), out, inputs):
        return shown
    if len(shown) == 1:
        return {}
    keys = sorted(shown)
    half = len(keys) // 2
    return {**compilable({k: shown[k] for k in keys[:half]}, tex_of, tmp, inputs),
            **compilable({k: shown[k] for k in keys[half:]}, tex_of, tmp, inputs)}


def region_ink(pdf, page, ours, formulas):
    """Ink overlap (F1) of our one-page PDF with the original inside each formula box."""
    a, b = compare.render(pdf, page), compare.render(ours, 1)
    b = b.resize(a.size) if a.size != b.size else b
    ma, mb = compare.ink(a), compare.ink(b)
    return [compare.overlap(ma, mb, compare.area(ma.shape, [box]))[2] for box in formulas]


def usable(found):
    """{region index: reading} of the readings in found that are non-empty and balanced."""
    return {k: r for k, r in found.items() if r and readings.balanced(r)}


def choose(pdf, page, pg, paras, loose, groups, formulas, read, art=None, inputs=None, teacher=None, body=None):
    """({region index: reading} to set as displays, {their ink boxes}, {regions, read, ink, readings, review,
    source}): every region's reading where the region stands alone (readings.alone) and the reading is balanced
    and compiles. teacher ({region index: LaTeX}, typeset.teacher) is preferred to the reader's (read, which may
    be None); a region whose teacher LaTeX does not compile falls back to the reader's. The maths being right
    matters more than its ink matching the original's (our maths font is not the paper's), so ink only flags
    readings to review ({index: overlap}); the placed pieces are kept only for a region with no usable reading.
    art is the page's graphics, in the folder inputs. body, when given, is the size every formula is read at
    (a scan's: its formulas' own line heights are unreliable, from 2 to 27 points on one page)."""
    keys = [k for k in readings.alone(formulas) if k in groups]
    cut = readings.crops(pdf, page, [formulas[k] for k in keys])
    places = dict(zip(keys, points_boxes(pg, [ink for _, ink in cut])))
    ours = usable(dict(zip(keys, read([(img, body or readings.points(groups[k])) for k, (img, _) in zip(keys, cut)]))))\
        if read else {}
    taught = usable({k: v for k, v in (teacher or {}).items() if k in places})
    tex_of = lambda shown: page_tex(pg, paras, loose, groups, shown, places, art)  # noqa: E731
    with tempfile.TemporaryDirectory(prefix="choose-") as tmp:
        shown = compilable({**ours, **taught}, tex_of, tmp, inputs)
        fallback = {k: ours[k] for k in taught if k not in shown and k in ours}
        shown = {**shown, **compilable(fallback, lambda f: tex_of({**shown, **f}), tmp, inputs)} if fallback else shown
        source = {k: "teacher" if taught.get(k) == r else "reader" for k, r in shown.items()}
        made = Path(tmp) / "read.pdf"
        if shown and compiles(page_tex(pg, paras, loose, groups, shown, places, art), made, inputs):
            after = region_ink(pdf, page, made, formulas)
            ink = {k: round(after[k], 3) for k in shown}
        else:
            ink = {}
    return shown, places, {"regions": len(groups), "read": len(shown), "ink": ink,
                           "readings": shown, "source": source,
                           "review": {k: shown[k] for k in shown if ink.get(k, 1) < REVIEW}}


def compile_tex(tex, out, inputs=None, halt=True):
    """Compile tex to out (a .pdf path), finding its graphics in the folder inputs; returns the log. halt False goes
    on past errors, for a document that comes out whatever is wrong with it."""
    CACHE.mkdir(parents=True, exist_ok=True)
    env = {**os.environ, "TEXMFVAR": str(CACHE)}
    if inputs:
        env["TEXINPUTS"] = f"{Path(inputs).resolve()}//:"
    with tempfile.TemporaryDirectory(prefix="typeset-") as tmp:
        (Path(tmp) / "page.tex").write_text(tex)
        subprocess.run(["lualatex", "-interaction=nonstopmode", *["-halt-on-error"] * halt, "page.tex"], cwd=tmp, env=env,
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


def page_art(pdf, page, pg, out_dir, formulas, figures, drawings=True):
    """The page's graphics (Art), written into out_dir: page-NNN-drawings.pdf (unless drawings is False: a scan's
    would be the whole scan, text and all) and page-NNN-figure-K.pdf."""
    stem = f"page-{page:03d}"
    drawn = graphics.drawings(pdf, page, Path(out_dir) / f"{stem}-drawings.pdf") if drawings else None
    crops = []
    for k, box in enumerate(points_boxes(pg, figures), 1):
        made = graphics.figure(pdf, page, box, pg.height, Path(out_dir) / f"{stem}-figure-{k}.pdf")
        crops += [(made.name, box)] if made else []
    return Art(drawn.name if drawn else None, crops, points_boxes(pg, formulas))


@dataclass
class Prepared:
    """A page made ready to set: its source (pg), paragraphs (ps), loose formula pieces, {region: pieces}
    (groups), the readings set ({region: LaTeX}, shown) on their ink boxes (places), its graphics (art), the
    equations' counts (build.choose), the display-formula boxes (0-1000 units, distinct) and its tables cut out
    ([(file name, box in points)]; only when asked for, by the reflowing mode)."""
    pg: object
    ps: list
    loose: list
    groups: dict
    shown: dict
    places: dict
    art: Art
    equations: dict
    formulas: list
    tables: list = field(default_factory=list)


def prepare(pdf, page, out_dir, formulas=(), read=None, figures=(), taught=(), scan=None, tables=None):
    """Read one page and choose its formulas' readings (Prepared), writing its graphics into out_dir; see
    typeset_page. tables (0-1000 boxes), when given, are cut out as figures are (page-NNN-table-K.pdf) and their
    text left out, for the reflowing mode, which sets them as graphics."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    pg = (scanned.read(pdf, page, scan, maths=readings.reader(scanmaths.MODEL, threads=8)) if scan is not None
          else source.read(pdf, page))
    formulas = formula_blocks.distinct(formulas)
    figures = [f for f in formula_blocks.distinct(figures) if f != formula_blocks.EMPTY]
    art = page_art(pdf, page, pg, out_dir, formulas, figures, drawings=scan is None)
    cut = cut_tables(pdf, page, pg, out_dir, tables) if tables else []
    ps, loose, groups = split(pg, formulas, figures + list(tables or ()))
    teacher = taught_readings.matched(formulas, taught) if taught else {}
    body = scan_body(pg) if scan is not None else None
    shown, places, equations = choose(pdf, page, pg, ps, loose, groups, formulas, read, art, out_dir, teacher, body) \
        if (read or teacher) and groups else ({}, {}, {})
    return Prepared(pg, ps, loose, groups, shown, places, art, equations, formulas, cut)


def scan_body(pg):
    """A scanned page's body size: the median size of its text's pieces (None on a page without any)."""
    pieces = [p for b in pg.blocks for p in formula_blocks.pieces(b)]
    return readings.points(pieces) if pieces else None


def cut_tables(pdf, page, pg, out_dir, tables):
    """[(file name, box in points)] of the tables cut from the page (page-NNN-table-K.pdf)."""
    out = []
    for k, box in enumerate(points_boxes(pg, [t for t in formula_blocks.distinct(tables) if t != formula_blocks.EMPTY]), 1):
        made = graphics.figure(pdf, page, box, pg.height, Path(out_dir) / f"page-{page:03d}-table-{k}.pdf")
        out += [(made.name, box)] if made else []
    return out


def typeset_page(pdf, page, out_dir, formulas=(), read=None, figures=(), taught=(), scan=None):
    """Typeset one page into out_dir (page-NNN.tex and .pdf, with its graphics beside them); returns (pdf path
    or None, fits, log, equations). formulas and figures are the page's display-formula and figure boxes (0-1000
    units), when the layout detector found them; read (typeset.readings.reader) reads the formulas as LaTeX, and
    taught is the teacher's formulas on the page ([(box, LaTeX)], typeset.teacher.formulas), preferred to the
    reader's; equations counts {regions, read, ink, readings, review, source} (build.choose). scan, a scanned
    page's layout regions ([(label, 0-1000 box)]), reads its text with the line recognizer (typeset.scanned)
    instead of the text layer, and sets no drawings."""
    out_dir = Path(out_dir)
    got = prepare(pdf, page, out_dir, formulas, read, figures, taught, scan)
    tex = page_tex(got.pg, got.ps, got.loose, got.groups, got.shown, got.places, got.art)
    stem = out_dir / f"page-{page:03d}"
    stem.with_suffix(".tex").write_text(tex)
    stem.with_suffix(".pdf").unlink(missing_ok=True)       # a failed compile must not leave the last one's
    log = compile_tex(tex, stem.with_suffix(".pdf"), out_dir)
    made = stem.with_suffix(".pdf")
    return (made if made.exists() else None), fits(log, got.ps), log, got.equations
