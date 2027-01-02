r"""Reflowing mode: the pages' content as an ordinary LaTeX document, not placed where it was.

The same reading as the placed mode (typeset.build.prepare: paragraphs, formula readings, figures), with each
paragraph labelled by the layout detector's region holding it:
- **title** becomes a heading (\section*), **abandon** (running heads, page numbers, margins) is left out but
  for its footnotes, set at their marks (typeset.footnotes);
- **figure_caption** and **table_caption** go to the nearest figure or table below or above them, and
  **formula_caption** (an equation number) to the display on its row, as its \tag;
- everything else is a paragraph, set as text with its inline maths (typeset.latex.text), no fitting.
Display formulas are their readings in equation* (with the number as \tag), or, unread, a cut of the original.
Figures and tables are floats pinned where they were ([H]), so the reading order holds: figures as cuts of the
original, tables as tabulars (typeset.tables) where they can be made, else cuts.

A float or display goes before the first paragraph, in reading order, of its column that starts below its
top. A paragraph whose last line runs full into the next block (Paragraph.runs_on) is joined to the next
paragraph, across columns and pages; a paragraph after a display that starts flush left goes on the same
paragraph as the text before the display.

A document that does not compile has the formulas and tables to blame set as pictures (typeset.rescue).
"""
import re
import statistics
from dataclasses import dataclass
from pathlib import Path

from typeset import fonts, footnotes, graphics, inline, latex, mend, rescue, running, tables
from typeset import formulas as formula_blocks
from typeset import teacher as taught_readings
from eqbench.crops import page_image

DROP = {"abandon"}
CAPTIONS = {"figure_caption": "figure", "table_caption": "table"}
NEAR = 3.0          # a caption's gap to its figure, in the caption's line heights, at most
SIZES = (10, 11, 12)


@dataclass
class Item:
    kind: str           # heading, para, display, figure, table
    box: tuple          # points, top-left origin
    body: str = ""      # LaTeX: the text, the reading, or a graphic's file name
    tag: str = ""       # a display's number
    caption: str = ""   # a float's caption, as LaTeX text
    para: object = None  # the Paragraph, for text
    continues: bool = False   # the page's first paragraph, going on with the last page's last one
    page: int = 0
    tex: str = ""       # a table's tabular, set instead of its cut


def para_box(p):
    """A paragraph's box in points: from its first line's top to its last line's bottom."""
    return (p.x, p.baseline - p.size, p.x + p.width, p.baseline + (p.lines - 1) * p.skip + 0.3 * p.size)


def label_of(box, regions):
    """The label of the region (label, box in points) holding most of box, if it holds at least half; else
    "plain text"."""
    best, label = 0.0, "plain text"
    for lab, r in regions:
        share = formula_blocks.inside(box, [r])
        if share > best:
            best, label = share, lab
    return label if best >= 0.5 else "plain text"


def overlaps_x(a, b):
    return min(a[2], b[2]) - max(a[0], b[0]) > 0


def nearest(item, floats, kind):
    """The float of kind nearest above or below item (sharing some width), within NEAR of its line heights."""
    h = item.box[3] - item.box[1]
    best, gap_best = None, NEAR * max(item.para.skip if item.para else h, 1)
    for f in floats:
        if f.kind != kind or f.caption or not overlaps_x(f.box, item.box):
            continue
        gap = max(item.box[1] - f.box[3], f.box[1] - item.box[3], 0)
        if gap <= gap_best:
            best, gap_best = f, gap
    return best


def on_row(item, displays):
    """The display whose rows hold item's middle (an equation number beside it)."""
    mid = (item.box[1] + item.box[3]) / 2
    return next((d for d in displays if d.box[1] - 2 <= mid <= d.box[3] + 2 and not d.tag), None)


def tag_text(text):
    return text.strip().strip("()").strip()


def page_items(got, regions, page, out_dir, pdf, skip=frozenset()):
    """([Item] in reading order, [footnotes.Note]) for one prepared page (build.Prepared); regions are its
    layout regions [(label, box in points)]; skip, the ids of paragraphs left out (running heads and feet)."""
    displays = []
    for k, box in enumerate(got.art.formulas):
        if k in got.shown:
            displays.append(Item("display", box, got.shown[k]))
        elif k in got.groups:
            made = graphics.figure(pdf, page, box, got.pg.height, out_dir / f"page-{page:03d}-formula-{k + 1}.pdf")
            displays += [Item("figure", box, made.name)] if made else []
    floats = ([Item("figure", box, name) for name, box in got.art.figures]
              + [Item("table", box, name) for name, box in got.tables])
    texts, dropped = [], []
    for p in got.ps:
        if id(p) in skip:
            continue
        box = para_box(p)
        label = label_of(box, regions)
        item = Item("para", box, latex.text(p), para=p, page=page)
        if label in DROP:
            dropped.append(item)
            continue
        if label in CAPTIONS and (f := nearest(item, floats, CAPTIONS[label])):
            f.caption = item.body
            continue
        if label == "formula_caption" and (d := on_row(item, displays)):
            d.tag = tag_text(" ".join(r.text for r in p.runs))
            continue
        item.kind = "heading" if label == "title" else "para"
        texts.append(item)
    footnotes.first_marked([t for t in texts if t.kind == "para"])
    sure = footnotes.among(texts, displays + floats, got.pg.height)
    texts = [t for t in texts if not any(t is s for s in sure)]
    found = footnotes.notes(page, dropped + sure, texts, got.pg.height, sure)
    return ordered(joined(texts), displays + floats), found


def full(p, right):
    """Whether a paragraph's last line runs to its column's right edge (right): a paragraph of several lines
    knows (Paragraph.runs_on); a one-line one, like each line of a double-spaced manuscript, which the text
    layer gives as a block of its own, reaches it."""
    return p.runs_on if p.lines > 1 else p.x + p.width >= right - p.size


def hanging(p):
    """Whether a paragraph's later lines are set in from its first: an entry of a list of references, whole as it
    is, though it and the next start flush left as a paragraph's second part does."""
    return p.hang > p.size / 2


def run_on(a, b):
    """Two parts of a paragraph as one text, a word cut at a hyphen between them made whole. A last half alone on
    its line may be read with a capital ("reciproc-", "Ity.")."""
    first = re.match(r"[A-Za-z]+", b)
    if re.search(r"[a-z]{2}-$", a) and first and (b[0].islower() or len(first.group(0)) + 1 >= len(b)):
        return a[:-1] + b[0].lower() + b[1:]
    return a + " " + b


def joined(texts):
    """texts with each paragraph joined to the next when that one starts flush with the column's left edge, close
    below it (within two of its line spacings), and either the first one's last line is full or the page's
    paragraphs start indented (a ragged-right manuscript's lines are never full): one paragraph the text layer
    cut into blocks."""
    paras = [t for t in texts if t.kind == "para"]
    def left_of(t):
        return min(u.box[0] for u in paras if overlaps_x(u.box, t.box))
    # a one-line block carries its indent as its left edge, not as Paragraph.indent
    indented = any(t.para.x + t.para.indent >= left_of(t) + t.para.size for t in paras)
    out = []
    for it in texts:
        prev = out[-1] if out else None
        if prev and prev.kind == it.kind == "para" and overlaps_x(prev.box, it.box) and not (
                hanging(prev.para) or hanging(it.para)):
            col = [t.box for t in texts if t.kind == "para" and overlaps_x(t.box, it.box)]
            left, right = min(b[0] for b in col), max(b[2] for b in col)
            p, q = prev.para, it.para
            gap = it.box[1] - prev.box[3]
            if (indented or full(p, right)) and q.x + q.indent <= left + q.size / 2 and -q.size < gap <= 2 * max(p.skip, q.skip):
                prev.body = run_on(prev.body, it.body)
                prev.box = (min(prev.box[0], it.box[0]), prev.box[1], max(prev.box[2], it.box[2]), it.box[3])
                prev.para = q if q.lines > 1 else prev.para    # the last part decides whether it runs on further
                continue
        out.append(it)
    first = next((t for t in out if t.kind in ("para", "heading")), None)
    if first is not None and first.kind == "para" and indented:
        q = first.para
        first.continues = q.x + q.indent <= left_of(first) + q.size / 2 and not hanging(q)
    if first is not None and first.kind == "para" and re.match("[a-z]{2}", first.body):
        first.continues = True                  # no paragraph starts in lower case
    return out


def ordered(texts, others):
    """texts (in reading order) with each of others before the first text of its column starting below its
    top (or after the last text above it in its column, or at the end)."""
    slots = {}
    for o in sorted(others, key=lambda o: (o.box[1], o.box[0])):
        at = next((i for i, t in enumerate(texts) if overlaps_x(t.box, o.box) and t.box[1] >= o.box[1] - 2), None)
        if at is None:
            above = [i for i, t in enumerate(texts) if overlaps_x(t.box, o.box)]
            at = above[-1] + 1 if above else len(texts)
        slots.setdefault(at, []).append(o)
    out = []
    for i in range(len(texts) + 1):
        out += slots.get(i, [])
        out += [texts[i]] if i < len(texts) else []
    return out


def tabular(item):
    return f"\\begin{{tabular}}{{@{{}}c@{{}}}}{item.tex}\\end{{tabular}}"


def graphic(item, width):
    r"""A float's LaTeX: the cut graphic (or a table's tabular), no wider than the text, and its caption under it
    (above it, for a table)."""
    if item.tex:
        caption = f"{{\\small {item.caption}}}\\par\\smallskip\n" if item.caption else ""
        return (f"\\begin{{table}}[H]\\centering{caption}\\begin{{adjustbox}}{{max width=\\linewidth}}\n"
                f"{tabular(item)}\n\\end{{adjustbox}}\n\\end{{table}}")
    scale = min(1.0, (item.box[2] - item.box[0]) / max(width, 1))
    env = "table" if item.kind == "table" else "figure"
    caption = f"\n\\par\\smallskip{{\\small {item.caption}}}" if item.caption else ""
    if item.caption and item.kind == "table":            # a table's caption is above it
        return (f"\\begin{{{env}}}[H]\\centering{{\\small {item.caption}}}\\par\\smallskip\n"
                f"\\includegraphics[width={scale:.3f}\\linewidth]{{{item.body}}}\n\\end{{{env}}}")
    return f"\\begin{{{env}}}[H]\\centering\n\\includegraphics[width={scale:.3f}\\linewidth]{{{item.body}}}{caption}\n\\end{{{env}}}"


def display(item):
    if item.tag:
        return f"\\begin{{equation*}}\n{item.body} \\tag{{{latex.escape(item.tag)}}}\n\\end{{equation*}}"
    return f"\\[\n{item.body}\n\\]"


def body(items, width):
    """The document's body: items in order, joining paragraphs that run on (see the module's notes)."""
    out, prev, joining, last = [], None, False, None
    for it in items:
        if it.kind == "para":
            p = it.para
            if out and prev in ("para", "display") and (joining or it.continues or (prev == "display" and not p.indent)):
                out[-1] = run_on(out[-1], it.body) if joining or it.continues else out[-1] + "\n" + it.body
                last = len(out) - 1
            elif it.continues and last is not None:
                out[last] = run_on(out[last], it.body)  # over the page break, past any float set between
            else:
                out.append(it.body)
                last = len(out) - 1
            joining = p.runs_on and not hanging(p)
        elif it.kind == "display":
            if out and prev in ("para", "display"):
                out[-1] += "\n" + display(it)          # a display inside its paragraph
            else:
                out.append(display(it))
            joining = False
        else:
            out.append(f"\\section*{{{it.body}}}" if it.kind == "heading" else graphic(it, width))
            joining = False
            last = None if it.kind == "heading" else last
        prev = it.kind
    return "\n\n".join(out)


PREAMBLE = r"""\RequirePackage{fix-cm}
\documentclass[%(size)dpt]{article}
\usepackage[paperwidth=%(w).1fbp,paperheight=%(h).1fbp,left=%(left).1fbp,right=%(right).1fbp,top=%(top).1fbp,bottom=%(bottom).1fbp]{geometry}
\usepackage{amsmath,amssymb,upgreek}
%(maths)s
\usepackage{fontspec}
\usepackage{xcolor,graphicx,float,booktabs,adjustbox}
\directlua{luaotfload.add_fallback("fallback", {"Latin Modern Math:mode=node;"})}
\setmainfont{%(font)s}[RawFeature={fallback=fallback}]
\linespread{%(spread).2f}
\pagestyle{plain}
%(macros)s\begin{document}
"""


def document(pages, items):
    """The whole document: pages are the prepared pages (for the measure: the commonest paragraph size, line
    spacing, family and margins), items all their items in order."""
    ps = [p for g in pages for p in g.ps] or [None]
    pg = pages[0].pg
    if ps[0] is None:
        size, spread, family, left, right = 10, 1.0, "times", 72, 72
    else:
        size = statistics.median(p.size for p in ps)
        spread = statistics.median(p.skip / p.size for p in ps if p.lines > 1) / 1.2 if any(p.lines > 1 for p in ps) else 1.0
        family = statistics.mode(p.family for p in ps)
        left = min(p.x for p in ps)
        right = pg.width - max(p.x + p.width for p in ps)
    width = pg.width - left - right
    top = min((it.box[1] for it in items), default=72)
    bottom = pg.height - max((it.box[3] for it in items), default=pg.height - 72)
    return (PREAMBLE % {"size": min(SIZES, key=lambda s: abs(s - size)), "w": pg.width, "h": pg.height,
                        "left": max(left, 18), "right": max(right, 18), "top": max(top, 18),
                        "bottom": max(bottom, 18), "font": fonts.FAMILIES.get(family, fonts.FAMILIES["times"])[1],
                        "spread": max(0.8, min(spread, 1.6)), "macros": footnotes.MACROS,
                        "maths": fonts.maths_package(fonts.maths_family([f for g in pages for f in fonts.page_fonts(g.pg)], family))}
            + body(items, width) + "\n\\end{document}\n")


def set_tables(items, pdf, page, got, taught, scanned=False, refused=frozenset()):
    """Give the page's table Items their tabulars (typeset.tables): the teacher's (taught: [(0-1000 box, HTML)])
    where it read the table, else from the text layer; a scanned page's only from the teacher. One whose tabular is in refused stays a
    cut."""
    mine = [it for it in items if it.kind == "table"]
    if not mine:
        return
    boxes = [(b[0] * 1000 / got.pg.width, b[1] * 1000 / got.pg.height, b[2] * 1000 / got.pg.width,
              b[3] * 1000 / got.pg.height) for b in (it.box for it in mine)]
    read = taught_readings.matched(boxes, taught, cleaned=str) if taught else {}
    img = page_image(pdf, page) if len(read) < len(mine) and not scanned else None
    for k, it in enumerate(mine):
        it.tex = (tables.from_html(read[k]) if k in read else None) or \
            (tables.from_words(got.pg, it.box, img) if img is not None else None) or ""
        it.tex = "" if it.tex in refused else it.tex


def reflow(pdf, pages, out_dir, regions, read=None, taught=None, scanned=False, tabled=None):
    """Reflow pages of pdf into out_dir/document.tex (and .pdf, with its graphics beside it); returns (pdf path
    or None, log). regions is {page: [(label, 0-1000 box)]}, the layout detector's; taught {page: teacher
    formulas}; read the equation reader; scanned reads the pages' text with the line recognizer; tabled {page: the teacher's tables} (typeset.teacher.formulas(..., ("table",)))."""
    from typeset import build
    out_dir = Path(out_dir)
    got, labelled = [], []
    for page in pages:
        rs = regions.get(page, [])
        boxes = lambda label: [b for l, b in rs if l == label]  # noqa: E731
        g = build.prepare(pdf, page, out_dir, boxes("isolate_formula"), read, boxes("figure"),
                          (taught or {}).get(page, []), rs if scanned else None, tables=boxes("table"))
        got.append(g)
        labelled.append([(l, b) for (l, _), b in zip(rs, build.points_boxes(g.pg, [b for _, b in rs]))])
    make = lambda refused=frozenset(): assemble(pdf, pages, got, labelled, out_dir, scanned, tabled or {}, refused)  # noqa: E731
    made = out_dir / "document.pdf"
    made.unlink(missing_ok=True)
    items = make()
    tex = document(got, items)
    log = build.compile_tex(tex, made, out_dir)
    if not made.exists():
        flags, refused = pictured(pdf, pages, got, items, tex, out_dir)
        if flags:
            tex = rescue.header(document(got, make(refused)), flags)
            log = build.compile_tex(tex, made, out_dir)
        if not made.exists():                   # something else is wrong: a document with its errors beats none
            log = build.compile_tex(tex, made, out_dir, halt=False)
    (out_dir / "document.tex").write_text(tex)
    return (made if made.exists() else None), log


def assemble(pdf, pages, got, labelled, out_dir, scanned, tabled, refused=frozenset()):
    """The document's Items: the prepared pages' (got) in order, mended, the footnotes at their marks. labelled is
    each page's layout regions in points; refused, the tabulars that do not compile."""
    items, notes = [], []
    skip = running.running([running.edges(g.ps, para_box, g.pg.height) for g in got])
    for page, g, pts in zip(pages, got, labelled):
        made, found = page_items(g, pts, page, out_dir, pdf, skip)
        set_tables(made, pdf, page, g, tabled.get(page, []), scanned, refused)
        for it in made:
            it.page = page
        items += made
        notes += found
    if scanned:
        mend.mend(items)
        for n in notes:
            n.body = mend.brackets(n.body)
    footnotes.place(items, notes)
    return items


def pictured(pdf, pages, got, items, tex, out_dir):
    """(flags, refused tabulars) for a document (tex, of items) that does not compile: each formula TeX refuses is
    set to be a picture in the prepared pages (got), so that assembling them again leaves its reading out."""
    from typeset import build
    runs = [(page, g, r) for page, g in zip(pages, got) for p in g.ps for r in p.runs if r.latex]
    inlined = {id(r): inline.given(r)[0] for _, _, r in runs}
    shown = [it for it in items if it.kind == "display"]
    tabled = [it for it in items if it.tex]
    bad = rescue.refused(tex, [*inlined.values(), *map(display, shown), *map(tabular, tabled)],
                         lambda t: build.compile_tex(t, out_dir / "trial.pdf", out_dir))
    (out_dir / "trial.pdf").unlink(missing_ok=True)
    flags, drawn = [], {}
    for n, (page, g, r) in enumerate([x for x in runs if inlined[id(x[2])] in bad], 1):
        if page not in drawn:
            drawn[page] = page_image(pdf, page)
        r.picture = rescue.cut(pdf, page, g.pg.height, drawn[page], r.box, out_dir / f"page-{page:03d}-inline-{n}.pdf") or latex.escape(r.text)
        flags.append(rescue.flag(page, "inline formula", r.text))
    of_page = dict(zip(pages, got))
    for it in shown:
        if display(it) in bad:
            g = of_page[it.page]
            g.shown = {k: v for k, v in g.shown.items() if g.art.formulas[k] != it.box}
            flags.append(rescue.flag(it.page, "display", it.body))
    refused = {it.tex for it in tabled if tabular(it) in bad}
    flags += [rescue.flag(it.page, "table", it.tex) for it in tabled if it.tex in refused]
    return flags, refused
