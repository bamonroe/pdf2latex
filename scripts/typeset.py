#!/usr/bin/env python3
"""Typeset born-digital pages as LaTeX, each block of text a paragraph fitted to its place on the page
(see docs/architecture.md#typesetting).

usage: scripts/dev.sh run python3 scripts/typeset.py COMMAND ...
  page PDF PAGES [--out DIR] [--equations [MODEL]] [--teacher] [--scanned] [--lines MODEL]
                    typeset pages (1-based, comma-separated) to DIR/page-NNN.tex and .pdf, and score each
                    against the original (ink overlap, words read back); DIR/overlay-NNN.png shows both
  reflow PDF PAGES [--out DIR] [--equations [MODEL]] [--teacher] [--scanned] [--lines MODEL]
                    the pages (e.g. 3-7,9) as one ordinary LaTeX document, DIR/document.tex and .pdf: headings,
                    paragraphs in reading order, display formulas, figures and tables as cuts of the original;
                    running heads and page numbers left out; words scored against the original's
  score PDF PAGES TEX
                    score a reflowed TEX of the pages against the teacher's reading of them (reflow prints it too):
                    text words and maths tokens recovered in order, and the share of ours not in it
                    (typeset/latexscore.py)
  sample [--pages N] [--seed S] [--jobs N] [--out DIR] [--maths K] [--equations [MODEL]] [--teacher] [--scanned] [--lines MODEL]
                    typeset N random born-digital corpus pages, one per document, and summarize the scores;
                    with --maths, only pages with at least K display formulas, also scored inside them;
                    with --scanned, scanned pages, their text read by the line recognizer (typeset/scanned.py)

--teacher sets each display formula from PaddleOCR-VL's LaTeX (stage layout:paddle-vl in the corpus database)
where it has run and the LaTeX compiles, before the reader's (typeset/teacher.py).

--equations reads each display formula (DocLayout-YOLO's boxes, from the corpus database) with the equation
reader (MODEL, default state/models/eqreader/run21/last.pt) and sets every reading that compiles; readings
whose ink overlaps the original's little are flagged to review (scripts/review.py equations).

--lines reads scanned lines' inline maths with MODEL (default state/models/eqreader/run23/last.pt;
typeset/scanmaths.py), for --scanned.

DIR defaults to scratch/typeset. Needs the corpus database for sample.
"""
import argparse
import subprocess
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from corpus import db  # noqa: E402
from layoutbench import textscore  # noqa: E402
from typeset import bench, build, compare, latexscore, readings, reflow, rescue, scanmaths, teacher  # noqa: E402


def corpus_document(pdf):
    """(database connection, document id) of a corpus PDF (by its path), or None for a PDF outside the corpus."""
    try:
        rel = str(Path(pdf).resolve().relative_to(db.ROOT))
    except ValueError:
        return None
    con = db.connect()
    row = con.execute("SELECT document_id FROM files WHERE path = ?", (rel,)).fetchone()
    return (con, row[0]) if row else None


def page_regions(pdf):
    """({page: display-formula boxes}, {page: figure boxes}, {page: teacher formulas}, {page: all layout regions})
    for a corpus PDF, from the corpus database; empty for a PDF outside the corpus."""
    found = corpus_document(pdf)
    if not found:
        return {}, {}, {}, {}
    con, doc = found
    return bench.formulas(con, doc), bench.figures(con, doc), teacher.formulas(con, doc), bench.layout(con, doc)


def page_numbers(text):
    """[pages] from "3-7,9"."""
    out = []
    for part in text.split(","):
        a, _, b = part.partition("-")
        out += list(range(int(a), int(b or a) + 1))
    return out


def reflow_command(args):
    """Reflow the pages into one document and score its words against the original's, in order."""
    _, _, taught, regions = page_regions(args.pdf)
    pages = page_numbers(args.pages)
    read = readings.reader(args.equations) if args.equations else None
    found = corpus_document(args.pdf) if args.teacher else None
    tabled = teacher.formulas(*found, ("table",)) if found else None
    made, log = reflow.reflow(args.pdf, pages, args.out, regions, read, taught if args.teacher else None,
                              args.scanned, tabled)
    if not made:
        print("did not compile:", *[l for l in log.splitlines() if l.startswith("!")][:3])
        return
    for flagged in rescue.flags(Path(made).with_suffix(".tex").read_text()):
        print("set as a picture:", flagged[:200])
    errors = [l for l in log.splitlines() if l.startswith("!")]
    if errors:
        print("compiled with errors:", *errors[:3])
    original = "".join(compare.text(args.pdf, p) for p in pages)
    ours = subprocess.run(["pdftotext", "-q", str(made), "-"], capture_output=True, text=True).stdout
    words, extra, _ = textscore.score(original, ours)
    print(f"{made}: {len(pages)} pages, words {words:.3f}, extra {extra:.3f}")
    teacher_score(args.pdf, pages, Path(made).with_suffix(".tex"))


def teacher_score(pdf, pages, tex):
    """Print the reflowed LaTeX's score against the teacher's reading of the pages (typeset.latexscore), if
    the teacher has read them."""
    found = corpus_document(pdf)
    ref = latexscore.reference(*found, set(pages)) if found else ""
    if not ref:
        print("teacher: no reading of these pages")
        return
    s = latexscore.score(ref, latexscore.body(Path(tex).read_text()))
    print(f"teacher: text {s['text'][0]:.3f} (extra {s['text'][1]:.3f}), maths {s['maths'][0]:.3f} "
          f"(extra {s['maths'][1]:.3f}), all {s['all'][0]:.3f}; reference {s['tokens'][0]} words, "
          f"{s['tokens'][1]} maths tokens")


def main(argv):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = p.add_subparsers(dest="command", required=True)
    a = sub.add_parser("page")
    a.add_argument("pdf")
    a.add_argument("pages")
    a.add_argument("--out", default="scratch/typeset")
    a.add_argument("--equations", nargs="?", const=readings.MODEL, help="read display formulas with this model")
    a.add_argument("--teacher", action="store_true", help="set the teacher's LaTeX for display formulas first")
    a.add_argument("--scanned", action="store_true", help="read the text with the line recognizer, not the text layer")
    a.add_argument("--lines", metavar="MODEL", help="read scanned lines' inline maths with this model")
    r = sub.add_parser("reflow")
    r.add_argument("pdf")
    r.add_argument("pages", help="1-based, comma-separated, with ranges: 3-7,9")
    r.add_argument("--out", default="scratch/reflow")
    r.add_argument("--equations", nargs="?", const=readings.MODEL, help="read display formulas with this model")
    r.add_argument("--teacher", action="store_true", help="set the teacher's LaTeX for display formulas first")
    r.add_argument("--scanned", action="store_true", help="read the text with the line recognizer, not the text layer")
    r.add_argument("--lines", metavar="MODEL", help="read scanned lines' inline maths with this model")
    c = sub.add_parser("score")
    c.add_argument("pdf")
    c.add_argument("pages", help="1-based, comma-separated, with ranges: 3-7,9")
    c.add_argument("tex", help="a reflowed document.tex of those pages")
    s = sub.add_parser("sample")
    s.add_argument("--pages", type=int, default=40)
    s.add_argument("--seed", type=int, default=0)
    s.add_argument("--jobs", type=int, default=8)
    s.add_argument("--out", default="scratch/typeset/sample")
    s.add_argument("--maths", type=int, default=0, help="only pages with at least this many display formulas")
    s.add_argument("--equations", nargs="?", const=readings.MODEL, help="read display formulas with this model")
    s.add_argument("--teacher", action="store_true", help="set the teacher's LaTeX for display formulas first")
    s.add_argument("--scanned", action="store_true", help="scanned pages, read by the line recognizer")
    s.add_argument("--lines", metavar="MODEL", help="read scanned lines' inline maths with this model")
    args = p.parse_args(argv)
    if getattr(args, "lines", None):
        os.environ["TYPESET_LINE_READER"] = scanmaths.MODEL = args.lines
    if args.command == "score":
        teacher_score(args.pdf, page_numbers(args.pages), args.tex)
    elif args.command == "reflow":
        reflow_command(args)
    elif args.command == "page":
        found, figs, taught, regions = page_regions(args.pdf)
        boxes = found if args.equations or args.teacher else {}
        taught = taught if args.teacher else {}
        read = readings.reader(args.equations) if args.equations else None
        for page in (int(x) for x in args.pages.split(",")):
            made, fits, log, equations = build.typeset_page(args.pdf, page, args.out, boxes.get(page, []), read,
                                                               figs.get(page, []), taught.get(page, []),
                                                               regions.get(page, []) if args.scanned else None)
            if not made:
                print(f"page {page}: did not compile:", *[l for l in log.splitlines() if l.startswith("!")][:3])
                continue
            scores = compare.compare(args.pdf, page, made, boxes.get(page, []))
            compare.overlay(args.pdf, page, made, Path(args.out) / f"overlay-{page:03d}.png")
            print(f"page {page}: {made}", json.dumps({**scores, **equations}))
    else:
        rows = bench.bench(db.connect(), args.out, args.pages, args.seed, args.jobs, say=lambda m: None,
                           maths=args.maths, model=args.equations, taught=args.teacher,
                           scans=args.scanned)
        print(bench.summary(rows))


if __name__ == "__main__":
    main(sys.argv[1:])
