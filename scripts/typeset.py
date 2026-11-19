#!/usr/bin/env python3
"""Typeset born-digital pages as LaTeX, each block of text a paragraph fitted to its place on the page
(see docs/architecture.md#typesetting).

usage: scripts/dev.sh run python3 scripts/typeset.py COMMAND ...
  page PDF PAGES [--out DIR]
                    typeset pages (1-based, comma-separated) to DIR/page-NNN.tex and .pdf, and score each
                    against the original (ink overlap, words read back); DIR/overlay-NNN.png shows both
  sample [--pages N] [--seed S] [--jobs N] [--out DIR] [--maths K]
                    typeset N random born-digital corpus pages, one per document, and summarize the scores;
                    with --maths, only pages with at least K display formulas, also scored inside them

DIR defaults to testing/typeset. Needs the corpus database for sample.
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from corpus import db  # noqa: E402
from typeset import bench, build, compare  # noqa: E402


def main(argv):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = p.add_subparsers(dest="command", required=True)
    a = sub.add_parser("page")
    a.add_argument("pdf")
    a.add_argument("pages")
    a.add_argument("--out", default="testing/typeset")
    s = sub.add_parser("sample")
    s.add_argument("--pages", type=int, default=40)
    s.add_argument("--seed", type=int, default=0)
    s.add_argument("--jobs", type=int, default=8)
    s.add_argument("--out", default="testing/typeset/sample")
    s.add_argument("--maths", type=int, default=0, help="only pages with at least this many display formulas")
    args = p.parse_args(argv)
    if args.command == "page":
        for page in (int(x) for x in args.pages.split(",")):
            made, fits, log = build.typeset_page(args.pdf, page, args.out)
            if not made:
                print(f"page {page}: did not compile:", *[l for l in log.splitlines() if l.startswith("!")][:3])
                continue
            scores = compare.compare(args.pdf, page, made)
            compare.overlay(args.pdf, page, made, Path(args.out) / f"overlay-{page:03d}.png")
            print(f"page {page}: {made}", json.dumps(scores))
    else:
        rows = bench.bench(db.connect(), args.out, args.pages, args.seed, args.jobs, say=lambda m: None, maths=args.maths)
        print(bench.summary(rows))


if __name__ == "__main__":
    main(sys.argv[1:])
