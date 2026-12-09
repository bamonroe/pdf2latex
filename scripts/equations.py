#!/usr/bin/env python3
"""Synthetic display equations for the equation reader: random equation trees written as canonical LaTeX and
drawn by pdfLaTeX (as TeX or as hot-metal journals), LibreOffice Math or a simulated typewriter in several
fonts (see docs/architecture.md#synthetic-equations).

usage: scripts/dev.sh run python3 scripts/equations.py COMMAND ...
  sample [--count N] [--seed S] [--renderer R] [--style NAME] [--out DIR]
                    print N equations from seed S on (their LaTeX, and for LibreOffice their StarMath), and
                    draw them to DIR/<seed>.png
  build [--split train|val] [--count N] [--renderer R] [--jobs N] [--out ROOT] [--source DIR]
                    write the split's first N equations as 1,000-equation tars under ROOT/<split>/,
                    keeping shards already built; one JSON summary line per shard. With --source, the
                    equations are DIR's real ones (from arxiv) instead of the grammar's
  arxiv --out DIR SHARD...
                    pull the display lines the equation tree can say out of RedPajama arXiv shards (JSONL)
                    into DIR/train.jsonl and DIR/val.jsonl, with DIR/summary.json, and the whole several-line
                    displays into DIR/several/ (a source of their own)
  pages --shard SHARD [--split train|val] [--count N] [--jobs N] [--device cuda|cpu] [--out ROOT]
                    set SHARD's papers (RedPajama arXiv JSONL) as whole pages in our own template, box their
                    equations with the layout detector (DocLayout-YOLO), and write each box's 300 dpi crop,
                    labelled with the true LaTeX of the displays inside it, as tars under ROOT/<split>/ until
                    N crops are written (resuming after the chunks already there); ROOT defaults to
                    state/equations/pages-v1. Run with DEV_GPU=1 for --device cuda (the default)
  taught [--out ROOT]
                    the teacher's (PaddleOCR-VL's) readings of the corpus's scanned display formulas, cut at
                    300 dpi and kept when their drawing matches the crop (equations/taught.py), as tars under
                    ROOT/<split>/ (state/equations/taught-v1); test-set documents are left out
  pages-long [--source ROOT] [--out ROOT] [--least N]
                    copy a page set's crops whose label has N lines or more (default 2) to their own set,
                    state/equations/pages-long-v1 by default, so the long mix can weight them up

R is pdflatex (default), hotmetal, libreoffice or typewriter. DIR defaults to scratch/equations; ROOT to state/equations/v1 for
pdflatex, state/equations/libreoffice-v1 for libreoffice and
state/equations/typewriter-v2 for typewriter and state/equations/hotmetal-v1 for hotmetal; with --source,
state/equations/arxiv-R-v1.
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from equations import build  # noqa: E402
from equations.generate import equation  # noqa: E402
from equations.latex import latex  # noqa: E402

ROOTS = {"pdflatex": "state/equations/v1", "libreoffice": "state/equations/libreoffice-v1",
         "typewriter": "state/equations/typewriter-v2", "hotmetal": "state/equations/hotmetal-v1"}


def sample(count, seed, renderer, style, out, full=False):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    styles, _, spell, draw, _ = build.RENDERERS[renderer]
    style = style or sorted(styles)[0]
    seeds = range(seed, seed + count)
    trees = [equation(s, full) for s in seeds]
    sources = [spell(t) for t in trees]
    for s, tree, source, img in zip(seeds, trees, sources, draw(sources, style, 11, 300)):
        shown = f"{latex(tree)}\t{source}" if isinstance(source, str) and source != latex(tree) else latex(tree)
        print(f"{s}\t{shown}" + ("" if img else "\t(does not draw)"))
        if img:
            img.save(out / f"{s}.png")


def main(argv):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = p.add_subparsers(dest="command", required=True)
    s = sub.add_parser("sample")
    s.add_argument("--count", type=int, default=10)
    s.add_argument("--seed", type=int, default=0)
    s.add_argument("--renderer", choices=sorted(build.RENDERERS), default="pdflatex")
    s.add_argument("--style", help="a font of the renderer's (default: its first)")
    s.add_argument("--out", default="scratch/equations")
    s.add_argument("--full", action="store_true", help="from the full grammar")
    b = sub.add_parser("build")
    b.add_argument("--split", choices=sorted(build.OFFSETS), default="train")
    b.add_argument("--count", type=int, default=200_000)
    b.add_argument("--renderer", choices=sorted(build.RENDERERS), default="pdflatex")
    b.add_argument("--jobs", type=int, default=8)
    b.add_argument("--out")
    b.add_argument("--source")
    b.add_argument("--full", action="store_true", help="the full grammar: the whole symbol table in a long tail")
    a = sub.add_parser("arxiv")
    a.add_argument("--out", default="state/arxiv/equations-v1")
    a.add_argument("shards", nargs="+")
    g = sub.add_parser("pages")
    g.add_argument("--shard", required=True)
    g.add_argument("--split", choices=("train", "val"), default="train")
    g.add_argument("--count", type=int, default=50_000)
    g.add_argument("--jobs", type=int, default=6)
    g.add_argument("--device", default="cuda")
    g.add_argument("--out", default="state/equations/pages-v1")
    tg = sub.add_parser("taught")
    tg.add_argument("--out", default="state/equations/taught-v1")
    tg.add_argument("--since-run", type=int, default=0, help="only readings from teacher runs after this run id")
    tg.add_argument("--jobs", type=int, default=1, help="processes reading pages")
    tg.add_argument("--val-by-page", action="store_true",
                    help="hold out a share of pages, not documents, for validation (a set of a few books)")
    tg.add_argument("--digital", action="store_true", help="the teacher's readings on born-digital pages, not scanned")
    tg.add_argument("--verdicts", help="scripts/glyph-check.py's verdicts JSON: leave out the readings it failed")
    lg = sub.add_parser("pages-long")
    lg.add_argument("--source", default="state/equations/pages-v1")
    lg.add_argument("--out", default="state/equations/pages-long-v1")
    lg.add_argument("--least", type=int, default=2)
    args = p.parse_args(argv)
    if args.command == "sample":
        sample(args.count, args.seed, args.renderer, args.style, args.out, args.full)
    elif args.command == "pages":
        from equations import pageset
        totals = pageset.build(args.shard, args.out, args.split, args.count, args.jobs, args.device,
                               say=lambda m: print(m, flush=True))
        print(json.dumps(totals))
    elif args.command == "taught":
        from corpus import db
        from equations import taught
        print(json.dumps(taught.build(db.connect(), args.out, since_run=args.since_run, jobs=args.jobs,
                                         by_page=args.val_by_page,
                                         kinds=taught.DIGITAL if args.digital else taught.SCANNED,
                                         verdicts=json.load(open(args.verdicts)) if args.verdicts else None)))
    elif args.command == "pages-long":
        from equations import pageset
        print(json.dumps(pageset.longer(args.source, args.out, args.least)))
    elif args.command == "arxiv":
        from equations import arxiv
        summary = arxiv.collect(args.shards, args.out, say=lambda m: print(m, flush=True))
        print({k: v for k, v in summary.items() if k != "left_out"})
    else:
        out = args.out or (f"state/equations/arxiv-{args.renderer}-v1" if args.source else ROOTS[args.renderer])
        failed = [x for x in build.build(out, args.split, args.count, args.renderer, args.jobs,
                                         source=build.FULL if args.full else args.source) if x["error"]]
        return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
