#!/usr/bin/env python3
"""The corpus database: register the PDF library, classify its pages, and report what is known.

usage: scripts/dev.sh run python3 scripts/corpus.py COMMAND ...
  scan [DIR] [--jobs N]          register new or changed PDFs under DIR (default data/), flag missing ones
  classify [--jobs N] [--limit N] [--retry-failed]
                                 classify pages of documents not yet classified (resumable)
  layout [--tool doclayout-yolo|tesseract|pdftotext|paddle-vl] [--device cuda|cpu] [--jobs N] [--limit PAGES]
         [--retry-failed] [--after TIME] [--until TIME] [--pages FILE]
                                 layout regions for every page the tool applies to, not yet done (resumable);
                                 TIME is ISO 8601 with its UTC offset, e.g. 2026-11-19T22:00-05:00; FILE lists
                                 "DOCUMENT PAGE" per line, to run just those pages, of any kind
  fuse [--limit PAGES] [--retry-failed]
                                 fuse DocLayout-YOLO regions with text lines on pages whose layout runs are done
  works                          regroup documents into works (versions of one paper) and summarise
  status                         counts by kind and stage
  show QUERY                     a document by id, SHA-256 prefix, or text in its path or title
  sql QUERY                      run a read-only SQL query and print the rows
  backup FILE                    write a consistent copy of the database
  last-run                       the newest run's id (a queue job notes it before its layout run)
  export --after RUN FILE        write the runs after RUN, their stage rows and regions, as JSON lines
  import FILE                    add an export's runs, stage rows and regions to this database

The database is state/corpus.sqlite (override with PDF2LATEX_DB). See docs/architecture.md#corpus-database.
"""
import argparse
import sqlite3
import sys
import time
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from corpus import db, report, transfer, works  # noqa: E402
from corpus.classify import classify  # noqa: E402
from corpus.ingest import scan  # noqa: E402
from corpus.fuse import fuse  # noqa: E402
from corpus.layout import layout  # noqa: E402
from corpus.layout_tools import TOOLS  # noqa: E402


def page_list(path):
    """{(document, page)} from a file of "DOCUMENT PAGE" lines."""
    return {tuple(int(v) for v in line.split()[:2]) for line in Path(path).read_text().splitlines() if line.strip()}


def parser():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="command", required=True)
    s = sub.add_parser("scan")
    s.add_argument("dir", nargs="?", default="data")
    s.add_argument("--jobs", type=int, default=8)
    c = sub.add_parser("classify")
    c.add_argument("--jobs", type=int, default=8)
    c.add_argument("--limit", type=int)
    c.add_argument("--retry-failed", action="store_true")
    lay = sub.add_parser("layout")
    lay.add_argument("--tool", default="doclayout-yolo", choices=sorted(TOOLS))
    lay.add_argument("--device", default="cuda", help="doclayout-yolo only")
    lay.add_argument("--jobs", type=int, default=8, help="processes rendering pages or running CPU tools")
    lay.add_argument("--limit", type=int, help="at most this many pages")
    lay.add_argument("--retry-failed", action="store_true")
    lay.add_argument("--after", type=when, help="wait until this time before starting")
    lay.add_argument("--until", type=when, help="start no new pages after this time")
    lay.add_argument("--pages", type=page_list, help='file of "DOCUMENT PAGE" lines: only these pages, of any kind')
    fu = sub.add_parser("fuse")
    fu.add_argument("--limit", type=int, help="at most this many pages")
    fu.add_argument("--retry-failed", action="store_true")
    sub.add_parser("works")
    sub.add_parser("status")
    sub.add_parser("show").add_argument("query")
    sub.add_parser("sql").add_argument("query")
    sub.add_parser("backup").add_argument("file")
    sub.add_parser("last-run")
    ex = sub.add_parser("export")
    ex.add_argument("--after", type=int, required=True)
    ex.add_argument("file")
    sub.add_parser("import").add_argument("file")
    return ap


def when(text):
    """An ISO 8601 time with its UTC offset, as a time.time() value."""
    t = datetime.fromisoformat(text)
    if t.tzinfo is None:
        raise argparse.ArgumentTypeError("give the UTC offset, e.g. 2026-11-19T22:00-05:00")
    return t.timestamp()


def sql(query):
    ro = sqlite3.connect(f"file:{db.path()}?mode=ro", uri=True)
    cur = ro.execute(query)
    print("\t".join(c[0] for c in cur.description or []))
    for row in cur:
        print("\t".join("" if v is None else str(v) for v in row))


def layout_progress(done, total, seconds):
    if done and (done % 200 < 8 or done == total):
        eta = (total - done) * seconds / done / 3600
        print(f"{done}/{total} pages, {done / seconds:.1f} pages/s, {eta:.1f} h left", file=sys.stderr, flush=True)


def main():
    args = parser().parse_args()
    if args.command == "sql":
        return sql(args.query)
    con = db.connect()
    if args.command == "scan":
        seen, changed, gone = scan(con, args.dir, args.jobs)
        print(f"{seen} PDFs found, {changed} new or changed, {gone} no longer present")
    elif args.command == "classify":
        progress = lambda d, n: print(f"{d}/{n} documents", file=sys.stderr, flush=True)  # noqa: E731
        print(f"classified {classify(con, args.jobs, args.limit, args.retry_failed, progress)} documents")
    elif args.command == "layout":
        if args.after and args.after > time.time():
            print(f"waiting until {datetime.fromtimestamp(args.after).isoformat()}", file=sys.stderr, flush=True)
            time.sleep(args.after - time.time())
        n = layout(con, args.tool, args.device, jobs=args.jobs, limit=args.limit, retry_failed=args.retry_failed,
                   progress=layout_progress, until=args.until, only=args.pages)
        print(f"stored regions for {n} pages")
    elif args.command == "fuse":
        print(f"fused {fuse(con, args.limit, args.retry_failed, layout_progress)} pages")
        report.flags(con)
    elif args.command == "works":
        n, shared = works.build(con)
        print(f"{n} works; {shared} documents share a work with another version")
        report.works(con)
    elif args.command == "status":
        report.status(con)
    elif args.command == "show":
        report.show(con, args.query)
    elif args.command == "backup":
        db.backup(con, args.file)
        print(f"backed up to {args.file}")
    elif args.command == "last-run":
        print(transfer.last_run(con))
    elif args.command == "export":
        print(f"exported {transfer.export(con, args.after, args.file)} runs")
    elif args.command == "import":
        print("imported {} runs, {} stage rows, {} regions".format(*transfer.import_(con, args.file)))


if __name__ == "__main__":
    main()
