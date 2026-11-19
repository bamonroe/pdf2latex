#!/usr/bin/env python3
"""The corpus database: register the PDF library, classify its pages, and report what is known.

usage: scripts/dev.sh run python3 scripts/corpus.py COMMAND ...
  scan [DIR] [--jobs N]          register new or changed PDFs under DIR (default data/), flag missing ones
  classify [--jobs N] [--limit N] [--retry-failed]
                                 classify pages of documents not yet classified (resumable)
  status                         counts by kind and stage
  show QUERY                     a document by id, SHA-256 prefix, or text in its path or title
  sql QUERY                      run a read-only SQL query and print the rows
  backup FILE                    write a consistent copy of the database

The database is state/corpus.sqlite (override with PDF2LATEX_DB). See docs/architecture.md#corpus-database.
"""
import argparse
import sqlite3
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from corpus import db, report  # noqa: E402
from corpus.classify import classify  # noqa: E402
from corpus.ingest import scan  # noqa: E402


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
    sub.add_parser("status")
    sub.add_parser("show").add_argument("query")
    sub.add_parser("sql").add_argument("query")
    sub.add_parser("backup").add_argument("file")
    return ap


def sql(query):
    ro = sqlite3.connect(f"file:{db.path()}?mode=ro", uri=True)
    cur = ro.execute(query)
    print("\t".join(c[0] for c in cur.description or []))
    for row in cur:
        print("\t".join("" if v is None else str(v) for v in row))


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
    elif args.command == "status":
        report.status(con)
    elif args.command == "show":
        report.show(con, args.query)
    elif args.command == "backup":
        db.backup(con, args.file)
        print(f"backed up to {args.file}")


if __name__ == "__main__":
    main()
