#!/usr/bin/env python3
"""Classify every page of every PDF as born digital or scanned, from the PDF's own structure.

usage: scripts/dev.sh run python3 scripts/page-kind.py PDF_OR_DIR... --out FILE.jsonl [--jobs N]

Writes one JSON line per document with per-page signals and a kind for each page, then prints a
corpus summary. scripts/corpus.py classify stores the same results in the corpus database. See
docs/architecture.md#page-kinds for the rules.
"""
import argparse
import json
import sys
from collections import Counter
from multiprocessing import Pool
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from corpus.pagekind import classify, doc_kind  # noqa: E402

def pdfs(paths):
    for p in map(Path, paths):
        yield from sorted(p.rglob("*.pdf")) if p.is_dir() else [p]


def summarise(records):
    pages = Counter(p["kind"] for r in records for p in r.get("pages", []))
    docs = Counter(doc_kind(r) for r in records)
    covers = sum(1 for r in records if doc_kind(r) == "scanned" and r["pages"]
                 and r["pages"][0]["kind"] not in ("scan", "scan-ocr"))
    print(f"documents: {dict(docs)}  (scanned with a digital first page: {covers})")
    print(f"pages: {dict(pages)}")


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("paths", nargs="+")
    ap.add_argument("--out", required=True)
    ap.add_argument("--jobs", type=int, default=8)
    args = ap.parse_args()
    records = []
    with Pool(args.jobs) as pool, open(args.out, "w") as out:
        for i, record in enumerate(pool.imap_unordered(classify, pdfs(args.paths)), 1):
            records.append(record)
            out.write(json.dumps(record) + "\n")
            if i % 100 == 0:
                print(f"{i} documents", file=sys.stderr, flush=True)
    summarise(records)


if __name__ == "__main__":
    main()
