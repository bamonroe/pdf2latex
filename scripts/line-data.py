#!/usr/bin/env python3
"""Line-recognition training data from the corpus's born-digital pages (see docs/architecture.md#line-data).

usage: scripts/dev.sh run python3 scripts/line-data.py COMMAND ...
  build [--out DIR] [--jobs N] [--limit DOCUMENTS] [--documents ID,...]
                    crops and labels for every document not yet built (resumable by document)
  clean [--from DIR] [--to DIR]
                    a copy of the data with the labels its PDFs give wrong put right or left out
                    (linedata/labels.py; unchanged documents are hard links)
  summary [--out DIR]
                    lines kept and dropped, by reason and split, from DIR/index.jsonl

DIR defaults to state/lines/v1, clean's --to to state/lines/v1-clean. Needs the corpus database's classify and works stages.
"""
import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from corpus import db  # noqa: E402
from linedata import labels  # noqa: E402
from linedata.build import build  # noqa: E402

OUT = "state/lines/v1"


def summary(out):
    """Latest summary per document (a rebuilt document appears again in the index)."""
    latest = {}
    for line in open(Path(out) / "index.jsonl"):
        s = json.loads(line)
        latest[s["document"]] = s
    by_split, errors, failed = defaultdict(Counter), 0, 0
    for s in latest.values():
        by_split[s["split"]].update(s["lines"])
        by_split[s["split"]]["documents"] += 1
        errors += bool(s["error"])
        failed += len(s["failed_pages"])
    for name, c in sorted(by_split.items()):
        print(name, " ".join(f"{k}={v}" for k, v in sorted(c.items())))
    print(f"{len(latest)} documents, {errors} with errors, {failed} pages failed the text-layer check")


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="command", required=True)
    b = sub.add_parser("build")
    b.add_argument("--out", default=OUT)
    b.add_argument("--jobs", type=int, default=8)
    b.add_argument("--limit", type=int, help="at most this many documents")
    b.add_argument("--documents", type=lambda v: {int(i) for i in v.split(",")}, help="only these document ids")
    sub.add_parser("summary").add_argument("--out", default=OUT)
    c = sub.add_parser("clean")
    c.add_argument("--from", dest="root", default=OUT)
    c.add_argument("--to", default=OUT + "-clean")
    c.add_argument("--jobs", type=int, default=8)
    args = ap.parse_args()
    if args.command == "clean":
        for name, counts in labels.clean(args.root, args.to, args.jobs).items():
            print(name, " ".join(f"{k}={v}" for k, v in sorted(counts.items())))
        return None
    if args.command == "summary":
        return summary(args.out)

    def progress(done, total, s):
        kept = sum(v for k, v in s["lines"].items() if k.startswith("kept"))
        print(f"{done}/{total} documents; {s['document']}: {kept} lines, {s['seconds']} s"
              + (f", error {s['error']}" if s["error"] else ""), file=sys.stderr, flush=True)
    print(f"built {build(db.connect(), args.out, args.jobs, args.limit, progress, args.documents)} documents")


if __name__ == "__main__":
    main()
