#!/usr/bin/env python3
"""The equation test set: display equations cut from scanned old papers, each with hand-checked LaTeX in
eqbench/sets/<name>.jsonl (see docs/architecture.md#equation-test-set). Never trained on.

usage: scripts/dev.sh run python3 scripts/equation-bench.py COMMAND ...
  detect --document ID --name NAME   cut a corpus document's display equations as the fused layout
                                     found them (isolate_formula boxes) to state/eqbench/NAME/<id>.png
                                     with an index.json, for drafting a new set
  crops --name NAME                  cut a finished set's equations (eqbench/sets/NAME.jsonl) to
                                     state/eqbench/NAME/<id>.png at 300 dpi
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from corpus import db  # noqa: E402
from eqbench import crops  # noqa: E402


def pdf_of(con, document):
    return con.execute("SELECT path FROM files WHERE document_id = ? ORDER BY path LIMIT 1", (document,)).fetchone()[0]


def main(argv):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = p.add_subparsers(dest="command", required=True)
    d = sub.add_parser("detect")
    d.add_argument("--document", type=int, required=True)
    d.add_argument("--name", required=True)
    c = sub.add_parser("crops")
    c.add_argument("--name", required=True)
    args = p.parse_args(argv)
    out = Path("state/eqbench") / args.name
    if args.command == "detect":
        con = db.connect()
        keys = crops.write(con, args.document, pdf_of(con, args.document), out)
    else:
        entries = crops.load(Path("eqbench/sets") / f"{args.name}.jsonl")
        crops.from_set(entries, out)
        keys = [e["id"] for e in entries]
    print(f"{len(keys)} equations: {' '.join(keys)}")


if __name__ == "__main__":
    main(sys.argv[1:])
