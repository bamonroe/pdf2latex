#!/usr/bin/env python3
"""Make review sets for the owner's review desk (reviewdesk/, http://review.bam) and read their notes.

usage: scripts/dev.sh run python3 scripts/review.py COMMAND ...
  equations SAMPLE_DIR [--name NAME] [--all]
                    a set of the equation reader's readings on a typeset sample (scripts/typeset.py sample
                    --equations --out SAMPLE_DIR): each formula as the paper has it and as we set it, with the
                    LaTeX to correct; the flagged readings, or with --all every one (flagged first)
  versus OLD_DIR NEW_DIR [--name NAME]
                    two typeset samples of the same pages read by different equation readers: each formula
                    whose LaTeX differs, as the paper has it and as each sets it, to say which reader is right
  recreated SAMPLE_DIR [--name NAME]
                    whole pages of a typeset sample (scripts/typeset.py sample --out SAMPLE_DIR): each as the
                    paper has it, as we set it and both overlaid, with our LaTeX; lowest ink overlap first
  pages ROOT [--name NAME] [--split S] [--count N]
                    a set of N detector-cut training crops of a page set (scripts/equations.py pages), each
                    beside its label drawn, to check the boxes were matched to the right displays
  models SET --model NAME=CHECKPOINT ... [--name NAME] [--cpu] [--only ID ...]
                    a set of a scanned test set (eqbench/sets/SET.jsonl) read by each model, oldest first: the
                    crop, the true LaTeX and every model's reading, drawn, misread equations first (--only: just
                    those entries); run in /opt/doclayout-yolo's Python, which has torch
  list              the sets and how many items of each are judged
  notes NAME        what the owner said on a set: verdict and tag counts, then each judged item

Sets live in state/review/NAME/; the desk writes the owner's notes to state/review/NAME/notes.json.
"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from reviews import sets  # noqa: E402


def listing():
    """One line per set: name, judged of total, title."""
    for path in sorted(sets.SETS.glob("*/items.json")):
        body = json.loads(path.read_text())
        name = path.parent.name
        print(f"{name}: {len(sets.notes(name))} of {len(body['items'])} judged - {body['title']}")


def main(argv):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = p.add_subparsers(dest="command", required=True)
    e = sub.add_parser("equations")
    e.add_argument("sample_dir")
    e.add_argument("--name")
    e.add_argument("--all", action="store_true")
    v = sub.add_parser("versus")
    v.add_argument("old_dir")
    v.add_argument("new_dir")
    v.add_argument("--name")
    r = sub.add_parser("recreated")
    r.add_argument("sample_dir")
    r.add_argument("--name")
    g = sub.add_parser("pages")
    g.add_argument("root")
    g.add_argument("--name")
    g.add_argument("--split", default="val")
    g.add_argument("--count", type=int, default=60)
    m = sub.add_parser("models")
    m.add_argument("set")
    m.add_argument("--model", action="append", required=True, help="NAME=CHECKPOINT, oldest first")
    m.add_argument("--name")
    m.add_argument("--cpu", action="store_true")
    m.add_argument("--only", nargs="+", help="just these entry ids of the set")
    sub.add_parser("list")
    n = sub.add_parser("notes")
    n.add_argument("name")
    args = p.parse_args(argv)
    if args.command == "equations":
        from reviews import equations
        name = args.name or Path(args.sample_dir).name + ("-all" if args.all else "")
        print(equations.build(name, args.sample_dir, args.all))
    elif args.command == "versus":
        from reviews import versus
        print(versus.build(args.name or f"{Path(args.new_dir).name}-vs-{Path(args.old_dir).name}",
                           args.old_dir, args.new_dir))
    elif args.command == "recreated":
        from reviews import recreated
        print(recreated.build(args.name or Path(args.sample_dir).name + "-pages", args.sample_dir))
    elif args.command == "pages":
        from reviews import pagecrops
        print(pagecrops.build(args.name or Path(args.root).name + "-labels", args.root, args.split, args.count))
    elif args.command == "models":
        from reviews import readers
        path = Path(args.set) if args.set.endswith(".jsonl") else ROOT / "eqbench/sets" / f"{args.set}.jsonl"
        models = dict(m.split("=", 1) for m in args.model)
        readings, crops = readers.read(path, models, args.cpu)
        print(readers.build(args.name or f"{path.stem}-models", path, readings, crops, only=args.only))
    elif args.command == "list":
        listing()
    else:
        print("\n".join(sets.summary(args.name)))


if __name__ == "__main__":
    main(sys.argv[1:])
