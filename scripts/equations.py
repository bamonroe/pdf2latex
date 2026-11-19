#!/usr/bin/env python3
"""Synthetic display equations for the equation reader: random equation trees written as canonical LaTeX and
drawn in several maths fonts (see docs/architecture.md#synthetic-equations).

usage: scripts/dev.sh run python3 scripts/equations.py COMMAND ...
  sample [--count N] [--seed S] [--style NAME] [--out DIR]
                    print N equations' LaTeX from seed S on, and draw them to DIR/<seed>.png
  build [--split train|val] [--count N] [--jobs N] [--out ROOT]
                    write the split's first N equations as 1,000-equation tars under ROOT/<split>/,
                    keeping shards already built; one JSON summary line per shard

DIR defaults to testing/equations, ROOT to state/equations/v1.
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from equations import build  # noqa: E402
from equations.generate import equation  # noqa: E402
from equations.latex import latex  # noqa: E402
from equations.render import STYLES, render  # noqa: E402


def sample(count, seed, style, out):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    seeds = range(seed, seed + count)
    sources = [latex(equation(s)) for s in seeds]
    for s, source, img in zip(seeds, sources, render(sources, style, 11, 300)):
        print(f"{s}\t{source}" + ("" if img else "\t(does not compile)"))
        if img:
            img.save(out / f"{s}.png")


def main(argv):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = p.add_subparsers(dest="command", required=True)
    s = sub.add_parser("sample")
    s.add_argument("--count", type=int, default=10)
    s.add_argument("--seed", type=int, default=0)
    s.add_argument("--style", choices=sorted(STYLES), default="cm")
    s.add_argument("--out", default="testing/equations")
    b = sub.add_parser("build")
    b.add_argument("--split", choices=sorted(build.OFFSETS), default="train")
    b.add_argument("--count", type=int, default=200_000)
    b.add_argument("--jobs", type=int, default=8)
    b.add_argument("--out", default="state/equations/v1")
    args = p.parse_args(argv)
    if args.command == "sample":
        sample(args.count, args.seed, args.style, args.out)
    else:
        failed = [x for x in build.build(args.out, args.split, args.count, args.jobs) if x["error"]]
        return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
