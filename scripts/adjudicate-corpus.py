#!/usr/bin/env python3
"""Ask the vision model what the corpus's doubtful scan regions are, and store the answers as a run.

usage: python3 scripts/adjudicate-corpus.py OUT [--limit N] [--reasons low-body,abandon,lines-only,overlap]
       (on the host: it talks to Ollama)

Chooses and draws the regions in the development container (layoutbench/doubtful.py), asks the local Ollama
labeller about each (answers cached next to the crops in OUT, so a stopped run resumes), then stores them in
the container as an "adjudicate" run. Regions already stored are not asked again.
"""
import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
adjudicate_bench = __import__("adjudicate-bench")


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("out")
    p.add_argument("--limit", type=int)
    p.add_argument("--reasons", default="low-body,abandon,lines-only,overlap")
    a = p.parse_args()
    out = Path(a.out).resolve()
    inside = f"/workspace/{out.relative_to(ROOT)}"
    limit = ["--limit", str(a.limit)] if a.limit else []
    adjudicate_bench.container("python3", "-m", "layoutbench.doubtful", "crops", inside, "--reasons", a.reasons, *limit)
    for crop in sorted(out.glob("*.png")):
        answer = crop.with_suffix(".answer.json")
        if not answer.exists():
            t = time.monotonic()
            answer.write_text(adjudicate_bench.ask(crop))
            print(f"{crop.stem} {time.monotonic() - t:.0f}s {answer.read_text().strip()}", file=sys.stderr, flush=True)
    adjudicate_bench.container("python3", "-m", "layoutbench.doubtful", "store", inside)


if __name__ == "__main__":
    main()
