#!/usr/bin/env python3
"""Score layout tools on page images that carry ground truth (from scripts/synth-scan.py).

usage: scripts/dev.sh run python3 scripts/layout-baseline.py DIR... [--tools tesseract] [--jobs 6]

For each DIR (one degradation profile) and tool, saves DIR/<tool>/page-NNN.json and prints the score of
each box granularity per page and pooled. See layoutbench/scoring.py for the measures.
"""
import argparse
import json
import sys
import time
from multiprocessing import Pool
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from layoutbench.scoring import score, total  # noqa: E402
from layoutbench.truth import Line  # noqa: E402
from layoutbench.tools import doclayout, tesseract, unpaper  # noqa: E402


def cleaned(tool, noise):
    """Run tool on a copy of the page cleaned by unpaper (coordinates unchanged)."""
    def run(image):
        out = image.parent / f"unpaper{noise}" / f"{image.stem}.pgm"
        out.parent.mkdir(exist_ok=True)
        if not out.exists():
            unpaper.clean(image, out, noise)
        return tool(out)
    return run


TOOLS = {"tesseract": tesseract.run, "unpaper4+tesseract": cleaned(tesseract.run, 4),
         "unpaper30+tesseract": cleaned(tesseract.run, 30),
         "doclayout-yolo": doclayout.run, "unpaper30+doclayout-yolo": cleaned(doclayout.run, 30)}


def run_one(job):
    tool, image = job
    out = image.parent / tool / f"{image.stem}.json"
    if not out.exists():
        t = time.monotonic()
        boxes = TOOLS[tool](image)
        out.parent.mkdir(exist_ok=True)
        out.write_text(json.dumps({"seconds": round(time.monotonic() - t, 2), "boxes": boxes}))
    return tool, image, json.loads(out.read_text())


def truth(image):
    meta = json.loads(image.with_suffix(".truth.json").read_text())
    return [Line(l["box"], l["block"]) for l in meta["lines"]]


def report(results):
    by = {}
    for tool, image, res in results:
        for gran, boxes in res["boxes"].items():
            if gran.startswith("_"):  # labelled detail kept for fusion, not scored on its own
                continue
            by.setdefault((image.parent.name, tool, gran), []).append((image.stem, score(boxes, truth(image)),
                                                                      res["seconds"]))
    for (profile, tool, gran), rows in sorted(by.items()):
        print(f"== {profile} {tool} {gran}")
        for stem, s, secs in sorted(rows):
            print(f"   {stem} {secs:5.1f}s {s}")
        print(f"   TOTAL        {total([s for _, s, _ in rows])}", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("dirs", nargs="+")
    ap.add_argument("--tools", default="tesseract")
    ap.add_argument("--jobs", type=int, default=6)
    args = ap.parse_args()
    jobs = [(tool, img) for d in args.dirs for img in sorted(Path(d).glob("page-*.png"))
            for tool in args.tools.split(",")]
    with Pool(args.jobs) as pool:
        report(pool.map(run_one, jobs))


if __name__ == "__main__":
    main()
