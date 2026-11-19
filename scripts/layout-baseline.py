#!/usr/bin/env python3
"""Score layout tools on page images that carry ground truth (from scripts/synth-scan.py).

usage: scripts/dev.sh run python3 scripts/layout-baseline.py DIR... [--tools tesseract] [--jobs 6]

For each DIR (one degradation profile) and tool, saves DIR/<tool>/page-NNN.json and prints the score of
each box granularity per page and pooled. See layoutbench/scoring.py for the measures.
"""
import argparse
from collections import Counter
import json
import sys
import time
from multiprocessing import Pool
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from layoutbench.scoring import score, total  # noqa: E402
from layoutbench.truth import Line  # noqa: E402
from layoutbench import fusion, labels  # noqa: E402
from layoutbench.tools import despeckle, doclayout, paddle_pages, tesseract, unpaper  # noqa: E402


def cleaned(tool, noise, cleaner=unpaper, name="unpaper"):
    """Run tool on a copy of the page cleaned of specks (coordinates unchanged)."""
    def run(image):
        out = image.parent / f"{name}{noise}" / f"{image.stem}.pgm"
        out.parent.mkdir(exist_ok=True)
        if not out.exists():
            cleaner.clean(image, out, noise)
        return tool(out)
    return run


def fused(image):
    """DocLayout-YOLO regions fused with unpaper30+Tesseract lines (layoutbench/fusion.py)."""
    regions = run_one(("doclayout-yolo", image))[2]["boxes"]["_regions"]
    lines = run_one(("unpaper30+tesseract", image))[2]["boxes"]["line"]
    out = fusion.fuse([(r["label"], r["conf"], r["box"]) for r in regions], lines)
    return {"region": [r.box for r in out], "confirmed": [r.box for r in out if "lines-only" not in r.flags],
            "_regions": [{"label": r.label, "conf": r.conf, "box": r.box, "flags": r.flags} for r in out]}


TOOLS = {"tesseract": tesseract.run, "unpaper4+tesseract": cleaned(tesseract.run, 4),
         "unpaper30+tesseract": cleaned(tesseract.run, 30),
         "despeckle30+tesseract": cleaned(tesseract.run, 30, despeckle, "despeckle"),
         "doclayout-yolo": doclayout.run, "unpaper30+doclayout-yolo": cleaned(doclayout.run, 30),
         "fusion": fused}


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


def label_report(results):
    """Pooled label accuracy against layoutbench/labels for tools that return labelled _regions."""
    by = {}
    for tool, image, res in results:
        meta = json.loads(image.with_suffix(".truth.json").read_text())
        classes = labels.load(meta["pdf"], meta["page"])
        if classes is None or "_regions" not in res["boxes"]:
            continue
        by.setdefault((image.parent.name, tool), Counter()).update(
            labels.score(res["boxes"]["_regions"], truth(image), classes))
    for (profile, tool), pairs in sorted(by.items()):
        strict, coarse = labels.accuracy(pairs)
        wrong = ", ".join(f"{t}→{p} {n}" for (t, p), n in pairs.most_common() if t != p)
        print(f"== labels {profile} {tool}: strict {strict:.0%} coarse {coarse:.0%} of {sum(pairs.values())} lines"
              f" | {wrong}")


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
    for tool in set(args.tools.split(",")) & set(paddle_pages.TOOLS):  # one GPU worker per tool, before the pool
        paddle_pages.prepare(tool, [img for t, img in jobs if t == tool])
    with Pool(args.jobs) as pool:
        results = pool.map(run_one, jobs)
    report(results)
    label_report(results)


if __name__ == "__main__":
    main()
