#!/usr/bin/env python3
"""Train and score the lean line recognizer (see docs/architecture.md#line-recognizer).

usage: DEV_GPU=1 scripts/dev.sh run /opt/doclayout-yolo/bin/python scripts/line-ocr.py COMMAND ...
  train [--data DIR] [--out DIR] [--steps N] [--until TIME] [--workers N] [--gpu-mib MIB] [--budget PIXELS]
        [--eval-every N] [--eval-lines N] [--init FILE] [--stop-at STEP]
                    train from random initialization, or resume OUT/last.pt; stops at N steps or TIME
                    (ISO 8601 with its UTC offset), or for now at STEP; a new run may start from the weights of
                    another's checkpoint FILE
  score [--data DIR] [--model FILE] [--split NAME] [--lines N] [--tesseract] [--cpu]
                    character and word error rates per damage profile, and Tesseract's on the same crops
  read-pages [--model FILE] --manifest FILE
                    read scanned pages for the typesetter: per JSON line {image, regions}, the lines found in
                    each text region and their text (lineocr/pageread.py)
  region-lines [--model FILE] --manifest FILE --crops DIR
                    per JSON line {image, regions: [{id, box}]}, each region's lines on its own, their crops
                    written to DIR and read (lineocr/regionlines.py), for lining up the teacher's paragraphs
  bench [--model FILE] SCAN_DIR...
                    read the layout benchmark's scanned pages (lines found in DocLayout-YOLO's regions, and
                    the true lines) and score them beside Tesseract and PaddleOCR, as layoutbench.textscore

DIR defaults to state/lines/v1 and OUT to state/models/lineocr/run1.
"""
import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lineocr import train as trainer  # noqa: E402

DATA, OUT = "state/lines/v1", "state/models/lineocr/run1"


def when(text):
    """An ISO 8601 time with its UTC offset, as a time.time() value."""
    t = datetime.fromisoformat(text)
    if t.tzinfo is None:
        raise argparse.ArgumentTypeError("give the UTC offset, e.g. 2026-11-19T21:30-05:00")
    return t.timestamp()


def main(argv):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = p.add_subparsers(dest="command", required=True)
    t = sub.add_parser("train")
    t.add_argument("--data", default=DATA)
    t.add_argument("--out", default=OUT)
    t.add_argument("--until", type=when)
    t.add_argument("--init")
    t.add_argument("--stop-at", type=int)
    for k, v in trainer.DEFAULTS.items():
        t.add_argument("--" + k.replace("_", "-"), type=type(v), default=v)
    s = sub.add_parser("score")
    s.add_argument("--data", default=DATA)
    s.add_argument("--model", default=OUT + "/best.pt")
    s.add_argument("--split", default="test")
    s.add_argument("--lines", type=int, default=1500)
    s.add_argument("--tesseract", action="store_true")
    s.add_argument("--cpu", action="store_true")
    r = sub.add_parser("read-pages")
    r.add_argument("--model", default=OUT + "/best.pt")
    r.add_argument("--manifest", required=True)
    g = sub.add_parser("region-lines")
    g.add_argument("--model", default=OUT + "/best.pt")
    g.add_argument("--manifest", required=True)
    g.add_argument("--crops", required=True)
    b = sub.add_parser("bench")
    b.add_argument("--model", default=OUT + "/best.pt")
    b.add_argument("dirs", nargs="+")
    a = p.parse_args(argv)
    if a.command == "train":
        cfg = {k: getattr(a, k) for k in trainer.DEFAULTS}
        trainer.train(a.data, a.out, cfg, until=a.until, init=a.init, stop_at=a.stop_at, say=lambda m: print(m, flush=True))
    elif a.command == "read-pages":
        from lineocr import pageread, score
        model, charset, _ = score.load(a.model)
        for out in pageread.read_manifest(model, charset, open(a.manifest)):
            print(out, flush=True)
    elif a.command == "region-lines":
        from lineocr import regionlines, score
        model, charset, _ = score.load(a.model)
        for out in regionlines.read_manifest(model, charset, open(a.manifest), a.crops):
            print(out, flush=True)
    elif a.command == "bench":
        from lineocr import bench, score
        model, charset, state = score.load(a.model)
        print(f"model {a.model}, step {state['step']}")
        for d, rows in bench.bench(model, charset, a.dirs).items():
            for k, (w, e, c, n) in rows.items():
                print(f"{d:6s} {k:17s} words {w:.1%} extra {e:.1%} chars {c:.1%} ({n} pages)")
    else:
        from lineocr import score
        print(json.dumps(score.score(a.data, a.model, a.split, a.lines, a.tesseract, a.cpu), indent=1))


if __name__ == "__main__":
    main(sys.argv[1:])
