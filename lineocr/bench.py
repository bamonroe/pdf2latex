"""The line recognizer on the layout benchmark's scanned pages, scored as layoutbench.textscore scores the
other tools (words and characters of the page's own text recovered in order).

Two readings per page:
  found   lines found by lineocr.pagelines in DocLayout-YOLO's regions (the pipeline as it would run)
  truth   the page's true line boxes (the born-digital text layer's, on the page straightened by its known
          tilt), so the recognizer is scored apart from line finding
Tesseract and the PaddleOCR tools are scored on the same pages beside them, from their cached output.
"""
import json
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from layoutbench import textscore
from layoutbench.degrade import PROFILES
from layoutbench.truth import page_lines
from linedata.crop import PAD_X, PAD_Y
from lineocr import data, pagelines


@torch.no_grad()
def read(model, charset, page, boxes, budget=20000):
    """The text of each pixel box of page, in the boxes' order."""
    items = []
    for i, b in enumerate(boxes):
        x = data.prepare(page.crop(b))
        if x.shape[1] // data.STRIDE >= 1:
            items.append((i, x[:, :data.MAX_WIDTH * 2], [], ""))
    out = [""] * len(boxes)
    for batch in data.batches(items, budget, pool=len(items) or 1):
        images, widths, _, _, _, keys = data.collate(batch)
        logp, frames = model(torch.from_numpy(images), widths)
        for i, row, f in zip(keys, logp.argmax(-1).tolist(), frames.tolist()):
            out[i] = charset.decode(row[:f])
    return out


def truth_boxes(meta, size):
    """The true lines as padded pixel boxes on the page straightened by its known tilt, in text-layer order."""
    _, _, lines = page_lines(meta["pdf"], meta["page"])
    w, h = size
    out = []
    for line in lines:
        x0, y0, x1, y1 = (line.box[0] * w / 1000, line.box[1] * h / 1000, line.box[2] * w / 1000, line.box[3] * h / 1000)
        pad = y1 - y0
        out.append((max(0, int(x0 - PAD_X * pad)), max(0, int(y0 - PAD_Y * pad)),
                    min(w, int(x1 + PAD_X * pad + 1)), min(h, int(y1 + PAD_Y * pad + 1))))
    return out


def regions(image):
    f = image.parent / "doclayout-yolo" / f"{image.stem}.json"
    return [(r["label"], r["box"]) for r in json.loads(f.read_text())["boxes"]["_regions"]]


def page(model, charset, image):
    """{reading: (words, extra, chars)} for one benchmark page, and what the line finder saw."""
    meta = json.loads(image.with_suffix(".truth.json").read_text())
    ref = textscore.truth(meta)
    img = Image.open(image).convert("L")
    t = time.time()
    straight, angle, found = pagelines.find(img, regions(image))
    got = {"found": "\n".join(read(model, charset, straight, found))}
    seconds = time.time() - t
    known = PROFILES[meta["profile"]].tilt
    exact = pagelines.straighten(img, known)
    got["truth"] = "\n".join(read(model, charset, exact, truth_boxes(meta, exact.size)))
    got["tesseract"] = textscore.tesseract(image)
    for tool in textscore.PADDLE:
        text = textscore.paddle(image, tool)
        if text is not None:
            got[tool] = text
    info = {"tilt": known, "found_tilt": angle, "lines": len(found), "true_lines": len(meta["lines"]),
            "seconds": round(seconds, 1)}
    return {k: textscore.score(ref, v) for k, v in got.items()}, info, got["found"]


def bench(model, charset, dirs, say=print):
    """{scan dir: {reading: mean (words, extra, chars)}}; prints a line per page and reading."""
    out = {}
    for d in map(Path, dirs):
        rows = {}
        for image in sorted(d.glob("page-*.png")):
            scores, info, _ = page(model, charset, image)
            say(f"{d.name} {image.stem} " + json.dumps(info))
            for k, v in scores.items():
                rows.setdefault(k, []).append(v)
        out[d.name] = {k: [round(float(np.mean(col)), 4) for col in zip(*v)] + [len(v)] for k, v in rows.items()}
    return out
