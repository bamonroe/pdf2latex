"""Tesseract page layout analysis: block, paragraph and line boxes from its TSV output."""
import csv
import io
import os
import subprocess

LEVELS = {2: "block", 3: "paragraph", 4: "line"}


def run(image, psm=3):
    env = dict(os.environ, OMP_THREAD_LIMIT="1")   # deterministic and parallel-friendly
    out = subprocess.run(["tesseract", str(image), "stdout", "-l", "eng", "--psm", str(psm), "tsv"],
                         capture_output=True, check=True, text=True, env=env).stdout
    return parse(out)


def parse(tsv):
    rows = list(csv.DictReader(io.StringIO(tsv), delimiter="\t", quoting=csv.QUOTE_NONE))
    page = next(r for r in rows if r["level"] == "1")
    w, h = int(page["width"]), int(page["height"])
    boxes = {name: [] for name in LEVELS.values()}
    words = {}
    for r in rows:
        level = int(r["level"])
        if level == 5 and r["text"].strip():
            key = (r["block_num"], r["par_num"], r["line_num"])
            words[key] = words.get(key, 0) + 1
    for r in rows:
        level = int(r["level"])
        if level not in LEVELS:
            continue
        if level == 4 and not words.get((r["block_num"], r["par_num"], r["line_num"])):
            continue  # an empty line: Tesseract found shapes but no word
        x, y, bw, bh = (int(r[k]) for k in ("left", "top", "width", "height"))
        boxes[LEVELS[level]].append([x * 1000 / w, y * 1000 / h, (x + bw) * 1000 / w, (y + bh) * 1000 / h])
    return boxes
