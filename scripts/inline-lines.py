#!/usr/bin/env python3
"""Scanned text lines with their inline maths, from the teacher's paragraph readings (linedata/inline.py).

usage: scripts/dev.sh run python3 scripts/inline-lines.py cases [--pages N] [--seed S] [--name NAME]
  Samples N scanned pages (one a paper at most, then more) whose teacher text holds inline maths, cuts each
  teacher paragraph's lines (lineocr/regionlines.py, on the CPU), lines the teacher's reading up with them and
  writes state/inline/NAME/: crops/, lines.jsonl (every kept line: id, crop (a path in the project), read,
  target, maths) and the
  judge's cases, state/judges/NAME.jsonl: the lines with maths, for `judge-readings.py run --cases NAME`
  (a line with no maths whose reading agrees with the teacher's, AGREE, needs no judge).
"""
import argparse
import json
import random
import subprocess
import sys
from difflib import SequenceMatcher
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from corpus.db import ROOT, connect  # noqa: E402
from eqbench.crops import page_image  # noqa: E402
from linedata import inline  # noqa: E402

PYTHON = "/opt/doclayout-yolo/bin/python"
AGREE = 0.95            # a maths-free line kept unjudged when the recognizer's reading is this like the teacher's
PAGES = """SELECT DISTINCT r.document_id, r.page FROM regions r JOIN runs u ON u.id = r.run_id
           JOIN pages p ON p.document_id = r.document_id AND p.page = r.page
           WHERE u.stage = 'layout:paddle-vl' AND r.label = 'text' AND p.kind IN ('scan', 'scan-ocr')
           AND r.extra LIKE '%$%'"""
BLOCKS = """SELECT r.id, r.x0, r.y0, r.x1, r.y1, r.extra FROM regions r JOIN runs u ON u.id = r.run_id
            WHERE u.stage = 'layout:paddle-vl' AND r.label = 'text' AND r.document_id = ? AND r.page = ?"""


def sample(con, n, seed):
    """n (document, page) pairs, spread over papers: a page from each in turn, in a random order."""
    by_doc = {}
    for doc, page in con.execute(PAGES):
        by_doc.setdefault(doc, []).append(page)
    rng = random.Random(seed)
    docs = sorted(by_doc)
    rng.shuffle(docs)
    for pages in by_doc.values():
        rng.shuffle(pages)
    out, depth = [], 0
    while len(out) < n and any(len(p) > depth for p in by_doc.values()):
        out += [(d, by_doc[d][depth]) for d in docs if len(by_doc[d]) > depth][:n - len(out)]
        depth += 1
    return out


def manifest(con, picks, out):
    """Render the pages and write the region-lines manifest; {block id: teacher text}."""
    pages = out / "pages"
    pages.mkdir(parents=True, exist_ok=True)
    teacher, rows = {}, []
    for doc, page in picks:
        pdf = con.execute("SELECT path FROM files WHERE document_id = ? AND NOT missing", (doc,)).fetchone()
        if not pdf:
            continue
        img = pages / f"{doc}-{page}.png"
        if not img.exists():
            page_image(ROOT / pdf[0], page).save(img)
        regions = []
        for rid, x0, y0, x1, y1, extra in con.execute(BLOCKS, (doc, page)):
            text = json.loads(extra or "{}").get("content") or ""
            if text.strip():
                key = f"{doc}-{page}-{rid}"
                teacher[key] = text
                regions.append({"id": key, "box": [x0, y0, x1, y1]})
        rows.append(json.dumps({"image": str(img), "regions": regions}))
    (out / "manifest.jsonl").write_text("\n".join(rows) + "\n")
    return teacher


def lines(out):
    """The recognizer's lines of every region (scripts/line-ocr.py region-lines), cached in regions.jsonl."""
    got = out / "regions.jsonl"
    if not got.exists():
        with open(got, "w") as f:
            subprocess.run([PYTHON, str(ROOT / "scripts/line-ocr.py"), "region-lines", "--manifest",
                            str(out / "manifest.jsonl"), "--crops", str(out / "crops")],
                           stdout=f, check=True, env={"PYTHONPATH": str(ROOT), "OMP_NUM_THREADS": "8",
                                                      "PATH": "/usr/bin:/bin"})
    return [json.loads(l) for l in got.read_text().splitlines() if l.strip()]


def kept(teacher, regions):
    """[{id, crop, read, target, maths}]: every line kept, the maths-free ones only where both readings agree."""
    out = []
    for r in regions:
        got = inline.split(teacher[r["id"]], [x["text"] for x in r["lines"]]) or []
        for k, (x, g) in enumerate(zip(r["lines"], got)):
            if not g:
                continue
            maths = "$" in g[1]
            if maths or SequenceMatcher(None, g[0], g[1], autojunk=False).ratio() >= AGREE:
                out.append({"id": f"{r['id']}-{k}", "crop": str(Path(x["crop"]).relative_to(ROOT)), "read": g[0], "target": g[1],
                            "maths": maths})
    return out


def cases(a):
    con = connect()
    out = ROOT / "state/inline" / a.name
    picks = sample(con, a.pages, a.seed)
    teacher = manifest(con, picks, out)
    rows = kept(teacher, lines(out))
    (out / "lines.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
    judged = [{"id": f"{a.name}/{r['id']}", "set": a.name, "image": r["crop"], "latex": r["target"],
               "kind": "line", "owner": None, "note": ""} for r in rows if r["maths"]]
    (ROOT / "state/judges" / f"{a.name}.jsonl").write_text("".join(json.dumps(c, ensure_ascii=False) + "\n"
                                                                  for c in judged))
    print(f"{len(picks)} pages, {len(teacher)} paragraphs: {len(rows)} lines kept, {len(judged)} with maths "
          f"to judge (state/judges/{a.name}.jsonl)")


def main(argv):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = p.add_subparsers(dest="command", required=True)
    c = sub.add_parser("cases")
    c.add_argument("--pages", type=int, default=200)
    c.add_argument("--seed", type=int, default=1)
    c.add_argument("--name", default="inline-v1")
    a = p.parse_args(argv)
    cases(a)


if __name__ == "__main__":
    main(sys.argv[1:])
