#!/usr/bin/env python3
"""Scanned text lines with their inline maths, from the teacher's paragraph readings (linedata/inline.py).

usage: scripts/dev.sh run python3 scripts/inline-lines.py cases [--pages N] [--seed S] [--name NAME]
  Samples N scanned pages (one a paper at most, then more) whose teacher text holds inline maths, cuts each
  teacher paragraph's lines (lineocr/regionlines.py, on the CPU), lines the teacher's reading up with them and
  writes state/inline/NAME/: crops/, lines.jsonl (every kept line: id, crop (a path in the project), read,
  target, maths) and the
  judge's cases, state/judges/NAME.jsonl: the lines with maths, for `judge-readings.py run --cases NAME`
  (a line with no maths whose reading agrees with the teacher's, AGREE, needs no judge).
usage: python3 scripts/inline-lines.py keep --judge JUDGE [--name NAME] [--out DIR]
  The training set (DIR, default state/equations/NAME, the reader's layout: split/<n>.tar of crop and JSON):
  the maths lines the judge has passed so far and every maths-free line, each as one canonical LaTeX line,
  its text in \text{...} (linedata.inline.as_latex). Lines from papers whose crops are held out of training
  (the teacher sets' validation split, which scripts/judged-bench.py tests on) are the validation split.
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


HELD = ("state/equations/taught-pjm2-v1", "state/equations/taught-books-v1", "state/equations/taught-v3")
SHARDS = 16


def held_out():
    """The documents of the teacher sets' validation splits."""
    from common.shards import samples, shards
    return {meta.get("document") for root in HELD for tar in shards(ROOT / root, "val")
            for _, _, meta in samples(tar)}


def line_size(png):
    """A line crop's font size in points: the crop is framed as the typesetter's scanned lines are
    (typeset.scanned.font_box), its font box BOX_SIZE times the font size, at 300 dpi."""
    import io
    from PIL import Image
    from linedata.crop import PAD_Y
    from lineocr.pagelines import CROP_BOX, FONT_BOX
    from typeset.scanned import BOX_SIZE
    h = Image.open(io.BytesIO(png)).height / (1 + 2 * PAD_Y) * FONT_BOX / CROP_BOX
    return round(h / BOX_SIZE * 72 / 300, 2)


def keep(a):
    import io
    import tarfile
    passed = set((ROOT / "state/judges" / f"{a.name}-passed-{a.judge}.txt").read_text().split())
    held, out = held_out(), ROOT / (a.out or f"state/equations/{a.name}")
    rows = [json.loads(l) for l in (ROOT / "state/inline" / a.name / "lines.jsonl").read_text().splitlines()]
    counts, dst = {}, {}
    for split, n in (("train", SHARDS), ("val", 1)):
        (out / split).mkdir(parents=True, exist_ok=True)
        dst[split] = [tarfile.open(out / split / f"{i}.tar", "w") for i in range(n)]
    for r in rows:
        latex = inline.as_latex(r["target"])
        if latex is None or (r["maths"] and r["id"] not in passed):
            continue
        doc, page = map(int, r["id"].split("-")[:2])
        split = "val" if doc in held else "train"
        png = (ROOT / r["crop"]).read_bytes()
        meta = {"latex": latex, "renderer": "page", "size": line_size(png), "dpi": 300, "document": doc,
                "page": page, "teacher": r["target"], "judge": a.judge if r["maths"] else None}
        tar = dst[split][counts.get(split, 0) % len(dst[split])]
        for name, data in ((f"{r['id']}.png", png),
                           (f"{r['id']}.json", json.dumps(meta).encode())):
            info = tarfile.TarInfo(name)
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))
        counts[split] = counts.get(split, 0) + 1
    for tars in dst.values():
        for t in tars:
            t.close()
    print(f"{out.relative_to(ROOT)}: {counts} of {len(rows)} lines")


def main(argv):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = p.add_subparsers(dest="command", required=True)
    c = sub.add_parser("cases")
    c.add_argument("--pages", type=int, default=200)
    c.add_argument("--seed", type=int, default=1)
    c.add_argument("--name", default="inline-v1")
    k = sub.add_parser("keep")
    k.add_argument("--judge", required=True)
    k.add_argument("--name", default="inline-v1")
    k.add_argument("--out")
    a = p.parse_args(argv)
    (cases if a.command == "cases" else keep)(a)


if __name__ == "__main__":
    main(sys.argv[1:])
