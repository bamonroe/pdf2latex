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
usage: scripts/dev.sh run python3 scripts/inline-lines.py test --judge JUDGE [--fixer FIXER] [--name NAME]
  The held-out test (linedata/linetest.py) from lines cut with `cases --held`: state/inline/NAME/test.jsonl, the
  maths lines the judge passed, those it passed as FIXER corrected them, and the maths-free lines.
usage: scripts/dev.sh run python3 scripts/inline-lines.py compare RUN [RUN] [--maths] [--typeset] [--name NAME]
  Score each reader's readings of the test (read on the GPU queue first: scripts/queue-lines.py), the second against the first with 95% intervals;
  with --typeset, the lines as the typesetter sets them (typeset.scanmaths.trusted, else the recognizer's text).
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
from linedata import held, inline, linereadings, linetest  # noqa: E402

PYTHON = "/opt/doclayout-yolo/bin/python"
AGREE = 0.95            # a maths-free line kept unjudged when the recognizer's reading is this like the teacher's
PAGES = """SELECT DISTINCT r.document_id, r.page FROM regions r JOIN runs u ON u.id = r.run_id
           JOIN pages p ON p.document_id = r.document_id AND p.page = r.page
           WHERE u.stage = 'layout:paddle-vl' AND r.label = 'text' AND p.kind IN ('scan', 'scan-ocr')
           AND r.extra LIKE '%$%'"""
BLOCKS = """SELECT r.id, r.x0, r.y0, r.x1, r.y1, r.extra FROM regions r JOIN runs u ON u.id = r.run_id
            WHERE u.stage = 'layout:paddle-vl' AND r.label = 'text' AND r.document_id = ? AND r.page = ?"""


def sample(con, n, seed, test=False):
    """n (document, page) pairs, spread over papers: a page from each in turn, in a random order; from the held
    papers (linedata.held) for a test set, else from all the others."""
    by_doc, kept_out = {}, held.documents(con)
    for doc, page in con.execute(PAGES):
        if (doc in kept_out) == test:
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
    picks = sample(con, a.pages, a.seed, a.held)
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
    """The held papers' documents and those of the teacher sets' validation splits."""
    from common.shards import samples, shards
    return held.documents(connect()) | {meta.get("document") for root in HELD for tar in shards(ROOT / root, "val")
            for _, _, meta in samples(tar)}


def line_size(png):
    """A line crop's font size in points, as the typesetter reads its scanned lines (typeset.scanmaths)."""
    import io
    from PIL import Image
    from typeset.scanmaths import line_points
    from typeset.scanned import BOX_SIZE
    return line_points(Image.open(io.BytesIO(png)).height, BOX_SIZE)


def keep(a):
    import io
    import tarfile
    passed = set((ROOT / "state/judges" / f"{a.name}-passed-{a.judge}.txt").read_text().split())
    val, out = held_out(), ROOT / (a.out or f"state/equations/{a.name}")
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
        split = "val" if doc in val else "train"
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


def judged_ids(cases, judge):
    return set((ROOT / "state/judges" / f"{cases}-passed-{judge}.txt").read_text().split())


def test(a):
    out, fixed = ROOT / "state/inline" / a.name, {}
    if a.fixer:
        mended = f"fixed-{a.fixer}-{a.name}"
        good = judged_ids(mended, a.judge)
        for line in (ROOT / "state/judges" / f"{mended}.jsonl").read_text().splitlines():
            c = json.loads(line)
            key = c["id"].split("/", 1)[1]
            if key in good:
                fixed[key] = c["latex"]
    rows = [json.loads(l) for l in (out / "lines.jsonl").read_text().splitlines()]
    got = linetest.items(rows, judged_ids(a.name, a.judge), fixed, lambda crop: line_size((ROOT / crop).read_bytes()))
    (out / "test.jsonl").write_text("".join(json.dumps(i, ensure_ascii=False) + "\n" for i in got))
    n = sum(i["maths"] for i in got)
    print(f"{len(got)} of {len(rows)} lines from {len({i['document'] for i in got})} papers: {n} of "
          f"{sum(r['maths'] for r in rows)} with maths, {sum(i['fixed'] for i in got)} of them corrected")


def readings(out, items, run):
    """run's readings of the test's lines, kept in read-RUN.jsonl by scripts/queue-lines.py."""
    model = ROOT / "state/models/eqreader" / run / "last.pt"
    return linereadings.readings(items, out / f"read-{run}.jsonl", linereadings.stamp(model))


def typeset(out, items, latex):
    """The lines as the typesetter would set them: each reading by its rule (typeset.scanmaths.trusted), or the
    recognizer's text where the rule refuses it."""
    from linedata.inline import as_latex
    from typeset.scanmaths import joined, trusted
    read = {r["id"]: r["read"] for r in map(json.loads, (out / "lines.jsonl").read_text().splitlines())}
    took = [trusted(x, read[i["id"]]) for i, x in zip(items, latex, strict=True)]
    return [joined(t) if t else as_latex(read[i["id"]]) or "" for i, t in zip(items, took)]


def compare(a):
    out = ROOT / "state/inline" / a.name
    items = [json.loads(l) for l in (out / "test.jsonl").read_text().splitlines()]
    items = [i for i in items if i["maths"] or not a.maths]
    pjm = {d for (d,) in connect().execute("SELECT document_id FROM files WHERE path LIKE 'data/pjm/%'")}

    def read_by(run):
        got = readings(out, items, run)
        return typeset(out, items, got) if a.typeset else got

    marks = {run: [linetest.marks(i, x) for i, x in zip(items, latex, strict=True)]
             for run in a.runs for latex in [read_by(run)]}
    groups = {"maths lines": lambda i: i["maths"], "  passed as read": lambda i: i["maths"] and not i["fixed"],
              "  corrected": lambda i: i["fixed"], "  Pacific J. Math": lambda i: i["maths"] and i["document"] in pjm,
              "  other papers": lambda i: i["maths"] and i["document"] not in pjm,
              "maths-free lines": lambda i: not i["maths"]}
    for name, member in groups.items():
        at = [k for k, i in enumerate(items) if member(i)]
        if not at:
            continue
        print(f"{name.strip()}: {len(at)} lines, {len({items[k]['document'] for k in at})} papers")
        for run in a.runs:
            s = linetest.summary([marks[run][k] for k in at])
            print(f"  {run:8} exact {s['exact']:.3f}  maths exact {s['maths']:.3f}  characters {s['same']:.3f}  token error {s['ter']:.4f}")
        if len(a.runs) == 2:
            one, two = ([marks[run][k] for k in at] for run in a.runs)
            for key in ("exact", "maths", "same", "ter"):
                low, high = linetest.interval([items[k] for k in at], one, two, key)
                d = linetest.summary(two)[key] - linetest.summary(one)[key]
                print(f"    {a.runs[1]} - {a.runs[0]} {key:6} {d:+.4f}  95% [{low:+.4f}, {high:+.4f}]")


def main(argv):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = p.add_subparsers(dest="command", required=True)
    c = sub.add_parser("cases")
    c.add_argument("--pages", type=int, default=200)
    c.add_argument("--seed", type=int, default=1)
    c.add_argument("--name", default="inline-v1")
    c.add_argument("--held", action="store_true", help="pages of the held papers (linedata/held.py), for a test set")
    k = sub.add_parser("keep")
    k.add_argument("--judge", required=True)
    k.add_argument("--name", default="inline-v1")
    k.add_argument("--out")
    t = sub.add_parser("test")
    t.add_argument("--judge", required=True)
    t.add_argument("--fixer")
    t.add_argument("--name", default="inline-held-v1")
    m = sub.add_parser("compare")
    m.add_argument("runs", nargs="+", help="one reader to score, or two to compare")
    m.add_argument("--maths", action="store_true", help="only the lines with maths")
    m.add_argument("--typeset", action="store_true", help="as the typesetter sets them, not as read")
    m.add_argument("--name", default="inline-held-v1")
    a = p.parse_args(argv)
    {"cases": cases, "keep": keep, "test": test, "compare": compare}[a.command](a)


if __name__ == "__main__":
    main(sys.argv[1:])
