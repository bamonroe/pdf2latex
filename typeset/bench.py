"""Typeset a random sample of the corpus's born-digital pages and score each against its original."""
import json
import random
import time
import traceback
from multiprocessing import Pool
from pathlib import Path

from corpus.db import ROOT
from corpus.layout_tools import SCANNED
from linedata.build import documents
from typeset import build, compare, readings, teacher


LAYOUT = """SELECT r.page, r.label, r.x0, r.y0, r.x1, r.y1 FROM regions r JOIN runs u ON u.id = r.run_id
             WHERE u.stage = 'layout:doclayout-yolo' AND r.document_id = ?"""
REGIONS = """SELECT r.page, r.x0, r.y0, r.x1, r.y1 FROM regions r JOIN runs u ON u.id = r.run_id
              WHERE u.stage = 'layout:doclayout-yolo' AND r.label = ? AND r.document_id = ?"""


def regions(con, doc, label):
    """{page: [boxes, 0-1000 units]} of DocLayout-YOLO's regions with this label."""
    out = {}
    for page, *box in con.execute(REGIONS, (label, doc)):
        out.setdefault(page, []).append(tuple(box))
    return out


def formulas(con, doc):
    """{page: [display-formula boxes]} (regions)."""
    return regions(con, doc, "isolate_formula")


def figures(con, doc):
    """{page: [figure boxes]} (regions)."""
    return regions(con, doc, "figure")


def layout(con, doc):
    """{page: [(label, box)]} of all DocLayout-YOLO's regions in a document (a scanned page's line finder's)."""
    out = {}
    for page, label, *box in con.execute(LAYOUT, (doc,)):
        out.setdefault(page, []).append((label, tuple(box)))
    return out


def scanned_documents(con):
    """[(document, path, None, [scanned pages])], as linedata.build.documents gives the born-digital ones."""
    rows = con.execute(f"""
        SELECT p.document_id AS doc, f.path, p.page FROM pages p
        JOIN (SELECT document_id, MIN(path) AS path FROM files WHERE missing = 0 GROUP BY document_id) f
          ON f.document_id = p.document_id
        WHERE p.kind IN ({",".join("?" * len(SCANNED))}) AND COALESCE(p.rotation, 0) = 0
        ORDER BY p.document_id, p.page""", SCANNED).fetchall()
    out = []
    for doc, path, page in rows:
        if out and out[-1][0] == doc:
            out[-1][3].append(page)
        else:
            out.append((doc, path, None, [page]))
    return out


def sample(con, n, seed=0, maths=0, taught=False, scans=False):
    """[(document, pdf path, page, formula boxes, figure boxes, teacher formulas)]: n pages, one per document;
    with maths, pages with at least that many display formulas; with taught, the teacher's formulas on each
    page (typeset.teacher.formulas; none where it has not run). With scans, scanned pages, each with its layout
    regions last (read by the line recognizer, typeset.scanned); otherwise that is None."""
    docs = scanned_documents(con) if scans else documents(con)
    rng = random.Random(seed)
    rng.shuffle(docs)
    out = []
    for d, path, _, pages in docs:
        boxes = formulas(con, d)
        choices = [p for p in pages if len(boxes.get(p, [])) >= maths] if maths else pages
        if choices:
            page = rng.choice(choices)
            out.append((d, str(ROOT / path), page, boxes.get(page, []), figures(con, d).get(page, []),
                        teacher.formulas(con, d).get(page, []) if taught else [],
                        layout(con, d).get(page, []) if scans else None))
        if len(out) == n:
            break
    return out


def one(task):
    doc, pdf, page, maths, figs, taught, scan, out, model = task
    t = time.time()
    row = {"document": doc, "page": page}
    try:
        read = readings.reader(model) if model else None
        made, fits, log, equations = build.typeset_page(pdf, page, Path(out) / str(doc), maths, read, figs, taught, scan)
        row.update({f"equations_{k}": v for k, v in equations.items()})
        row["missing"] = "".join(build.missing(log))
        row["compiled"] = made is not None
        done = [f for f in fits if f["lines"] is not None]
        row.update({"paragraphs": len(fits), "unlogged": len(fits) - len(done),
                    "squeezed": sum(f["width"] < 1 for f in done), "stretched": sum(f["width"] > 1 for f in done),
                    "shrunk": sum(f["shrink"] > 0.005 for f in done), "max_shrink": max((f["shrink"] for f in done), default=0),
                    "short": sum(f["lines"] < f["target"] for f in done), "overflow": sum(f["lines"] > f["target"] for f in done)})
        if made:
            row.update(compare.compare(pdf, page, made, maths))
            compare.overlay(pdf, page, made, Path(out) / str(doc) / f"overlay-{page:03d}.png")
    except Exception as e:
        row["error"] = f"{type(e).__name__}: {e}"[:300]
        row["trace"] = traceback.format_exc()[-800:]
    row["seconds"] = round(time.time() - t, 1)
    return row


def bench(con, out, n=40, seed=0, jobs=8, say=print, maths=0, model=None, taught=False, scans=False):
    """Typeset a sample (sample) in jobs processes into out, scoring each page; model is the equation
    reader's checkpoint, to read the display formulas (None: placed pieces only), and taught sets the
    teacher's LaTeX for them first, where it has run; scans samples scanned pages instead of born-digital ones."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    with Pool(jobs) as pool, open(out / "results.jsonl", "w") as f:
        for row in pool.imap_unordered(one, [(*t, str(out), model) for t in sample(con, n, seed, maths, taught, scans)]):
            f.write(json.dumps(row) + "\n")
            rows.append(row)
            say(json.dumps({k: v for k, v in row.items() if k != "trace"}))
    return rows


def summary(rows):
    """Lines of text: pages compiled, medians and spread of the scores, and what the fitting did."""
    ok = [r for r in rows if r.get("compiled")]
    out = [f"{len(rows)} pages, {len(ok)} compiled, {sum('error' in r for r in rows)} errors"]
    for k in ("ink", "maths_ink", "precision", "recall", "words", "extra"):
        v = sorted(r[k] for r in ok if k in r)
        if v:
            out.append(f"{k:9s} median {v[len(v) // 2]:.3f}  p10 {v[len(v) // 10]:.3f}  p90 {v[9 * len(v) // 10]:.3f}")
    counts = {k: sum(r.get(k, 0) for r in ok) for k in ("paragraphs", "squeezed", "stretched", "shrunk", "short", "overflow")}
    out.append("paragraphs " + ", ".join(f"{k} {v}" for k, v in counts.items()))
    if any("equations_regions" in r for r in ok):
        eq = {k: sum(r.get(f"equations_{k}", 0) for r in ok) for k in ("regions", "read")}
        flagged = sum(len(r.get("equations_review", {})) for r in ok)
        out.append(f"display formulas {eq['regions']}, set as read LaTeX {eq['read']}, flagged to review {flagged}")
        sources = [v for r in ok for v in r.get("equations_source", {}).values()]
        if "teacher" in sources:
            out.append(f"  of them from the teacher {sources.count('teacher')}, from the reader {sources.count('reader')}")
    gone = sorted(set("".join(r.get("missing", "") for r in ok)))
    out.append(f"characters no font could draw: {len(gone)} ({''.join(gone)[:80]})")
    return "\n".join(out)
