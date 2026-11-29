"""Build the line dataset from the corpus's born-digital pages: one tar per document, resumable by document.

Each document goes to OUT/<split>/<document id>.tar (the split fixed by its work), holding for each usable
line <key>.png (the clean 300 dpi greyscale crop) and <key>.json (text, maths flag, boxes, provenance),
with key <document>-<page>-<line>. Scan damage is not baked in: the trainer applies the degradation
profiles to each crop as it loads it, with a seed per crop and epoch. OUT/index.jsonl gets one summary
line per document: lines kept and dropped by reason, and the pages whose text layer failed the check.
"""
import json
import os
import shutil
import subprocess
import tarfile
import tempfile
import time
from collections import Counter
from io import BytesIO
from multiprocessing import Pool
from pathlib import Path

from corpus.db import ROOT
from linedata import crop, gate, glyphnames, mathfonts, textlayer
from linedata.split import split

KINDS = ("digital",)
VERSION = 2          # 2: maths glyphs named (linedata.glyphnames), 2026-11-29


def documents(con):
    """[(document, path, work, [pages])] with born-digital, unrotated pages, in document order."""
    rows = con.execute(f"""
        SELECT p.document_id AS doc, f.path, COALESCE(m.work_id, p.document_id) AS work, p.page FROM pages p
        JOIN (SELECT document_id, MIN(path) AS path FROM files WHERE missing = 0 GROUP BY document_id) f
          ON f.document_id = p.document_id
        LEFT JOIN work_members m ON m.document_id = p.document_id
        WHERE p.kind IN ({",".join("?" * len(KINDS))}) AND COALESCE(p.rotation, 0) = 0
        ORDER BY p.document_id, p.page""", KINDS).fetchall()
    out = []
    for r in rows:
        if out and out[-1][0] == r["doc"]:
            out[-1][3].append(r["page"])
        else:
            out.append((r["doc"], r["path"], r["work"], [r["page"]]))
    return out


def equations(con, doc):
    """{page: [box in 0-1000 units]} of DocLayout-YOLO's display-formula regions in a document."""
    out = {}
    for r in con.execute("""SELECT r.page, r.x0, r.y0, r.x1, r.y1 FROM regions r JOIN runs u ON u.id = r.run_id
                            WHERE u.stage = 'layout:doclayout-yolo' AND r.document_id = ?
                            AND r.label = 'isolate_formula'""", (doc,)):
        out.setdefault(r[0], []).append(tuple(r[1:]))
    return out


def layers(pdf, first, last):
    """({page: (width, height, [Line])}, {page: [maths run boxes]}) for pages first..last."""
    run = lambda cmd: subprocess.run(cmd, capture_output=True, timeout=1800, text=True, errors="replace").stdout  # noqa: E731
    text = run(["pdftotext", "-q", "-bbox-layout", "-f", str(first), "-l", str(last), str(pdf), "-"])
    found = dict(zip(range(first, last + 1), textlayer.pages(text)))
    xml = run(["pdftohtml", "-q", "-xml", "-i", "-stdout", "-fontfullname", "-f", str(first), "-l", str(last), str(pdf)])
    return found, mathfonts.math_runs(xml, {p: v[0] for p, v in found.items()})


def add(tar, name, data):
    info = tarfile.TarInfo(name)
    info.size, info.mtime = len(data), 0
    tar.addfile(info, BytesIO(data))


def page_lines(tar, doc, work, page, layer, runs, img, stats, pdf=None):
    """Write one page's usable lines to the tar; returns the gate score. runs are the maths-font runs and
    display-formula regions, in points; with pdf, the page's maths glyphs are named first (linedata.glyphnames)."""
    w, h, lines = layer
    mathfonts.mark(lines, runs)
    if pdf is not None:
        fixed, _ = glyphnames.named(pdf, page, lines)
        stats["glyphs-named"] += fixed
    score = gate.check(lines, img)
    for n, line in enumerate(lines):
        if not line.drop and score < gate.MIN_RECALL:
            line.drop = "page-check"
        stats[line.drop or ("kept-unmapped" if line.unmapped else "kept-math" if line.math else "kept")] += 1
        if line.drop:
            continue
        key = f"{doc}-{page:04d}-{n:03d}"
        box = crop.pixel_box(line.box, img.size, (w, h))
        meta = {"text": line.text, "math": line.math, "unmapped": line.unmapped, "document": doc, "work": work, "page": page, "line": n,
                "box": [round(v * 1000 / s, 2) for v, s in zip(line.box, (w, h, w, h))], "crop": list(box),
                "dpi": crop.DPI, "version": VERSION}
        add(tar, f"{key}.png", crop.png(img, box))
        add(tar, f"{key}.json", json.dumps(meta, ensure_ascii=False, sort_keys=True).encode())
    return score


def build_document(task):
    """Write one document's tar; returns its summary. Never raises."""
    doc, path, work, pages, formulas, out = task
    start, stats, failed = time.monotonic(), Counter(), {}
    name = split(work)
    target = Path(out) / name / f"{doc}.tar"
    tmp = Path(tempfile.mkdtemp(prefix="lines-"))
    try:
        pdf = ROOT / path
        found, runs = layers(pdf, min(pages), max(pages))
        with tarfile.open(tmp / "part.tar", "w") as tar:
            for page in pages:
                if page not in found:
                    stats["no-text-layer"] += 1
                    continue
                w, h, _ = found[page]
                regions = [(x0 * w / 1000, y0 * h / 1000, x1 * w / 1000, y1 * h / 1000)
                           for x0, y0, x1, y1 in formulas.get(page, [])]
                score = page_lines(tar, doc, work, page, found[page], runs.get(page, []) + regions,
                                   crop.render(pdf, page, tmp), stats, pdf)
                if score < gate.MIN_RECALL:
                    failed[page] = round(score, 3)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(tmp / "part.tar", target)
        error = None
    except Exception as e:
        error = f"{type(e).__name__}: {e}"[:300]
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    return {"document": doc, "work": work, "split": name, "pages": len(pages), "lines": dict(sorted(stats.items())),
            "failed_pages": failed, "error": error, "seconds": round(time.monotonic() - start, 1)}


def build(con, out, jobs=8, limit=None, progress=None, only=None):
    """Build every document (or those in only) without a tar yet; returns the number built."""
    out = Path(out)
    docs = [d for d in documents(con) if not only or d[0] in only][:limit]
    todo = [(*d, equations(con, d[0]), str(out)) for d in docs
            if not any((out / s / f"{d[0]}.tar").exists() for s in ("train", "val", "test"))]
    out.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("OMP_THREAD_LIMIT", "1")  # one Tesseract thread per process; the pool is the parallelism
    done = 0
    with Pool(jobs) as pool, open(out / "index.jsonl", "a") as index:
        for summary in pool.imap_unordered(build_document, todo):
            index.write(json.dumps(summary, sort_keys=True) + "\n")
            index.flush()
            done += 1
            progress and progress(done, len(todo), summary)
    return done
