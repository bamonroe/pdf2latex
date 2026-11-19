"""Fuse each page's stored DocLayout-YOLO regions with its text lines (layoutbench.fusion) as stage "fuse".

Lines come from pdftotext on born-digital pages (exact) and from Tesseract on scans (ink); a page is ready
once DocLayout-YOLO and its line tool are done. Pages with no text layer and no scan (vector drawings,
blank pages) are fused with no lines. Fused regions are stored like any other run's, with their flags,
the alternative label and the number of lines in `extra`, and replace the page's previous fused regions.
"""
import json
import time

from corpus.layout_tools import SCANNED, TEXT_KINDS
from corpus.stages import finish_run, set_stage, start_run
from layoutbench import fusion

STAGE = "fuse"
DETECTOR = "layout:doclayout-yolo"


def line_stage(kind):
    return "layout:tesseract" if kind in SCANNED else "layout:pdftotext" if kind in TEXT_KINDS else None


def ready(con, retry_failed=False):
    """[(document, page, kind)] whose inputs are done and that have no finished fuse stage."""
    skip = ("done", "skipped") if retry_failed else ("done", "skipped", "failed")
    done = "SELECT 1 FROM stages s WHERE s.document_id = p.document_id AND s.page = p.page AND s.status = 'done'"
    return con.execute(f"""
        SELECT p.document_id AS doc, p.page, p.kind FROM pages p
        WHERE EXISTS ({done} AND s.stage = ?)
          AND (p.kind NOT IN ({','.join('?' * len(SCANNED + TEXT_KINDS))})
               OR EXISTS ({done} AND s.stage = CASE WHEN p.kind IN {SCANNED!r} THEN 'layout:tesseract'
                                                    ELSE 'layout:pdftotext' END))
          AND NOT EXISTS (SELECT 1 FROM stages s WHERE s.document_id = p.document_id AND s.page = p.page
                          AND s.stage = ? AND s.status IN ({','.join('?' * len(skip))}))
        ORDER BY p.document_id, p.page
    """, (DETECTOR, *SCANNED, *TEXT_KINDS, STAGE, *skip)).fetchall()


def latest(con, doc, page, stage, labels=None):
    """Regions of the page from the most recent run of stage."""
    rows = con.execute("""
        SELECT g.label, g.conf, g.x0, g.y0, g.x1, g.y1 FROM regions g JOIN runs r ON r.id = g.run_id
        WHERE g.document_id = ? AND g.page = ? AND r.stage = ?
          AND g.run_id = (SELECT MAX(g2.run_id) FROM regions g2 JOIN runs r2 ON r2.id = g2.run_id
                          WHERE g2.document_id = ? AND g2.page = ? AND r2.stage = ?)
        ORDER BY g.id""", (doc, page, stage, doc, page, stage)).fetchall()
    return [(r["label"], r["conf"], [r["x0"], r["y0"], r["x1"], r["y1"]]) for r in rows
            if labels is None or r["label"] in labels]


def inputs(con, doc, page, kind):
    """(detected, lines, blocks, lines_are) for one page."""
    detected = latest(con, doc, page, DETECTOR)
    stage = line_stage(kind)
    if not stage:
        return detected, [], [], "ink"
    found = latest(con, doc, page, stage)
    lines = [box for label, _, box in found if label == "line"]
    groups = [box for label, _, box in found if label == ("paragraph" if kind in SCANNED else "block")]
    blocks = [next((n for n, g in enumerate(groups) if fusion.intersection(l, g) >= 0.5 * fusion.area(l)), None)
              for l in lines]
    blocks = [b if b is not None else -1 - i for i, b in enumerate(blocks)]  # an unplaced line is its own block
    return detected, lines, blocks, "ink" if kind in SCANNED else "exact"


def store(con, doc, page, regions, run_id):
    """Replace the page's fused regions. Call inside a transaction."""
    con.execute("DELETE FROM regions WHERE document_id = ? AND page = ? AND run_id IN "
                "(SELECT id FROM runs WHERE stage = ?)", (doc, page, STAGE))
    con.executemany("INSERT INTO regions (run_id, document_id, page, label, conf, x0, y0, x1, y1, extra) "
                    "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                    [(run_id, doc, page, r.label, r.conf, *(round(v, 2) for v in r.box),
                      json.dumps({"flags": r.flags, "alt": r.alt, "lines": len(r.lines), "sources": r.sources}))
                     for r in regions])
    set_stage(con, doc, page=page, stage=STAGE, status="done", run_id=run_id)


def fuse(con, limit=None, retry_failed=False, progress=None):
    """Fuse every ready page; returns pages fused. Resumable; rerun after more layout pages finish."""
    pages = ready(con, retry_failed)[:limit]
    if not pages:
        return 0
    config = {k: getattr(fusion, k) for k in ("HOLD", "EXTENT", "GAP", "OVERLAP")}
    run_id = start_run(con, STAGE, "layoutbench.fusion", config=config)
    start, status = time.monotonic(), "interrupted"
    try:
        for n, p in enumerate(pages, 1):
            detected, lines, blocks, lines_are = inputs(con, p["doc"], p["page"], p["kind"])
            with con:
                try:
                    store(con, p["doc"], p["page"], fusion.fuse(detected, lines, blocks, lines_are), run_id)
                except Exception as e:
                    set_stage(con, p["doc"], STAGE, "failed", page=p["page"], run_id=run_id,
                              error=f"{type(e).__name__}: {e}"[:300])
            if progress:
                progress(n, len(pages), time.monotonic() - start)
        status = "done"
    finally:
        finish_run(con, run_id, status)
    return len(pages)
