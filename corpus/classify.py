"""Store page kinds (corpus.pagekind) for documents that have not been classified yet."""
import json
from multiprocessing import Pool

from corpus import pagekind
from corpus.db import ROOT
from corpus.stages import finish_run, set_stage, start_run, todo

CONFIG = {"scan_cover": pagekind.SCAN_COVER, "scan_ppi": pagekind.SCAN_PPI, "visible": pagekind.VISIBLE}
PAGE_FIELDS = ("page", "width_pt", "height_pt", "rotation", "kind", "image_cover", "words", "text_visible",
               "invisible_text", "fonts_embedded", "fonts")


def work(item):
    doc, path = item
    return doc, pagekind.classify(ROOT / path)


def store(con, doc, record, run_id):
    if "error" in record:
        set_stage(con, doc, "classify", "failed", run_id=run_id, error=record["error"])
        con.execute("UPDATE documents SET kind = 'error' WHERE id = ?", (doc,))
        return
    con.execute("DELETE FROM pages WHERE document_id = ?", (doc,))
    rows = []
    for p in record["pages"]:
        p = dict(p, fonts=json.dumps(p["fonts"]), invisible_text=int(p["invisible_text"]),
                 fonts_embedded=int(p["fonts_embedded"]))
        rows.append((doc, *(p[k] for k in PAGE_FIELDS)))
    con.executemany(f"INSERT INTO pages (document_id, {', '.join(PAGE_FIELDS)}) "
                    f"VALUES (?, {', '.join('?' * len(PAGE_FIELDS))})", rows)
    con.execute("UPDATE documents SET kind = ?, pages = ?, updated = datetime('now') WHERE id = ?",
                (pagekind.doc_kind(record), len(record["pages"]), doc))
    set_stage(con, doc, "classify", "done", run_id=run_id)


def classify(con, jobs=8, limit=None, retry_failed=False, progress=None):
    """Classify pending documents; returns the number processed. Safe to interrupt and rerun."""
    items = [(r["id"], r["path"]) for r in todo(con, "classify", retry_failed)][:limit]
    if not items:
        return 0
    run_id = start_run(con, "classify", "corpus.pagekind", config=CONFIG)
    with con:
        for doc, _ in items:
            set_stage(con, doc, "classify", "running", run_id=run_id)
    done = 0
    with Pool(jobs) as pool:
        for doc, record in pool.imap_unordered(work, items):
            with con:
                store(con, doc, record, run_id)
            done += 1
            if progress and done % 100 == 0:
                progress(done, len(items))
    finish_run(con, run_id)
    return done
