"""Asking the vision model about the corpus's doubtful scan regions (layoutbench.adjudicate's question), and
storing its answers as a run.

Asking costs about 16 s a box, too slow for all 600,699 fused regions, so only regions of the kinds the
benchmark showed the fused labels get wrong, on scanned pages, are asked (REASONS, in this order):
- **low-body:** plain text starting in the page's lowest quarter whose lines are set closer than TIGHT of
  the page's body text (its height over its line count against the page's median): on heavy scans the
  detector calls footnotes body text, which the question fixes (90% to 98% of lines on the benchmark). A
  first pilot without the spacing test (2026-11-29) asked 30 such regions of textbooks: all were body;
- **abandon:** abandon the position rule left over;
- **lines-only:** regions only Tesseract found (a dark page edge, a blot-stretched line, or a missed line);
- **overlap:** regions flagged as overlapping another.

Commands, in the development container (the asking runs on the host: scripts/adjudicate-corpus.py):
  python3 -m layoutbench.doubtful crops OUT [--limit N] [--reasons low-body,abandon]   choose regions and
                                     draw OUT/<region id>.png and .json, as adjudicate.crops draws them
  python3 -m layoutbench.doubtful store OUT   store OUT's answers as a run (stage "adjudicate"): a region row
                                     per answer, its label the class, extra the region it answers, the question
                                     and the model
"""
import argparse
import json
import sys
from pathlib import Path

REASONS = {
    "low-body": "r.label IN ('plain text', 'text') AND r.y0 > 750",
    "abandon": "r.label = 'abandon'",
    "lines-only": "json_extract(r.extra, '$.flags') LIKE '%lines-only%'",
    "overlap": "json_extract(r.extra, '$.flags') LIKE '%overlap%'",
}
MODEL = "default:labeller"
TIGHT = 0.9


def pitch(con, run, doc, page):
    """The median line pitch (height over lines, 0-1000 units) of a page's body regions of three lines or more."""
    got = [(y1 - y0) / n for y0, y1, n in con.execute(
        "SELECT y0, y1, json_extract(extra, '$.lines') FROM regions WHERE run_id = ? AND document_id = ? AND page = ?"
        " AND label IN ('plain text', 'text')", (run, doc, page)) if n and n >= 3]
    return sorted(got)[len(got) // 2] if got else None


def tight(con, run, rid, doc, page, box):
    n = con.execute("SELECT json_extract(extra, '$.lines') FROM regions WHERE id = ?", (rid,)).fetchone()[0]
    body = pitch(con, run, doc, page)
    return bool(n and body and (box[3] - box[1]) / n < TIGHT * body)


def chosen(con, reasons, limit=None):
    """[(region id, document, page, box, label, reason)] of the latest fused run's doubtful scan regions not
    yet asked, by reason in order, then document and page."""
    run = con.execute("SELECT max(id) FROM runs WHERE stage = 'fuse'").fetchone()[0]
    asked = {json.loads(e)["region"] for (e,) in con.execute(
        "SELECT r.extra FROM regions r JOIN runs u ON u.id = r.run_id WHERE u.stage = 'adjudicate'")}
    out = []
    for reason in reasons:
        rows = con.execute(f"""SELECT r.id, r.document_id, r.page, r.x0, r.y0, r.x1, r.y1, r.label FROM regions r
            JOIN pages p ON p.document_id = r.document_id AND p.page = r.page
            WHERE r.run_id = ? AND p.kind IN ('scan', 'scan-ocr') AND {REASONS[reason]}
            ORDER BY r.document_id, r.page, r.y0""", (run,))
        seen = {o[0] for o in out}
        out += [(i, d, pg, (x0, y0, x1, y1), label, reason) for i, d, pg, x0, y0, x1, y1, label in rows
                if i not in asked and i not in seen
                and (reason != "low-body" or tight(con, run, i, d, pg, (x0, y0, x1, y1)))]
    return out[:limit] if limit else out


def draw(con, regions, out):
    """OUT/<region id>.png (the page's width from a quarter page above to below, the box outlined) and .json."""
    from PIL import Image, ImageDraw
    from eqbench.crops import page_image
    from layoutbench.adjudicate import CONTEXT, WIDTH
    out.mkdir(parents=True, exist_ok=True)
    pages = {}
    for rid, doc, page, box, label, reason in regions:
        if (out / f"{rid}.png").exists():
            continue
        if (doc, page) not in pages:
            pdf = con.execute("SELECT path FROM files WHERE document_id = ? AND missing = 0 LIMIT 1", (doc,)).fetchone()[0]
            pages = {(doc, page): page_image(Path(__file__).resolve().parents[1] / pdf, page).convert("RGB")}
        img = pages[(doc, page)]
        img = img.resize((WIDTH, round(img.height * WIDTH / img.width)))
        w, h = img.size
        x0, y0, x1, y1 = (box[0] * w / 1000, box[1] * h / 1000, box[2] * w / 1000, box[3] * h / 1000)
        ImageDraw.Draw(img).rectangle([x0 - 4, y0 - 4, x1 + 4, y1 + 4], outline=(230, 0, 0), width=4)
        img.crop((0, max(0, y0 - CONTEXT * h), w, min(h, y1 + CONTEXT * h))).save(out / f"{rid}.png")
        (out / f"{rid}.json").write_text(json.dumps({"top": round(box[1]), "bottom": round(box[3]), "region": rid,
                                                     "document": doc, "page": page, "box": box, "label": label,
                                                     "reason": reason}))


def store(con, out):
    """Store OUT's answers (<id>.answer.json) as one run; returns how many."""
    from corpus.stages import finish_run, start_run
    from layoutbench.adjudicate import PROMPT
    answers = []
    for f in sorted(out.glob("*.answer.json")):
        meta = json.loads(f.with_name(f.name.replace(".answer", "")).read_text())
        answers.append((meta, json.loads(f.read_text())["class"]))
    if not answers:
        return 0
    run = start_run(con, "adjudicate", "ollama", MODEL, {"prompt": PROMPT, "think": False, "temperature": 0})
    with con:
        for meta, cls in answers:
            con.execute("INSERT INTO regions (run_id, document_id, page, label, x0, y0, x1, y1, extra) "
                        "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                        (run, meta["document"], meta["page"], cls, *meta["box"],
                         json.dumps({"region": meta["region"], "was": meta["label"], "reason": meta["reason"]})))
    finish_run(con, run)
    return len(answers)


def main(argv):
    from corpus import db
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("command", choices=("crops", "store"))
    p.add_argument("out")
    p.add_argument("--limit", type=int)
    p.add_argument("--reasons", default=",".join(REASONS))
    a = p.parse_args(argv)
    con, out = db.connect(), Path(a.out)
    if a.command == "crops":
        regions = chosen(con, a.reasons.split(","), a.limit)
        draw(con, regions, out)
        print(json.dumps({"regions": len(regions)}))
    else:
        print(json.dumps({"stored": store(con, out)}))


if __name__ == "__main__":
    main(sys.argv[1:])
