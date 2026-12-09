#!/usr/bin/env python3
"""Check the teacher's readings of born-digital display formulas against their pages' text layers
(equations.glyphcheck): how well each reading's symbols match the symbols the page draws in its box.

  scripts/dev.sh run python3 scripts/glyph-check.py sample --n 400        # a random sample, summarised
  scripts/dev.sh run python3 scripts/glyph-check.py all --dir books        # every reading under data/books
  python3 scripts/glyph-check.py verdicts                                  # pass/fail/unchecked per reading

Rows go to state/glyphcheck/<name>.jsonl: {region, document, page, latex, pdf, checkable, full, core, exact,
missing, extra}. `verdicts` reads all.jsonl and writes state/glyphcheck/verdicts.json, {region: verdict}: a book's
text layer is trusted when at least TRUST of its checkable readings (and MIN_CHECKED of them) match exactly; there
a checkable reading passes when its symbols match and fails when a letter or digit differs
(glyphcheck.verdict); every other reading is unchecked (left to the judge). `equations.py taught --digital --verdicts` leaves the failed ones out of the teacher set.
"""
import argparse
import json
import random
import sys
from collections import Counter
from multiprocessing import Pool
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from corpus import db  # noqa: E402
from equations import glyphcheck  # noqa: E402

OUT = Path("state/glyphcheck")
TRUST, MIN_CHECKED = 0.7, 30
READINGS = """SELECT r.id, r.document_id, r.page, r.x0, r.y0, r.x1, r.y1, r.extra, f.path FROM regions r
    JOIN runs u ON u.id = r.run_id JOIN pages p ON p.document_id = r.document_id AND p.page = r.page
    JOIN files f ON f.document_id = r.document_id AND f.missing = 0
    WHERE u.tool = 'paddle-vl' AND r.label = 'display_formula' AND p.kind IN ('digital', 'digital-over-image')
    AND f.path LIKE ? GROUP BY r.id ORDER BY r.document_id, r.page"""


def readings(con, folder):
    """{(pdf, document, page): [(region, box, latex)]} of the teacher's display formulas on digital pages."""
    out = {}
    for rid, doc, page, x0, y0, x1, y1, extra, path in con.execute(READINGS, (f"data/{folder}/%",)):
        latex = json.loads(extra or "{}").get("content", "")
        out.setdefault((path, doc, page), []).append((rid, (x0, y0, x1, y1), latex))
    return out


def check_page(task):
    """The rows for one page's readings, and the unknown LaTeX commands met."""
    from typeset import source
    (pdf, doc, page), regions = task
    unknown = Counter()
    try:
        p = source.read(pdf, page)
    except Exception as e:                         # a page poppler can't read: no rows, said once
        return [], unknown, f"{pdf} p{page}: {e}"
    rows = []
    for rid, box, latex in regions:
        text = glyphcheck.words_in(p, box)
        rows.append({"region": rid, "document": doc, "page": page, "latex": latex, "pdf": text,
                     **glyphcheck.compare(text, latex, unknown)})
    return rows, unknown, None


def run(tasks, out, jobs):
    """Check the pages in jobs processes, writing rows to out; (rows, unknown commands)."""
    out.parent.mkdir(parents=True, exist_ok=True)
    rows, unknown = [], Counter()
    with Pool(jobs) as pool, out.open("w") as f:
        for got, unk, err in pool.imap_unordered(check_page, tasks, chunksize=2):
            if err:
                print(err, file=sys.stderr)
            unknown.update(unk)
            for row in got:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
            rows.extend(got)
    return rows, unknown


def summary(rows, unknown):
    """Shares exact and above core-score thresholds, the commonest mismatched symbols and unknown commands."""
    n = len(rows) or 1
    out = {"readings": len(rows), "exact": round(sum(r["exact"] for r in rows) / n, 3),
           "empty_pdf": sum(not r["pdf"].strip() for r in rows)}
    for t in (1.0, 0.95, 0.9, 0.8):
        out[f"core>={t}"] = round(sum(r["core"] >= t for r in rows) / n, 3)
    out["missing"] = Counter(c for r in rows for c in r["missing"]).most_common(15)
    out["extra"] = Counter(c for r in rows for c in r["extra"]).most_common(15)
    out["unknown_commands"] = unknown.most_common(15)
    return out


def trusted(rows):
    """{document: (checkable readings, share exact)} and the set of documents whose text layer is trusted."""
    by = {}
    for r in rows:
        if r["checkable"]:
            by.setdefault(r["document"], []).append(r["exact"])
    stats = {d: (len(v), sum(v) / len(v)) for d, v in by.items()}
    return stats, {d for d, (n, share) in stats.items() if n >= MIN_CHECKED and share >= TRUST}


def verdicts(name="all"):
    """Write verdicts.json from <name>.jsonl; the per-book table and counts."""
    rows = [json.loads(line) for line in (OUT / f"{name}.jsonl").open()]
    stats, trust = trusted(rows)
    out = {}
    for r in rows:
        got = glyphcheck.verdict(r["pdf"], r["latex"]) if r["document"] in trust and r["checkable"] else "unchecked"
        out[str(r["region"])] = "unchecked" if got == "unclear" else got
    (OUT / "verdicts.json").write_text(json.dumps(out))
    books = {d: {"checkable": n, "exact": round(share, 3), "trusted": d in trust} for d, (n, share) in stats.items()}
    return {"books": books, "counts": Counter(out.values())}


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("command", choices=("sample", "all", "verdicts"))
    ap.add_argument("--dir", default="books", help="the PDFs' folder under data/")
    ap.add_argument("--n", type=int, default=400, help="sample: about this many readings (whole pages)")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--jobs", type=int, default=16)
    ap.add_argument("--name", help="the output's name (default: the command)")
    a = ap.parse_args()
    if a.command == "verdicts":
        print(json.dumps(verdicts(a.name or "all"), indent=1))
        return
    pages = list(readings(db.connect(), a.dir).items())
    if a.command == "sample":
        random.Random(a.seed).shuffle(pages)
        picked, total = [], 0
        for page in pages:
            if total >= a.n:
                break
            picked.append(page)
            total += len(page[1])
        pages = picked
    rows, unknown = run(pages, OUT / f"{a.name or a.command}.jsonl", a.jobs)
    print(json.dumps(summary(rows, unknown), ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
