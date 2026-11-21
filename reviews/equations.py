"""A review set of the equation reader's readings on typeset pages (scripts/typeset.py sample --equations).

Each item shows a display formula as the paper has it and as our page sets the reader's LaTeX, with the
LaTeX itself for the owner to correct; flagged readings (ink below typeset.build.REVIEW) come first,
lowest overlap first.
"""
import json
from pathlib import Path

from corpus import db
from reviews import sets
from typeset import bench, compare

DPI = 200
PAD = 6, 8          # crop padding around the region, 0-1000 page units: sides, above and below
QUESTION = "Is the model's LaTeX exactly the maths in the original?"
CHOICES = ("right", "wrong", "unsure")
TAGS = ("dropped line", "missing bar or accent", "wrong script", "wrong symbol", "words read as maths",
        "bold lost", "extra or missing term", "wrong structure", "not an equation", "layout only")


def readings(results, every=False):
    """[(ink, document, page, region, LaTeX)] from a sample's results.jsonl: the flagged readings, or with
    every all set readings, flagged first by lowest ink."""
    out = []
    for line in Path(results).read_text().splitlines():
        r = json.loads(line)
        got = r.get("equations_readings" if every else "equations_review") or r.get("equations_review", {})
        for k, latex in got.items():
            out.append((r["equations_ink"].get(k, 1.0), r["document"], r["page"], int(k), latex))
    return sorted(out)


def pdf_of(con, document):
    """A corpus document's PDF path."""
    row = con.execute("SELECT path FROM files WHERE document_id = ? LIMIT 1", (document,)).fetchone()
    return db.ROOT / row[0]


def cut(img, box):
    """The region box (0-1000 page units) of img with PAD around it."""
    w, h = img.size
    return img.crop((int((box[0] - PAD[0]) * w / 1000), int((box[1] - PAD[1]) * h / 1000),
                     int((box[2] + PAD[0]) * w / 1000), int((box[3] + PAD[1]) * h / 1000)))


def build(name, sample_dir, every=False, root=sets.SETS):
    """Write the review set name from a typeset sample's output directory; returns its directory."""
    con = db.connect()
    out = sets.directory(name, root)
    out.mkdir(parents=True, exist_ok=True)
    pages, items = {}, []
    for n, (ink, doc, page, k, latex) in enumerate(readings(Path(sample_dir) / "results.jsonl", every), 1):
        if (doc, page) not in pages:
            ours = compare.render(Path(sample_dir) / str(doc) / f"page-{page:03d}.pdf", 1, DPI)
            pages[(doc, page)] = (compare.render(pdf_of(con, doc), page, DPI), ours)
        original, ours = pages[(doc, page)]
        box = bench.formulas(con, doc)[page][k]
        cut(original, box).save(out / f"{n}-original.png")
        cut(ours.resize(original.size), box).save(out / f"{n}-ours.png")
        items.append(sets.item(n, f"document {doc}, page {page}, formula {k}", f"ink overlap {ink:.2f}",
                               [(f"{n}-original.png", "the paper"), (f"{n}-ours.png", "set from the model's LaTeX")],
                               [("model's LaTeX", latex, True)]))
    title = f"Equation readings: {Path(sample_dir).name}" + (" (all)" if every else " (flagged)")
    return sets.write(name, title, QUESTION, CHOICES, TAGS, items, root)
