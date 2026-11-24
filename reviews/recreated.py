"""A review set of whole pages recreated by a typeset sample (scripts/typeset.py sample --out SAMPLE_DIR): each page
as the paper has it, as we set it, and both inks overlaid (the original's red, ours blue, both black), with our
LaTeX to read. Lowest ink overlap first, so the worst pages come up early.
"""
import json
from pathlib import Path

from corpus import db
from reviews import equations, sets
from typeset import compare

QUESTION = "Is our page a faithful recreation of the paper's?"
CHOICES = ("good", "close", "poor", "unsure")
TAGS = ("text misplaced", "wrong font", "maths wrong", "missing figure", "missing rules", "text missing", "overflow")


def pages(sample_dir):
    """The sample's compiled pages as results.jsonl rows, lowest ink overlap first."""
    rows = [json.loads(line) for line in (Path(sample_dir) / "results.jsonl").read_text().splitlines() if line]
    return sorted((r for r in rows if r.get("compiled")), key=lambda r: r["ink"])


def info(r):
    """A page's scores in a line."""
    maths = f", maths ink {r['maths_ink']:.2f}" if r.get("maths_ink") is not None else ""
    return f"ink overlap {r['ink']:.2f}, words read back {r['words']:.2f}{maths}"


def build(name, sample_dir, root=sets.SETS):
    """Write review set name of sample_dir's pages; returns its directory."""
    con = db.connect()
    sample = Path(sample_dir)
    out = sets.directory(name, root)
    out.mkdir(parents=True, exist_ok=True)
    items = []
    for n, r in enumerate(pages(sample), 1):
        doc, p = r["document"], r["page"]
        here = sample / str(doc)
        original = compare.render(equations.pdf_of(con, doc), p, equations.DPI)
        original.save(out / f"{n}-original.png")
        compare.render(here / f"page-{p:03d}.pdf", 1, equations.DPI).resize(original.size).save(out / f"{n}-ours.png")
        compare.overlay(equations.pdf_of(con, doc), p, here / f"page-{p:03d}.pdf", out / f"{n}-overlay.png")
        tex = (here / f"page-{p:03d}.tex").read_text()
        items.append(sets.item(n, f"document {doc}, page {p}", info(r),
                               [(f"{n}-original.png", "the paper"), (f"{n}-ours.png", "our recreation"),
                                (f"{n}-overlay.png", "overlay: paper red, ours blue, both black")],
                               [("our LaTeX", tex, False)]))
    return sets.write(name, f"Recreated pages: {sample.name}", QUESTION, CHOICES, TAGS, items, root)
