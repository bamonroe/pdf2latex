"""A review set of two typeset samples of the same pages read by different equation readers (scripts/typeset.py
sample --equations, same seed): each formula whose LaTeX differs, as the paper has it and as each sample sets
it, so the owner can say which reader is right. Lowest ink overlap of the newer reading first.
"""
import re
from pathlib import Path

from corpus import db
from reviews import equations, sets
from typeset import bench, compare

QUESTION = "Which reading is exactly the maths in the paper?"
CHOICES = ("new right", "old right", "both right", "both wrong", "unsure")
TAGS = equations.TAGS


def same(a, b):
    """Whether two readings are the same LaTeX but for spacing between tokens."""
    return re.sub(r"\s+", "", a) == re.sub(r"\s+", "", b)


def differing(old_dir, new_dir):
    """[(new ink, document, page, region, old LaTeX, new LaTeX)] for the formulas both samples read differently."""
    old = {(d, p, k): latex for _, d, p, k, latex in equations.readings(Path(old_dir) / "results.jsonl", True)}
    out = []
    for ink, d, p, k, latex in equations.readings(Path(new_dir) / "results.jsonl", True):
        if (d, p, k) in old and not same(old[(d, p, k)], latex):
            out.append((ink, d, p, k, old[(d, p, k)], latex))
    return sorted(out)


def page(sample_dir, doc, page_no, size):
    """A sample's typeset page, drawn at the original's size."""
    return compare.render(Path(sample_dir) / str(doc) / f"page-{page_no:03d}.pdf", 1, equations.DPI).resize(size)


def build(name, old_dir, new_dir, root=sets.SETS):
    """Write review set name comparing old_dir's readings with new_dir's; returns its directory."""
    con = db.connect()
    out = sets.directory(name, root)
    out.mkdir(parents=True, exist_ok=True)
    pages, items = {}, []
    for n, (ink, doc, p, k, old, new) in enumerate(differing(old_dir, new_dir), 1):
        if (doc, p) not in pages:
            original = compare.render(equations.pdf_of(con, doc), p, equations.DPI)
            pages[(doc, p)] = original, page(old_dir, doc, p, original.size), page(new_dir, doc, p, original.size)
        box = bench.formulas(con, doc)[p][k]
        for img, tag in zip(pages[(doc, p)], ("original", "old", "new")):
            equations.cut(img, box).save(out / f"{n}-{tag}.png")
        items.append(sets.item(n, f"document {doc}, page {p}, formula {k}", f"new reading's ink overlap {ink:.2f}",
                               [(f"{n}-original.png", "the paper"), (f"{n}-old.png", "old reader, set"),
                                (f"{n}-new.png", "new reader, set")],
                               [("old reader's LaTeX", old, False), ("new reader's LaTeX", new, True)]))
    title = f"Readers compared: {Path(old_dir).name} vs {Path(new_dir).name}"
    return sets.write(name, title, QUESTION, CHOICES, TAGS, items, root)
