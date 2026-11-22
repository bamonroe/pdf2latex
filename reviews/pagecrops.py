"""A review set of detector-cut training crops (equations/detected.py): each crop beside its label drawn by
pdfLaTeX, the label to correct, so the owner can check that the matching of boxes to displays is right."""
import io
import random

from PIL import Image

from equations.render import render
from lineocr.shards import samples, shards
from reviews import sets

QUESTION = "Is the label exactly the maths in the crop: every equation in it, nothing more?"
CHOICES = ("right", "wrong", "unsure")
TAGS = ("equation missing", "extra equation", "cut off", "wrong order", "label wrong", "not an equation")


def picked(root, split, count, seed=0):
    """count (key, png, meta) of a page set's split, drawn evenly at random."""
    every = [s for path in shards(root, split) for s in samples(path)]
    return random.Random(seed).sample(every, min(count, len(every)))


def build(name, root, split="val", count=60, seed=0, out_root=sets.SETS):
    """Write the review set name from a page set under root; returns its directory."""
    out = sets.directory(name, out_root)
    out.mkdir(parents=True, exist_ok=True)
    chosen = picked(root, split, count, seed)
    drawn = render([meta["latex"] for _, _, meta in chosen], "cm", 12, 200)
    items = []
    for n, ((key, png, meta), label_img) in enumerate(zip(chosen, drawn), 1):
        Image.open(io.BytesIO(png)).save(out / f"{n}-crop.png")
        images = [(f"{n}-crop.png", "the detector's crop")]
        if label_img is not None:
            label_img.save(out / f"{n}-label.png")
            images.append((f"{n}-label.png", "the label, drawn"))
        look = meta["look"]
        info = f"{look['font']} {look['size']}pt{' two columns' if look['columns'] else ''}, page {meta['page']}"
        items.append(sets.item(n, f"paper {meta['paper']}, {key}", info, images, [("label", meta["latex"], True)]))
    return sets.write(name, f"Detector crops and labels: {root} ({split})", QUESTION, CHOICES, TAGS, items, out_root)
