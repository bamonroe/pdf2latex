"""Crops of a scanned paper's display equations for the equation test set: the fused layout's
isolate_formula boxes (0-1000 page units), padded a little because the boxes clip trailing commas, cut
from the page drawn at 300 dpi. An equation's id is its page and its place in reading order (p03-2)."""
import json
import subprocess
import tempfile
from pathlib import Path

from PIL import Image

DPI = 300
PAD = (6, 8)                    # page units added left/right and above/below (boxes clip commas and exponents)


def boxes(con, document):
    """{page: [(x0, y0, x1, y1)]} of the latest fused run's display formulas, in reading order."""
    run = con.execute("SELECT max(id) FROM runs WHERE stage = 'fuse'").fetchone()[0]
    out = {}
    for page, *box in con.execute("SELECT page, x0, y0, x1, y1 FROM regions WHERE run_id = ? AND document_id = ?"
                                  " AND label = 'isolate_formula' ORDER BY page, y0, x0", (run, document)):
        out.setdefault(page, []).append(tuple(box))
    return out


def page_image(pdf, page):
    with tempfile.TemporaryDirectory() as tmp:
        subprocess.run(["pdftoppm", "-r", str(DPI), "-gray", "-png", "-singlefile", "-f", str(page), "-l", str(page),
                        str(pdf), f"{tmp}/page"], check=True, timeout=300)
        return Image.open(f"{tmp}/page.png").copy()


def crop(img, box):
    x0, y0, x1, y1 = box
    w, h = img.size
    return img.crop((max(0, int((x0 - PAD[0]) * w / 1000)), max(0, int((y0 - PAD[1]) * h / 1000)),
                     min(w, int((x1 + PAD[0]) * w / 1000)), min(h, int((y1 + PAD[1]) * h / 1000))))


def write(con, document, pdf, out):
    """Write <out>/<id>.png for each display equation and <out>/index.json ({id: page, box}); returns the ids."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    index = {}
    for page, found in sorted(boxes(con, document).items()):
        img = page_image(pdf, page)
        for k, box in enumerate(found, 1):
            key = f"p{page:02d}-{k}"
            crop(img, box).save(out / f"{key}.png")
            index[key] = {"page": page, "box": box}
    (out / "index.json").write_text(json.dumps(index, indent=1))
    return list(index)


def load(path):
    """A test set's entries: {id, pdf, page, box, latex, note?} per line."""
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def from_set(entries, out):
    """Write <out>/<id>.png for each entry of a test set, cut from its PDF page at 300 dpi."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    pages = {}
    for e in entries:
        key = (e["pdf"], e["page"])
        if key not in pages:
            pages[key] = page_image(e["pdf"], e["page"])
        crop(pages[key], e["box"]).save(out / f"{e['id']}.png")
