"""Training crops from the teacher's readings of the corpus's own scanned display formulas (PaddleOCR-VL,
typeset.teacher), kept only when its LaTeX, drawn, looks like the crop.

The check (match): the LaTeX drawn by pdfLaTeX (equations.render) and the crop are each cut to their ink and
scaled to the crop's ink box; the score is the F1 of their ink within TOLERANCE of the box's height. A drawing
in another font matches its own equation far better than another one (calibrated on the test sets, whose
labels are known: see docs/architecture.md#equation-reader).
"""
import numpy as np
from PIL import Image, ImageFilter

INK = 160
TOLERANCE = 0.04        # share of the ink box's height a pixel may be off and still count
SIDE = 64               # the ink boxes are compared at this height (their width kept in proportion)


def mask(img):
    """The ink of a greyscale image, cut to its box (None for an empty one)."""
    a = np.asarray(img.convert("L")) < INK
    ys, xs = np.nonzero(a)
    if not len(ys):
        return None
    return a[ys.min():ys.max() + 1, xs.min():xs.max() + 1]


def scaled(m, size):
    return np.asarray(Image.fromarray(m.astype(np.uint8) * 255).resize(size, Image.BILINEAR)) > 64


def near(m, r):
    return np.asarray(Image.fromarray(m.astype(np.uint8) * 255).filter(ImageFilter.MaxFilter(2 * r + 1))) > 0


def match(crop, drawn):
    """The ink F1 of drawn (the LaTeX's drawing) against crop, both cut to their ink and scaled alike."""
    a, b = mask(crop), mask(drawn)
    if a is None or b is None:
        return 0.0
    h = SIDE
    w = max(8, round(a.shape[1] * h / a.shape[0]))
    a, b = scaled(a, (w, h)), scaled(b, (w, h))
    r = max(1, round(TOLERANCE * h))
    precision = (b & near(a, r)).sum() / max(b.sum(), 1)
    recall = (a & near(b, r)).sum() / max(a.sum(), 1)
    return float(2 * precision * recall / max(precision + recall, 1e-9))


THRESHOLD = 0.7         # best match over LOOKS to keep a reading (test sets: half the true labels, 3% of others)
LOOKS = ("cm", "times")
PER_TAR = 1000
VAL = 0.02              # share of documents (by a hash of the id) held out for validation
LINE_EM = 1.15          # a Tesseract line box's height (ink, ascender to descender) over the text's em
TEACHER = """SELECT r.document_id, r.page, r.x0, r.y0, r.x1, r.y1, r.extra FROM regions r
              JOIN runs u ON u.id = r.run_id JOIN pages p ON p.document_id = r.document_id AND p.page = r.page
              WHERE u.stage = 'layout:paddle-vl' AND r.label IN ('display_formula', 'formula')
              AND p.kind IN ('scan', 'scan-ocr') ORDER BY r.document_id, r.page"""


def tested(con):
    """Documents with an equation test set: never trained on."""
    import json as _json
    from pathlib import Path
    paths = {_json.loads(line)["pdf"] for f in Path("eqbench/sets").glob("*.jsonl") for line in f.open()}
    return {d for (d,) in con.execute(f"SELECT document_id FROM files WHERE path IN ({','.join('?' * len(paths))})",
                                       sorted(paths))}


def points(con, doc, page, height_pt):
    """The page's body text size in points, from its Tesseract lines' median height (None without them)."""
    hs = sorted(y1 - y0 for y0, y1 in con.execute(
        "SELECT r.y0, r.y1 FROM regions r JOIN runs u ON u.id = r.run_id WHERE u.stage = 'layout:tesseract'"
        " AND r.document_id = ? AND r.page = ? AND r.label = 'line'", (doc, page)))
    return round(hs[len(hs) // 2] * height_pt / 1000 / LINE_EM, 2) if hs else None


def split_of(doc):
    import hashlib
    return "val" if int(hashlib.sha256(str(doc).encode()).hexdigest()[:8], 16) / 0xFFFFFFFF < VAL else "train"


def readings(con):
    """{(document, page): [(box, canonical LaTeX, teacher's LaTeX)]} of the teacher's scanned-page formulas the
    grammar can say, test-set documents left out."""
    import json as _json
    from equations.papers import canonical
    from typeset import teacher
    skip, out = tested(con), {}
    for doc, page, x0, y0, x1, y1, extra in con.execute(TEACHER):
        text = (_json.loads(extra or "{}").get("content") or "").strip()
        bare = teacher.TAGS.sub("", teacher.WRAPPERS.sub("", text)).strip()
        latex = canonical(bare, 3, 200) if bare and doc not in skip else None
        if latex:
            out.setdefault((doc, page), []).append(((x0, y0, x1, y1), latex, text))
    return out


def kept(crop, latex):
    """The best match of latex's drawings in LOOKS against crop."""
    from equations import render
    drawn = [render.render([latex], look, 12, 300)[0] for look in LOOKS]
    return max((match(crop, d) for d in drawn if d is not None), default=0.0)


def build(con, out, say=print):
    """Write OUT/<split>/<n>.tar of the teacher's scanned-page readings that match their crops (renderer "page",
    so the reader frames them as the page cut them); returns counts."""
    import io
    import json as _json
    import tarfile
    from collections import Counter
    from pathlib import Path
    from corpus.db import ROOT
    from eqbench.crops import crop, page_image
    from equations.build import add
    counts, n, tars = Counter(), Counter(), {}
    out = Path(out)
    for (doc, page), found in sorted(readings(con).items()):
        pdf = ROOT / con.execute("SELECT path FROM files WHERE document_id = ? AND missing = 0 LIMIT 1", (doc,)).fetchone()[0]
        img = page_image(pdf, page)
        size = points(con, doc, page, img.height * 72 / 300) or 10.0
        split = split_of(doc)
        for k, (box, latex, raw) in enumerate(found):
            cut = crop(img, box)
            score = kept(cut, latex)
            counts["kept" if score >= THRESHOLD else "unlike"] += 1
            if score < THRESHOLD:
                continue
            if split not in tars or n[split] % PER_TAR == 0:
                if split in tars:
                    tars[split].close()
                (out / split).mkdir(parents=True, exist_ok=True)
                tars[split] = tarfile.open(out / split / f"{n[split] // PER_TAR}.tar", "w")
            png = io.BytesIO()
            cut.save(png, "PNG", optimize=True)
            key = f"{doc}-{page}-{k}"
            meta = {"latex": latex, "renderer": "page", "size": size, "dpi": 300, "document": doc, "page": page,
                    "box": list(box), "teacher": raw, "match": round(score, 3), "width": cut.width, "height": cut.height}
            add(tars[split], f"{key}.png", png.getvalue())
            add(tars[split], f"{key}.json", _json.dumps(meta, ensure_ascii=False).encode())
            n[split] += 1
        say(_json.dumps({"document": doc, "page": page, **counts}))
    for t in tars.values():
        t.close()
    return dict(counts, **{f"written_{k}": v for k, v in n.items()})
