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
SCANNED, DIGITAL = ("scan", "scan-ocr"), ("digital", "digital-over-image")
TEACHER = """SELECT r.id, r.document_id, r.page, r.x0, r.y0, r.x1, r.y1, r.extra FROM regions r
              JOIN runs u ON u.id = r.run_id JOIN pages p ON p.document_id = r.document_id AND p.page = r.page
              WHERE u.stage = 'layout:paddle-vl' AND r.label IN ('display_formula', 'formula')
              AND p.kind IN ({kinds}) AND u.id > ? ORDER BY r.document_id, r.page"""


def tested(con):
    """Documents with an equation test set: never trained on."""
    import json as _json
    from pathlib import Path
    paths = {_json.loads(line)["pdf"] for f in Path("eqbench/sets").glob("*.jsonl") for line in f.open()}
    return {d for (d,) in con.execute(f"SELECT document_id FROM files WHERE path IN ({','.join('?' * len(paths))})",
                                       sorted(paths))}


def split_of(doc, page=None):
    """"val" for a VAL share of documents, or of pages when page is given (a set of a few books, where one
    document held out would be most of it), by a hash of the id; otherwise "train"."""
    import hashlib
    key = str(doc) if page is None else f"{doc}-{page}"
    return "val" if int(hashlib.sha256(key.encode()).hexdigest()[:8], 16) / 0xFFFFFFFF < VAL else "train"


def readings(con, since_run=0, kinds=SCANNED, verdicts=None):
    """{(document, page): [(box, canonical LaTeX, teacher's LaTeX, glyph verdict)]} of the teacher's formulas
    on pages of those kinds that the grammar can say, test-set documents left out, and those the glyph check
    failed (verdicts: {region id: "pass", "fail" or "unchecked"}, from scripts/glyph-check.py)."""
    import json as _json
    from equations.papers import canonical
    from typeset import teacher
    skip, out = tested(con), {}
    query = TEACHER.format(kinds=", ".join(f"'{k}'" for k in kinds))
    for rid, doc, page, x0, y0, x1, y1, extra in con.execute(query, (since_run,)):
        verdict = (verdicts or {}).get(str(rid))
        if verdict == "fail":
            continue
        text = (_json.loads(extra or "{}").get("content") or "").strip()
        bare = teacher.TAGS.sub("", teacher.WRAPPERS.sub("", text)).strip()
        latex = canonical(bare, 3, 200) if bare and doc not in skip else None
        if latex:
            out.setdefault((doc, page), []).append(((x0, y0, x1, y1), latex, text, verdict))
    return out


def kept(crop, latex):
    """The best match of latex's drawings in LOOKS against crop."""
    from equations import render
    drawn = [render.render([latex], look, 12, 300)[0] for look in LOOKS]
    return max((match(crop, d) for d in drawn if d is not None), default=0.0)


def tasks(con, since_run=0, kinds=SCANNED, verdicts=None):
    """One task per page with readings from runs after since_run: (document, page, PDF path, Tesseract line
    heights, readings), all the database work done here so workers need none."""
    from corpus.db import ROOT
    out = []
    for (doc, page), found in sorted(readings(con, since_run, kinds, verdicts).items()):
        pdf = ROOT / con.execute("SELECT path FROM files WHERE document_id = ? AND missing = 0 LIMIT 1", (doc,)).fetchone()[0]
        heights = sorted(y1 - y0 for y0, y1 in con.execute(
            "SELECT r.y0, r.y1 FROM regions r JOIN runs u ON u.id = r.run_id WHERE u.stage = 'layout:tesseract'"
            " AND r.document_id = ? AND r.page = ? AND r.label = 'line'", (doc, page)))
        out.append((doc, page, str(pdf), heights, found))
    return out


def page_crops(task):
    """A page's kept crops: (document, page, [(key, PNG bytes, metadata)], unlike count)."""
    import io
    from eqbench.crops import crop, page_image
    doc, page, pdf, heights, found = task
    img = page_image(pdf, page)
    height_pt = img.height * 72 / 300
    size = round(heights[len(heights) // 2] * height_pt / 1000 / LINE_EM, 2) if heights else 10.0
    keep, unlike = [], 0
    for k, (box, latex, raw, verdict) in enumerate(found):
        cut = crop(img, box)
        score = kept(cut, latex)
        if score < THRESHOLD:
            unlike += 1
            continue
        png = io.BytesIO()
        cut.save(png, "PNG", optimize=True)
        keep.append((f"{doc}-{page}-{k}", png.getvalue(),
                     {"latex": latex, "renderer": "page", "size": size, "dpi": 300, "document": doc, "page": page,
                      "box": list(box), "teacher": raw, "glyphs": verdict, "match": round(score, 3), "width": cut.width,
                      "height": cut.height}))
    return doc, page, keep, unlike


def build(con, out, say=print, since_run=0, jobs=1, by_page=False, kinds=SCANNED, verdicts=None):
    """Write OUT/<split>/<n>.tar of the teacher's scanned-page readings (from runs after since_run) that match
    their crops (renderer "page", so the reader frames them as the page cut them), reading pages in jobs
    processes (by_page: hold out pages, not documents, for validation; kinds: the page kinds, SCANNED or
    DIGITAL; verdicts: the glyph check's, whose failed readings are left out); returns counts."""
    import json as _json
    import tarfile
    from collections import Counter
    from multiprocessing import Pool
    from pathlib import Path
    from equations.build import add
    from linedata import held
    counts, n, tars, out = Counter(), Counter(), {}, Path(out)
    never = held.documents(con)
    with Pool(jobs) as pool:
        for doc, page, keep, unlike in pool.imap(page_crops, tasks(con, since_run, kinds, verdicts), chunksize=4):
            split = "val" if doc in never else split_of(doc, page if by_page else None)
            counts["kept"] += len(keep)
            counts["unlike"] += unlike
            for key, png, meta in keep:
                if split not in tars or n[split] % PER_TAR == 0:
                    if split in tars:
                        tars[split].close()
                    (out / split).mkdir(parents=True, exist_ok=True)
                    tars[split] = tarfile.open(out / split / f"{n[split] // PER_TAR}.tar", "w")
                add(tars[split], f"{key}.png", png)
                add(tars[split], f"{key}.json", _json.dumps(meta, ensure_ascii=False).encode())
                n[split] += 1
            say(_json.dumps({"document": doc, "page": page, **counts}))
    for t in tars.values():
        t.close()
    return dict(counts, **{f"written_{k}": v for k, v in n.items()})
