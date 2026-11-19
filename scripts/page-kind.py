#!/usr/bin/env python3
"""Classify every page of every PDF as born digital or scanned, from the PDF's own structure.

usage: scripts/dev.sh run python3 scripts/page-kind.py PDF_OR_DIR... --out FILE.jsonl [--jobs N]

Writes one JSON line per document with per-page signals and a kind for each page, then prints a
corpus summary. See docs/architecture.md#page-kinds for the rules.
"""
import argparse
import json
import re
import subprocess
import sys
from collections import Counter
from multiprocessing import Pool
from pathlib import Path

from pypdf import PdfReader

SCAN_COVER = 0.7      # images cover at least this share of the page
SCAN_PPI = 100        # ...at a resolution typical of a scan
VISIBLE = 0.6        # share of the page's ink that disappears when text is not drawn
INVISIBLE = re.compile(rb"(?<![\d.])3\s+Tr\b")


def run(*cmd, timeout=300):
    return subprocess.run(cmd, capture_output=True, timeout=timeout, check=False).stdout.decode("utf-8", "replace")


def page_sizes(pdf):
    """Area in square points of each page, from pdfinfo."""
    out = run("pdfinfo", "-f", "1", "-l", "100000", str(pdf))
    return {int(n): float(w) * float(h) for n, w, h in re.findall(r"Page\s+(\d+) size:\s+([\d.]+) x ([\d.]+)", out)}


def image_cover(pdf):
    """Share of each page covered by images drawn at scan-like resolution, from pdfimages -list."""
    cover, sizes = Counter(), page_sizes(pdf)
    for line in run("pdfimages", "-list", str(pdf)).splitlines()[2:]:
        f = line.split()
        # count ppi from the end: an inline image's object ID is one field ("[inline]"), not two
        if len(f) < 13 or f[2] != "image" or not all(v.replace(".", "").isdigit() for v in f[3:5] + f[-4:-2]):
            continue
        page, w, h, xppi, yppi = int(f[0]), int(f[3]), int(f[4]), float(f[-4]), float(f[-3])
        if min(xppi, yppi) >= SCAN_PPI and sizes.get(page):
            cover[page] += (w / xppi * 72) * (h / yppi * 72) / sizes[page]
    return sizes, {p: min(1.0, c) for p, c in cover.items()}


def word_counts(pdf):
    pages = run("pdftotext", "-q", str(pdf), "-").split("\f")
    return {n: len(t.split()) for n, t in enumerate(pages, 1)}


def gray(pdf, n, text):
    cmd = ["gs", "-q", "-dSAFER", "-dNOPAUSE", "-dBATCH", "-sDEVICE=pgmraw", "-r36", f"-dFirstPage={n}", f"-dLastPage={n}"]
    raw = subprocess.run(cmd + ([] if text else ["-dFILTERTEXT"]) + ["-sOutputFile=-", str(pdf)],
                         capture_output=True, timeout=300, check=False).stdout
    return raw.split(maxsplit=4)[4] if raw.startswith(b"P5") else b""


def text_visible(pdf, n):
    """Share of the page's ink that comes from its text layer: render with and without text and compare.
    Hidden OCR text (render mode 3, text under the image, clipped) leaves the page unchanged."""
    a, b = gray(pdf, n, True), gray(pdf, n, False)
    ink = sum(v < 128 for v in a)
    if not ink or len(a) != len(b):
        return None
    return round(sum(abs(x - y) > 48 for x, y in zip(a, b)) / ink, 3)


def font_embedded(font):
    font = font.get_object()
    if font.get("/Subtype") == "/Type3":
        return True
    if font.get("/Subtype") == "/Type0":
        font = font["/DescendantFonts"][0].get_object()
    desc = font.get("/FontDescriptor")
    return bool(desc) and any(k in desc.get_object() for k in ("/FontFile", "/FontFile2", "/FontFile3"))


def streams(page):
    """The page's content plus its form XObjects, one level deep (OCR layers sometimes live in a form)."""
    data = [page.get_contents().get_data()] if page.get_contents() else []
    xobjects = (page.get("/Resources") or {}).get("/XObject") or {}
    for x in xobjects.get_object().values():
        x = x.get_object()
        if x.get("/Subtype") == "/Form":
            data.append(x.get_data())
    return data


def text_layer(page):
    """(any invisible text, every font embedded, font names) for one page."""
    fonts = ((page.get("/Resources") or {}).get("/Font") or {})
    fonts = fonts.get_object() if fonts else {}
    names = sorted({str(f.get_object().get("/BaseFont", "?")) for f in fonts.values()})
    embedded = all(font_embedded(f) for f in fonts.values())
    invisible = any(INVISIBLE.search(s) for s in streams(page))
    return invisible, embedded, names


def kind(cover, words, visible):
    if cover >= SCAN_COVER:
        if words == 0:
            return "scan"
        return "digital-over-image" if visible is not None and visible >= VISIBLE else "scan-ocr"
    return "digital" if words else "no-text"


def metadata(reader):
    meta = reader.metadata or {}
    return {k: str(meta.get(f"/{k}", "") or "") for k in ("Creator", "Producer")}


def classify(pdf):
    record = {"file": str(pdf)}
    try:
        reader = PdfReader(pdf)
        if reader.is_encrypted:
            reader.decrypt("")
        record.update(metadata(reader))
        sizes, cover = image_cover(pdf)
        words = word_counts(pdf)
        pages = []
        for n, page in enumerate(reader.pages, 1):
            try:
                invisible, embedded, fonts = text_layer(page)
            except Exception:  # a damaged page still gets a kind from images and words
                invisible, embedded, fonts = False, True, []
            c, w = round(cover.get(n, 0.0), 3), words.get(n, 0)
            visible = text_visible(pdf, n) if c >= SCAN_COVER and w else None
            pages.append({"page": n, "kind": kind(c, w, visible), "image_cover": c, "words": w,
                          "text_visible": visible, "invisible_text": invisible, "fonts_embedded": embedded,
                          "fonts": fonts[:8]})
        record["pages"] = pages
    except Exception as e:
        record["error"] = f"{type(e).__name__}: {e}"
    return record


def doc_kind(record):
    kinds = Counter(p["kind"] for p in record.get("pages", []))
    if not kinds:
        return "error"
    scanned = kinds["scan"] + kinds["scan-ocr"]
    if scanned == 0:
        return "digital"
    return "scanned" if scanned >= sum(kinds.values()) - 1 else "mixed"


def pdfs(paths):
    for p in map(Path, paths):
        yield from sorted(p.rglob("*.pdf")) if p.is_dir() else [p]


def summarise(records):
    pages = Counter(p["kind"] for r in records for p in r.get("pages", []))
    docs = Counter(doc_kind(r) for r in records)
    covers = sum(1 for r in records if doc_kind(r) == "scanned" and r["pages"]
                 and r["pages"][0]["kind"] not in ("scan", "scan-ocr"))
    print(f"documents: {dict(docs)}  (scanned with a digital first page: {covers})")
    print(f"pages: {dict(pages)}")


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("paths", nargs="+")
    ap.add_argument("--out", required=True)
    ap.add_argument("--jobs", type=int, default=8)
    args = ap.parse_args()
    records = []
    with Pool(args.jobs) as pool, open(args.out, "w") as out:
        for i, record in enumerate(pool.imap_unordered(classify, pdfs(args.paths)), 1):
            records.append(record)
            out.write(json.dumps(record) + "\n")
            if i % 100 == 0:
                print(f"{i} documents", file=sys.stderr, flush=True)
    summarise(records)


if __name__ == "__main__":
    main()
