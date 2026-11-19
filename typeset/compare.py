"""How close a typeset page is to its original.

ink     both pages rendered at DPI and thresholded; precision is the share of our ink within TOLERANCE
        pixels of the original's, recall the share of the original's within TOLERANCE of ours, and ink their
        harmonic mean. Rules, figures and images we do not yet set count against recall.
maths_ink  ink, counted only inside the page's display formulas (DocLayout-YOLO's isolate_formula boxes)
words   the share of the original's words read back from our PDF in order, and the share of ours not in
        the original, as layoutbench.textscore scores OCR. Both are read in poppler's reading order, not
        -layout's, which interleaves columns line by line and so would score different line breaks as
        scrambled text.
"""
import subprocess
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter

from layoutbench import textscore

DPI = 100
TOLERANCE = 2


def render(pdf, page, dpi=DPI):
    with tempfile.TemporaryDirectory() as tmp:
        subprocess.run(["pdftoppm", "-q", "-r", str(dpi), "-gray", "-f", str(page), "-l", str(page), "-singlefile",
                        str(pdf), f"{tmp}/p"], check=True, timeout=300)
        img = Image.open(f"{tmp}/p.pgm")
        img.load()
        return img


def ink(img):
    return np.asarray(img) < 160


def near(mask):
    """Pixels within TOLERANCE of ink."""
    img = Image.fromarray((mask * 255).astype(np.uint8)).filter(ImageFilter.MaxFilter(2 * TOLERANCE + 1))
    return np.asarray(img) > 0


def text(pdf, page):
    return subprocess.run(["pdftotext", "-q", "-f", str(page), "-l", str(page), str(pdf), "-"],
                          capture_output=True, text=True, timeout=300).stdout


def overlap(ma, mb, keep=None):
    """(precision, recall, F1) of ink mb against ma, within TOLERANCE, counting only pixels in keep."""
    keep = np.ones_like(ma) if keep is None else keep
    precision = float((mb & near(ma) & keep).sum() / max((mb & keep).sum(), 1))
    recall = float((ma & near(mb) & keep).sum() / max((ma & keep).sum(), 1))
    return precision, recall, 2 * precision * recall / max(precision + recall, 1e-9)


def area(shape, boxes):
    """A mask of the boxes (0-1000 page units)."""
    m = np.zeros(shape, bool)
    h, w = shape
    for x0, y0, x1, y1 in boxes:
        m[int(y0 * h / 1000):int(y1 * h / 1000) + 1, int(x0 * w / 1000):int(x1 * w / 1000) + 1] = True
    return m


def compare(original, page, ours, maths=()):
    """{ink, precision, recall, words, extra} for our one-page PDF against the original's page, and
    maths_ink, ink overlap inside the display-formula boxes maths (0-1000 units), when there are any."""
    a, b = render(original, page), render(ours, 1)
    if a.size != b.size:
        b = b.resize(a.size)
    ma, mb = ink(a), ink(b)
    precision, recall, f1 = overlap(ma, mb)
    words, extra, _ = textscore.score(text(original, page), text(ours, 1))
    out = {"ink": round(f1, 4), "precision": round(precision, 4), "recall": round(recall, 4),
           "words": round(words, 4), "extra": round(extra, 4)}
    if maths:
        out["maths_ink"] = round(overlap(ma, mb, area(ma.shape, maths))[2], 4)
    return out


def overlay(original, page, ours, out):
    """An image of both pages' ink: the original's red, ours blue, both black."""
    a, b = render(original, page), render(ours, 1)
    b = b.resize(a.size) if a.size != b.size else b
    ma, mb = ink(a), ink(b)
    rgb = np.full(ma.shape + (3,), 255, np.uint8)
    rgb[ma & ~mb] = (220, 30, 30)
    rgb[mb & ~ma] = (30, 60, 220)
    rgb[ma & mb] = (0, 0, 0)
    Image.fromarray(rgb).save(out)
