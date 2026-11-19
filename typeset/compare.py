"""How close a typeset page is to its original.

ink     both pages rendered at DPI and thresholded; precision is the share of our ink within TOLERANCE
        pixels of the original's, recall the share of the original's within TOLERANCE of ours, and ink their
        harmonic mean. Rules, figures and images we do not yet set count against recall.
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


def compare(original, page, ours):
    """{ink, precision, recall, words, extra} for our one-page PDF against the original's page."""
    a, b = render(original, page), render(ours, 1)
    if a.size != b.size:
        b = b.resize(a.size)
    ma, mb = ink(a), ink(b)
    precision = float((mb & near(ma)).sum() / max(mb.sum(), 1))
    recall = float((ma & near(mb)).sum() / max(ma.sum(), 1))
    words, extra, _ = textscore.score(text(original, page), text(ours, 1))
    return {"ink": round(2 * precision * recall / max(precision + recall, 1e-9), 4), "precision": round(precision, 4),
            "recall": round(recall, 4), "words": round(words, 4), "extra": round(extra, 4)}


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
