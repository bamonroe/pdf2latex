"""Remove specks from a scanned page: dark connected clusters of at most `size` pixels become white.

This is unpaper's noise filter (--noisefilter-intensity) without the rest of unpaper, done with scipy in a
fraction of a second where unpaper's filter takes over ten seconds on a 300 dpi library scan. Nothing
moves, so boxes found on the cleaned image are in the original coordinates.
"""
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage

DARK = 128      # gray level below which a pixel is ink
EIGHT = np.ones((3, 3), dtype=bool)


def despeckle(pixels, size=30):
    """A copy of a grayscale array with dark clusters of at most size pixels (8-connected) set to white."""
    dark = pixels < DARK
    labels, n = ndimage.label(dark, structure=EIGHT)
    if not n:
        return pixels.copy()
    counts = np.bincount(labels.ravel())
    small = counts <= size
    small[0] = False  # the background
    out = pixels.copy()
    out[small[labels]] = 255
    return out


def clean(image, out, size=30):
    """Write a despeckled copy of image to out; returns out."""
    pixels = np.asarray(Image.open(image).convert("L"))
    Image.fromarray(despeckle(pixels, size)).save(out)
    return Path(out)
