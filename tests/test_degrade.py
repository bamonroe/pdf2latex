"""Synthetic-scan transforms keep ground truth on the content they describe."""
from PIL import Image, ImageDraw

from layoutbench.degrade import PROFILES, degrade, rotate_box, rotate_point


def dark_centroid(img):
    w, _ = img.size
    pts = [(i % w, i // w) for i, v in enumerate(img.getdata()) if v < 128]
    return sum(p[0] for p in pts) / len(pts), sum(p[1] for p in pts) / len(pts)


def test_rotate_point_matches_pillow():
    img = Image.new("L", (400, 600), 255)
    ImageDraw.Draw(img).rectangle([60, 80, 70, 90], fill=0)
    x, y = dark_centroid(img.rotate(5, resample=Image.BICUBIC, fillcolor=255))
    ex, ey = rotate_point(65, 85, 400, 600, 5)
    assert abs(x - ex) < 1 and abs(y - ey) < 1


def test_rotate_box_without_tilt_is_identity():
    assert rotate_box([10, 20, 30, 40], 100, 100, 0) == [10, 20, 30, 40]


def test_degrade_is_deterministic():
    img = Image.new("L", (300, 400), 255)
    ImageDraw.Draw(img).text((20, 20), "Layout", fill=0)
    a, b = degrade(img, PROFILES["heavy"], 7), degrade(img, PROFILES["heavy"], 7)
    assert a.tobytes() == b.tobytes()
