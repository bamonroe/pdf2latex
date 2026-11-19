"""Turn a clean page render into a synthetic scan, deterministically, and move ground truth with it.

A profile is applied in scanner order: dark border, tilt, optical blur, sensor noise, dust specks, then
either JPEG compression (grey scans) or a fixed threshold (1-bit scans). Only the tilt moves content, so
ground-truth boxes are rotated with the same transform and replaced by their enclosing boxes.
"""
import io
import math
import random
from dataclasses import dataclass, replace

from PIL import Image, ImageChops, ImageDraw, ImageFilter


@dataclass(frozen=True)
class Profile:
    tilt: float = 0.0          # degrees, counter-clockwise as displayed
    blur: float = 0.0          # Gaussian radius in pixels at 300 dpi
    noise: int = 0             # peak amplitude of uniform grey noise
    specks: int = 0            # small dust specks per page
    blobs: int = 0             # larger blots per page
    border: bool = False       # dark gutter and top-edge shadow
    threshold: int = 0         # >0: binarise at this grey level, like a 1-bit scan
    jpeg: int = 0              # >0: JPEG quality for a grey scan


PROFILES = {
    "clean": Profile(),
    "light": Profile(tilt=0.3, blur=0.5, noise=10, specks=150, jpeg=75),
    "heavy": Profile(tilt=1.0, blur=0.9, noise=25, specks=1200, blobs=40, border=True, threshold=150),
}


def rotate_point(x, y, w, h, deg):
    """Where pixel (x, y) lands after Image.rotate(deg) about the centre (y down)."""
    t, cx, cy = math.radians(deg), w / 2, h / 2
    dx, dy = x - cx, y - cy
    return cx + dx * math.cos(t) + dy * math.sin(t), cy - dx * math.sin(t) + dy * math.cos(t)


def rotate_box(box, w, h, deg):
    """Enclosing box, in 0-1000 units, of a 0-1000 box after the page is rotated."""
    if not deg:
        return list(box)
    px = [(box[0] * w / 1000, box[1] * h / 1000), (box[2] * w / 1000, box[1] * h / 1000),
          (box[0] * w / 1000, box[3] * h / 1000), (box[2] * w / 1000, box[3] * h / 1000)]
    pts = [rotate_point(x, y, w, h, deg) for x, y in px]
    return [min(p[0] for p in pts) * 1000 / w, min(p[1] for p in pts) * 1000 / h,
            max(p[0] for p in pts) * 1000 / w, max(p[1] for p in pts) * 1000 / h]


def add_border(img):
    w, h = img.size
    shade = Image.new("L", img.size, 40)
    mask = Image.new("L", img.size, 0)
    draw = ImageDraw.Draw(mask)
    for i in range(int(.03 * w)):           # gutter shadow fading in from the left edge
        draw.line([(i, 0), (i, h)], fill=255 - i * 255 // int(.03 * w))
    for j in range(int(.012 * h)):          # thin shadow along the top
        draw.line([(0, j), (w, j)], fill=max(255 - j * 255 // int(.012 * h), 0))
    return Image.composite(shade, img, mask)


def add_noise(img, amp, rng):
    w, h = img.size
    raw = Image.frombytes("L", (w, h), rng.randbytes(w * h))
    noise = raw.point(lambda v: 128 + (v - 128) * amp // 128)
    return ImageChops.add(img, noise, scale=1, offset=-128)


def add_specks(img, count, rmin, rmax, rng):
    draw = ImageDraw.Draw(img)
    w, h = img.size
    for _ in range(count):
        x, y, r = rng.uniform(0, w), rng.uniform(0, h), rng.uniform(rmin, rmax)
        draw.ellipse([x - r, y - r, x + r, y + r], fill=rng.randint(0, 60))
    return img


def degrade(img, profile, seed):
    """A degraded greyscale copy of img; the same seed gives the same scan."""
    rng = random.Random(seed)
    img = img.convert("L")
    if profile.border:
        img = add_border(img)
    if profile.tilt:
        img = img.rotate(profile.tilt, resample=Image.BICUBIC, fillcolor=255)
    if profile.blur:
        img = img.filter(ImageFilter.GaussianBlur(profile.blur))
    if profile.noise:
        img = add_noise(img, profile.noise, rng)
    img = add_specks(img, profile.specks, 0.5, 2.5, rng)
    img = add_specks(img, profile.blobs, 3, 6, rng)
    if profile.threshold:
        img = img.point(lambda v: 0 if v < profile.threshold else 255)
    if profile.jpeg:
        buf = io.BytesIO()
        img.save(buf, "JPEG", quality=profile.jpeg)
        img = Image.open(io.BytesIO(buf.getvalue())).convert("L")
    return img


LETTER_300DPI = (2550, 3300)


def line_profile(profile, size, page=LETTER_300DPI):
    """The profile for a line crop of size (pixels at 300 dpi): no tilt or border, since lines are cut from
    deskewed pages, and specks and blots scaled to the crop's share of a page."""
    share = size[0] * size[1] / (page[0] * page[1])
    return replace(profile, tilt=0.0, border=False, specks=round(profile.specks * share),
                   blobs=round(profile.blobs * share))


def degrade_line(img, name, seed):
    """A line crop as it would look cut from a scan at the named profile; the same seed gives the same crop."""
    return degrade(img, line_profile(PROFILES[name], img.size), seed)
