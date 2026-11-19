"""Marks on the page for the typewriter renderer: a Box is laid-out ink (small greyscale masks placed relative to
its left edge and baseline, 255 = full ink) with the width and the height above and below the baseline that
layout uses. Typed glyphs get ribbon texture, uneven strike and a little misalignment; hand-lettered glyphs
are a font's glyph warped and thickened; strokes are smoothed, wobbling pen lines."""
import math
import subprocess
from dataclasses import dataclass, field
from functools import lru_cache

from PIL import Image, ImageChops, ImageDraw, ImageFilter, ImageFont

NOT_A_GLYPH = ""      # a private-use character: no font here draws it, so its mask is the missing-glyph box


@dataclass
class Box:
    w: float
    up: float                       # extent above the baseline
    down: float                     # extent below it
    items: list = field(default_factory=list)      # (x, y, mask): mask's top left, y down from the baseline

    def moved(self, dx, rise):
        """The items moved right by dx and up by rise."""
        return [(x + dx, y - rise, m) for x, y, m in self.items]


def space(w):
    return Box(w, 0, 0)


def hbox(boxes):
    """Boxes side by side on one baseline."""
    out, x = Box(0, 0, 0), 0
    for b in boxes:
        out.items += b.moved(x, 0)
        out.up, out.down = max(out.up, b.up), max(out.down, b.down)
        x += b.w
    out.w = x
    return out


def put(target, box, dx, rise):
    """Add box to target at (dx, rise), growing target's extents."""
    target.items += box.moved(dx, rise)
    target.up = max(target.up, box.up + rise)
    target.down = max(target.down, box.down - rise)
    target.w = max(target.w, dx + box.w)


@lru_cache(maxsize=None)
def font_file(family):
    return subprocess.run(["fc-match", "-f", "%{file}", family], capture_output=True, text=True,
                          check=True).stdout.strip()


@lru_cache(maxsize=None)
def font(family, size):
    return ImageFont.truetype(font_file(family), max(4, int(round(size))))


@lru_cache(maxsize=None)
def has(family, ch):
    """Whether the family draws ch (its mask differs from the missing-glyph box)."""
    f = font(family, 40)
    mask = f.getmask(ch)
    missing = f.getmask(NOT_A_GLYPH)
    return mask.size != missing.size or bytes(mask) != bytes(missing)


def glyph_mask(f, ch, pad):
    """ch drawn white on black with its baseline at (pad, ascent + pad); returns (mask, ascent + pad)."""
    ascent, descent = f.getmetrics()
    width = int(f.getlength(ch)) + 1
    img = Image.new("L", (width + 2 * pad, ascent + descent + 2 * pad))
    ImageDraw.Draw(img).text((pad, ascent + pad), ch, font=f, fill=255, anchor="ls")
    return img, ascent + pad


def ribbon(mask, rng, ink, grain):
    """Typed ink: the mask scaled to this strike's darkness and mottled by the ribbon's weave."""
    noise = Image.frombytes("L", mask.size, rng.randbytes(mask.width * mask.height))
    noise = noise.filter(ImageFilter.GaussianBlur(0.6)).point(lambda v: int(255 * (1 - grain * v / 255)))
    return ImageChops.multiply(mask.point(lambda v: int(v * ink)), noise)


def affine(img, origin, tilt, shear, scale):
    """img turned by tilt degrees, sheared and scaled about origin (a hand's slant and size)."""
    a = math.radians(tilt)
    m = [[scale * math.cos(a), scale * (math.sin(a) + shear)], [-scale * math.sin(a), scale * math.cos(a)]]
    det = m[0][0] * m[1][1] - m[0][1] * m[1][0]
    inv = [[m[1][1] / det, -m[0][1] / det], [-m[1][0] / det, m[0][0] / det]]
    ox, oy = origin
    c = ox - inv[0][0] * ox - inv[0][1] * oy
    f = oy - inv[1][0] * ox - inv[1][1] * oy
    return img.transform(img.size, Image.AFFINE, (inv[0][0], inv[0][1], c, inv[1][0], inv[1][1], f),
                         resample=Image.BILINEAR)


def chaikin(points, rounds=3):
    """A polyline's corners cut until it reads as a smooth curve (ends kept)."""
    for _ in range(rounds):
        out = [points[0]]
        for (x0, y0), (x1, y1) in zip(points, points[1:]):
            out += [(0.75 * x0 + 0.25 * x1, 0.75 * y0 + 0.25 * y1), (0.25 * x0 + 0.75 * x1, 0.25 * y0 + 0.75 * y1)]
        points = out + [points[-1]]
    return points


def wobble(points, rng, amount):
    """Points nudged by a slowly varying offset, as a hand drifts along a line."""
    phase, freq = rng.uniform(0, 2 * math.pi), rng.uniform(0.5, 1.5)
    n = max(1, len(points) - 1)
    return [(x + amount * math.sin(phase + freq * 6.3 * i / n), y + amount * math.cos(phase * 1.7 + freq * 5 * i / n))
            for i, (x, y) in enumerate(points)]


def strokes(paths, width, ink, rng, smooth=True):
    """Pen strokes along paths (lists of (x, y), y down from the baseline) as a Box."""
    paths = [wobble(chaikin(p) if smooth and len(p) > 2 else p, rng, width * 0.3) for p in paths]
    xs = [x for p in paths for x, _ in p]
    ys = [y for p in paths for _, y in p]
    pad = int(width) + 2
    x0, y0 = math.floor(min(xs)) - pad, math.floor(min(ys)) - pad
    img = Image.new("L", (math.ceil(max(xs)) - x0 + pad, math.ceil(max(ys)) - y0 + pad))
    draw = ImageDraw.Draw(img)
    for p in paths:
        draw.line([(x - x0, y - y0) for x, y in p], fill=int(255 * ink), width=max(1, int(round(width))),
                  joint="curve")
    return Box(max(xs) + width / 2, -min(ys) + width / 2, max(ys) + width / 2, [(x0, y0, img)])


def render(box, border=4):
    """The box's ink as a greyscale image, black on white, cut to its marks with a border."""
    if not box.items:
        return None
    x0 = min(x for x, _, _ in box.items)
    y0 = min(y for _, y, _ in box.items)
    x1 = max(x + m.width for x, _, m in box.items)
    y1 = max(y + m.height for _, y, m in box.items)
    x0, y0 = x0 - border, y0 - border
    canvas = Image.new("L", (int(x1 - x0) + border + 2, int(y1 - y0) + border + 2))
    for x, y, m in box.items:
        left, top = int(round(x - x0)), int(round(y - y0))
        region = canvas.crop((left, top, left + m.width, top + m.height))
        canvas.paste(ImageChops.lighter(region, m), (left, top))
    bbox = canvas.point(lambda v: 255 if v > 64 else 0).getbbox()
    if not bbox:
        return None
    canvas = canvas.crop((max(0, bbox[0] - border), max(0, bbox[1] - border),
                          min(canvas.width, bbox[2] + border), min(canvas.height, bbox[3] + border)))
    return ImageChops.invert(canvas)
