"""What a crop of a real scan holds besides its equation: clipped neighbouring lines, a loose margin and
the print's texture.

Test crops are cut from a layout box padded a little (eqbench/crops.py), so they catch the bottom of the
prose line above or the top of the line below, carry more paper than a tight render, and show grey paper,
soft edges and type that printed thicker or thinner than drawn. Training crops get the same at load time,
on the scaled image (EM pixels to the em), seeded with the equation."""
import functools
import io
import random

from PIL import Image, ImageFilter

from lineocr.shards import samples, shards

PROSE_ROOT = "state/lines/v1"   # born-digital text lines at 300 dpi (scripts/line-data.py)
PROSE_EM = 300 * 10 / 72        # their em in pixels, taken as 10 point text
NEIGHBOUR = 0.35                # chance of a clipped line above, and again below
SHOWN = (0.15, 0.6)             # share of the neighbour's height in the crop
GAP = (0.15, 0.6)               # paper between it and the equation, in ems
MARGIN = (1, 16), (1, 20)       # paper on each side, pixels: left/right, top/bottom


@functools.lru_cache(maxsize=4)
def prose(scale, count=400, root=PROSE_ROOT, spread=8):
    """Up to count body-text lines (grey PIL images, scaled by scale from 300 dpi), an even share from each of
    spread training shards across the set; headings and short lines are left out."""
    found = shards(root, "train")
    lines = []
    for path in found[::max(1, len(found) // spread)][:spread]:
        taken = 0
        for _, png, meta in samples(path):
            if body(meta):
                img = Image.open(io.BytesIO(png)).convert("L")
                lines.append(img.resize((max(1, round(img.width * scale)), max(1, round(img.height * scale)))))
                taken += 1
                if taken >= count // spread:
                    break
    return tuple(lines)


def body(meta):
    """Whether a line is body text: words, not maths, and no taller than 10 to 12 point type sets."""
    return not meta["math"] and len(meta["text"]) >= 25 and meta["box"][3] - meta["box"][1] <= 13


def strip(line, width, share, top, rng):
    """A width-wide strip of line showing share of its height: its bottom (top=True: the line is above)
    or its top, cut from a random place along it."""
    keep = max(1, round(line.height * share))
    box = (0, line.height - keep, line.width, line.height) if top else (0, 0, line.width, keep)
    part = line.crop(box)
    out = Image.new("L", (width, keep), 255)
    if part.width > width:
        x = rng.randint(0, part.width - width)
        out.paste(part.crop((x, 0, x + width, keep)), (0, 0))
    else:
        out.paste(part, (rng.randint(0, width - part.width), 0))
    return out


def surround(img, rng, neighbours, em):
    """img framed with paper (MARGIN) and, now and then, clipped neighbouring lines above and below."""
    left, right = rng.randint(*MARGIN[0]), rng.randint(*MARGIN[0])
    width = img.width + left + right
    parts = []
    for top in (True, False):
        if neighbours and rng.random() < NEIGHBOUR:
            line = strip(rng.choice(neighbours), width, rng.uniform(*SHOWN), top, rng)
            parts.append((line, round(rng.uniform(*GAP) * em)))
        else:
            parts.append((None, rng.randint(*MARGIN[1])))
    (above, gap_above), (below, gap_below) = parts
    height = (above.height if above else 0) + gap_above + img.height + gap_below + (below.height if below else 0)
    out = Image.new("L", (width, height), 255)
    y = 0
    if above:
        out.paste(above, (0, 0))
        y = above.height
    out.paste(img, (left, y + gap_above))
    if below:
        out.paste(below, (0, height - below.height))
    return out


def texture(img, rng):
    """img as printed and scanned: type spread or thinned (blur, then a curve darkening or lightening the
    edges), grey paper and ink short of black, and a soft focus, each now and then."""
    if rng.random() < 0.4:
        gamma = rng.uniform(1.5, 3.0) if rng.random() < 0.7 else rng.uniform(0.4, 0.7)
        img = img.filter(ImageFilter.GaussianBlur(rng.uniform(0.5, 1.0)))
        img = img.point(lambda v: round(255 * (v / 255) ** gamma))
    if rng.random() < 0.5:
        paper, ink = rng.randint(185, 250), rng.randint(0, 90)
        img = img.point(lambda v: ink + (paper - ink) * v // 255)
    if rng.random() < 0.3:
        img = img.filter(ImageFilter.GaussianBlur(rng.uniform(0.4, 0.9)))
    return img


def scanned(img, seed, neighbours, em):
    """The scaled crop as the test sets' crops look: surround, then texture, seeded."""
    rng = random.Random(seed)
    return texture(surround(img, rng, neighbours, em), rng)
