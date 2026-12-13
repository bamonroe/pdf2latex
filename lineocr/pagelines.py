"""Finding the text lines of a scanned page, so the line recognizer can read it.

1. Straighten: the page's tilt is the small angle at which its rows of ink are sharpest (the horizontal
   ink profile has the most variance), found on a quarter-size copy; the page is rotated back by it.
2. Regions: the layout detector's text-bearing regions (not figures), mapped onto the straightened page,
   and put in reading order: top to bottom, with narrow regions between two full-width ones read left
   column first.
3. Lines: in each region, rows whose ink is above a share of the region's busiest rows are text; runs of
   such rows are line cores, grown through fainter rows to take in ascenders and descenders. Runs much thinner than the region's typical line (accents, sub- and superscripts)
   join their nearest neighbour; runs much taller (two lines touching) are split at their faintest row.
4. Extent: a line runs between the outermost columns of its ink, ignoring specks apart from the rest by
   more than a few line heights. The crop is framed as the training crops were: they are cut from the
   text layer's line box (the font's full height, about 1.7 times the ink's), padded by a quarter of its
   height above and below and half at each end (linedata.crop), so they show slivers of the
   neighbouring lines and the model expects text at that scale.

Only numpy and Pillow, so it runs wherever the recognizer does.
"""
import numpy as np
from PIL import Image

from layoutbench.degrade import rotate_box
from linedata.crop import PAD_X, PAD_Y

TEXT_LABELS = {"title", "plain text", "abandon", "figure_caption", "table_caption", "table_footnote",
               "isolate_formula", "formula_caption", "table"}
MAX_TILT, TILT_STEP = 2.0, 0.1      # degrees
INK = 160                            # grey level below which a pixel is ink
ROW_SHARE = 0.06                     # a line's core rows have at least this share of the busy-row ink
FAINT = 0.02                         # ... and it grows through rows with at least this share
THIN, TALL = 0.45, 1.75              # line heights, against the region's median, to join or split
GAP = 4.0                            # line heights of blank columns that end a line
RULE = 0.7                           # a row inked across this share of its region in one stroke is a rule
FONT_BOX = 1.7                       # text-layer line box height over the ink's (benchmark median 1.65-1.69)
CROP_BOX = 1.3                       # the crop is framed as if the font box were this many ink heights: the
                                     # benchmark's three papers read best at 1.2-1.35 (2026-11-29; at 1.7, Lau &
                                     # Yoo's heavy scans lost 7% of words to text read too small)
SPECK = 0.12                         # a column with less ink than this share of the line height is a speck
SOLID = 0.6                          # a "line" with this share of ink is a bar (a short rule), not text


def ink(img):
    return np.asarray(img.convert("L")) < INK


def tilt(img):
    """The page's tilt in degrees (as Image.rotate takes it): the angle whose rotation straightens it, negated.
    The ink mask is turned with NEAREST at every angle: a blurring resample left the unturned page (0°, not
    resampled) sharpest, so 0° won on pages tilted 0.3° (2026-11-29, Lau & Yoo 2021 light scans). Angles that
    move no pixel of the reduced page score alike; the middle of the best run of them is taken."""
    small = img.convert("L").reduce(4).point(lambda v: 255 if v < INK else 0)    # ink white, as a mask
    angles = np.arange(-MAX_TILT, MAX_TILT + 1e-9, TILT_STEP)
    scores = [float(np.var((np.asarray(small.rotate(-a, resample=Image.NEAREST, fillcolor=0)) > 127).sum(1)))
              for a in angles]
    k = int(np.argmax(scores))
    end = k
    while end + 1 < len(scores) and scores[end + 1] == scores[k]:
        end += 1
    return round(float(angles[(k + end) // 2]), 2) + 0.0


def straighten(img, angle):
    return img.rotate(-angle, resample=Image.BICUBIC, fillcolor=255) if angle else img


def reading_order(regions, width=1000):
    """Regions (0-1000 boxes) in reading order: by top edge, except that runs of narrow regions between
    full-width ones are read column by column."""
    out, run = [], []

    def flush():
        out.extend(sorted(run, key=lambda b: ((b[0] + b[2]) / 2 > width / 2, b[1])))
        run.clear()

    for b in sorted(regions, key=lambda b: b[1]):
        if b[2] - b[0] > 0.6 * width:
            flush()
            out.append(b)
        else:
            run.append(b)
    flush()
    return out


def merged(boxes):
    """Boxes with every overlapping pair replaced by their union, until none overlap (the detector's
    regions overlap at times, and one starting mid-line would cut that line in two)."""
    boxes = [list(b) for b in boxes]
    changed = True
    while changed:
        changed = False
        for i in range(len(boxes)):
            for j in range(i + 1, len(boxes)):
                a, b = boxes[i], boxes[j]
                if min(a[2], b[2]) > max(a[0], b[0]) and min(a[3], b[3]) > max(a[1], b[1]):
                    boxes[i] = [min(a[0], b[0]), min(a[1], b[1]), max(a[2], b[2]), max(a[3], b[3])]
                    del boxes[j]
                    changed = True
                    break
            if changed:
                break
    return boxes


def rules(mask):
    """Which rows of a region's ink mask are rules (tables, footnote separators): inked across RULE of its width
    in one unbroken stroke. Bold type set close fills as much of a row, but in letters with gaps between."""
    out = mask.sum(1) > RULE * mask.shape[1]
    for y in np.flatnonzero(out):
        row = np.concatenate(([0], mask[y].astype(np.int8), [0]))
        edges = np.flatnonzero(np.diff(row))
        out[y] = (edges[1::2] - edges[::2]).max() > RULE * mask.shape[1]
    return out


def bands(mask):
    """(top, bottom) row ranges of the text lines in a region's ink mask. Rules (see rules) are not text and
    are ignored."""
    rows = mask.sum(1)
    rows = np.where(rules(mask), 0, rows)
    busy = np.percentile(rows[rows > 0], 90) if rows.any() else 0
    on = rows > max(2, ROW_SHARE * busy)
    runs, start = [], None
    for y, v in enumerate(np.append(on, False)):
        if v and start is None:
            start = y
        elif not v and start is not None:
            runs.append([start, y])
            start = None
    if not runs:
        return []
    typical = float(np.median([b - a for a, b in runs if b - a > 2] or [b - a for a, b in runs]))   # specks aside
    runs = join_thin(runs, typical)
    # measured again once the specks are joined: a paragraph thick with inline maths has so many (dots,
    # primes, bars, scripts) that the first median is a third of a line, and every line was split in two
    typical = float(np.median([b - a for a, b in runs]))
    runs = [part for run in runs for part in split_tall(run, rows, typical)]
    return grow(runs, mask, max(3, FAINT * busy))


def grow(runs, mask, faint):
    """Widen each line's core (the busy rows, mostly the x-height) through rows with ink, to take in
    ascenders and descenders, but never past halfway to the next line. Only columns inked in the core
    count, since ascenders and descenders join it and scan specks mostly do not."""
    out = []
    for i, (a, b) in enumerate(runs):
        top = (runs[i - 1][1] + a) // 2 if i else 0
        bottom = (b + runs[i + 1][0]) // 2 if i + 1 < len(runs) else len(mask)
        cols = mask[a:b].any(0)
        rows = mask[:, cols].sum(1)
        while a > top and rows[a - 1] >= faint:
            a -= 1
        while b < bottom and rows[b] >= faint:
            b += 1
        out.append([a, b])
    return out


def join_thin(runs, typical):
    """Merge runs thinner than THIN typical heights into the nearer neighbour."""
    runs = [list(r) for r in runs]
    changed = True
    while changed and len(runs) > 1:
        changed = False
        for i, (a, b) in enumerate(runs):
            if b - a >= THIN * typical:
                continue
            up = a - runs[i - 1][1] if i > 0 else float("inf")
            down = runs[i + 1][0] - b if i + 1 < len(runs) else float("inf")
            j = i - 1 if up <= down else i + 1
            runs[j] = [min(runs[j][0], a), max(runs[j][1], b)]
            del runs[i]
            changed = True
            break
    return runs


def split_tall(run, rows, typical):
    """A run taller than TALL typical heights, cut at its faintest row in the middle half, recursively."""
    a, b = run
    if b - a <= max(TALL * typical, 8):
        return [run]
    lo, hi = a + (b - a) // 4, b - (b - a) // 4
    cut = lo + int(np.argmin(rows[lo:hi]))
    return split_tall([a, cut], rows, typical) + split_tall([cut, b], rows, typical)


def extent(mask, height):
    """(left, right) columns of a line's ink, dropping specks cut off by GAP line heights of blank and
    columns with no more ink than a speck."""
    cols = np.flatnonzero(mask.sum(0) >= max(2, SPECK * height))   # columns a speck alone would not fill
    if not len(cols):
        return None
    groups, start = [], cols[0]
    for prev, c in zip(cols, cols[1:]):
        if c - prev > GAP * height:
            groups.append((start, prev + 1))
            start = c
    groups.append((start, cols[-1] + 1))
    weight = [mask[:, g0:g1].sum() for g0, g1 in groups]
    keep = [g for g, w in zip(groups, weight) if w >= 0.1 * max(weight)]
    return keep[0][0], keep[-1][1]


def region_lines(mask, box):
    """Padded line boxes, in page pixels, inside one region's pixel box."""
    x0, y0, x1, y1 = box
    out = []
    region = mask[y0:y1, x0:x1].copy()
    region[rules(region)] = False                               # rules would stretch a line's extent too
    for a, b in bands(region):
        h = b - a
        span = extent(region[a:b], h)
        if not span or h < 4 or region[a:b, span[0]:span[1]].mean() > SOLID:
            continue
        box, mid = CROP_BOX * h, y0 + (a + b) / 2       # framed as a training crop, at the scale read best
        out.append((max(0, int(x0 + span[0] - PAD_X * box)), max(0, int(mid - (0.5 + PAD_Y) * box)),
                    min(mask.shape[1], int(x0 + span[1] + PAD_X * box)), min(mask.shape[0], int(mid + (0.5 + PAD_Y) * box))))
    return out


def find_blocks(img, regions, angle=None):
    """(straightened page, angle, [[padded line boxes in pixels] per text region, in reading order]) for a
    scanned page and its layout regions [(label, 0-1000 box)] found on the page as scanned; overlapping regions
    are merged, and a line found in two regions is kept in the first."""
    angle = tilt(img) if angle is None else angle
    page = straighten(img, angle)
    w, h = page.size
    mask = ink(page)
    boxes = merged(rotate_box(b, w, h, -angle) for label, b in regions if label in TEXT_LABELS)
    blocks, seen = [], []
    for b in reading_order(boxes):
        px = (max(0, int(b[0] * w / 1000) - 4), max(0, int(b[1] * h / 1000) - 4),
              min(w, int(b[2] * w / 1000) + 4), min(h, int(b[3] * h / 1000) + 4))
        lines = [l for l in region_lines(mask, px) if not any(overlaps(l, m) for m in seen)]
        seen += lines
        blocks += [lines] if lines else []
    return page, angle, blocks


def find(img, regions, angle=None):
    """(straightened page, angle, [padded line boxes in pixels, in reading order]) for a scanned page and
    its layout regions [(label, 0-1000 box)] found on the page as scanned."""
    page, angle, blocks = find_blocks(img, regions, angle)
    return page, angle, [l for b in blocks for l in b]


def overlaps(a, b):
    """Whether two line boxes share most of the shorter one's height and more width than that height (regions
    overlapped): side by side in two close columns, their padding alone overlaps, by less."""
    dy = min(a[3], b[3]) - max(a[1], b[1])
    dx = min(a[2], b[2]) - max(a[0], b[0])
    tall = min(a[3] - a[1], b[3] - b[1])
    return dx > tall and dy > 0.6 * tall
