"""Fuse a region detector's labelled boxes with a line tool's text lines, and flag what they disagree on.

The detector (DocLayout-YOLO) is good at region extent and coarse labels; the line tool (pdftotext on
born-digital pages, Tesseract after unpaper on scans) is good at text geometry: edges within 1-2 units
against 2-6 for the detector in the benchmark. So:

1. Each line goes to the region holding its centre (text regions first, then the smallest), else to the
   region covering at least half of it.
2. A text region's edges come from its lines where the line tool is trusted (EDGES) and the two agree within
   EXTENT units; otherwise the detector's edge stays. pdftotext lines are exact, so they set every edge.
   Tesseract line boxes hug the ink, about 4.5 units inside pdftotext's font boxes at the top and bottom
   on the benchmark pages, and blots on heavy scans stretch their right edges, so on scans they set only
   the left and right edges and only when they agree with the detector. A figure, table or formula keeps
   the detector's box, grown to cover its lines when the lines are exact.
3. Lines that no region holds are grouped into new "text" regions by vertical adjacency.
4. Flags mark what a person or the vision model should look at:
     no-lines        a text region with no line in or over it (a false detection, or text the line tool missed)
     extent          the detector box and the line union differ by more than EXTENT units on an edge
     gap             a large vertical gap between consecutive lines of one region (maybe two regions)
     split           a one-line region cut from a same-label region sharing its source block (maybe one)
     overlap         two detector regions on the same spot with different labels (alt holds the other)
     lines-only      a region found only by the line tool
5. DocLayout-YOLO's "abandon" (headers, footers, footnotes and page numbers alike) is split by position into
   header, footer and footnote (name_margins).
"""
import statistics
from dataclasses import dataclass, field

TEXT = {"plain text", "title", "abandon", "figure_caption", "table_caption", "table_footnote", "formula_caption",
        "header", "footer", "footnote"}
HOLD = 0.5       # share of a line's area a region must hold to own it
EXTENT = 15      # units of edge disagreement worth a flag
GAP = 2.5        # vertical gap, in median line heights, worth a flag
OVERLAP = 0.6    # intersection over union at which two detector regions are the same region
MARGIN_SLACK = 5   # units a header or footnote may overlap the body's extent
FOOTER_HEIGHT = 30 # units: taller regions below the body are footnotes, not a footer
EDGES = {"exact": (True, True, True, True),     # pdftotext: lines set x0, y0, x1, y1
         "ink": (True, False, True, False)}     # Tesseract: lines set x0 and x1 only


@dataclass
class Region:
    label: str
    box: list
    conf: float = None
    sources: list = field(default_factory=list)
    flags: list = field(default_factory=list)
    lines: list = field(default_factory=list)    # indices into the line list
    alt: str = None


def area(b):
    return max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])


def intersection(a, b):
    return area([max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])])


def union(boxes):
    return [min(b[0] for b in boxes), min(b[1] for b in boxes), max(b[2] for b in boxes), max(b[3] for b in boxes)]


def assign(regions, lines):
    """Index of the owning region per line, or None: the smallest text region holding the line's centre, else
    the smallest other region holding it, else the region covering most of the line (at least HOLD). Centres
    matter because pdftotext's font-height line boxes overlap the regions above and below on tight pages."""
    owners = []
    for line in lines:
        cx, cy = (line[0] + line[2]) / 2, (line[1] + line[3]) / 2
        holding = [i for i, r in enumerate(regions) if r.box[0] <= cx <= r.box[2] and r.box[1] <= cy <= r.box[3]]
        if holding:
            owners.append(min(holding, key=lambda i: (regions[i].label not in TEXT, area(regions[i].box))))
            continue
        shares = [(intersection(line, r.box) / (area(line) or 1), i) for i, r in enumerate(regions)]
        best = max(shares, default=(0, None))
        owners.append(best[1] if best[0] >= HOLD else None)
    return owners


def iou(a, b):
    i = intersection(a, b)
    return i / ((area(a) + area(b) - i) or 1)


def overlaps(regions):
    """Keep the more confident of two regions on the same spot; flag it when their labels differ."""
    out = []
    for r in sorted(regions, key=lambda r: -(r.conf or 0)):
        twin = next((o for o in out if iou(o.box, r.box) >= OVERLAP), None)
        if twin is None:
            out.append(r)
        elif twin.label != r.label and "overlap" not in twin.flags:
            twin.flags.append("overlap")
            twin.alt = r.label
    return out


def fuse(detected, lines, blocks=None, lines_are="ink"):
    """Fused regions from detected [(label, conf, box)] and line boxes; blocks gives each line's source block
    (pdftotext block or Tesseract paragraph), used for the split flag; lines_are is a key of EDGES."""
    regions = overlaps([Region(label, list(box), conf, ["detector"]) for label, conf, box in detected])
    owners = assign(regions, lines)
    for i, owner in enumerate(owners):
        if owner is not None:
            regions[owner].lines.append(i)
    for r in regions:
        shape(r, lines, EDGES[lines_are])
    regions += leftovers(lines, [i for i, o in enumerate(owners) if o is None])
    if blocks is not None:
        flag_splits(regions, blocks)
    name_margins(regions)
    return regions


def name_margins(regions):
    """Split DocLayout-YOLO's "abandon" by position: above the body it is a header; below it, the lowest short
    region is the footer and the rest are footnotes. Anything else (a side note) stays "abandon". The old
    label is kept in alt."""
    body = [r for r in regions if r.label not in ("abandon", "text")  # "text" is lines-only: unconfirmed
            and r.label in TEXT | {"figure", "table", "isolate_formula"}]
    if not body:
        return
    top, bottom = min(r.box[1] for r in body), max(r.box[3] for r in body)
    below = sorted((r for r in regions if r.label == "abandon" and r.box[1] >= bottom - MARGIN_SLACK),
                   key=lambda r: r.box[3])
    for r in regions:
        if r.label != "abandon":
            continue
        new = ("header" if r.box[3] <= top + MARGIN_SLACK else
               "footer" if below and r is below[-1] and r.box[3] - r.box[1] <= FOOTER_HEIGHT else
               "footnote" if r in below else None)
        if new:
            r.alt, r.label = r.alt or "abandon", new


def shape(r, lines, trusted):
    """Set a detector region's edges from its lines where trusted and agreeing, and flag disagreements."""
    if not r.lines:
        covered = any(intersection(l, r.box) >= HOLD * area(r.box) for l in lines)  # e.g. an equation number
        if r.label in TEXT and not covered:                                        # on its formula's line
            r.flags.append("no-lines")
        return
    joined = union([lines[i] for i in r.lines])
    r.sources.append("lines")
    far = [abs(a - b) > EXTENT for a, b in zip(r.box, joined)]
    # Exact lines simply grow a figure or formula; a display formula's ink line usually runs on to its
    # equation number, so it is not a disagreement either.
    if any(far) and (r.label in TEXT or not all(trusted) and r.label != "isolate_formula"):
        r.flags.append("extent")
    if r.label in TEXT:
        r.box = [j if t and (not f or all(trusted)) else d for d, j, t, f in zip(r.box, joined, trusted, far)]
    elif all(trusted):
        r.box = union([r.box, joined])
    if big_gap([lines[i] for i in r.lines]):
        r.flags.append("gap")


def big_gap(boxes):
    if len(boxes) < 2:
        return False
    boxes = sorted(boxes, key=lambda b: b[1])
    height = statistics.median(b[3] - b[1] for b in boxes) or 1
    return any(b[1] - a[3] > GAP * height for a, b in zip(boxes, boxes[1:]))


def leftovers(lines, free):
    """Group lines no region holds into text regions: a line joins the group above it when the vertical gap
    is under one line height and they overlap horizontally."""
    groups = []
    for i in sorted(free, key=lambda i: (lines[i][1], lines[i][0])):
        b = lines[i]
        h = b[3] - b[1]
        home = next((g for g in groups if 0 <= b[1] - g.box[3] < max(h, 1)
                     and min(b[2], g.box[2]) > max(b[0], g.box[0])), None)
        if home:
            home.lines.append(i)
            home.box = union([home.box, b])
        else:
            groups.append(Region("text", list(b), None, ["lines"], ["lines-only"], [i]))
    return groups


def flag_splits(regions, blocks):
    """Flag a one-line text region cut from a region of the same label whose lines share its source block:
    the usual detector slip. Two full paragraphs in one block are not flagged, since pdftotext blocks often
    hold several paragraphs."""
    spread = {}
    for n, r in enumerate(regions):
        for i in r.lines:
            spread.setdefault(blocks[i], set()).add(n)
    for owners in spread.values():
        for n in owners:
            r = regions[n]
            if (r.label in TEXT | {"text"} and len(r.lines) == 1 and "split" not in r.flags
                    and any(regions[m].label == r.label for m in owners if m != n)):
                r.flags.append("split")
