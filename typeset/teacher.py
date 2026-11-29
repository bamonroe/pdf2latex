"""The teacher's LaTeX for display formulas: PaddleOCR-VL's parsed blocks (stage layout:paddle-vl in the corpus
database), matched to the layout detector's display-formula regions.

The teacher reads the whole page, so its formula blocks are its own boxes, not DocLayout-YOLO's; a region takes
the teacher formula that covers most of it, if that is at least MATCH of the region's area. The teacher's LaTeX
is written its own way (\\[ ... \\], \\tag, no spaces between tokens), so it is made canonical (equations.papers)
where the grammar can say it, the form the equation reader writes and typeset.readings.balanced checks; LaTeX the
grammar cannot say is kept as written, unwrapped, and has to compile (typeset.build.compilable) to be set.
"""
import json
import re

from equations.papers import canonical

LABELS = ("display_formula", "formula")
MATCH = 0.5          # share of a region's area a teacher formula must cover to be its reading
LONGEST = 2000       # canonical tokens at most (the reader's own limit is far lower; the teacher's is not)
WRAPPERS = re.compile(r"^\s*(\$\$|\\\[|\$)\s*|\s*(\$\$|\\\]|\$)\s*$")
TAGS = re.compile(r"\\(tag|label)\s*\{[^{}]*\}")

QUERY = """SELECT r.page, r.x0, r.y0, r.x1, r.y1, r.extra FROM regions r JOIN runs u ON u.id = r.run_id
           WHERE u.stage = 'layout:paddle-vl' AND r.document_id = ? AND r.label IN ({})"""


def formulas(con, doc, labels=LABELS):
    """{page: [(box in 0-1000 units, LaTeX as the teacher wrote it)]} of the teacher's display formulas (or its
    other blocks of labels: ("table",) gives its tables as HTML)."""
    out = {}
    for page, x0, y0, x1, y1, extra in con.execute(QUERY.format(",".join("?" * len(labels))), (doc, *labels)):
        text = json.loads(extra or "{}").get("content") or ""
        if text.strip():
            out.setdefault(page, []).append(((x0, y0, x1, y1), text))
    return out


def clean(text):
    """The teacher's LaTeX without its display wrappers, equation numbers or labels: canonical when the grammar
    can say it, else as written."""
    bare = TAGS.sub("", WRAPPERS.sub("", text.strip())).strip()
    return canonical(bare, 1, LONGEST) or bare


def covered(region, box):
    """The share of region's area that box covers (both 0-1000 units)."""
    w = min(region[2], box[2]) - max(region[0], box[0])
    h = min(region[3], box[3]) - max(region[1], box[1])
    area = (region[2] - region[0]) * (region[3] - region[1])
    return w * h / area if w > 0 and h > 0 and area > 0 else 0.0


def matched(regions, found, cleaned=clean):
    """{region index: cleaned LaTeX} for the regions (0-1000 units) a teacher formula (found: [(box, text)])
    covers at least MATCH of; each teacher formula goes to one region, the one it covers most of."""
    best = {}
    for j, (box, _) in enumerate(found):
        shares = [covered(r, box) for r in regions]
        k = max(range(len(regions)), key=shares.__getitem__, default=None)
        if k is not None and shares[k] >= MATCH and shares[k] > best.get(k, (0, None))[0]:
            best[k] = (shares[k], j)
    return {k: cleaned(found[j][1]) for k, (_, j) in best.items()}
