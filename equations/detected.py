"""Training crops cut where the layout detector boxes our pages' equations (equations/pages.py), labelled with
the true LaTeX of the displays inside each box.

A detector box (DocLayout-YOLO's isolate_formula, as the typesetter reads) is cut from the page at 300 dpi
with eqbench.crops' padding, exactly as a real page's region is. Its label is every display whose ink lies
inside that cut, in reading order, several as one aligned environment; a box cutting through a display's
ink, or holding none, says nothing true and is left out (counted).
"""
import json
from io import BytesIO

from eqbench.crops import PAD, crop, page_image
from equations import arxiv, papers

LABEL = "isolate_formula"
INSIDE, OUTSIDE = 0.97, 0.03      # share of a display's ink box within a cut that puts it in, or out


def share(box, area):
    """The share of box's area inside area (0-1000 units)."""
    w = min(box[2], area[2]) - max(box[0], area[0])
    h = min(box[3], area[3]) - max(box[1], area[1])
    whole = max((box[2] - box[0]) * (box[3] - box[1]), 1e-9)
    return max(0.0, w) * max(0.0, h) / whole


def padded(box):
    """The area eqbench.crops.crop cuts for a region box."""
    return box[0] - PAD[0], box[1] - PAD[1], box[2] + PAD[0], box[3] + PAD[1]


def held(box, displays):
    """("ok", [display ks in reading order]) for the displays a region's cut holds, ("cut", []) when it cuts
    one, ("none", []) when it holds none. displays is {k: [ink box, pixels]}."""
    area, inside = padded(box), []
    for k, (ink, _) in displays.items():
        s = share(ink, area)
        if s > INSIDE:
            inside.append((ink[1], ink[0], int(k)))
        elif s > OUTSIDE:
            return "cut", []
    return ("ok", [k for _, _, k in sorted(inside)]) if inside else ("none", [])


def joined(texts):
    """One label for several displays read as one crop: their lines as one aligned environment."""
    if len(texts) == 1:
        return texts[0]
    rows = []
    for t in texts:
        inner = t[len("\\begin{aligned}"):-len("\\end{aligned}")] if t.startswith("\\begin{aligned}") else t
        rows += [line.replace("\x00", "&").strip() for line in arxiv.split_lines(inner)]
    return papers.canonical("\\begin{aligned} " + " \\\\ ".join(rows) + " \\end{aligned}")


def labelled(paper, regions):
    """[(page number from 1, region box, label)] of a set paper (pages.set_paper) and its pages' detector
    regions ([[{label, box}]] a page), with counts of why the others were left out."""
    out, counts = [], {"ok": 0, "cut": 0, "none": 0, "unsaid": 0}
    for n, (page, found) in enumerate(zip(paper["pages"], regions), 1):
        for r in found:
            if r["label"] != LABEL:
                continue
            why, ks = held(r["box"], page["displays"])
            label = joined([paper["displays"][k - 1] for k in ks]) if why == "ok" else None
            if why == "ok" and label is None:
                why = "unsaid"
            counts[why] += 1
            if label:
                out.append((n, r["box"], label))
    return out, counts


def members(key, paper, found):
    """[(tar member name, bytes)]: each labelled region's 300 dpi crop (PNG) and its metadata (JSON)."""
    pages, out = {}, []
    for i, (n, box, label) in enumerate(found):
        if n not in pages:
            pages[n] = page_image(paper["pdf"], n)
        img = crop(pages[n], box)
        png = BytesIO()
        img.save(png, "PNG", optimize=True)
        meta = {"latex": label, "renderer": "page", "style": paper["look"]["font"], "size": paper["look"]["size"],
                "dpi": 300, "width": img.width, "height": img.height, "paper": paper.get("paper", ""),
                "page": n, "box": [round(v, 2) for v in box], "look": paper["look"]}
        out += [(f"{key}-{i}.png", png.getvalue()), (f"{key}-{i}.json", json.dumps(meta, ensure_ascii=False).encode())]
    return out
