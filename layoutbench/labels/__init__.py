"""Hand-labelled region classes for benchmark pages, and scoring of a tool's region labels against them.

Each ground-truth line takes its block's class. A tool's label for the line is the label of the region
holding the line's centre (layoutbench.fusion.assign), mapped to a class by CLASSES. DocLayout-YOLO's
"abandon" covers headers, footers and footnotes alike, so scores are given strictly (abandon is wrong) and
coarsely (abandon counts for any of the three).
"""
import tomllib
from collections import Counter
from pathlib import Path

HERE = Path(__file__).parent
CLASSES = {"plain text": "body", "text": "body", "title": "heading", "abandon": "abandon",
           "figure_caption": "caption", "table_caption": "caption", "formula_caption": "equation",
           "table_footnote": "footnote", "table": "table", "figure": "figure", "isolate_formula": "equation",
           "header": "header", "footer": "footer", "footnote": "footnote",
           # PaddleOCR (PP-DocLayout and PaddleOCR-VL); a bare page "number" may be header or footer
           "paragraph_title": "heading", "doc_title": "heading", "abstract": "body", "content": "body",
           "reference": "body", "reference_content": "body", "algorithm": "body", "vertical_text": "body",
           "figure_title": "caption", "chart_title": "caption", "image": "figure", "chart": "figure",
           "seal": "figure", "formula": "equation", "display_formula": "equation", "inline_formula": "equation",
           "formula_number": "equation", "vision_footnote": "footnote", "header_image": "header",
           "footer_image": "footer", "number": "abandon", "aside_text": "abandon"}
ABANDON = {"header", "footer", "footnote"}


def load(pdf, page):
    """[class per block] for a page of pdf, or None if it is not labelled."""
    for f in HERE.glob("*.toml"):
        data = tomllib.loads(f.read_text())
        if Path(data["pdf"]).name == Path(pdf).name:
            return data["pages"].get(str(page))
    return None


def score(regions, lines, classes):
    """Counter of (truth, predicted) class pairs, one per line; predicted is None when no region holds it."""
    from layoutbench.fusion import Region, assign
    boxes = [Region(r["label"], r["box"]) for r in regions]
    owners = assign(boxes, [l.box for l in lines])
    return Counter((classes[l.block], CLASSES.get(boxes[o].label, boxes[o].label) if o is not None else None)
                   for l, o in zip(lines, owners))


def accuracy(pairs):
    """(strict, coarse) share of lines with the right class."""
    n = sum(pairs.values()) or 1
    strict = sum(c for (t, p), c in pairs.items() if t == p)
    coarse = strict + sum(c for (t, p), c in pairs.items() if p == "abandon" and t in ABANDON)
    return strict / n, coarse / n
