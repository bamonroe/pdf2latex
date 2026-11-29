"""Read a scanned page's lines for the typesetter: the lines found in each text region (lineocr.pagelines),
read by the recognizer, as JSON the typesetter (typeset.scanned) turns into a page of words.

Run in /opt/doclayout-yolo's Python, which has torch: `scripts/line-ocr.py read-pages --manifest FILE`, one
JSON line in per page ({"image", "regions": [[label, box]]}) and one out ({"image", "angle", "width", "height",
"blocks": [[{"box", "text"}]]}); boxes are padded crop boxes in pixels of the straightened page.
"""
import json

from PIL import Image

from lineocr import bench, pagelines


def read_page(model, charset, img, regions):
    """{angle, width, height, blocks}: each text region's lines with their text, on the straightened page."""
    page, angle, blocks = pagelines.find_blocks(img, regions)
    texts = iter(bench.read(model, charset, page, [l for b in blocks for l in b]))
    return {"angle": angle, "width": page.size[0], "height": page.size[1],
            "blocks": [[{"box": list(l), "text": next(texts)} for l in b] for b in blocks]}


def read_manifest(model, charset, lines):
    """One JSON line out per JSON line in (see the module's notes)."""
    for line in lines:
        item = json.loads(line)
        img = Image.open(item["image"]).convert("L")
        yield json.dumps({"image": item["image"], **read_page(model, charset, img, item["regions"])},
                         ensure_ascii=False)
