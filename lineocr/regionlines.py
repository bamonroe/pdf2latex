"""Lines of given regions on scanned pages, each region on its own (not merged with overlapping ones, as
lineocr.pagelines.find_blocks does for the typesetter): for lining the teacher's paragraph readings up with our
lines (linedata.inline).

Run in /opt/doclayout-yolo's Python (torch): `scripts/line-ocr.py region-lines --manifest FILE --crops DIR`, one
JSON line in per page ({"image", "regions": [{"id", "box"}]}, boxes 0-1000 on the page as scanned) and one out per
region ({"id", "lines": [{"crop", "text"}]}): each line's crop (a PNG in DIR, framed as a training crop on the
straightened page) and the recognizer's plain reading of it.
"""
import json
from pathlib import Path

from PIL import Image

from layoutbench.degrade import rotate_box
from lineocr import bench, pagelines


def page_lines(img, regions):
    """(straightened page, [[padded line boxes] per region, in the regions' order])."""
    angle = pagelines.tilt(img)
    page = pagelines.straighten(img, angle)
    w, h = page.size
    mask = pagelines.ink(page)
    out = []
    for r in regions:
        b = rotate_box(r["box"], w, h, -angle)
        px = (max(0, int(b[0] * w / 1000) - 4), max(0, int(b[1] * h / 1000) - 4),
              min(w, int(b[2] * w / 1000) + 4), min(h, int(b[3] * h / 1000) + 4))
        out.append(pagelines.region_lines(mask, px))
    return page, out


def read_manifest(model, charset, lines, crops):
    """One JSON line out per region of each page in (see the module's notes); crops are written to crops."""
    crops = Path(crops)
    crops.mkdir(parents=True, exist_ok=True)
    for line in lines:
        item = json.loads(line)
        page, found = page_lines(Image.open(item["image"]).convert("L"), item["regions"])
        texts = iter(bench.read(model, charset, page, [b for boxes in found for b in boxes]))
        for r, boxes in zip(item["regions"], found):
            got = []
            for k, b in enumerate(boxes):
                path = crops / f"{r['id']}-{k}.png"
                page.crop(b).save(path)
                got.append({"crop": str(path), "text": next(texts)})
            yield json.dumps({"id": r["id"], "lines": got}, ensure_ascii=False)
