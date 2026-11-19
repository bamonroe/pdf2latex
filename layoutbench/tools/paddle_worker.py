"""Run a PaddleOCR page pipeline over page images; one JSON line per image on stdout. Runs in /opt/paddle.

usage: /opt/paddle/bin/python paddle_worker.py --pipeline structure|vl [--device gpu] [--markdown DIR] IMAGE...|-

With "-" the image paths are read from stdin, one per line, and each is answered as soon as it is read.

The first line is a header {"pipeline", "version"}. Each image line holds, in 0-1000 units of the image:
  regions  the layout detector's boxes [{label, conf, box}]
  blocks   the parsed blocks in reading order [{label, box, content}] (formulas as LaTeX, tables as HTML)
  lines    the text lines PP-OCRv5 found [{box, text, conf}] (structure only; the VL model reads whole blocks)
A failing image gives {"image", "error"} and the worker carries on.
"""
import argparse
import json
import os
import sys
import time
from importlib.metadata import version


def scale(box, w, h):
    x0, y0, x1, y1 = box
    return [round(x0 * 1000 / w, 2), round(y0 * 1000 / h, 2), round(x1 * 1000 / w, 2), round(y1 * 1000 / h, 2)]


def link_models():
    """Give PaddleX a writable cache whose official_models is the image's read-only model folder."""
    cache, models = os.environ.get("PADDLE_PDX_CACHE_HOME"), os.environ.get("PADDLE_MODELS")
    if cache and models:
        os.makedirs(cache, exist_ok=True)
        link = os.path.join(cache, "official_models")
        if not os.path.lexists(link):
            os.symlink(models, link)


def pipeline(name, device, server=None):
    link_models()
    if name == "structure":
        from paddleocr import PPStructureV3
        return PPStructureV3(device=device, use_doc_orientation_classify=False, use_doc_unwarping=False,
                             use_textline_orientation=False)
    from paddleocr import PaddleOCRVL
    served = {"vl_rec_backend": "vllm-server", "vl_rec_server_url": server} if server else {}
    return PaddleOCRVL(device=device, use_doc_orientation_classify=False, use_doc_unwarping=False, **served)


def record(res):
    d = res.json["res"]
    w, h = d["width"], d["height"]
    out = {"regions": [{"label": b["label"], "conf": round(b["score"], 4), "box": scale(b["coordinate"], w, h)}
                       for b in d.get("layout_det_res", {}).get("boxes", [])],
           "blocks": [{"label": b["block_label"], "box": scale(b["block_bbox"], w, h),
                       "content": b.get("block_content", "")} for b in d.get("parsing_res_list", [])]}
    ocr = d.get("overall_ocr_res")
    if ocr:
        out["lines"] = [{"box": scale(b, w, h), "text": t, "conf": round(s, 4)}
                        for b, t, s in zip(ocr["rec_boxes"], ocr["rec_texts"], ocr["rec_scores"])]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pipeline", choices=("structure", "vl"), required=True)
    ap.add_argument("--device", default="gpu")
    ap.add_argument("--server", help="vl only: a PaddleX vLLM server's URL (e.g. http://127.0.0.1:8118/v1) to read text")
    ap.add_argument("--markdown", help="also save each page's Markdown here")
    ap.add_argument("images", nargs="+", help='image paths, or "-" to read them from stdin')
    args = ap.parse_args()
    pipe = pipeline(args.pipeline, args.device, args.server)
    print(json.dumps({"pipeline": args.pipeline, "version": version("paddleocr")}), flush=True)
    images = (line.strip() for line in sys.stdin) if args.images == ["-"] else args.images
    for image in filter(None, images):
        t = time.monotonic()
        try:
            res = next(iter(pipe.predict(image)))
            if args.markdown:
                res.save_to_markdown(args.markdown)
            print(json.dumps({"image": image, "seconds": round(time.monotonic() - t, 2), **record(res)}), flush=True)
        except Exception as e:  # one bad page must not stop the run
            print(json.dumps({"image": image, "error": f"{type(e).__name__}: {e}"[:300]}), flush=True)


if __name__ == "__main__":
    sys.exit(main())
