"""Runs inside /opt/doclayout-yolo: load DocLayout-YOLO once and print one JSON line per image.
usage: /opt/doclayout-yolo/bin/python layoutbench/tools/doclayout_yolo_worker.py [--device cpu|cuda]
       [--conf 0.2] [--threads N] IMAGE...   (IMAGE "-" reads one path per line from stdin)
Each line is {"image", "seconds", "regions": [{label, conf, box}]} (or {"image", "error"}), boxes in 0-1000
units. The first line is {"load_seconds", "device", "version"}."""
import argparse
import json
import os
import sys
import time
from importlib.metadata import version

os.environ.setdefault("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", "1")  # the 2024 checkpoint is a pickled model
import numpy as np  # noqa: E402
import torch  # noqa: E402
from doclayout_yolo import YOLOv10  # noqa: E402
from PIL import Image  # noqa: E402

WEIGHTS = "/opt/models/doclayout-yolo/doclayout_yolo_docstructbench_imgsz1024.pt"


def regions(result):
    h, w = result.orig_shape
    boxes = result.boxes
    return [{"label": result.names[int(c)], "conf": round(p, 4),
             "box": [x0 * 1000 / w, y0 * 1000 / h, x1 * 1000 / w, y1 * 1000 / h]}
            for (x0, y0, x1, y1), c, p in zip(boxes.xyxy.tolist(), boxes.cls.tolist(), boxes.conf.tolist())]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--conf", type=float, default=0.2)
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("images", nargs="+")
    args = ap.parse_args()
    t = time.monotonic()
    torch.set_num_threads(args.threads)
    model = YOLOv10(WEIGHTS)
    print(json.dumps({"load_seconds": round(time.monotonic() - t, 3), "device": args.device,
                      "version": f"doclayout-yolo {version('doclayout-yolo')}, torch {torch.__version__}"}), flush=True)
    images = (line.strip() for line in sys.stdin) if args.images == ["-"] else args.images
    for image in images:
        if not image:
            continue
        t = time.monotonic()
        try:
            pixels = np.ascontiguousarray(np.array(Image.open(image).convert("RGB"))[:, :, ::-1])  # BGR, any format
            result = model.predict(pixels, imgsz=1024, conf=args.conf, device=args.device, verbose=False)[0]
            if args.device.startswith("cuda"):
                torch.cuda.synchronize()
            record = {"image": image, "seconds": round(time.monotonic() - t, 4), "regions": regions(result)}
        except Exception as e:  # one bad image must not end a corpus run
            record = {"image": image, "error": f"{type(e).__name__}: {e}"}
        print(json.dumps(record), flush=True)


if __name__ == "__main__":
    main()
