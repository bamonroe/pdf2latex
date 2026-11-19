"""Runs inside /opt/doclayout-yolo: print DocLayout-YOLO detections for one image as JSON.
usage: /opt/doclayout-yolo/bin/python layoutbench/tools/doclayout_yolo_worker.py IMAGE [CONF]"""
import json
import os
import sys

os.environ.setdefault("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", "1")  # the 2024 checkpoint is a pickled model
import numpy as np  # noqa: E402
import torch  # noqa: E402
from doclayout_yolo import YOLOv10  # noqa: E402
from PIL import Image  # noqa: E402

WEIGHTS = "/opt/models/doclayout-yolo/doclayout_yolo_docstructbench_imgsz1024.pt"


def main():
    image, conf = sys.argv[1], float(sys.argv[2]) if len(sys.argv) > 2 else 0.2
    torch.set_num_threads(int(os.environ.get("TORCH_THREADS", "2")))
    torch.use_deterministic_algorithms(True)
    model = YOLOv10(WEIGHTS)
    pixels = np.ascontiguousarray(np.array(Image.open(image).convert("RGB"))[:, :, ::-1])  # BGR, any format
    result = model.predict(pixels, imgsz=1024, conf=conf, device="cpu", verbose=False)[0]
    h, w = result.orig_shape
    out = []
    for (x0, y0, x1, y1), c, p in zip(result.boxes.xyxy.tolist(), result.boxes.cls.tolist(), result.boxes.conf.tolist()):
        out.append({"label": result.names[int(c)], "conf": round(p, 4),
                    "box": [x0 * 1000 / w, y0 * 1000 / h, x1 * 1000 / w, y1 * 1000 / h]})
    print(json.dumps(out))


if __name__ == "__main__":
    main()
