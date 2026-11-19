"""DocLayout-YOLO (DocStructBench weights, unchanged): labelled region boxes, run in its own environment."""
import json
import subprocess
from pathlib import Path

PYTHON = "/opt/doclayout-yolo/bin/python"
WORKER = Path(__file__).with_name("doclayout_yolo_worker.py")


def detect_many(images, device="cpu", conf=0.2, threads=2):
    """(header, [per-image records]) from one worker process that loads the model once."""
    cmd = [PYTHON, str(WORKER), "--device", device, "--conf", str(conf), "--threads", str(threads), *map(str, images)]
    lines = [json.loads(l) for l in subprocess.run(cmd, capture_output=True, check=True, text=True).stdout.splitlines()
             if l.startswith("{")]
    return lines[0], lines[1:]


def detect(image, conf=0.2):
    """[{label, conf, box}] with boxes in 0-1000 units."""
    return detect_many([image], conf=conf)[1][0]["regions"]


def run(image):
    regions = detect(image)
    return {"region": [r["box"] for r in regions], "_regions": regions}
