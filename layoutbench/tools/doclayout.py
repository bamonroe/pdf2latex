"""DocLayout-YOLO (DocStructBench weights, unchanged): labelled region boxes, run in its own environment."""
import json
import subprocess
from pathlib import Path

PYTHON = "/opt/doclayout-yolo/bin/python"
WORKER = Path(__file__).with_name("doclayout_yolo_worker.py")


def detect(image, conf=0.2):
    """[{label, conf, box}] with boxes in 0-1000 units."""
    out = subprocess.run([PYTHON, str(WORKER), str(image), str(conf)], capture_output=True, check=True, text=True)
    return json.loads(out.stdout.strip().splitlines()[-1])


def run(image):
    regions = detect(image)
    return {"region": [r["box"] for r in regions], "_regions": regions}
