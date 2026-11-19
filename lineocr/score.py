"""Scoring a trained recognizer on a split's lines, per damage profile, beside Tesseract on the same crops.

The sample is the one training validates on (lineocr.train.sample): lines spread over the split's shards,
each damaged at a fixed seed. Tesseract reads each damaged crop as a single line (--psm 7) at its stored
300 dpi, not the model's scaled input, which is fairer to it.
"""
import io
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch
from PIL import Image

from lineocr import charset as charsets
from lineocr import data
from lineocr.metrics import Rates
from lineocr.model import LineOCR
from lineocr.shards import samples, shards
from layoutbench.degrade import degrade_line


def load(path, device="cpu"):
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    model = LineOCR(**ckpt["model_config"])
    model.load_state_dict(ckpt["model"])
    return model.to(device).eval(), charsets.Charset(ckpt["chars"]), ckpt["state"]


def tesseract(png):
    r = subprocess.run(["tesseract", "-", "-", "--psm", "7", "--dpi", "300"], input=png, capture_output=True, timeout=60)
    return charsets.normalize(r.stdout.decode(errors="replace"))


def crops(root, split, keys, profile):
    """The damaged 300 dpi crop (PNG bytes) for each key, as the sample saw it (epoch 0 seed)."""
    want, out = set(keys), {}
    for path in shards(root, split):
        doc = path.stem
        if not any(k.startswith(doc + "-") for k in want):
            continue
        for key, png, _ in samples(path):
            if key in want:
                img = degrade_line(Image.open(io.BytesIO(png)), profile, data.seed(key, 0))
                buf = io.BytesIO()
                img.save(buf, "PNG")
                out[key] = buf.getvalue()
    return out


def score(root, model_path, split="test", n=1500, with_tesseract=False, cpu=False):
    from lineocr.train import evaluate, sample
    device = torch.device("cpu" if cpu or not torch.cuda.is_available() else "cuda")
    model, charset, state = load(model_path, device)
    out = {"model": str(model_path), "step": state["step"], "split": split, "device": device.type}
    for name, lines in sample(root, charset, n, split).items():
        t = time.time()
        row = {"model": evaluate(model, charset, lines, device, 20000)}
        row["model"]["lines_per_s"] = round(len(lines) / (time.time() - t))
        if with_tesseract:
            pngs = crops(root, split, [k for k, *_ in lines], name)
            with ThreadPoolExecutor(16) as pool:
                got = list(pool.map(tesseract, [pngs[k] for k, *_ in lines]))
            rates = Rates()
            for (_, _, _, ref), g in zip(lines, got):
                rates.add(ref, g)
            row["tesseract"] = rates.summary()
        out[name] = row
    return out
