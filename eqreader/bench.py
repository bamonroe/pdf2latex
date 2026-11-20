"""Reading a test set of scanned papers' equations (eqbench/sets/) and scoring it with eqbench.score."""
from pathlib import Path

import numpy as np
from PIL import Image

from eqbench.crops import DPI, from_set, load
from eqbench.score import Score
from eqreader.data import EM, prepare

POINTS = 10                 # the papers' body size, until a set records its own


def crops(path, cache="state/eqbench"):
    """(entries, {id: image}) of a test set, its crops cut once into <cache>/<set>/crops/."""
    entries = load(path)
    out = Path(cache) / Path(path).stem / "crops"
    if not all((out / f"{e['id']}.png").exists() for e in entries):
        from_set(entries, out)
    return entries, {e["id"]: Image.open(out / f"{e['id']}.png").convert("L") for e in entries}


def arrays(entries, images):
    """(id, image array, latex) per entry, scaled as the reader was trained (EM pixels to the em)."""
    out = []
    for e in entries:
        points = e.get("points", POINTS)
        x = prepare(images[e["id"]], EM / (points * DPI / 72), 4)
        out.append((e["id"], (x * 255).astype(np.uint8), e["latex"]))
    return out


def read(reader, items):
    """{id: LaTeX} read by reader (a function from [image array] to [LaTeX])."""
    return dict(zip([k for k, _, _ in items], reader([x.astype(np.float32) / 255 for _, x, _ in items])))


def score(items, got):
    s = Score()
    for k, _, ref in items:
        s.add(ref, got[k])
    return s.summary()
