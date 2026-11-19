"""The synthetic equation dataset: state/equations/<version>/<split>/<shard>.tar in the line data's WebDataset
layout (<key>.png, <key>.json with the LaTeX and how it was drawn). Shard k of a split holds equations
k * SHARD .. (k + 1) * SHARD - 1; an equation's seed is its split's offset plus its number, so a shard is the
same whenever it is built. Each batch of BATCH equations is drawn in one look (font, point size,
resolution) chosen from the batch's own seed. Existing shards are kept, so a build resumes. Equations come
clean: damage is applied at load time, as for the line data."""
import json
import random
import shutil
import tarfile
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor
from io import BytesIO
from pathlib import Path

from equations.generate import equation
from equations.latex import latex
from equations.render import SIZES, STYLES, render

SHARD = 1000
BATCH = 50
OFFSETS = {"train": 0, "val": 1_000_000_000}
DPIS = (150, 200, 250, 300, 400)


def look(split, batch):
    """(style, size, dpi) for one batch."""
    rng = random.Random(f"{split}-look-{batch}")
    return rng.choice(sorted(STYLES)), rng.choice(SIZES), rng.choice(DPIS)


def add(tar, name, data):
    info = tarfile.TarInfo(name)
    info.size, info.mtime = len(data), 0
    tar.addfile(info, BytesIO(data))


def write_batch(tar, split, batch, stats):
    style, size, dpi = look(split, batch)
    seeds = [OFFSETS[split] + batch * BATCH + i for i in range(BATCH)]
    sources = [latex(equation(s)) for s in seeds]
    for seed, source, img in zip(seeds, sources, render(sources, style, size, dpi)):
        if img is None:
            stats["failed"] += 1
            continue
        png = BytesIO()
        img.save(png, "PNG", optimize=True)
        meta = {"latex": source, "seed": seed, "renderer": "pdflatex", "style": style, "size": size, "dpi": dpi,
                "width": img.width, "height": img.height}
        add(tar, f"{seed}.png", png.getvalue())
        add(tar, f"{seed}.json", json.dumps(meta, ensure_ascii=False).encode())
        stats["written"] += 1


def build_shard(task):
    """Write one shard's tar; returns its summary. Never raises."""
    out, split, shard = task
    target = Path(out) / split / f"{shard}.tar"
    start, stats, error = time.monotonic(), {"written": 0, "failed": 0}, None
    tmp = Path(tempfile.mkdtemp(prefix="eqshard-"))
    try:
        with tarfile.open(tmp / "part.tar", "w") as tar:
            first = shard * SHARD // BATCH
            for batch in range(first, first + SHARD // BATCH):
                write_batch(tar, split, batch, stats)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(tmp / "part.tar", target)
    except Exception as e:
        error = f"{type(e).__name__}: {e}"[:300]
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    return {"split": split, "shard": shard, **stats, "error": error, "seconds": round(time.monotonic() - start, 1)}


def build(out, split, count, jobs=8, progress=print):
    """Build the split's first count equations (rounded up to whole shards), skipping shards already built."""
    shards = [k for k in range(-(-count // SHARD)) if not (Path(out) / split / f"{k}.tar").exists()]
    summaries = []
    with ProcessPoolExecutor(jobs) as pool:
        for summary in pool.map(build_shard, [(out, split, k) for k in shards]):
            progress(json.dumps(summary))
            summaries.append(summary)
    return summaries
