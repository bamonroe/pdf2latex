"""The synthetic equation datasets: <root>/<split>/<shard>.tar in the line data's WebDataset layout (<key>.png,
<key>.json with the LaTeX and how it was drawn), one root per renderer (pdfLaTeX, hot-metal pdfLaTeX, LibreOffice Math, typewriter). Shard k of
a split holds equations k * SHARD .. (k + 1) * SHARD - 1; an equation's seed is its split's and renderer's
offsets plus its number, so a shard is the same whenever it is built and renderers draw different equations. Each batch of BATCH equations is drawn in one look (font, point size,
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

from equations import hotmetal, office, render, starmath, typewriter
from equations.generate import equation
from equations.latex import latex

SHARD = 1000
BATCH = 50
OFFSETS = {"train": 0, "val": 1_000_000_000}
DPIS = (150, 200, 250, 300, 400)
# name: (looks, point sizes, the tree in the renderer's language, the drawing function, seed offset)
RENDERERS = {
    "pdflatex": (render.STYLES, render.SIZES, latex, render.render, 0),
    "libreoffice": (office.FONTS, office.SIZES, starmath.write, office.render, 2_000_000_000),
    "hotmetal": (hotmetal.STYLES, hotmetal.SIZES, latex, hotmetal.render, 4_000_000_000),
    "typewriter": (typewriter.FONTS, typewriter.SIZES, typewriter.write, typewriter.render, 3_000_000_000),
}


def look(split, batch, renderer="pdflatex"):
    """(style, size, dpi) for one batch."""
    styles, sizes = RENDERERS[renderer][:2]
    rng = random.Random(f"{split}-look-{batch}" if renderer == "pdflatex" else f"{renderer}-{split}-look-{batch}")
    return rng.choice(sorted(styles)), rng.choice(sizes), rng.choice(DPIS)


def seed(split, renderer, n):
    """The seed of a split's nth equation for a renderer (each renderer draws different equations)."""
    return OFFSETS[split] + RENDERERS[renderer][4] + n


def add(tar, name, data):
    info = tarfile.TarInfo(name)
    info.size, info.mtime = len(data), 0
    tar.addfile(info, BytesIO(data))


def write_batch(tar, split, renderer, batch, stats):
    style, size, dpi = look(split, batch, renderer)
    _, _, spell, draw, _ = RENDERERS[renderer]
    seeds = [seed(split, renderer, batch * BATCH + i) for i in range(BATCH)]
    trees = [equation(s) for s in seeds]
    sources = [spell(t) for t in trees]
    for s, tree, source, img in zip(seeds, trees, sources, draw(sources, style, size, dpi)):
        if img is None:
            stats["failed"] += 1
            continue
        png = BytesIO()
        img.save(png, "PNG", optimize=True)
        meta = {"latex": latex(tree), "seed": s, "renderer": renderer, "style": style, "size": size, "dpi": dpi,
                "width": img.width, "height": img.height}
        if isinstance(source, str) and source != meta["latex"]:
            meta["source"] = source
        add(tar, f"{s}.png", png.getvalue())
        add(tar, f"{s}.json", json.dumps(meta, ensure_ascii=False).encode())
        stats["written"] += 1


def build_shard(task):
    """Write one shard's tar; returns its summary. Never raises."""
    out, split, renderer, shard = task
    target = Path(out) / split / f"{shard}.tar"
    start, stats, error = time.monotonic(), {"written": 0, "failed": 0}, None
    tmp = Path(tempfile.mkdtemp(prefix="eqshard-"))
    try:
        with tarfile.open(tmp / "part.tar", "w") as tar:
            first = shard * SHARD // BATCH
            for batch in range(first, first + SHARD // BATCH):
                write_batch(tar, split, renderer, batch, stats)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(tmp / "part.tar", target)
    except Exception as e:
        error = f"{type(e).__name__}: {e}"[:300]
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    return {"split": split, "renderer": renderer, "shard": shard, **stats, "error": error,
            "seconds": round(time.monotonic() - start, 1)}


def build(out, split, count, renderer="pdflatex", jobs=8, progress=print):
    """Build the split's first count equations (rounded up to whole shards), skipping shards already built."""
    shards = [k for k in range(-(-count // SHARD)) if not (Path(out) / split / f"{k}.tar").exists()]
    summaries = []
    with ProcessPoolExecutor(jobs) as pool:
        for summary in pool.map(build_shard, [(out, split, renderer, k) for k in shards]):
            progress(json.dumps(summary))
            summaries.append(summary)
    return summaries
