"""The synthetic equation datasets: <root>/<split>/<shard>.tar in the line data's WebDataset layout (<key>.png,
<key>.json with the LaTeX and how it was drawn), one root per renderer (pdfLaTeX, hot-metal pdfLaTeX, LibreOffice Math, typewriter). Shard k of
a split holds equations k * SHARD .. (k + 1) * SHARD - 1; an equation's seed is its split's and renderer's
offsets plus its number, so a shard is the same whenever it is built and renderers draw different equations. Each batch of BATCH equations is drawn in one look (font, point size,
resolution) chosen from the batch's own seed. Existing shards are kept, so a build resumes. Equations come
clean: damage is applied at load time, as for the line data.

With a source (a directory of real equations from equations/arxiv.py, <split>.jsonl), equation n of a split
is line (k * lines / 4 + n) of the source's split instead, k the renderer's place in RENDERERS, so each
renderer draws a different quarter of the lines while there are enough; its key is the line number."""
import json
from array import array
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
from equations.parse import parse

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


_LINES = {}


class Lines:
    """A source split's lines read on demand: only each line's byte offset is held (8 bytes a line), since
    every build process holding 1.8 million parsed lines ran the machine out of memory."""

    def __init__(self, path):
        self.path, offsets, pos = path, [], 0
        with open(path, "rb") as f:
            for line in f:
                offsets.append(pos)
                pos += len(line)
        self.offsets = array("q", offsets)

    def __len__(self):
        return len(self.offsets)

    def __getitem__(self, i):
        with open(self.path, "rb") as f:
            f.seek(self.offsets[i])
            return json.loads(f.readline())


def real_lines(source, split):
    """The real equations of a source's split (indexed once a process)."""
    key = (str(source), split)
    if key not in _LINES:
        _LINES[key] = Lines(Path(source) / f"{split}.jsonl")
    return _LINES[key]


FULL = "grammar:full"         # as the source: the full grammar (equations.generate, full=True) rather than real lines


def equations(split, renderer, numbers, source=None):
    """[(key, tree, extra metadata)] for a split's equations by number: the grammar's (source None, or FULL for
    the full grammar), or a source's lines."""
    if source is None or source == FULL:
        return [(s, equation(s, source == FULL), {}) for s in (seed(split, renderer, n) for n in numbers)]
    lines = real_lines(source, split)
    start = list(RENDERERS).index(renderer) * len(lines) // len(RENDERERS)
    out = []
    for n in numbers:
        i = (start + n) % len(lines)
        line = lines[i]
        out.append((i, parse(line["source"]), {"paper": line["paper"]}))
    return out


def write_batch(tar, split, renderer, batch, stats, source=None):
    style, size, dpi = look(split, batch, renderer)
    _, _, spell, draw, _ = RENDERERS[renderer]
    spelled = []
    for s, tree, extra in equations(split, renderer, range(batch * BATCH, (batch + 1) * BATCH), source):
        try:
            spelled.append((s, tree, extra, spell(tree)))
        except (ValueError, KeyError):                # a construct this renderer cannot write (fraktur in Math)
            stats["failed"] += 1
    if not spelled:
        return
    keys, trees, extras, sources = zip(*spelled)
    for s, tree, extra, source_text, img in zip(keys, trees, extras, sources, draw(list(sources), style, size, dpi)):
        if img is None:
            stats["failed"] += 1
            continue
        png = BytesIO()
        img.save(png, "PNG", optimize=True)
        meta = {"latex": latex(tree), "seed": s, "renderer": renderer, "style": style, "size": size, "dpi": dpi,
                "width": img.width, "height": img.height, **extra}
        if isinstance(source_text, str) and source_text != meta["latex"]:
            meta["source"] = source_text
        add(tar, f"{s}.png", png.getvalue())
        add(tar, f"{s}.json", json.dumps(meta, ensure_ascii=False).encode())
        stats["written"] += 1


def build_shard(task):
    """Write one shard's tar; returns its summary. Never raises."""
    out, split, renderer, shard, source = task
    target = Path(out) / split / f"{shard}.tar"
    start, stats, error = time.monotonic(), {"written": 0, "failed": 0}, None
    tmp = Path(tempfile.mkdtemp(prefix="eqshard-"))
    try:
        with tarfile.open(tmp / "part.tar", "w") as tar:
            first = shard * SHARD // BATCH
            for batch in range(first, first + SHARD // BATCH):
                write_batch(tar, split, renderer, batch, stats, source)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(tmp / "part.tar", target)
    except Exception as e:
        error = f"{type(e).__name__}: {e}"[:300]
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    return {"split": split, "renderer": renderer, "shard": shard, **stats, "error": error,
            "seconds": round(time.monotonic() - start, 1)}


def build(out, split, count, renderer="pdflatex", jobs=8, progress=print, source=None):
    """Build the split's first count equations (rounded up to whole shards), skipping shards already built;
    from the grammar, or from a directory of real equations."""
    shards = [k for k in range(-(-count // SHARD)) if not (Path(out) / split / f"{k}.tar").exists()]
    summaries = []
    with ProcessPoolExecutor(jobs) as pool:
        for summary in pool.map(build_shard, [(out, split, renderer, k, source) for k in shards]):
            progress(json.dumps(summary))
            summaries.append(summary)
    return summaries
