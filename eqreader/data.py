"""Training and scoring batches from the synthetic equation sets.

Each equation is damaged as a scan (layoutbench.degrade.degrade_line, a profile chosen and seeded by the
equation and the epoch), then scaled so the body text's em is EM pixels, give or take JITTER so the reader
does not depend on knowing the size exactly, and inverted (ink is 1). In training it is then framed as a
test crop is (eqreader.scan: a loose margin, clipped prose or equation lines above and below now and then,
the print's texture); scoring keeps a plain 4 pixel frame. Batches hold
equations of similar size, up to a pixel budget, so little of a batch is padding."""
import hashlib
import io
import collections
import itertools
import os
import random

import numpy as np
from PIL import Image, ImageOps

from eqreader import scan
from layoutbench.degrade import degrade_line
from lineocr.data import profile
from common.shards import samples, shards

ROOTS = {"pdflatex": "state/equations/v1", "hotmetal": "state/equations/hotmetal-v1",
         "libreoffice": "state/equations/libreoffice-v1", "typewriter": "state/equations/typewriter-v2"}
REAL = {f"arxiv-{r}": f"state/equations/arxiv-{r}-v3" for r in ROOTS}     # from equations-v2, 250,000 each
SEVERAL = {f"several-{r}": f"state/equations/several-{r}-v1" for r in ROOTS}  # equations-v3's several-line displays
# training mixes: {name: (root, weight)}; equations are read from each root in turn, weight times per round
MIXES = {"grammar": {name: (root, 1) for name, root in ROOTS.items()},
         "real": {**{name: (root, 1) for name, root in ROOTS.items()}, **{name: (root, 2) for name, root in REAL.items()}},
         "lines": {**{name: (root, 1) for name, root in ROOTS.items()}, **{name: (root, 2) for name, root in REAL.items()},
                   **{name: (root, 1) for name, root in SEVERAL.items()}}}
PAGES = {"pages": "state/equations/pages-v1"}   # detector-cut crops of papers set as pages (equations/detected.py)
MIXES["pages"] = {**MIXES["lines"], **{name: (root, 8) for name, root in PAGES.items()}}   # a third page crops
LONG = {"pages-long": "state/equations/pages-long-v1"}   # pages-v1's crops of two lines or more (pageset.longer)
MIXES["long"] = {**MIXES["pages"], **{name: (root, 4) for name, root in LONG.items()}}  # a seventh more of them
REAL4 = {f"arxiv-{r}": f"state/equations/arxiv-{r}-v4" for r in ROOTS}     # equations-v4: six files and the newer
SEVERAL2 = {f"several-{r}": f"state/equations/several-{r}-v2" for r in ROOTS}  # constructs (binomials, braces...)
MIXES["wide"] = {**{name: (root, 1) for name, root in ROOTS.items()}, **{name: (root, 2) for name, root in REAL4.items()},
                 **{name: (root, 1) for name, root in SEVERAL2.items()}, **{name: (root, 8) for name, root in PAGES.items()},
                 **{name: (root, 4) for name, root in LONG.items()}}           # long's mix on the wider real sets
# both real generations at weight 1 each (the same real share as long and wide), so the wider constructs come
# without losing the older sets' hot-metal and born-digital strengths (run7, on wide alone, lost them)
MIXES["both"] = {**{name: (root, 1) for name, root in ROOTS.items()},
                 **{f"{name}-v3": (root, 1) for name, root in REAL.items()},
                 **{f"{name}-v4": (root, 1) for name, root in REAL4.items()},
                 **{f"{name}-v1": (root, 1) for name, root in SEVERAL.items()},
                 **{f"{name}-v2": (root, 1) for name, root in SEVERAL2.items()},
                 **{name: (root, 8) for name, root in PAGES.items()}, **{name: (root, 4) for name, root in LONG.items()}}
# long's mix and the corpus's own scanned crops read by the teacher (PaddleOCR-VL) and passed by a big judge
# (scripts/judge-readings.py keep: gpt-6.1-terra, 2,800 of 3,229), a fifteenth of the crops (2026-12-03)
TAUGHT = {"taught": "state/equations/taught-terra-v1"}
MIXES["taught"] = {**MIXES["long"], **{name: (root, 2) for name, root in TAUGHT.items()}}
TAUGHT2 = {"taught": "state/equations/taught-terra-v2"}   # the same from taught-v2 (9,314 readings, 256 papers),
MIXES["taught2"] = {**MIXES["long"], **{name: (root, 4) for name, root in TAUGHT2.items()}}  # an eighth of crops
MIXES["taught2x"] = {**MIXES["long"], **{name: (root, 8) for name, root in TAUGHT2.items()}}  # a fifth (run11)
TAUGHT3 = {"taught": "state/equations/taught-terra-v3"}   # the same from taught-v3 (with the Pacific J. Math pilot)
MIXES["taught3"] = {**MIXES["long"], **{name: (root, 4) for name, root in TAUGHT3.items()}}  # an eighth (run12)
# the full grammar (equations.py build --full: the whole symbol table in a long tail, built on the queue by
# scripts/queue-sets.py) in the grammar's place, so the reader sees every symbol in every look (2026-12-06)
FULL = {f"full-{r}": f"state/equations/full-{r}-v1" for r in ROOTS}
MIXES["longfull"] = {**{k: v for k, v in MIXES["long"].items() if k not in ROOTS}, **{n: (r, 1) for n, r in FULL.items()}}
MIXES["taught3full"] = {**MIXES["longfull"], **{name: (root, 4) for name, root in TAUGHT3.items()}}
# taught3full and the Pacific J. Math scans' teacher readings (taught-pjm2-v1, 37,000 crops of 869 papers) that
# DeepSeek V4.1 Flash passed, at the same weight: real scans a fifth of the crops instead of an eighth (run18)
PJM = {"taught-pjm": "state/equations/taught-deepseek-pjm2-v1"}
MIXES["taught4full"] = {**MIXES["taught3full"], **{name: (root, 4) for name, root in PJM.items()}}
# taught4full and the five scanned textbooks' teacher readings that DeepSeek passed (935 of 1,149, 2026-12-09), at
# weight 1: a set this small would come round every few hundred steps at 4
BOOKS = {"taught-books": "state/equations/taught-deepseek-books-v1"}
MIXES["taught5full"] = {**MIXES["taught4full"], **{name: (root, 1) for name, root in BOOKS.items()}}
# taught5full and the textbooks' born-digital teacher readings that passed the glyph check (or weren't checkable)
# and DeepSeek (taught-deepseek-digital-v1, about 17,000 of 19,896 from 35 books, 2026-12-09), at the Pacific J.
# Math readings' weight: a second large real source, so the reader isn't learning one journal's typesetting (run20)
DIGITAL = {"taught-digital": "state/equations/taught-deepseek-digital-v1"}
MIXES["taught6full"] = {**MIXES["taught5full"], **{name: (root, 4) for name, root in DIGITAL.items()}}
EM = 28                   # pixels to the body text's em
JITTER = 0.2               # training scales vary by this fraction either way
MAX_H, MAX_W = 960, 1600   # larger equations (after scaling) are left out (960: about eight lines; was 480,
                           # four, until detector-cut page crops brought longer displays, 2026-11-21)
MAX_TOKENS = 600           # was 256; the longest page crops run to about 400 tokens
OLD_CASES = "\\{ \\begin{cases}"      # sets built before 2026-11-20 drew cases with a second brace
STRIDE = 8                 # image pixels per encoder position, each way (eqreader.model)


def seed(*parts):
    return int.from_bytes(hashlib.sha256("/".join(map(str, parts)).encode()).digest()[:8], "little")


def bare_array(latex):
    """Whether a label has a bare matrix outside \\left...\\right: the arxiv-*-v3 sets drew real arrays that
    lay out lines as matrices, which taught the reader to read any several-line crop as one (2026-11-20)."""
    if "\\begin{aligned}" in latex:
        return False                                # several lines, labelled as such (sets from v4 on)
    tokens = latex.split(" ")
    if "& &" in latex or "& \\\\" in latex or "\\\\ &" in latex or "& \\end{" in latex:
        return True                                 # empty cells: a table used to lay out lines
    return any(t == "\\begin{matrix}" and not (i >= 2 and tokens[i - 2] == "\\left") for i, t in enumerate(tokens))


def em_pixels(meta):
    """The body text's em in pixels of the equation's image: its point size at its dpi (a typewriter's
    size is its pitch in characters per inch, and 10 cpi is a 12 point face)."""
    points = 120 / meta["size"] if meta["renderer"] == "typewriter" else meta["size"]
    return points * meta["dpi"] / 72


def prepare(img, scale, pad=2):
    """A float32 array (height, width): img scaled by scale, framed with pad pixels of paper, ink 1."""
    img = img.convert("L")
    w, h = max(1, round(img.width * scale)), max(1, round(img.height * scale))
    img = ImageOps.expand(img.resize((w, h), Image.BILINEAR), pad, fill=255)
    return 1.0 - np.asarray(img, dtype=np.float32) / 255.0


EDGE_SPACES = {"\\,", "\\;", "\\quad", "\\qquad"}


def trim(latex):
    """A label without spacing at its ends, which a crop cannot show: a real display's carried-on line starts
    with the \\quad that indented it (1.5% of equations-v3's lines), which taught the reader to start a
    reading with \\quad when unsure (run3, 2026-11-20)."""
    tokens = latex.split(" ")
    while tokens and tokens[0] in EDGE_SPACES:
        tokens.pop(0)
    while tokens and tokens[-1] in EDGE_SPACES:
        tokens.pop()
    return " ".join(tokens)


RECENT = 64                # equations kept to clip as neighbouring lines


def neighbours(recent):
    """Lines to clip above and below a crop: prose (eqreader.scan.prose, when its root is there) and the
    last few equations."""
    found = scan.prose(EM / scan.PROSE_EM) if os.path.isdir(scan.PROSE_ROOT) else ()
    return found + tuple(recent)


def framed(img, scale, s, recent):
    """A training array: img scaled by scale, framed as a test crop is (eqreader.scan.scanned), ink 1; the
    scaled image joins recent."""
    img = img.resize((max(1, round(img.width * scale)), max(1, round(img.height * scale))), Image.BILINEAR)
    out = scan.scanned(img, s, neighbours(recent), EM)
    recent.append(img)
    return 1.0 - np.asarray(out, dtype=np.float32) / 255.0


def textured(img, scale, s):
    """A training array of a crop cut from a whole page (equations/detected.py): img scaled by scale with the
    print's texture only (eqreader.scan.texture), ink 1."""
    img = img.resize((max(1, round(img.width * scale)), max(1, round(img.height * scale))), Image.BILINEAR)
    out = scan.texture(img, random.Random(s))
    return 1.0 - np.asarray(out, dtype=np.float32) / 255.0


def fits(x, ids):
    return x.shape[0] <= MAX_H and x.shape[1] <= MAX_W and len(ids) <= MAX_TOKENS


def examples(root, split, vocab, epoch=0, part=(0, 1), damage=None, jitter=True):
    """(key, image array, token ids, latex) for the root's usable equations, in shard order. part=(i, n)
    takes every nth shard from the ith; damage fixes the profile (None: chosen per equation)."""
    recent = collections.deque(maxlen=RECENT)
    for path in shards(root, split)[part[0]::part[1]]:
        for key, png, meta in samples(path):
            latex = trim(meta["latex"])
            ids = vocab.encode(latex)
            if ids is None or OLD_CASES in latex or bare_array(latex):
                continue
            s = seed(root, path.stem, key, epoch)
            rng = random.Random(s)
            img = degrade_line(Image.open(io.BytesIO(png)).convert("L"), damage or profile(rng), s)
            scale = EM / em_pixels(meta) * (rng.uniform(1 - JITTER, 1 + JITTER) if jitter else 1)
            if meta["renderer"] == "page":      # cut from a whole page: its margins and neighbours are real
                x = textured(img, scale, s) if jitter else prepare(img, scale, 0)
            else:
                x = framed(img, scale, s, recent) if jitter else prepare(img, scale, 4)
            if fits(x, ids):
                yield f"{meta['renderer']}/{path.stem}/{key}", x, ids, latex


def rounds(weights):
    """One round's order of roots by index, each weight times, spread out: [1, 2] gives 0 1 1."""
    return [k for r in range(max(weights)) for k, w in enumerate(weights) if w > r]


def mixed(roots, split, vocab, epoch, part, weights=None):
    """The roots' equations interleaved, weight from each root per round (one each by default), each root
    endlessly (new damage per pass)."""
    def endless(root):
        own = part if shards(root, split)[part[0]::part[1]] else (0, 1)   # a set of fewer shards than workers:
        for e in itertools.count(epoch):                                  # read whole (or a worker spins forever)
            yield from examples(root, split, vocab, e, own)
    streams = [endless(r) for r in roots]
    for k in itertools.cycle(rounds(weights or [1] * len(roots))):
        yield next(streams[k])


def batches(items, budget, pool=2000, rng=None, tokens=None):
    """Group items (key, image, ids, latex) into lists of similar size whose padded area is at most budget
    pixels (and, given tokens, whose padded token count is at most that), from a pool of items at a time;
    batch order is shuffled with rng when given."""
    buf = []

    def flush():
        buf.sort(key=lambda it: (it[1].shape[0] // 32, it[1].shape[1]))
        out, cur, h, w, n = [], [], 0, 0, 0
        for it in buf:
            nh, nw, nn = max(h, it[1].shape[0]), max(w, it[1].shape[1]), max(n, len(it[2]) + 2)
            if cur and ((len(cur) + 1) * nh * nw > budget or (tokens and (len(cur) + 1) * nn > tokens)):
                out.append(cur)
                cur, nh, nw, nn = [], it[1].shape[0], it[1].shape[1], len(it[2]) + 2
            cur.append(it)
            h, w, n = nh, nw, nn
        if cur:
            out.append(cur)
        if rng:
            rng.shuffle(out)
        buf.clear()
        return out

    for it in items:
        buf.append(it)
        if len(buf) >= pool:
            yield from flush()
    if buf:
        yield from flush()


def collate(batch):
    """(images (n, 1, H, W) zero-padded, sizes [(h, w)], tokens (n, L) as <s> ids </s> padded, latex, keys)."""
    from eqreader.vocab import BOS, EOS, PAD
    h = max(it[1].shape[0] for it in batch)
    w = max(it[1].shape[1] for it in batch)
    h, w = -(-h // STRIDE) * STRIDE, -(-w // STRIDE) * STRIDE
    images = np.zeros((len(batch), 1, h, w), np.float32)
    length = max(len(it[2]) for it in batch) + 2
    tokens = np.full((len(batch), length), PAD, np.int64)
    for i, it in enumerate(batch):
        images[i, 0, :it[1].shape[0], :it[1].shape[1]] = it[1]
        tokens[i, :len(it[2]) + 2] = [BOS, *it[2], EOS]
    sizes = [it[1].shape for it in batch]
    return images, sizes, tokens, [it[3] for it in batch], [it[0] for it in batch]
# run10's own mix (long: the grammar's degraded looks, arXiv and several-construct lines, page crops) with all the
# judged real readings at a quarter of the crops: run17-20, on longfull and ever more real readings, lost the
# scan-like synthetic looks that carry over to the old scans, while run10 never saw the newer real sets (run21)
MIXES["taught7"] = {**MIXES["long"], **{name: (root, 4) for name, root in TAUGHT3.items()},
                    **{name: (root, 2) for name, root in {**PJM, **DIGITAL}.items()},
                    **{name: (root, 1) for name, root in BOOKS.items()}}

# taught7 with scanned text lines read whole, their inline maths in canonical LaTeX and their text in \text{...}
# (scripts/inline-lines.py: the teacher's paragraphs cut into our lines, the maths lines passed by Codex): the
# reader learns to read a line of prose and maths together (run22)
INLINE = {"inline": "state/equations/inline-v1"}
MIXES["inline1"] = {**MIXES["taught7"], **{name: (root, 8) for name, root in INLINE.items()}}
