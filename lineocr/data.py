"""Training and scoring batches from the line dataset.

A crop is damaged at load time with one of the scan profiles (layoutbench.degrade.degrade_line), chosen
and seeded by the crop's key and the epoch, so a run repeats exactly and each epoch sees new damage. It is
then scaled to HEIGHT pixels tall, keeping its shape, and inverted (ink is 1). Batches hold lines of
similar width, up to a pixel budget, so little of a batch is padding.
"""
import hashlib
import io
import random
import re

import numpy as np
from PIL import Image

from layoutbench.degrade import degrade_line
from lineocr.charset import normalize, plain
from common.shards import samples, shards

HEIGHT = 40
MAX_WIDTH = 2000           # wider lines (after scaling) are left out
STRIDE = 4                 # image columns per output frame (lineocr.model)
BROKEN = re.compile(r"[a-z]-$")
HYPHENED = 3               # times an epoch such a line is read: run2 dropped the hyphen on 1 such scanned line in 11
PROFILES = (("clean", 0.2), ("light", 0.4), ("heavy", 0.4))


def seed(key, epoch):
    return int.from_bytes(hashlib.sha256(f"{key}/{epoch}".encode()).digest()[:8], "little")


def profile(rng):
    names, weights = zip(*PROFILES)
    return rng.choices(names, weights)[0]


def prepare(img, height=HEIGHT):
    """A float32 array (height, width): the crop scaled to height, ink 1 and paper 0."""
    w = max(1, round(img.width * height / img.height))
    img = img.convert("L").resize((w, height), Image.BILINEAR)
    return 1.0 - np.asarray(img, dtype=np.float32) / 255.0


def lines(root, split, charset, epoch=0, part=(0, 1), damage=None, shuffle=False):
    """(key, image array, label ids, text) for the split's usable plain lines, in shard order. part=(i, n)
    takes every nth shard from the ith; damage fixes the profile (None: chosen per crop). shuffle (training) takes
    the shards in the epoch's own order, so a run resumed in short pieces does not keep to the first ones, and
    reads a line as many times as its "repeat" says (linedata.labels), and one ending in a broken word's hyphen HYPHENED times, each damaged anew."""
    paths = shards(root, split)
    if shuffle:
        random.Random(epoch).shuffle(paths)
    for path in paths[part[0]::part[1]]:
        for key, png, meta in samples(path):
            text = normalize(meta["text"])
            if not plain(meta) or not text or not charset.covers(text):
                continue
            times = max(meta.get("repeat", 1), HYPHENED if BROKEN.search(text) else 1)
            for again in range(times if shuffle else 1):
                s = seed(f"{key}+{again}" if again else key, epoch)
                img = Image.open(io.BytesIO(png))
                img = degrade_line(img, damage or profile(random.Random(s)), s)
                x = prepare(img)
                if x.shape[1] <= MAX_WIDTH and x.shape[1] // STRIDE > len(text):   # CTC needs a frame a character
                    yield key, x, charset.encode(text), text


def batches(items, budget, pool=4000, rng=None):
    """Group items (key, image, ids, text) into lists of similar width, each at most budget pixels wide in
    total, from a pool of items at a time; batch order is shuffled with rng when given."""
    buf = []

    def flush():
        buf.sort(key=lambda it: it[1].shape[1])
        out, cur = [], []
        for it in buf:
            if cur and (len(cur) + 1) * it[1].shape[1] > budget:
                out.append(cur)
                cur = []
            cur.append(it)
        if cur:
            out.append(cur)
        rng and rng.shuffle(out)
        buf.clear()
        return out

    for it in items:
        buf.append(it)
        if len(buf) >= pool:
            yield from flush()
    if buf:
        yield from flush()


def collate(batch):
    """(images (n, 1, HEIGHT, width) zero-padded, widths, targets concatenated, target lengths, texts, keys)."""
    width = max(it[1].shape[1] for it in batch)
    images = np.zeros((len(batch), 1, HEIGHT, width), np.float32)
    for i, it in enumerate(batch):
        images[i, 0, :, :it[1].shape[1]] = it[1]
    widths = [it[1].shape[1] for it in batch]
    targets = [c for it in batch for c in it[2]]
    return images, widths, targets, [len(it[2]) for it in batch], [it[3] for it in batch], [it[0] for it in batch]
