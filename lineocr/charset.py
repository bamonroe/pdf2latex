"""The recognizer's characters: those in at least MIN_COUNT plain-text training lines' worth of uses.

Index 0 is CTC's blank. A line with a character outside the set is left out of training and scoring, and
counted, rather than taught as a wrong character.
"""
import json
import re
import unicodedata
from collections import Counter
from multiprocessing import Pool

from lineocr.shards import samples, shards

MIN_COUNT = 50
BLANK = 0


SPACES = re.compile(r"[\s\u00a0\u2000-\u200a\u202f\u205f\u3000]+")
INVISIBLE = dict.fromkeys(map(ord, "\u200b\u200c\u200d\u2060\u206c\ufeff"))
DASHES = str.maketrans({"\u2010": "-", "\u2011": "-", "\u2015": "\u2014"})


def normalize(text):
    """A line's label: composed accents, one kind of space, invisible characters gone, the hyphens that look
    alike made one. Everything visibly different (quotes, dashes, symbols) is kept as written."""
    text = unicodedata.normalize("NFC", text).translate(INVISIBLE).translate(DASHES)
    return SPACES.sub(" ", text).strip()


def plain(meta):
    """Whether a line's text is its label: not maths (maths gets LaTeX from the teacher)."""
    return not meta["math"] and not meta["unmapped"]


def _count(path):
    c = Counter()
    for _, _, meta in samples(path, images=False):
        if plain(meta):
            c.update(normalize(meta["text"]))
    return c


def count(root, split="train", jobs=16):
    total = Counter()
    with Pool(jobs) as pool:
        for c in pool.imap_unordered(_count, shards(root, split), chunksize=4):
            total.update(c)
    return total


class Charset:
    def __init__(self, chars):
        self.chars = list(chars)
        self.index = {c: i + 1 for i, c in enumerate(self.chars)}

    def __len__(self):
        return len(self.chars) + 1          # with the blank

    def covers(self, text):
        return all(c in self.index for c in text)

    def encode(self, text):
        return [self.index[c] for c in text]

    def decode(self, ids):
        """Greedy CTC: merge repeats, drop blanks."""
        out, prev = [], BLANK
        for i in ids:
            if i != prev and i != BLANK:
                out.append(self.chars[i - 1])
            prev = i
        return "".join(out)

    @classmethod
    def from_counts(cls, counts, min_count=MIN_COUNT):
        return cls(sorted(c for c, n in counts.items() if n >= min_count))

    def save(self, path):
        with open(path, "w") as f:
            json.dump({"chars": self.chars}, f, ensure_ascii=False)

    @classmethod
    def load(cls, path):
        with open(path) as f:
            return cls(json.load(f)["chars"])
