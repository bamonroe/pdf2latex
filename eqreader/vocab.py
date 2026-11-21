"""The reader's tokens: the canonical LaTeX tokens (equations/latex.py, joined by single spaces), except that a
\\text argument is spelled out a character at a time with SPACE between words, so prose needs no word list.
A token is in the vocabulary when it appears in at least MIN_COUNT training labels' worth of uses; a label
with any other token is left out of training rather than taught as <unk>."""
import json
from collections import Counter
from multiprocessing import Pool

from lineocr.shards import samples, shards

SPECIAL = ("<pad>", "<s>", "</s>")
PAD, BOS, EOS = 0, 1, 2
SPACE = "␣"
MIN_COUNT = 20


def tokenize(latex):
    """A canonical LaTeX string as the reader's tokens."""
    parts, out, i = latex.split(" "), [], 0
    while i < len(parts):
        out.append(parts[i])
        i += 1
        if out[-1] == "\\text" and i < len(parts) and parts[i] == "{":
            out.append("{")
            i += 1
            words = []
            while i < len(parts) and parts[i] != "}":
                words.append(parts[i])
                i += 1
            out += list(SPACE.join(words))
    return [t for t in out if t]


def one_line(latex):
    """A reading of one line wrapped in aligned (no \\\\ outside inner environments) without the wrapper
    and its alignment marks: canonical labels keep aligned for two lines or more, and a wrapped line cost a
    reading a dozen loose tokens (run3 began wrapping one-line crops, 2026-11-20)."""
    tokens = latex.split(" ")
    if len(tokens) < 2 or tokens[0] != "\\begin{aligned}" or tokens[-1] != "\\end{aligned}":
        return latex
    inner, depth = tokens[1:-1], 0
    for t in inner:
        depth += t.startswith("\\begin{") - t.startswith("\\end{")
        if depth == 0 and t == "\\\\":
            return latex
    out, depth = [], 0
    for t in inner:
        depth += t.startswith("\\begin{") - t.startswith("\\end{")
        if not (depth == 0 and t == "&"):
            out.append(t)
    return " ".join(out)


def detokenize(tokens):
    """The LaTeX string of the reader's tokens (the inverse of tokenize). A SPACE outside \\text (a reading
    spelling words in \\mathrm) becomes a tie, a space in maths, rather than a character TeX cannot set."""
    out, i = [], 0
    while i < len(tokens):
        out.append(tokens[i])
        i += 1
        if out[-1] == "{" and len(out) > 1 and out[-2] == "\\text":
            chars = []
            while i < len(tokens) and tokens[i] != "}":
                chars.append(tokens[i])
                i += 1
            out.append("".join(chars).replace(SPACE, " "))
    return " ".join("~" if t == SPACE else t for t in out if t)


class Vocab:
    def __init__(self, tokens):
        self.tokens = list(tokens)
        self.index = {t: i for i, t in enumerate(self.tokens)}

    def __len__(self):
        return len(self.tokens)

    def encode(self, latex):
        """Token ids of a label, or None if it uses a token outside the vocabulary."""
        ids = [self.index.get(t) for t in tokenize(latex)]
        return None if None in ids else ids

    def decode(self, ids):
        out = []
        for i in ids:
            if i == EOS:
                break
            if i >= len(SPECIAL):
                out.append(self.tokens[i])
        return detokenize(out)

    @classmethod
    def from_counts(cls, counts):
        kept = sorted(t for t, n in counts.items() if n >= MIN_COUNT)
        return cls(list(SPECIAL) + kept)


def _count(path):
    c = Counter()
    for _, _, meta in samples(path, images=False):
        c.update(tokenize(meta["latex"]))
    return c


def count(roots, split="train", jobs=8):
    """Token counts over the training labels of every root."""
    paths = [p for root in roots for p in shards(root, split)]
    total = Counter()
    with Pool(jobs) as pool:
        for c in pool.imap_unordered(_count, paths):
            total.update(c)
    return total


def save(vocab, path):
    with open(path, "w") as f:
        json.dump(vocab.tokens, f, ensure_ascii=False)


def load(path):
    with open(path) as f:
        return Vocab(json.load(f))
