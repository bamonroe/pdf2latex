"""Line labels the PDFs' text layers give wrong, put right or refused, before the recognizer trains on them.

It learns these slips as if they were reading, and makes them on scans (found on Andreoni 1995, 2027-01-02):
- small capitals cut after their large first letter ("T HE R ECURSIVE C ONSTRUCTION :"), joined;
- a word cut at its ligature ("fi rst", "f ield"), joined; a word cut anywhere else ("treatm ents") refused;
- documents whose font gives "(" and ")" as "Ž" and "." and an italic v as "¨", left out whole, since a line of
  theirs with only the closing bracket cannot be told from a sound one;
- documents whose text layer drops the hyphen of a word broken over two lines ("increas" / "ing"), left out whole:
  eight papers, but enough for the recognizer to begin dropping it too.
Which words are whole is told by the whole data's own word counts (vocabulary).
"""
import json
import re
import shutil
import tarfile
from collections import Counter
from functools import partial
from io import BytesIO
from multiprocessing import Pool
from pathlib import Path

from common.shards import samples, shards
from lineocr.charset import plain

CAP = "A-ZÀ-ÖØ-Þ"
CUT = re.compile(rf"(?<![{CAP}a-z.'’])([{CAP}]) ([{CAP}]+)(?![{CAP}a-z.])")        # a large capital and small ones
PAIR = re.compile(r"(?<![A-Za-z])([A-Za-z]+) (?=([a-z]{2,})(?![A-Za-z-]))")
LIGATURE = re.compile(r"(?:f|fi|fl|ff|ffi|ffl)$", re.I)
WORD = re.compile(r"[^\W\d_]+")
SHORT = {"AN", "AS", "AT", "IF", "IN", "IS", "IT"}
KNOWN = 20              # uses in the data that make a word
RARER = 5               # a cut word's second part is this many times rarer on its own than the whole
GARBLED = 20            # lines with a "Ž" before a space or a capital that mark a document's brackets as misnamed
BAD_BRACKET = re.compile(r"Ž(?![a-zà-ÿ])")
UNHYPHENED = 5          # words broken over two lines with no hyphen, more of them than with one, that mark a document
REPEAT = 4              # times an epoch a line with small capitals put right is read, each time damaged anew


def garbled(texts):
    """Whether a document's font misnames its brackets."""
    return sum(bool(BAD_BRACKET.search(t)) for t in texts) >= GARBLED


def unhyphened(texts, words):
    """Whether a document's text layer drops the hyphens at its lines' ends, by the words its neighbouring lines break."""
    with_, without = 0, 0
    for a, b in zip(texts, texts[1:]):
        first, last = re.search(r"([A-Za-z]*[a-z])(-?)$", a), re.match(r"[a-z]+", b)
        if first and last:
            both = words[(first[1] + last[0]).lower()]
            broken = both >= KNOWN and words[last[0]] * RARER < both and words[first[1].lower()] * RARER < both
            with_ += bool(broken and first[2])
            without += bool(broken and not first[2])
    return without >= UNHYPHENED and without > with_


def whole(first, last, words):
    """Whether first and last are one word cut in two, by the data's word counts."""
    both = words[(first + last).lower()]
    return both >= KNOWN and words[last.lower()] * RARER < both


def small_capitals(text, words):
    """text with its cut small capitals joined; as it is when no cut is certain; None when one may be there but the
    words are unknown (names)."""
    cuts = list(CUT.finditer(text))
    if not any(len(m[2]) > 1 and whole(m[1], m[2], words) for m in cuts):
        unknown = any(len(m[2]) > 3 and words[m[2].lower()] < RARER for m in cuts)
        return None if unknown else text

    def join(m):
        if m[1] + m[2] in SHORT:
            return m[1] + m[2]
        if m[1] in "AI" and words[m[2].lower()] >= KNOWN and not whole(m[1], m[2], words):
            return m[0]                                     # A CASE
        return m[1] + m[2]
    return re.sub(rf"(?<=[{CAP}]) (?=[,:;)](?: |$))", "", CUT.sub(join, text))


def ligatures(text, words):
    """text with words cut at a ligature joined, or None when one is cut elsewhere."""
    refused = False

    def join(m):
        nonlocal refused
        both = words[(m[1] + m[2]).lower()]
        if both < 50 or words[m[2]] * 20 >= both:
            return m[0]
        refused |= not LIGATURE.search(m[1])
        return m[1]
    text = PAIR.sub(join, text)
    return None if refused else text


def mended(text, words):
    """The line's label put right, or None when it cannot be trusted."""
    text = small_capitals(text, words)
    return text and ligatures(text, words)


def _words(path):
    c = Counter()
    for _, _, meta in samples(path, images=False):
        if plain(meta):
            c.update(w.lower() for w in WORD.findall(meta["text"]))
    return c


def vocabulary(root, jobs=8):
    total = Counter()
    with Pool(jobs) as pool:
        for c in pool.imap_unordered(_words, shards(root, "train"), chunksize=4):
            total.update(c)
    return total


def clean_shard(path, out, words):
    """Write path's lines to out with their labels put right; a tar with nothing to change is a hard link. Returns
    the counts."""
    texts = {k: m["text"] for k, _, m in samples(path, images=False) if plain(m)}
    if garbled(texts.values()) or unhyphened(list(texts.values()), words):
        return Counter(documents_left_out=1, lines_left_out=len(texts))
    new = {k: got for k, t in texts.items() if (got := mended(t, words)) != t}
    out.parent.mkdir(parents=True, exist_ok=True)
    out.unlink(missing_ok=True)
    if not new:
        out.hardlink_to(path)
        return Counter(documents_kept=1)
    with tarfile.open(out, "w") as tar:
        for key, png, meta in samples(path):
            if key in new and new[key] is None:
                continue
            if key in new:
                if small_capitals(meta["text"], words) != meta["text"]:
                    meta["repeat"] = REPEAT
                meta["text"] = new[key]
            for ext, data in (("png", png), ("json", json.dumps(meta, ensure_ascii=False, sort_keys=True).encode())):
                info = tarfile.TarInfo(f"{key}.{ext}")
                info.size = len(data)
                tar.addfile(info, BytesIO(data))
    refused = sum(v is None for v in new.values())
    return Counter(documents_changed=1, lines_mended=len(new) - refused, lines_refused=refused)


def _clean(words, job):
    return clean_shard(*job, words)


def clean(root, out, jobs=8):
    """Clean every split of root into out; returns {split: counts}."""
    root, out = Path(root), Path(out)
    words, got = vocabulary(root, jobs), {}
    with Pool(jobs) as pool:
        for split in ("train", "val", "test"):
            todo = [(p, out / split / p.name) for p in shards(root, split)]
            got[split] = sum(pool.imap_unordered(partial(_clean, words), todo), Counter())
    shutil.copy2(root / "index.jsonl", out / "index.jsonl")
    return got
