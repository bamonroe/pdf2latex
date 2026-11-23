"""Build a set of detector-cut equation crops (equations/detected.py) from RedPajama's arXiv papers: papers are
set as pages a chunk at a time in parallel (equations/pages.py), the chunk's pages are boxed by one
DocLayout-YOLO process, and each labelled box's crop goes into the chunk's tar, <out>/<split>/<chunk>.tar,
in the layout the reader's loader reads (lineocr.shards). Work files are removed as each chunk is written.
"""
import hashlib
import json
import shutil
import tarfile
from collections import Counter
from multiprocessing import Pool
from pathlib import Path

from equations import arxiv, detected, pages, papers
from equations.build import add
from layoutbench.tools.doclayout import detect_many
from lineocr.shards import samples, shards

CHUNK = 48          # papers a chunk (one tar)


def papers_of(path, split, skip=0):
    """(paper id, text) of a RedPajama shard's papers in split, after skipping skip of them."""
    seen = 0
    with open(path) as f:
        for line in f:
            doc = json.loads(line)
            paper = doc.get("meta", {}).get("arxiv_id", "") or hashlib.sha256(line[:200].encode()).hexdigest()[:12]
            if arxiv.split(paper) != split:
                continue
            seen += 1
            if seen > skip:
                yield paper, doc["text"]


def set_one(task):
    """A paper set as pages (pages.set_paper) with its id, or None. Never raises."""
    paper, text, work = task
    try:
        out = pages.set_paper(papers.content(text), paper, work)
    except Exception as e:  # one paper's odd LaTeX must not end a build
        return {"paper": paper, "error": f"{type(e).__name__}: {e}"}
    return {**out, "paper": paper} if out else None


def cut_one(task):
    """(a set paper's crops as tar members, counts) from its detector regions. Never raises."""
    paper, regions, key = task
    try:
        found, counts = detected.labelled(paper, regions)
        return detected.members(key, paper, found), counts
    except Exception:  # noqa: BLE001 - one paper's odd page must not end a build
        return [], {"errors": 1}


def chunk(batch, out, n, pool, device):
    """Set, box, cut and write one chunk of (paper, text); returns its counts."""
    work = Path(out) / "work" / str(n)
    done = [p for p in pool.map(set_one, [(paper, text, work / str(i)) for i, (paper, text) in enumerate(batch)]) if p]
    counts = Counter(errors=sum("error" in p for p in done))
    done = [p for p in done if "error" not in p]
    images = [pg["detect"] for p in done for pg in p["pages"]]
    _, records = detect_many(images, device=device) if images else (None, [])
    regions = {r["image"]: r.get("regions", []) for r in records}
    tasks = [(p, [regions.get(pg["detect"], []) for pg in p["pages"]], f"{n}-{i}") for i, p in enumerate(done)]
    with tarfile.open(out_tar(out, n), "w") as tar:
        for members, c in pool.map(cut_one, tasks):
            counts.update(c)
            for name, data in members:
                add(tar, name, data)
    counts.update(papers=len(batch), set=len(done), pages=len(images),
                  displays=sum(len(p["displays"]) for p in done))
    shutil.rmtree(work, ignore_errors=True)
    return counts


def out_tar(out, n):
    return Path(out) / f"{n}.tar"


def build(shard, out, split, count, jobs=6, device="cuda", skip=0, say=print):
    """Write chunks of up to CHUNK papers from shard's papers in split (after skip) until count crops are
    written, to <out>/<split>/; returns the totals."""
    root = Path(out) / split
    root.mkdir(parents=True, exist_ok=True)
    totals, batch, n = Counter(), [], len(list(root.glob("*.tar")))
    skip = skip or n * CHUNK            # a resumed build carries on after the papers its chunks hold
    with Pool(jobs) as pool:
        for item in papers_of(shard, split, skip):
            batch.append(item)
            if len(batch) == CHUNK:
                totals.update(chunk(batch, root, n, pool, device))
                say(json.dumps({"chunk": n, **totals}))
                batch, n = [], n + 1
                if totals["ok"] >= count:
                    break
        if batch and totals["ok"] < count:
            totals.update(chunk(batch, root, n, pool, device))
            say(json.dumps({"chunk": n, **totals}))
    return dict(totals)


def lines(latex):
    """How many lines a label has: its top-level row breaks plus one."""
    return latex.count("\\\\") + 1


def longer(src, out, least=2):
    """Copy a page set's crops whose label has at least least lines to out, tar for tar, so a training mix can
    weight the long equations up; returns {split: crops copied}."""
    copied = Counter()
    for split in ("train", "val"):
        (Path(out) / split).mkdir(parents=True, exist_ok=True)
        for path in shards(src, split):
            with tarfile.open(Path(out) / split / path.name, "w") as tar:
                for key, png, meta in samples(path):
                    if png is None or lines(meta["latex"]) < least:
                        continue
                    add(tar, f"{key}.png", png)
                    add(tar, f"{key}.json", json.dumps(meta, ensure_ascii=False).encode())
                    copied[split] += 1
    return dict(copied)
