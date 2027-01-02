"""Readings kept between runs, so a page typeset again after a change to the typesetter's rules is not read again.

With TYPESET_READINGS set to a folder, each model's answers are kept there in NAME-<the model's hash>.jsonl, one
{"key", "answer"} a line, an answer's key a hash of what the model was given. Unset, nothing is kept. The queue's
reflow jobs set it and bring the folder back with the document (scripts/queue-reflow.py).
"""
import functools
import hashlib
import json
import os
from pathlib import Path


@functools.lru_cache(maxsize=8)
def stamp(model):
    """The first digits of a model file's hash."""
    with open(model, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()[:12]


def key(image, *rest):
    """A question's key: an image's size and pixels, and whatever else was asked with it."""
    h = hashlib.sha256(json.dumps([image.size, image.mode, *rest]).encode())
    h.update(image.tobytes())
    return h.hexdigest()[:32]


def answers(name, model, keys, ask):
    """The answer to each of keys: a kept one, or from ask([index]) -> [answer], called once for the rest."""
    folder = os.environ.get("TYPESET_READINGS")
    if not folder:
        return ask(list(range(len(keys))))
    path = Path(folder) / f"{name}-{stamp(model)}.jsonl"
    kept = {}
    if path.exists():
        kept = {r["key"]: r["answer"] for r in map(json.loads, path.read_text().splitlines())}
    missing = [i for i, k in enumerate(keys) if k not in kept]
    if missing:
        new = dict(zip((keys[i] for i in missing), ask(missing)))
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a") as f:
            f.writelines(json.dumps({"key": k, "answer": a}) + "\n" for k, a in new.items())
        kept |= new
    return [kept[k] for k in keys]
