"""Kept readings of the held-out test's lines (linedata.linetest) by the equation reader: read on the GPU queue
(scripts/queue-lines.py), never on the host, and kept a line at a time, so a grown test reads only its new lines."""
import json
from pathlib import Path


def stamp(model):
    """What tells one checkpoint's queue readings from another's (and from the first ones, read on the CPU)."""
    s = Path(model).stat()
    return f"{s.st_size}-{s.st_mtime_ns}-queue"


def kept(path, mark):
    """{(line id, points): LaTeX} of the readings kept in path by the checkpoint mark; half a line, left by a stop,
    is passed over."""
    out = {}
    for line in Path(path).read_text().splitlines() if Path(path).exists() else []:
        try:
            r = json.loads(line)
        except json.JSONDecodeError:
            continue
        if r["model"] == mark:
            out[r["id"], r["points"]] = r["latex"]
    return out


def missing(items, path, mark):
    """The items path holds no reading of."""
    have = kept(path, mark)
    return [i for i in items if (i["id"], i["points"]) not in have]


def add(items, latex, path, mark):
    """Keep the items' readings, one for each."""
    rows = [json.dumps({"id": i["id"], "points": i["points"], "model": mark, "latex": x}) + "\n"
            for i, x in zip(items, latex, strict=True)]
    old = Path(path).read_text() if Path(path).exists() else ""
    with open(path, "a") as f:
        f.write(("\n" if old and not old.endswith("\n") else "") + "".join(rows))


def readings(items, path, mark):
    """The LaTeX of each item, all of which path must hold."""
    if gone := missing(items, path, mark):
        raise LookupError(f"{Path(path).name}: {len(gone)} lines not read yet; run scripts/queue-lines.py")
    have = kept(path, mark)
    return [have[i["id"], i["points"]] for i in items]
