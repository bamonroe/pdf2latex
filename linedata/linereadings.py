"""Readings of the held-out test's lines (linedata.linetest) by an equation reader on the CPU, in small batches read
side by side and kept a line at a time, so a stopped run carries on and a grown test reads only its new lines."""
import json
import os
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

BATCH = 48              # lines a process reads: about 45 seconds with THREADS (32 cores, 2026-12-29)
THREADS = 4
WORKERS = 6             # 24 of the host's 32 cores


def stamp(model):
    """What tells one checkpoint from another at the same path."""
    s = Path(model).stat()
    return f"{s.st_size}-{s.st_mtime_ns}"


def kept(path, mark):
    """{(line id, points): LaTeX} of the readings kept in path by the checkpoint mark; a line cut short by a stop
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


def command(python, root, model):
    """A function from a batch of lines to their LaTeX, by a process of its own (scripts/equation-reader.py read)."""
    def read(batch):
        with tempfile.NamedTemporaryFile("w", suffix=".manifest") as f:
            f.writelines(json.dumps({"image": str(root / i["crop"]), "points": i["points"]}) + "\n" for i in batch)
            f.flush()
            got = subprocess.run([python, str(root / "scripts/equation-reader.py"), "read", "--cpu", "--model",
                                  str(model), "--manifest", f.name], stdout=subprocess.PIPE, text=True, check=True,
                                 env={**os.environ, "OMP_NUM_THREADS": str(THREADS)}).stdout
        return [json.loads(line)["latex"] for line in got.splitlines()]
    return read


def readings(items, path, mark, read, say=lambda m: print(m, file=sys.stderr, flush=True)):
    """The LaTeX of each item, read where path does not hold it yet."""
    have = kept(path, mark)
    todo = [i for i in items if (i["id"], i["points"]) not in have]
    batches = [todo[k:k + BATCH] for k in range(0, len(todo), BATCH)]
    torn = Path(path).exists() and not Path(path).read_text().endswith("\n") and Path(path).stat().st_size
    with open(path, "a") as f, ThreadPoolExecutor(WORKERS) as pool:
        f.write("\n" if torn else "")                      # a stop left half a line
        jobs = {pool.submit(read, b): b for b in batches}
        for n, job in enumerate(as_completed(jobs), 1):
            for i, latex in zip(jobs[job], job.result(), strict=True):
                have[i["id"], i["points"]] = latex
                f.write(json.dumps({"id": i["id"], "points": i["points"], "model": mark, "latex": latex}) + "\n")
            f.flush()
            say(f"{Path(path).stem}: {n} of {len(batches)} batches")
    return [have[i["id"], i["points"]] for i in items]
