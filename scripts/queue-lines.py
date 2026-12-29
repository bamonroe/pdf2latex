#!/usr/bin/env python3
"""Read the held-out line test (scripts/inline-lines.py test) with equation readers, as one short GPU queue job.

    python3 scripts/queue-lines.py run22/10000 run23/10000 [--name inline-held-v1] [--runner potato]

Run on the host. Each reader is a chunk of a run (scripts/queue-train.py), pulled to state/models/eqreader/RUN. The
lines a reader has no kept reading of go up with their crops to the volume pdf2latex-NAME; the job reads them, a
reader after another, and the readings come back into state/inline/NAME/read-RUN.jsonl for `inline-lines.py compare`.
"""
import argparse
import hashlib
import json
import subprocess
import sys
import tarfile
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from linedata import linereadings  # noqa: E402

IMAGE = "docker.io/pytorch/pytorch:2.15.0-cuda13.2-cudnn9-runtime"      # as scripts/queue-train.py's
READ = """set -e
mkdir -p /w && for f in /code/*; do ln -s "$f" /w/; done
mkdir -p /tmp/crops && tar -xf /lines/crops.tar -C /tmp/crops
cd /w && for run in "$@"; do
    rm -f /tmp/part.* /tmp/got
    split -l 800 -d -a 4 "/lines/$run.manifest" /tmp/part.      # the reader holds all of a manifest's images in RAM
    for part in /tmp/part.*; do
        python scripts/equation-reader.py read --model "/model/$run/last.pt" --manifest "$part" >> /tmp/got
        echo "$run $(wc -l < /tmp/got) of $(wc -l < "/lines/$run.manifest")"
    done
    mv /tmp/got "/out/$run.jsonl"
done
"""
SIZE = {"cpus": 2, "min_ram_gb": 3.5, "min_vram_gb": 2}   # declared, so the job runs beside others on a busy machine


def gpuq(*args, stdin=None):
    r = subprocess.run(["gpuq", *args], capture_output=True, text=True, input=stdin)
    if r.returncode:
        sys.exit(f"gpuq {' '.join(args[:2])}: {r.stdout}{r.stderr}")
    return json.loads(r.stdout) if r.stdout.strip() else None


def push(todo, volume):
    """The batch's crops (one tar: thousands of small files push slowly) and each run's manifest, to a folder of the volume named by their content: its path."""
    texts = {run: "".join(json.dumps({"image": f"/tmp/crops/{Path(i['crop']).name}", "points": i["points"]}) + "\n"
                          for i in items) for run, items in todo.items()}
    batch = hashlib.sha256(json.dumps(texts, sort_keys=True).encode()).hexdigest()[:12]
    with tempfile.TemporaryDirectory(dir=ROOT / "state/queue") as tmp:
        with tarfile.open(Path(tmp) / "crops.tar", "w") as tar:
            for crop in sorted({i["crop"] for items in todo.values() for i in items}):
                tar.add(ROOT / crop, Path(crop).name)
        for run, text in texts.items():
            (Path(tmp) / f"{run}.manifest").write_text(text)
        gpuq("push", tmp, volume, f"in/{batch}", "--replace")
    return batch


def job(steps, volume, batch, runner=None):
    models = [{"volume": f"pdf2latex-{run}", "path": step, "target": f"/model/{run}"} for run, step in steps.items()]
    return {"name": f"pdf2latex held lines: {' '.join(steps)}", "image": IMAGE, "tags": ["personal"],
            "command": ["sh", "-c", READ, "read", *steps], "retry_on_loss": True, **SIZE,
            **({"runner": runner} if runner else {}),
            "mounts": [{"volume": "pdf2latex-code", "path": "train", "target": "/code"}, *models,
                       {"volume": volume, "path": f"in/{batch}", "target": "/lines"},
                       {"volume": volume, "path": f"out/{batch}", "target": "/out", "output": True}]}


def main(argv):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("readers", nargs="+", help="RUN/STEP")
    p.add_argument("--name", default="inline-held-v1")
    p.add_argument("--runner", help="pickle or potato (default: whichever is free)")
    a = p.parse_args(argv)
    here, volume = ROOT / "state/inline" / a.name, f"pdf2latex-{a.name}"
    items = [json.loads(line) for line in (here / "test.jsonl").read_text().splitlines()]
    steps = dict(r.split("/") for r in a.readers)
    marks = {run: linereadings.stamp(ROOT / "state/models/eqreader" / run / "last.pt") for run in steps}
    todo = {run: linereadings.missing(items, here / f"read-{run}.jsonl", marks[run]) for run in steps}
    steps = {run: step for run, step in steps.items() if todo[run]}
    if not steps:
        print("every line is read already")
        return
    todo = {run: todo[run] for run in steps}
    batch = push(todo, volume)
    queued = gpuq("submit", "-", stdin=json.dumps(job(steps, volume, batch, a.runner)))["id"]
    print(f"job {queued}: {', '.join(f'{run} {len(x)} lines' for run, x in todo.items())}", flush=True)
    if subprocess.run(["gpuq", "wait", queued], stdout=subprocess.DEVNULL).returncode:
        sys.exit(f"job {queued} did not complete; see gpuq logs {queued}")
    with tempfile.TemporaryDirectory(dir=ROOT / "state/queue") as tmp:
        gpuq("pull", volume, f"out/{batch}", tmp, "--overwrite")
        for run, read in todo.items():
            got = [json.loads(line)["latex"] for line in next(Path(tmp).rglob(f"{run}.jsonl")).read_text().splitlines()]
            linereadings.add(read, got, here / f"read-{run}.jsonl", marks[run])
    print("read; now: scripts/dev.sh run python3 scripts/inline-lines.py compare " + " ".join(marks))


if __name__ == "__main__":
    main(sys.argv[1:])
