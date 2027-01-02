#!/usr/bin/env python3
"""Train the line recognizer on the GPU queue (gpu_queue, `gpuq`) in short resumable chunks, as
scripts/queue-train.py does the equation reader.

Volumes: `pdf2latex-lines` (the cleaned line data at data/, the code at code/, runs to start from at init/) and one
per run, `pdf2latex-lineocr-<run>`, each chunk's output at /<step>.

    python3 scripts/queue-lineocr.py stage                     # push code, state/lines/v1-clean and run1
    python3 scripts/queue-lineocr.py submit run2 --until 120000 -- --init run1 --steps 120000 --lr 3e-4
    python3 scripts/queue-lineocr.py submit run2 --until 180000    # more chunks, up to that step
    python3 scripts/queue-lineocr.py pull run2                 # the newest finished chunk to state/models/lineocr/
    python3 scripts/queue-lineocr.py compare run1 run2         # a CPU job: the test split, and the held-out papers' paragraphs
    python3 scripts/queue-lineocr.py compared run1 run2        # its results to scratch/lineocr/, the paragraphs scored
"""
import argparse
import importlib.util
import json
import re
import shutil
import sqlite3
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
spec_ = importlib.util.spec_from_file_location("queue_train", ROOT / "scripts/queue-train.py")
base = importlib.util.module_from_spec(spec_)
spec_.loader.exec_module(base)

VOLUME = "pdf2latex-lines"
DATA = ROOT / "state/lines/v1-clean"
MODELS = ROOT / "state/models/lineocr"
CODE = ["lineocr", "common", "layoutbench", "linedata", "scripts/line-ocr.py"]
SIZE = {"min_vram_gb": 2, "cpus": 11, "min_ram_gb": 12}
RUN = """set -e
[ -d /prev ] && [ ! -f /out/last.pt ] && cp -a /prev/. /out/   # a moved chunk carries on from its own save
cd /code && exec python scripts/line-ocr.py train --data /data --out /out "$@"
"""

DEV_IMAGE = "pickle.bam.net:5000/pdf2latex-dev:2026-12-07"      # as scripts/queue-reflow.py's: the line finder's tools
HELD = ROOT / "state/inline/inline-held-v1"                     # its manifest: the held papers' paragraphs
COMPARE = """set -e
cd /code && for run in "$@"; do
    /opt/doclayout-yolo/bin/python scripts/line-ocr.py score --cpu --data /data --lines 3000 --model /in/$run.pt > /out/$run-score.json &
    /opt/doclayout-yolo/bin/python scripts/line-ocr.py region-lines --model /in/$run.pt --manifest /in/manifest.jsonl \\
        --crops /tmp/$run > /out/$run-held.jsonl &
done
for job in $(jobs -p); do wait "$job"; done
"""


def volume(run):
    return f"pdf2latex-lineocr-{run}"


def book(run):
    return base.STAGE / f"lineocr-{run}.json"


def submitted(run):
    """{"args": training options, "jobs": {step: job id}} of the chunks submitted for run."""
    return json.loads(book(run).read_text()) if book(run).exists() else {"args": [], "jobs": {}}


def push_code():
    code = base.STAGE / "lineocr-code"
    shutil.rmtree(code, ignore_errors=True)
    for name in CODE:
        src, to = ROOT / name, code / name
        to.parent.mkdir(parents=True, exist_ok=True)
        if src.is_dir():
            shutil.copytree(src, to, ignore=shutil.ignore_patterns("__pycache__"))
        else:
            shutil.copy2(src, to)
    print(base.gpuq("push", str(code), VOLUME, "code", "--replace"))


def stage(init):
    push_code()
    print(base.gpuq("push", str(DATA), VOLUME, "data", "--replace"))
    for run in init:
        print(base.gpuq("push", str(MODELS / run / "best.pt"), VOLUME, f"init/{run}.pt"))


def job(run, end, prev, args, runner=None):
    """The queue job that trains run from step prev to end; args are its first chunk's training options."""
    mounts = [{"volume": VOLUME, "path": "code", "target": "/code"}, {"volume": VOLUME, "path": "data", "target": "/data"},
              {"volume": volume(run), "path": str(end), "target": "/out", "output": True}]
    args = list(args)
    if "--init" in args:
        at = args.index("--init")
        if prev:
            del args[at:at + 2]                      # it carries on from its own checkpoint
        else:
            mounts.append({"volume": VOLUME, "path": "init", "target": "/init"})
            args[at + 1] = f"/init/{args[at + 1]}.pt"
    if prev:
        mounts.append({"volume": volume(run), "path": str(prev), "target": "/prev"})
    return {"name": f"pdf2latex lineocr {run} to step {end}", "image": base.IMAGE, "tags": ["personal"],
            "command": ["sh", "-c", RUN, "run", *args, "--stop-at", str(end)], "mounts": mounts, **SIZE,
            **({"runner": runner} if runner else {}), "resumable": True, "retry_on_loss": True,
            "status": ["sh", "-c", "tail -c 600 /out/log.jsonl; ls -l /out"]}


def submit(run, until, chunk, args, runner):
    done = submitted(run)
    args = done["args"] = args or done["args"]
    prev = max(map(int, done["jobs"]), default=0)
    while prev < until:
        end = min(prev + chunk, until)
        done["jobs"][str(end)] = base.gpuq("submit", "-", stdin=json.dumps(job(run, end, prev, args, runner)))["id"]
        print(f"{run} to step {end}: job {done['jobs'][str(end)]}")
        prev = end
        book(run).write_text(json.dumps(done, indent=1))


def pull(run):
    for end, at in sorted(submitted(run)["jobs"].items(), key=lambda j: -int(j[0])):
        if base.gpuq("show", at).get("state") == "completed":
            print(base.gpuq("pull", volume(run), end, str(MODELS / run), "--overwrite"))
            return
    sys.exit(f"no finished chunk of {run} yet")


def compare(runs):
    """Submit the job that reads the test split and the held papers' paragraphs with each run."""
    push_code()
    folder = base.STAGE / "lineocr-compare"
    shutil.rmtree(folder, ignore_errors=True)
    (folder / "pages").mkdir(parents=True)
    rows = [json.loads(line) for line in (HELD / "manifest.jsonl").read_text().splitlines()]
    for row in rows:
        name = Path(row["image"]).name
        shutil.copyfile(HELD / "pages" / name, folder / "pages" / name)
        row["image"] = f"/in/pages/{name}"
    (folder / "manifest.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    for run in runs:
        shutil.copyfile(MODELS / run / "best.pt", folder / f"{run}.pt")
    name = "-".join(runs)
    base.gpuq("push", str(folder), VOLUME, f"compare/{name}", "--replace")
    spec = {"name": f"pdf2latex lineocr compare {' '.join(runs)}", "image": DEV_IMAGE, "tags": ["personal"],
            "command": ["bash", "-c", COMPARE, "compare", *runs], "gpu": False, "cpus": 8, "min_ram_gb": 10,
            "runner": "pickle", "env": {"OMP_NUM_THREADS": "2"}, "retry_on_loss": True,
            "mounts": [{"volume": VOLUME, "path": "code", "target": "/code"}, {"volume": VOLUME, "path": "data", "target": "/data"},
                       {"volume": VOLUME, "path": f"compare/{name}", "target": "/in"},
                       {"volume": VOLUME, "path": f"compared/{name}", "target": "/out", "output": True}]}
    print("job", base.gpuq("submit", "-", stdin=json.dumps(spec))["id"])


def paragraphs(read, teacher):
    """Each region's lines in read (region-lines' output) as one paragraph, hyphens at line ends joined, for the
    regions whose teacher's text has no maths: {id: (teacher's text, read text)}."""
    from lineocr.charset import normalize
    out = {}
    for line in read.splitlines():
        r = json.loads(line)
        text = teacher.get(r["id"], "")
        if text and "$" not in text and "\\" not in text:
            got = " ".join(x["text"] for x in r["lines"])
            out[r["id"]] = tuple(re.sub(r"(?<=[a-z])- (?=[a-z])", "", normalize(t)) for t in (text, got))
    return out


def compared(runs):
    """Print each run's scores: the test split's, and its held paragraphs' against the teacher's text."""
    from common.metrics import Rates
    name = "-".join(runs)
    out = ROOT / "scratch/lineocr" / name
    base.gpuq("pull", VOLUME, f"compared/{name}", str(out), "--overwrite")
    ids = [r["id"] for line in (HELD / "manifest.jsonl").read_text().splitlines() for r in json.loads(line)["regions"]]
    con = sqlite3.connect(ROOT / "state/corpus.sqlite")
    teacher = {i: json.loads(con.execute("SELECT extra FROM regions WHERE id = ?", (i.split("-")[-1],)).fetchone()[0])
               .get("content", "") for i in ids}
    for run in runs:
        scores = json.loads((out / f"{run}-score.json").read_text())
        print(run, "test", {k: v["model"] for k, v in scores.items() if isinstance(v, dict)})
        rates = Rates()
        for want, got in paragraphs((out / f"{run}-held.jsonl").read_text(), teacher).values():
            rates.add(want, got)
        print(run, "held paragraphs", rates.summary())


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="command", required=True)
    sub.add_parser("stage").add_argument("--init", nargs="*", default=["run1"], help="runs whose best.pt to push")
    s = sub.add_parser("submit")
    s.add_argument("run")
    s.add_argument("--until", type=int, required=True, help="the step the last chunk ends at")
    s.add_argument("--chunk", type=int, default=15000, help="steps per job")
    s.add_argument("--runner", help="pin the jobs to one runner")
    s.add_argument("train_args", nargs="*", help="after --: line-ocr.py train options (first time only)")
    sub.add_parser("pull").add_argument("run")
    for name in ("compare", "compared"):
        sub.add_parser(name).add_argument("runs", nargs="+")
    a = ap.parse_args()
    if a.command == "stage":
        stage(a.init)
    elif a.command == "submit":
        submit(a.run, a.until, a.chunk, a.train_args, a.runner)
    elif a.command == "pull":
        pull(a.run)
    else:
        {"compare": compare, "compared": compared}[a.command](a.runs)


if __name__ == "__main__":
    main()
