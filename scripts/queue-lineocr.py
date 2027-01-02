#!/usr/bin/env python3
"""Train the line recognizer on the GPU queue (gpu_queue, `gpuq`) in short resumable chunks, as
scripts/queue-train.py does the equation reader.

Volumes: `pdf2latex-lines` (the cleaned line data at data/, the code at code/, runs to start from at init/) and one
per run, `pdf2latex-lineocr-<run>`, each chunk's output at /<step>.

    python3 scripts/queue-lineocr.py stage                     # push code, state/lines/v1-clean and run1
    python3 scripts/queue-lineocr.py submit run2 --until 120000 -- --init run1 --steps 120000 --lr 3e-4
    python3 scripts/queue-lineocr.py submit run2 --until 180000    # more chunks, up to that step
    python3 scripts/queue-lineocr.py pull run2                 # the newest finished chunk to state/models/lineocr/
"""
import argparse
import importlib.util
import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
spec_ = importlib.util.spec_from_file_location("queue_train", ROOT / "scripts/queue-train.py")
base = importlib.util.module_from_spec(spec_)
spec_.loader.exec_module(base)

VOLUME = "pdf2latex-lines"
DATA = ROOT / "state/lines/v1-clean"
MODELS = ROOT / "state/models/lineocr"
CODE = ["lineocr", "common", "layoutbench", "scripts/line-ocr.py"]
SIZE = {"min_vram_gb": 2, "cpus": 11, "min_ram_gb": 12}
RUN = """set -e
[ -d /prev ] && [ ! -f /out/last.pt ] && cp -a /prev/. /out/   # a moved chunk carries on from its own save
cd /code && exec python scripts/line-ocr.py train --data /data --out /out "$@"
"""


def volume(run):
    return f"pdf2latex-lineocr-{run}"


def book(run):
    return base.STAGE / f"lineocr-{run}.json"


def submitted(run):
    """{"args": training options, "jobs": {step: job id}} of the chunks submitted for run."""
    return json.loads(book(run).read_text()) if book(run).exists() else {"args": [], "jobs": {}}


def stage(init):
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
    print(base.gpuq("push", str(DATA), VOLUME, "data"))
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
    a = ap.parse_args()
    if a.command == "stage":
        stage(a.init)
    elif a.command == "submit":
        submit(a.run, a.until, a.chunk, a.train_args, a.runner)
    else:
        pull(a.run)


if __name__ == "__main__":
    main()
