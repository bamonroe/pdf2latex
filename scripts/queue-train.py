#!/usr/bin/env python3
"""Train the equation reader on the GPU queue (gpu_queue, `gpuq`) in short resumable chunks.

Volumes: `pdf2latex-data` (the training and test sets, at state/), `pdf2latex-code` (the code, at train/), and one
per run, `pdf2latex-<run>` (each chunk's output at /<step>, a local run's checkpoints at /local, scores at /scores),
so dropping a run is deleting its volume and the data is never written.

Each chunk is one queue job that resumes the run from the previous chunk's output, trains --chunk steps (saving
last.pt every 1,000), and leaves the whole run directory as its output, so the queue can stop between chunks
for other work and pick up on either GPU. Jobs are tagged `personal` and run the public PyTorch image.

    python3 scripts/queue-train.py stage                       # push code, training data and run6 to the volume
    python3 scripts/queue-train.py submit run13a --chunks 10 --init run6 -- --mix grammar --dim 512 ...
    python3 scripts/queue-train.py submit run13a --chunks 10   # ten more chunks after the last one submitted
    python3 scripts/queue-train.py submit run13b --chunks 8 --init run13a/2000 -- --lr 1e-4 ...   # from a chunk
    python3 scripts/queue-train.py pull run13a                 # the newest finished chunk to state/models/eqreader/
    python3 scripts/queue-train.py score run15/10000           # score a chunk (or a local run: score run10) on the test sets
"""
import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
STAGE = ROOT / "state" / "queue"
DATA = "pdf2latex-data"         # training and test sets, at state/ (mounted read-only at /data/state)
CODE_VOLUME = "pdf2latex-code"  # the code, at train/ (replaced on every stage)


def volume(run):
    """A run's own volume: its chunks at /<step>, a locally trained run's checkpoints at /local, scores at /scores."""
    return f"pdf2latex-{run}"


def init_mount(init):
    """(mount, checkpoint file) for --init: RUN/STEP is that chunk's last.pt, RUN a staged local run's best.pt."""
    run, _, step = init.partition("/")
    return {"volume": volume(run), "path": step or "local", "target": "/init"}, "last.pt" if step else "best.pt"


CODE_MOUNTS = [{"volume": CODE_VOLUME, "path": "train", "target": "/code"},
               {"volume": DATA, "path": "state", "target": "/data/state"}]
IMAGE = "docker.io/pytorch/pytorch:2.15.0-cuda13.2-cudnn9-runtime"
CODE = ["eqreader", "eqbench", "common", "layoutbench", "lineocr", "scripts/equation-reader.py"]
MIXES = ["longfull", "taught3full", "taught4full", "taught5full", "taught6full", "taught7", "inline1"]   # whose training sets stage pushes (the grammar's first sets are off
#                                                     the queue since 2026-12-08: stage a mix that needs them to bring them back)
RUN = """set -e
mkdir -p /w && for f in /code/*; do ln -s "$f" /w/; done && ln -s /data/state /w/state
[ -d /prev ] && [ ! -f /out/last.pt ] && cp -a /prev/. /out/   # a moved chunk carries on from its own save
cd /w && exec python scripts/equation-reader.py train --out /out "$@"
"""


def gpuq(*args, stdin=None):
    r = subprocess.run(["gpuq", *args], capture_output=True, text=True, input=stdin)
    if r.returncode:
        sys.exit(f"gpuq {' '.join(args[:2])}: {r.stdout}{r.stderr}")
    return json.loads(r.stdout) if r.stdout.strip() else None


def roots():
    """The training sets of MIXES, as paths relative to the repository."""
    code = ("from eqreader import data; print(' '.join(sorted({str(r) for m in %r for r, _ in data.MIXES[m].values()})))"
            % MIXES)                                    # in the dev container, which has eqreader's imports
    r = subprocess.run([str(ROOT / "scripts/dev.sh"), "run", "python3", "-c", code], capture_output=True, text=True,
                       check=True, cwd=ROOT)
    return r.stdout.split("\n")[-2].split()


def link_tree(src, dst):
    """dst as hard links to src's files (no copying; the queue store reads them like any files)."""
    for path in src.rglob("*"):
        if path.is_file() and "__pycache__" not in path.parts:
            to = dst / path.relative_to(src)
            to.parent.mkdir(parents=True, exist_ok=True)
            if to.exists() and not to.samefile(path):    # the set was rebuilt since: link the new file
                to.unlink()
            if not to.exists():
                os.link(path, to)


def stage(init):
    code = STAGE / "code"
    shutil.rmtree(code, ignore_errors=True)
    for name in CODE:
        src = ROOT / name
        if src.is_dir():
            shutil.copytree(src, code / name, ignore=shutil.ignore_patterns("__pycache__"))
        else:
            (code / name).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, code / name)
    for root in roots() + ["state/eqbench"]:
        link_tree(ROOT / root, STAGE / "data" / root)
    print(gpuq("push", str(code), CODE_VOLUME, "train", "--replace"))
    print(gpuq("push", str(STAGE / "data" / "state"), DATA, "state"))
    for run in init:
        print(gpuq("push", str(ROOT / "state/models/eqreader" / run / "best.pt"), volume(run), "local/best.pt"))


SCORE = """set -e
mkdir -p /w && for f in /code/*; do ln -s "$f" /w/; done && ln -s /data/state /w/state
cd /w && python scripts/equation-reader.py score --model "/model/$1" --mix "$2" --count "$3" > /out/score.json
cat /out/score.json
"""


SCORE_COUNT = 50       # validation equations per set: enough to see a run go wrong (the test sets are read whole)


def score(target, file, runner=None, mix="longfull", count=SCORE_COUNT):
    """A queue job scoring a model on the test sets (equation-reader.py score, validating on count equations of each
    of mix's sets; longfull, the default, compares runs on other mixes alike) into
    the run's volume at scores/<step>-<file>/score.json: target is RUN/STEP, a chunk, or RUN, a local run in
    state/models/eqreader whose FILE is pushed to the run's volume at local/."""
    run, _, step = target.partition("/")
    if not step:
        print(gpuq("push", str(ROOT / "state/models/eqreader" / run / file), volume(run), f"local/{file}"))
    path, scores = step or "local", f"scores/{step or 'local'}-{Path(file).stem}"
    job = {"name": f"pdf2latex score {target} {file}", "image": IMAGE, "tags": ["personal"],
           "command": ["sh", "-c", SCORE, "score", file, mix, str(count)],
           "mounts": [*CODE_MOUNTS, {"volume": volume(run), "path": path, "target": "/model"},
                      {"volume": volume(run), "path": scores, "target": "/out", "output": True}],
           "retry_on_loss": True, **({"runner": runner} if runner else {})}
    out = gpuq("submit", "-", stdin=json.dumps(job))
    print(f"score {target} {file}: job {out['id']}; then: gpuq pull {volume(run)} {scores} state/scores/{run}-{path}")


def submitted(run):
    """{step: job id} of the chunks submitted for run (kept in state/queue/<run>.json)."""
    path = STAGE / f"{run}.json"
    return {int(k): v for k, v in json.loads(path.read_text()).items()} if path.exists() else {}


SIZE = {"min_vram_gb": 6, "cpus": 9, "min_ram_gb": 16}   # declared only with --share: a declared job can share a runner


def spec(run, end, prev, init, train_args, chunk_args, share=False, runner=None):
    mounts = [*CODE_MOUNTS, {"volume": volume(run), "path": str(end), "target": "/out", "output": True}]
    if prev:
        mounts.append({"volume": volume(run), "path": str(prev), "target": "/prev"})
    args = list(train_args) + ["--stop-at", str(end), *chunk_args]
    if init:                                    # a staged run's best.pt, or RUN/STEP: that chunk's last.pt
        mount, file = init_mount(init)
        mounts.append(mount)
        args += ["--init", f"/init/{file}"]
    return {"name": f"pdf2latex {run} to step {end}", "image": IMAGE, "tags": ["personal"],
            "command": ["sh", "-c", RUN, "run", *args], "mounts": mounts, **(SIZE if share else {}),
            **({"runner": runner} if runner else {}),
            "resumable": True, "retry_on_loss": True,
            "status": ["sh", "-c", "tail -c 600 /out/log.jsonl; ls -l /out"]}


def mix_of(train_args):
    """The --mix a run's training options name (long if none)."""
    return train_args[train_args.index("--mix") + 1] if "--mix" in train_args else "long"


def submit(run, chunks, chunk, init, train_args, share=False, runner=None, score_every=2000):
    """Chunks of chunk steps after the run's last; they don't evaluate (--eval-every 0): a score job (score) follows
    every chunk ending on a multiple of score_every, on any free GPU, while the next chunk trains."""
    jobs = submitted(run)
    if jobs and init:
        sys.exit("init is for a run's first chunk only")
    args_path = STAGE / f"{run}.args.json"
    if not jobs:
        args_path.parent.mkdir(parents=True, exist_ok=True)
        args_path.write_text(json.dumps(train_args))
    train_args = train_args or json.loads(args_path.read_text())
    prev = max(jobs, default=0)
    for _ in range(chunks):
        end = prev + chunk
        job = gpuq("submit", "-", stdin=json.dumps(spec(run, end, prev, None if prev else init, train_args,
                                                         ["--eval-every", "0"] if score_every else [], share, runner)))
        jobs[end] = job["id"]
        print(f"{run} to step {end}: job {job['id']}")
        if score_every and end % score_every == 0:
            score(f"{run}/{end}", "last.pt", mix=mix_of(train_args))
        prev = end
    (STAGE / f"{run}.json").write_text(json.dumps(jobs, indent=1))


def pull(run):
    for end in sorted(submitted(run), reverse=True):
        job = gpuq("show", submitted(run)[end])
        if job.get("state") == "completed":
            out = ROOT / "state/models/eqreader" / run
            print(gpuq("pull", volume(run), str(end), str(out), "--overwrite"))
            return
    sys.exit(f"no finished chunk of {run} yet")


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="command", required=True)
    st = sub.add_parser("stage")
    st.add_argument("--init", nargs="*", default=["run6"], help="runs whose best.pt to push for --init")
    sb = sub.add_parser("submit")
    sb.add_argument("run")
    sb.add_argument("--chunks", type=int, default=10)
    sb.add_argument("--chunk", type=int, default=1000, help="steps per job")
    sb.add_argument("--init", help="a staged run, or RUN/STEP (a chunk's last.pt), to start from (first chunk only)")
    sb.add_argument("--share", action="store_true", help="declare the job's size so it may share a runner's GPU")
    sb.add_argument("--runner", help="pin the jobs to one runner (pickle or potato)")
    sb.add_argument("--score-every", type=int, default=2000, help="a score job after chunks ending on a multiple "
                    "(0: the chunks evaluate themselves, as before)")
    sb.add_argument("train_args", nargs="*", help="after --: equation-reader.py train options (first chunk only)")
    sub.add_parser("pull").add_argument("run")
    sc = sub.add_parser("score")
    sc.add_argument("target", help="RUN/STEP (a chunk in the volume) or RUN (a local run, pushed first)")
    sc.add_argument("--file", default="last.pt", help="the checkpoint in it (last.pt or best.pt)")
    sc.add_argument("--runner", help="pin the job to one runner")
    sc.add_argument("--mix", default="longfull", help="the mix whose sets to validate on")
    sc.add_argument("--count", type=int, default=SCORE_COUNT, help="validation equations per set")
    a = ap.parse_args()
    if a.command == "stage":
        stage(a.init)
    elif a.command == "submit":
        submit(a.run, a.chunks, a.chunk, a.init, a.train_args, a.share, a.runner, a.score_every)
    elif a.command == "score":
        score(a.target, a.file, a.runner, a.mix, a.count)
    else:
        pull(a.run)


if __name__ == "__main__":
    main()
