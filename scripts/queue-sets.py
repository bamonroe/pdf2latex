#!/usr/bin/env python3
"""Build synthetic equation sets as CPU jobs on the GPU queue (gpu_queue, `gpuq`), one job per renderer.

Each job runs `equations.py build` (train and val splits) in the slim renderer image (docker/render/Containerfile,
TeX, LibreOffice Math and fonts, no models) and leaves the set as its output in the `pdf2latex` volume at
eqreader/sets/<name>; `pull` copies finished sets to state/equations/<name>, where `queue-train.py stage` and the
mixes (eqreader/data.py) find them. Jobs say `"gpu": false` and their size, so they may share a runner with
other sized jobs; tagged `personal`.

    python3 scripts/queue-sets.py submit full --version v1 --count 100000 -- --full   # full-<renderer>-v1
    python3 scripts/queue-sets.py pull full --version v1
"""
import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
STAGE = ROOT / "state" / "queue" / "sets-code"
VOLUME = "pdf2latex"
IMAGE = "pickle.bam.net:5000/pdf2latex-render:2026-12-06"
CODE = ["equations", "typeset", "common", "eqbench", "layoutbench", "corpus", "scripts/equations.py"]
RENDERERS = ["pdflatex", "hotmetal", "libreoffice", "typewriter"]
CPUS = 12
BUILD = """set -e
cd /code
python3 scripts/equations.py build --renderer "$1" --split train --count "$2" --jobs "$3" --out /out "${@:4}"
python3 scripts/equations.py build --renderer "$1" --split val --count 2000 --jobs "$3" --out /out "${@:4}"
"""


def gpuq(*args, stdin=None):
    r = subprocess.run(["gpuq", *args], capture_output=True, text=True, input=stdin)
    if r.returncode:
        sys.exit(f"gpuq {' '.join(args[:2])}: {r.stdout}{r.stderr}")
    return json.loads(r.stdout) if r.stdout.strip() else None


def stage():
    """The renderers' code, pushed to the volume at eqreader/render-code."""
    shutil.rmtree(STAGE, ignore_errors=True)
    for name in CODE:
        src = ROOT / name
        if src.is_dir():
            shutil.copytree(src, STAGE / name, ignore=shutil.ignore_patterns("__pycache__"))
        else:
            (STAGE / name).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, STAGE / name)
    gpuq("push", str(STAGE), VOLUME, "eqreader/render-code", "--replace")


def submit(prefix, version, count, build_args, renderers):
    stage()
    for renderer in renderers:
        name = f"{prefix}-{renderer}-{version}"
        job = {"name": f"pdf2latex set {name}", "image": IMAGE, "tags": ["personal"],
               "command": ["bash", "-c", BUILD, "build", renderer, str(count), str(CPUS), *build_args],
               "mounts": [{"volume": VOLUME, "path": "eqreader/render-code", "target": "/code"},
                          {"volume": VOLUME, "path": f"eqreader/sets/{name}", "target": "/out", "output": True}],
               "gpu": False, "cpus": CPUS, "min_ram_gb": 16, "retry_on_loss": True,
               "status": ["sh", "-c", "ls /out/train | wc -l"]}
        print(f"{name}: job {gpuq('submit', '-', stdin=json.dumps(job))['id']}")


def pull(prefix, version, renderers):
    for renderer in renderers:
        name = f"{prefix}-{renderer}-{version}"
        print(gpuq("pull", VOLUME, f"eqreader/sets/{name}", str(ROOT / "state/equations" / name), "--overwrite"))


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("command", choices=("submit", "pull"))
    ap.add_argument("prefix", help="the sets' name before the renderer (full: full-pdflatex-v1 ...)")
    ap.add_argument("--version", default="v1")
    ap.add_argument("--count", type=int, default=100_000, help="train equations per renderer")
    ap.add_argument("--renderers", nargs="*", default=RENDERERS)
    ap.add_argument("build_args", nargs="*", help="after --: more equations.py build options (--full)")
    a = ap.parse_args()
    if a.command == "submit":
        submit(a.prefix, a.version, a.count, a.build_args, a.renderers)
    else:
        pull(a.prefix, a.version, a.renderers)


if __name__ == "__main__":
    main()
