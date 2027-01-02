#!/usr/bin/env python3
"""Reflow a whole scanned corpus paper into one LaTeX document (scripts/typeset.py reflow) as a CPU job on the queue.

    python3 scripts/queue-reflow.py submit "data/1995 - Andreoni = ....pdf" 1-14 --name andreoni-1995
    python3 scripts/queue-reflow.py pull andreoni-1995          # to scratch/reflow/andreoni-1995

Run on the host. The PDF, the reader models and the paper's own rows of the corpus database (the job needs its layout
regions and the teacher's readings) go to the volume pdf2latex-reflow at in/NAME with the committed code; the job runs
in the dev image, and its document, cuts and log come back from out/NAME. `--` passes other options to reflow
(default: --scanned --equations --teacher).
"""
import argparse
import json
import shutil
import sqlite3
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
VOLUME = "pdf2latex-reflow"
IMAGE = "pickle.bam.net:5000/pdf2latex-dev:2026-12-07"      # as scripts/queue-corpus.py's
LINE_OCR = "run1"                                           # typeset.scanned's line recognizer
MODELS = ["eqreader/run21/last.pt", "eqreader/run23/last.pt"]   # typeset's default equation readers
OPTIONS = ["--scanned", "--equations", "--teacher"]
SIZE = {"gpu": False, "cpus": 8, "min_ram_gb": 10}
REFLOW = """set -eo pipefail
mkdir -p /w && cp -a /in/code/. /w/ && cp -a /in/data /in/state /w/
cd /w && export PDF2LATEX_DB=/w/state/corpus.sqlite TYPESET_READINGS=/out/readings
python3 scripts/typeset.py reflow "$@" --out /out 2>&1 | tee /out/reflow.log
test -s /out/document.pdf
"""


def gpuq(*args, stdin=None):
    r = subprocess.run(["gpuq", *args], capture_output=True, text=True, input=stdin)
    if r.returncode:
        sys.exit(f"gpuq {' '.join(args[:2])}: {r.stdout}{r.stderr}")
    return json.loads(r.stdout) if r.stdout.strip() else None


def extract(source, pdf, target):
    """A corpus database at target holding only the paper at pdf (its path in the corpus), and every run."""
    con = sqlite3.connect(target)
    con.execute("ATTACH ? AS whole", (str(source),))
    row = con.execute("SELECT document_id FROM whole.files WHERE path = ?", (pdf,)).fetchone()
    if not row:
        sys.exit(f"{pdf} is not in the corpus")
    made = con.execute("SELECT type, name, sql FROM whole.sqlite_master WHERE sql IS NOT NULL "
                       "AND name NOT LIKE 'sqlite_%' ORDER BY type != 'table'").fetchall()
    for kind, name, sql in made:
        con.execute(sql)
        if kind != "table":
            continue
        columns = {c[1] for c in con.execute(f"PRAGMA whole.table_info({name})")}
        if name == "runs":
            con.execute("INSERT INTO main.runs SELECT * FROM whole.runs")
        elif name == "documents" or "document_id" in columns:
            key = "id" if name == "documents" else "document_id"
            con.execute(f"INSERT INTO main.{name} SELECT * FROM whole.{name} WHERE {key} = ?", row)
    version = con.execute("PRAGMA whole.user_version").fetchone()[0]     # corpus/db.py migrates by it
    con.execute(f"PRAGMA main.user_version = {version}")
    con.commit()
    con.close()


def stage(pdf, folder, line_ocr):
    """Everything the job reads, in folder: the committed code, the PDF, its database and the models."""
    (folder / "code").mkdir()
    archive = subprocess.run(["git", "archive", "HEAD"], cwd=ROOT, capture_output=True, check=True).stdout
    subprocess.run(["tar", "-x", "-C", str(folder / "code")], input=archive, check=True)
    for path in [pdf, *(f"state/models/{m}" for m in [f"lineocr/{line_ocr}/best.pt", *MODELS])]:
        (folder / path).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / path, folder / path)
    extract(ROOT / "state/corpus.sqlite", pdf, folder / "state/corpus.sqlite")


def job(name, pdf, pages, options, runner=None, line_ocr=LINE_OCR):
    return {"name": f"pdf2latex reflow {name}", "image": IMAGE, "tags": ["personal"], "retry_on_loss": True, **SIZE,
            **({"runner": runner} if runner else {}),
            "env": {"TYPESET_LINE_OCR": f"state/models/lineocr/{line_ocr}/best.pt"},
            "command": ["bash", "-c", REFLOW, "reflow", pdf, pages, *options],
            "mounts": [{"volume": VOLUME, "path": f"in/{name}", "target": "/in"},
                       {"volume": VOLUME, "path": f"out/{name}", "target": "/out", "output": True}]}


def main(argv):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = p.add_subparsers(dest="command", required=True)
    s = sub.add_parser("submit")
    s.add_argument("pdf", help="a corpus PDF, relative to the repository")
    s.add_argument("pages", help="1-based, comma-separated, with ranges: 1-14")
    s.add_argument("--name", required=True)
    s.add_argument("--runner", default="pickle", help="default pickle, which has the 31 GB dev image; any: whichever is free")
    s.add_argument("--line-ocr", default=LINE_OCR, help="the line recognizer's run (default %(default)s)")
    s.add_argument("options", nargs="*", help="reflow's options, after --")
    g = sub.add_parser("pull")
    g.add_argument("name")
    a = p.parse_args(argv)
    if a.command == "pull":
        print(gpuq("pull", VOLUME, f"out/{a.name}", str(ROOT / "scratch/reflow" / a.name), "--overwrite"))
        return
    with tempfile.TemporaryDirectory(dir=ROOT / "state/queue") as tmp:
        stage(a.pdf, Path(tmp), a.line_ocr)
        gpuq("push", tmp, VOLUME, f"in/{a.name}", "--replace")
    runner = None if a.runner == "any" else a.runner
    print("job", gpuq("submit", "-", stdin=json.dumps(job(a.name, a.pdf, a.pages, a.options or OPTIONS, runner, a.line_ocr)))["id"])


if __name__ == "__main__":
    main(sys.argv[1:])
