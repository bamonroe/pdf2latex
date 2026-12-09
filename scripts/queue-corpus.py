#!/usr/bin/env python3
"""Run the corpus's GPU layout steps (DocLayout-YOLO, the PaddleOCR-VL teacher) as GPU queue jobs (`gpuq`).

A job can't reach state/corpus.sqlite, so `submit` pushes a consistent copy of it to the `pdf2latex-corpus` volume
(db/), the pages still to do split into lists of about --pages-per-job (pages/<tool>-<n>.txt), the code (the
`pdf2latex-code` volume at corpus/) and the PDFs (`pdf2latex-data` at <dir>, e.g. pjm). Each job runs
`corpus.py layout --tool T --pages LIST` on its own copy of the database and exports what its run added
(`corpus.py export`) to results/<tool>-<n>/result.jsonl; `pull` fetches the finished results and imports them
(`corpus.py import`). Jobs run in the dev image (pushed to the registry as IMAGE), alone on a GPU, tagged `personal`.

    python3 scripts/queue-corpus.py submit paddle-vl --dir pjm --pages-per-job 2500
    python3 scripts/queue-corpus.py pull paddle-vl
"""
import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

VOLUME, DATA, CODE_VOLUME = "pdf2latex-corpus", "pdf2latex-data", "pdf2latex-code"
IMAGE = "pickle.bam.net:5000/pdf2latex-dev:2026-12-07"   # scripts/dev.sh build's image, pushed as is
CODE = ["corpus", "layoutbench", "scripts/corpus.py"]
STAGE = ROOT / "state" / "queue" / "corpus"
KINDS = {"paddle-vl": ("scan", "scan-ocr"), "doclayout-yolo": None}   # the kinds each tool reads (corpus.layout_tools)
RUN = """set -e
mkdir -p /w && cp -a /code/. /w/ && mkdir -p /w/data && ln -s /pdfs "/w/data/$2"
cp /db/corpus.sqlite /tmp/corpus.sqlite && export PDF2LATEX_DB=/tmp/corpus.sqlite
cd /w && after=$(python3 scripts/corpus.py last-run)
python3 scripts/corpus.py layout --tool "$1" --pages "/pages/$3.txt" --jobs 8 --retry-failed   # pending() counts failed pages as to do
python3 scripts/corpus.py export --after "$after" /out/result.jsonl
"""


def gpuq(*args, stdin=None):
    r = subprocess.run(["gpuq", *args], capture_output=True, text=True, input=stdin)
    if r.returncode:
        sys.exit(f"gpuq {' '.join(args[:2])}: {r.stdout}{r.stderr}")
    return json.loads(r.stdout) if r.stdout.strip() else None


def corpus(*args):
    """scripts/corpus.py in the dev container (the host's Python lacks its libraries); its output."""
    return subprocess.run([str(ROOT / "scripts" / "dev.sh"), "run", "python3", "scripts/corpus.py", *args],
                          capture_output=True, text=True, check=True, cwd=ROOT).stdout


FORMULA_PAGES = """AND p.kind IN ('digital', 'digital-over-image') AND EXISTS (SELECT 1 FROM regions r
          JOIN runs u ON u.id = r.run_id WHERE u.tool = 'doclayout-yolo' AND r.label = 'isolate_formula'
          AND r.document_id = p.document_id AND r.page = p.page)"""   # born-digital pages DocLayout-YOLO found displays on


def pending(tool, folder, formula_pages=False):
    """[(document, page)] under data/<folder> that the tool hasn't done yet, in order (formula_pages: the
    born-digital pages with a display formula instead of the tool's usual kinds)."""
    only = "AND p.kind IN ({})".format(", ".join(f"'{k}'" for k in KINDS[tool])) if KINDS[tool] else ""
    only = FORMULA_PAGES if formula_pages else only
    rows = corpus("sql", f"""
        SELECT p.document_id, p.page FROM pages p
        WHERE p.document_id IN (SELECT document_id FROM files WHERE path LIKE 'data/{folder}/%' AND missing = 0) {only}
          AND NOT EXISTS (SELECT 1 FROM stages s WHERE s.document_id = p.document_id AND s.page = p.page
                          AND s.stage = 'layout:{tool}' AND s.status IN ('done', 'skipped'))
        ORDER BY p.document_id, p.page""").splitlines()[1:]
    return [tuple(int(v) for v in row.split("\t")) for row in rows if row.strip()]


def check_pushed(folder):
    """Stop if a PDF under data/<folder> didn't reach the volume (gpuq push silently skipped names with commas until gpu_queue a6bd459; now a cheap guard)."""
    have = {f["path"] for f in gpuq("ls", DATA, folder)["files"]}
    local = (ROOT / "data" / folder)
    missing = [str(p.relative_to(local.parent)) for p in local.rglob("*.pdf")
               if str(p.relative_to(local.parent)) not in have]
    if missing:
        sys.exit(f"{len(missing)} PDFs not on {DATA} (push them again): {missing[:5]}")


def stage(tool, folder, per_job, limit=None, formula_pages=False):
    """Push the code, PDFs, a database copy and the page lists; the lists' names."""
    pages = pending(tool, folder, formula_pages)[:limit]
    if not pages:
        sys.exit(f"no {tool} pages left under data/{folder}")
    shutil.rmtree(STAGE, ignore_errors=True)
    for name in CODE:
        src, dst = ROOT / name, STAGE / "code" / name
        dst.parent.mkdir(parents=True, exist_ok=True)
        (shutil.copytree(src, dst, ignore=shutil.ignore_patterns("__pycache__")) if src.is_dir()
         else shutil.copy2(src, dst))
    gpuq("push", str(STAGE / "code"), CODE_VOLUME, "corpus", "--replace")
    gpuq("push", str(ROOT / "data" / folder), DATA, folder)
    check_pushed(folder)
    (STAGE / "db").mkdir(parents=True)
    corpus("backup", str((STAGE / "db" / "corpus.sqlite").relative_to(ROOT)))
    gpuq("push", str(STAGE / "db"), VOLUME, "db", "--replace")
    lists = []
    for n, start in enumerate(range(0, len(pages), per_job)):
        path = STAGE / "pages" / f"{tool}-{n}.txt"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("".join(f"{d} {p}\n" for d, p in pages[start:start + per_job]))
        lists.append(path.stem)
    gpuq("push", str(STAGE / "pages"), VOLUME, "pages")   # not --replace: the other tool's queued jobs still need theirs
    print(f"{len(pages)} {tool} pages in {len(lists)} jobs")
    return lists


def submit(tool, folder, per_job, runner=None, limit=None, formula_pages=False):
    jobs = {}
    for name in stage(tool, folder, per_job, limit, formula_pages):
        job = {"name": f"pdf2latex corpus {name}", "image": IMAGE, "tags": ["personal"],
               "command": ["bash", "-c", RUN, "layout", tool, folder, name],
               "mounts": [{"volume": CODE_VOLUME, "path": "corpus", "target": "/code"},
                          {"volume": DATA, "path": folder, "target": "/pdfs"},
                          {"volume": VOLUME, "path": "db", "target": "/db"},
                          {"volume": VOLUME, "path": "pages", "target": "/pages"},
                          {"volume": VOLUME, "path": f"results/{name}", "target": "/out", "output": True}],
               "retry_on_loss": True, **({"runner": runner} if runner else {})}
        jobs[name] = gpuq("submit", "-", stdin=json.dumps(job))["id"]
        print(f"{name}: job {jobs[name]}")
    (STAGE.parent / f"corpus-{tool}.json").write_text(json.dumps(jobs, indent=1))
    (STAGE.parent / f"corpus-{tool}-imported.json").unlink(missing_ok=True)   # the new jobs reuse the names


def pull(tool):
    """Import every finished job's results not imported yet (noted in state/queue/corpus-<tool>.json)."""
    record = STAGE.parent / f"corpus-{tool}.json"
    jobs = json.loads(record.read_text())
    imported = STAGE.parent / f"corpus-{tool}-imported.json"
    done = set(json.loads(imported.read_text())) if imported.exists() else set()
    for name, job in jobs.items():
        if name in done or gpuq("show", job)["state"] != "completed":
            continue
        local = ROOT / "state" / "tmp" / f"{name}.jsonl"
        gpuq("pull", VOLUME, f"results/{name}/result.jsonl", str(local), "--overwrite")
        print(name, corpus("import", str(local.relative_to(ROOT))).strip())
        local.unlink()
        done.add(name)
        imported.write_text(json.dumps(sorted(done)))
    print(f"{len(done)} of {len(jobs)} {tool} jobs imported")


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("command", choices=("submit", "pull"))
    ap.add_argument("tool", choices=sorted(KINDS))
    ap.add_argument("--dir", default="pjm", help="the PDFs' folder under data/")
    ap.add_argument("--pages-per-job", type=int, default=1200, help="2,500 is about an hour for paddle-vl (1.4 s a page)")
    ap.add_argument("--runner", help="pin the jobs to one runner (pickle or potato)")
    ap.add_argument("--limit", type=int, help="only the first N pages (a trial)")
    ap.add_argument("--digital-formula-pages", action="store_true",
                    help="the born-digital pages DocLayout-YOLO found a display formula on (for paddle-vl's readings)")
    a = ap.parse_args()
    if a.command == "submit":
        submit(a.tool, a.dir, a.pages_per_job, a.runner, a.limit, a.digital_formula_pages)
    else:
        pull(a.tool)


if __name__ == "__main__":
    main()
