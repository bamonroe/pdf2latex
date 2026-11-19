"""Run a layout detector over every classified page and store its regions. Resumable page by page.

Pages are rendered in small chunks by a pool of pdftoppm processes while one long-lived detector process
works through them, so the GPU stays busy and only a bounded number of rendered pages sit on disk.
Scanned pages go first, since born-digital pages already have exact text boxes from pdftotext.
Boxes are in 0-1000 units of the page as displayed (after /Rotate), with the origin at the top left.
"""
import json
import shutil
import subprocess
import tempfile
import time
from collections import deque
from multiprocessing import Pool
from pathlib import Path

from corpus.db import ROOT
from corpus.stages import finish_run, set_stage, start_run

DPI = 150    # boxes match 300 dpi renders within 1 unit; the detector resizes to 1024 px anyway
CHUNK = 8    # pages rendered per task
SCANNED = ("scan", "scan-ocr")


def pending(con, stage, retry_failed=False):
    """[(document, path, page)] for classified pages without a finished stage row, scanned pages first."""
    skip = ("done", "skipped") if retry_failed else ("done", "skipped", "failed")
    marks = ",".join("?" * len(skip))
    return con.execute(f"""
        SELECT p.document_id AS doc, f.path, p.page FROM pages p
        JOIN (SELECT document_id, MIN(path) AS path FROM files WHERE missing = 0 GROUP BY document_id) f
          ON f.document_id = p.document_id
        WHERE NOT EXISTS (SELECT 1 FROM stages s WHERE s.document_id = p.document_id AND s.page = p.page
                          AND s.stage = ? AND s.status IN ({marks}))
        ORDER BY p.kind NOT IN {SCANNED!r}, p.document_id, p.page
    """, (stage, *skip)).fetchall()


def chunks(rows, size=CHUNK):
    """Group pending pages into (document, path, [pages]) tasks of at most size pages from one document."""
    out = []
    for r in rows:
        if out and out[-1][0] == r["doc"] and len(out[-1][2]) < size:
            out[-1][2].append(r["page"])
        else:
            out.append((r["doc"], r["path"], [r["page"]]))
    return out


def render(task, workdir, dpi=DPI):
    """(task, {page: image}, error) with each page rendered to a grayscale PGM in its own directory."""
    doc, path, pages = task
    out = Path(tempfile.mkdtemp(dir=workdir))
    images, errors = {}, []
    for page in pages:
        prefix = out / f"p{page}"
        r = subprocess.run(["pdftoppm", "-q", "-f", str(page), "-l", str(page), "-r", str(dpi), "-gray",
                            "-singlefile", str(ROOT / path), str(prefix)], capture_output=True, timeout=300)
        image = prefix.with_suffix(".pgm")
        if r.returncode == 0 and image.exists():
            images[page] = str(image)
        else:
            errors.append(f"page {page}: pdftoppm exit {r.returncode} {r.stderr.decode(errors='replace')[:200]}")
    return task, images, "; ".join(errors) or None


def render_task(args):
    try:
        return render(*args)
    except Exception as e:
        return args[0], {}, f"{type(e).__name__}: {e}"


class Worker:
    """A detector process fed image paths on stdin, answering one JSON line each (see doclayout_yolo_worker)."""

    def __init__(self, cmd):
        self.cmd = cmd
        self.proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, bufsize=1)
        self.header = self.read()

    def read(self):
        while True:
            line = self.proc.stdout.readline()
            if not line:
                raise RuntimeError(f"detector exited ({self.proc.poll()})")
            if line.startswith("{"):
                return json.loads(line)

    def detect(self, images):
        for image in images:
            self.proc.stdin.write(image + "\n")
        self.proc.stdin.flush()
        return [self.read() for _ in images]

    def restart(self):
        self.close()
        self.__init__(self.cmd)

    def close(self):
        if self.proc.poll() is None:
            self.proc.stdin.close()
            try:
                self.proc.wait(timeout=60)
            except subprocess.TimeoutExpired:
                self.proc.kill()


def store_page(con, doc, page, stage, record, run_id):
    """Replace this stage's regions for one page with the detector's answer. Call inside a transaction."""
    if "error" in record:
        set_stage(con, doc, stage, "failed", page=page, run_id=run_id, error=record["error"])
        return
    con.execute("DELETE FROM regions WHERE document_id = ? AND page = ? AND run_id IN "
                "(SELECT id FROM runs WHERE stage = ?)", (doc, page, stage))
    con.executemany("INSERT INTO regions (run_id, document_id, page, label, conf, x0, y0, x1, y1) "
                    "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                    [(run_id, doc, page, r["label"], r["conf"], *(round(v, 2) for v in r["box"]))
                     for r in record["regions"]])
    set_stage(con, doc, stage, "done", page=page, run_id=run_id)


def close_document(con, doc, stage, run_id):
    """Mark the document-level stage done once every page is, failed if any page failed."""
    left = con.execute("""
        SELECT COUNT(*) AS n, SUM(s.status = 'failed') AS failed FROM pages p
        LEFT JOIN stages s ON s.document_id = p.document_id AND s.page = p.page AND s.stage = ?
        WHERE p.document_id = ? AND COALESCE(s.status, '') NOT IN ('done', 'skipped')""", (stage, doc)).fetchone()
    if not left["n"]:
        set_stage(con, doc, stage, "done", run_id=run_id)
    elif left["failed"]:
        set_stage(con, doc, stage, "failed", run_id=run_id, error=f"{left['failed']} pages failed")


def process(con, worker, stage, run_id, task, images, error):
    """Detect and store one rendered chunk."""
    doc, _, pages = task
    with con:
        for page in pages:
            set_stage(con, doc, stage, "running", page=page, run_id=run_id)
    try:
        records = dict(zip(images, worker.detect(list(images.values())))) if images else {}
    except RuntimeError as e:  # the detector died on this chunk: record it and carry on with a fresh one
        records, error = {}, str(e)
        worker.restart()
    with con:
        for page in pages:
            store_page(con, doc, page, stage, records.get(page) or {"error": error or "not rendered"}, run_id)
        close_document(con, doc, stage, run_id)
    return sum(1 for r in records.values() if "error" not in r)


def run(con, tool, cmd, config, jobs=8, limit=None, retry_failed=False, progress=None):
    """Run cmd (a stdin-fed worker) over pending pages as stage layout:<tool>; returns pages stored."""
    stage = f"layout:{tool}"
    tasks = chunks(pending(con, stage, retry_failed)[:limit])
    if not tasks:
        return 0
    worker = Worker(cmd)
    run_id = start_run(con, stage, tool, version=worker.header.get("version"), config=config)
    workdir = tempfile.mkdtemp(prefix="layout-")
    total, done, start, status = sum(len(t[2]) for t in tasks), 0, time.monotonic(), "interrupted"
    try:
        with Pool(jobs) as pool:
            queue = deque()
            for task in tasks:
                queue.append(pool.apply_async(render_task, ((task, workdir),)))
                if len(queue) > jobs * 3:
                    done += finish_chunk(con, worker, stage, run_id, queue.popleft().get())
                    progress and progress(done, total, time.monotonic() - start)
            while queue:
                done += finish_chunk(con, worker, stage, run_id, queue.popleft().get())
                progress and progress(done, total, time.monotonic() - start)
        status = "done"
    finally:
        worker.close()
        shutil.rmtree(workdir, ignore_errors=True)
        finish_run(con, run_id, status)
    return done


def finish_chunk(con, worker, stage, run_id, rendered):
    task, images, error = rendered
    try:
        return process(con, worker, stage, run_id, task, images, error)
    finally:
        for image in images.values():
            shutil.rmtree(Path(image).parent, ignore_errors=True)


def doclayout_yolo(con, device="cuda", conf=0.2, jobs=8, limit=None, retry_failed=False, progress=None):
    from layoutbench.tools import doclayout
    cmd = [doclayout.PYTHON, str(doclayout.WORKER), "--device", device, "--conf", str(conf), "--threads", "4", "-"]
    config = {"dpi": DPI, "gray": True, "conf": conf, "imgsz": 1024, "device": device,
              "weights": "juliozhao/DocLayout-YOLO-DocStructBench@8c3299a30b8ff29a1503c4431b035b93220f7b11"}
    return run(con, "doclayout-yolo", cmd, config, jobs, limit, retry_failed, progress)
