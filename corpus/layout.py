"""Run a layout tool over every classified page and store its regions. Resumable page by page.

A pool of processes prepares chunks of pages (renders them, or runs a CPU tool on them outright) while
the parent stores results; a GPU detector runs as one long-lived process fed the rendered images, so it
stays busy while only a bounded number of rendered pages sit on disk. Scanned pages go first, since
born-digital pages already have exact text boxes from pdftotext. Boxes are in 0-1000 units of the page
as displayed (after /Rotate), with the origin at the top left. The tools are in corpus.layout_tools.
"""
import json
import shutil
import subprocess
import tempfile
import time
from collections import deque
from multiprocessing import Pool
from pathlib import Path

from corpus.layout_tools import SCANNED, TOOLS
from corpus.stages import finish_run, set_stage, start_run


def pending(con, stage, retry_failed=False, kinds=None):
    """[(document, path, page)] for classified pages without a finished stage row, scanned pages first."""
    skip = ("done", "skipped") if retry_failed else ("done", "skipped", "failed")
    marks = ",".join("?" * len(skip))
    only = f"AND p.kind IN ({','.join('?' * len(kinds))})" if kinds else ""
    return con.execute(f"""
        SELECT p.document_id AS doc, f.path, p.page FROM pages p
        JOIN (SELECT document_id, MIN(path) AS path FROM files WHERE missing = 0 GROUP BY document_id) f
          ON f.document_id = p.document_id
        WHERE NOT EXISTS (SELECT 1 FROM stages s WHERE s.document_id = p.document_id AND s.page = p.page
                          AND s.stage = ? AND s.status IN ({marks})) {only}
        ORDER BY p.kind NOT IN {SCANNED!r}, p.document_id, p.page
    """, (stage, *skip, *(kinds or ()))).fetchall()


def chunks(rows, size=8):
    """Group pending pages into (document, path, [pages]) tasks of at most size pages from one document."""
    out = []
    for r in rows:
        if out and out[-1][0] == r["doc"] and len(out[-1][2]) < size:
            out[-1][2].append(r["page"])
        else:
            out.append((r["doc"], r["path"], [r["page"]]))
    return out


def prepare_task(args):
    """(task, {page: item}, error) in a pool process; never raises."""
    prepare, task, workdir = args
    try:
        return (task, *prepare(task[1], task[2], workdir))
    except Exception as e:
        return task, {}, f"{type(e).__name__}: {e}"[:300]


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


def close_document(con, doc, stage, run_id, kinds=None):
    """Mark the document-level stage done once every page the tool applies to is, failed if any failed."""
    only = f"AND p.kind IN ({','.join('?' * len(kinds))})" if kinds else ""
    left = con.execute(f"""
        SELECT COUNT(*) AS n, SUM(s.status = 'failed') AS failed FROM pages p
        LEFT JOIN stages s ON s.document_id = p.document_id AND s.page = p.page AND s.stage = ?
        WHERE p.document_id = ? AND COALESCE(s.status, '') NOT IN ('done', 'skipped') {only}""",
                       (stage, doc, *(kinds or ()))).fetchone()
    if not left["n"]:
        set_stage(con, doc, stage, "done", run_id=run_id)
    elif left["failed"]:
        set_stage(con, doc, stage, "failed", run_id=run_id, error=f"{left['failed']} pages failed")


def process(con, worker, stage, run_id, task, items, error, kinds=None):
    """Store one prepared chunk, first sending its images to the worker if the tool has one."""
    doc, _, pages = task
    records = items
    if worker:
        with con:
            for page in pages:
                set_stage(con, doc, stage, "running", page=page, run_id=run_id)
        try:
            records = dict(zip(items, worker.detect(list(items.values())))) if items else {}
        except RuntimeError as e:  # the detector died on this chunk: record it and carry on with a fresh one
            records, error = {}, str(e)
            worker.restart()
    with con:
        for page in pages:
            store_page(con, doc, page, stage, records.get(page) or {"error": error or "not prepared"}, run_id)
        close_document(con, doc, stage, run_id, kinds)
    return sum(1 for r in records.values() if "error" not in r)


def run(con, tool, jobs=8, limit=None, retry_failed=False, progress=None):
    """Run a corpus.layout_tools.Tool over pending pages as stage layout:<name>; returns pages stored."""
    stage = f"layout:{tool.name}"
    tasks = chunks(pending(con, stage, retry_failed, tool.kinds)[:limit], tool.chunk)
    if not tasks:
        return 0
    worker = Worker(tool.worker) if tool.worker else None
    version = worker.header.get("version") if worker else tool.version
    run_id = start_run(con, stage, tool.name, version=version, config=tool.config)
    workdir = tempfile.mkdtemp(prefix="layout-")
    total, done, start, status = sum(len(t[2]) for t in tasks), 0, time.monotonic(), "interrupted"
    try:
        with Pool(jobs) as pool:
            queue = deque()
            for task in tasks:
                queue.append(pool.apply_async(prepare_task, ((tool.prepare, task, workdir),)))
                if len(queue) > jobs * 3:
                    done += finish_chunk(con, worker, stage, run_id, queue.popleft().get(), tool.kinds)
                    progress and progress(done, total, time.monotonic() - start)
            while queue:
                done += finish_chunk(con, worker, stage, run_id, queue.popleft().get(), tool.kinds)
                progress and progress(done, total, time.monotonic() - start)
        status = "done"
    finally:
        worker and worker.close()
        shutil.rmtree(workdir, ignore_errors=True)
        finish_run(con, run_id, status)
    return done


def finish_chunk(con, worker, stage, run_id, prepared, kinds=None):
    task, items, error = prepared
    try:
        return process(con, worker, stage, run_id, task, items, error, kinds)
    finally:
        if worker:  # the items were images rendered for the worker
            for image in items.values():
                shutil.rmtree(Path(image).parent, ignore_errors=True)


def layout(con, tool="doclayout-yolo", device="cuda", **kw):
    """Run the named tool (see corpus.layout_tools.TOOLS)."""
    make = TOOLS[tool]
    return run(con, make(device) if tool == "doclayout-yolo" else make(), **kw)
