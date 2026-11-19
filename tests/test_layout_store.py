"""Corpus layout runs: pending pages, chunking, and storing a detector's answer per page and document."""
from corpus import db, layout
from corpus.stages import start_run

STAGE = "layout:fake"


class FakeWorker:
    def __init__(self, answers):
        self.answers = answers

    def detect(self, images):
        return [self.answers.pop(0) for _ in images]


def corpus(tmp_path, kinds):
    con = db.connect(tmp_path / "c.sqlite")
    with con:
        for doc, page_kinds in kinds.items():
            con.execute("INSERT INTO documents (id, sha256, size) VALUES (?, ?, 1)", (doc, f"h{doc}"))
            con.execute("INSERT INTO files (path, document_id, size, mtime) VALUES (?, ?, 1, 0)", (f"d{doc}.pdf", doc))
            con.executemany("INSERT INTO pages (document_id, page, kind) VALUES (?, ?, ?)",
                            [(doc, n, k) for n, k in enumerate(page_kinds, 1)])
    return con


def test_pending_puts_scanned_pages_first_and_chunks_by_document(tmp_path):
    con = corpus(tmp_path, {1: ["digital", "digital"], 2: ["scan", "scan", "scan"]})
    rows = layout.pending(con, STAGE)
    assert [(r["doc"], r["page"]) for r in rows] == [(2, 1), (2, 2), (2, 3), (1, 1), (1, 2)]
    assert layout.chunks(rows, size=2) == [(2, "d2.pdf", [1, 2]), (2, "d2.pdf", [3]), (1, "d1.pdf", [1, 2])]


def test_process_stores_regions_and_closes_the_document(tmp_path):
    con = corpus(tmp_path, {1: ["digital", "digital"]})
    run = start_run(con, STAGE, "fake")
    box = {"label": "plain text", "conf": 0.9, "box": [1, 2, 3, 4]}
    worker = FakeWorker([{"regions": [box, box]}, {"regions": [box]}])
    assert layout.process(con, worker, STAGE, run, (1, "d1.pdf", [1, 2]), {1: "a.pgm", 2: "b.pgm"}, None) == 2
    assert con.execute("SELECT COUNT(*) FROM regions").fetchone()[0] == 3
    assert con.execute("SELECT status FROM stages WHERE page = 0").fetchone()[0] == "done"
    assert layout.pending(con, STAGE) == []
    # a rerun of a page replaces its regions rather than adding to them
    with con:
        layout.store_page(con, 1, 1, STAGE, {"regions": [box]}, start_run(con, STAGE, "fake"))
    assert con.execute("SELECT COUNT(*) FROM regions WHERE page = 1").fetchone()[0] == 1


def test_unrendered_and_failed_pages_fail_the_document(tmp_path):
    con = corpus(tmp_path, {1: ["scan", "scan"]})
    run = start_run(con, STAGE, "fake")
    worker = FakeWorker([{"image": "a.pgm", "error": "OSError: truncated"}])
    layout.process(con, worker, STAGE, run, (1, "d1.pdf", [1, 2]), {1: "a.pgm"}, "page 2: pdftoppm exit 1")
    stages = dict(con.execute("SELECT page, error FROM stages WHERE status = 'failed'").fetchall())
    assert stages == {0: "2 pages failed", 1: "OSError: truncated", 2: "page 2: pdftoppm exit 1"}
    assert layout.pending(con, STAGE) == []
    assert len(layout.pending(con, STAGE, retry_failed=True)) == 2


def test_cpu_tools_store_records_without_a_worker(tmp_path):
    con = corpus(tmp_path, {1: ["digital"]})
    run = start_run(con, STAGE, "fake")
    box = {"label": "line", "conf": None, "box": [1, 2, 3, 4]}
    assert layout.process(con, None, STAGE, run, (1, "d1.pdf", [1]), {1: {"regions": [box]}}, None) == 1
    assert tuple(con.execute("SELECT label, conf FROM regions").fetchone()) == ("line", None)


def test_a_document_is_done_when_the_pages_the_tool_applies_to_are(tmp_path):
    con = corpus(tmp_path, {1: ["digital", "scan"]})
    run = start_run(con, STAGE, "fake")
    box = {"label": "line", "conf": None, "box": [1, 2, 3, 4]}
    layout.process(con, None, STAGE, run, (1, "d1.pdf", [1]), {1: {"regions": [box]}}, None, kinds=("digital",))
    assert con.execute("SELECT status FROM stages WHERE page = 0").fetchone()[0] == "done"


def test_parsed_blocks_are_stored_in_reading_order_with_their_content(tmp_path):
    con = corpus(tmp_path, {1: ["scan"]})
    run = start_run(con, STAGE, "fake")
    record = {"regions": [{"label": "text", "conf": 0.9, "box": [0, 0, 9, 9]}],
              "blocks": [{"label": "paragraph_title", "box": [1, 2, 3, 4], "content": "Results"},
                         {"label": "display_formula", "box": [5, 6, 7, 8], "content": "$$x^{2}$$"}]}
    with con:
        layout.store_page(con, 1, 1, STAGE, record, run)
    rows = con.execute("SELECT label, conf, reading_order, x0, extra FROM regions ORDER BY reading_order").fetchall()
    assert [tuple(r) for r in rows] == [("paragraph_title", None, 0, 1, '{"content": "Results"}'),
                                        ("display_formula", None, 1, 5, '{"content": "$$x^{2}$$"}')]


def test_a_stop_time_in_the_past_starts_nothing(tmp_path):
    from corpus.layout_tools import Tool
    con = corpus(tmp_path, {1: ["scan"]})
    tool = Tool("fake", lambda path, pages, workdir: ({}, None), {}, version="1")
    assert layout.run(con, tool, jobs=1, until=1.0) == 0
    assert con.execute("SELECT status FROM runs").fetchone()[0] == "stopped"
    assert len(layout.pending(con, "layout:fake")) == 1
