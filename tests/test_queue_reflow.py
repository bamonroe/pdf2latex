"""scripts/queue-reflow.py: the job's slice of the corpus database."""
import importlib.util
import sqlite3
from pathlib import Path

import pytest

spec = importlib.util.spec_from_file_location("queue_reflow", Path(__file__).parents[1] / "scripts" / "queue-reflow.py")
queue_reflow = importlib.util.module_from_spec(spec)
spec.loader.exec_module(queue_reflow)


@pytest.fixture
def corpus(tmp_path):
    con = sqlite3.connect(tmp_path / "corpus.sqlite")
    con.executescript("""
        CREATE TABLE documents (id INTEGER PRIMARY KEY, pages INTEGER);
        CREATE TABLE files (path TEXT, document_id INTEGER);
        CREATE TABLE runs (id INTEGER PRIMARY KEY, stage TEXT);
        CREATE TABLE regions (id INTEGER PRIMARY KEY, run_id INTEGER, document_id INTEGER);
        CREATE INDEX regions_page ON regions(document_id);
        CREATE VIEW summary AS SELECT id FROM documents;
        INSERT INTO documents VALUES (1, 3), (2, 5);
        INSERT INTO files VALUES ('data/a.pdf', 1), ('data/b.pdf', 2);
        INSERT INTO runs VALUES (7, 'layout'), (8, 'layout');
        INSERT INTO regions VALUES (1, 7, 1), (2, 7, 2), (3, 8, 2);
        PRAGMA user_version = 4;
    """)
    con.close()
    return tmp_path / "corpus.sqlite"


def test_extract_keeps_one_paper_and_every_run(corpus, tmp_path):
    queue_reflow.extract(corpus, "data/b.pdf", tmp_path / "one.sqlite")
    con = sqlite3.connect(tmp_path / "one.sqlite")
    assert con.execute("SELECT id FROM summary").fetchall() == [(2,)]
    assert con.execute("SELECT path FROM files").fetchall() == [("data/b.pdf",)]
    assert con.execute("SELECT id FROM regions").fetchall() == [(2,), (3,)]
    assert con.execute("SELECT count(*) FROM runs").fetchone() == (2,)
    assert con.execute("PRAGMA user_version").fetchone() == (4,)     # or corpus.db would make the tables again


def test_extract_refuses_a_paper_outside_the_corpus(corpus, tmp_path):
    with pytest.raises(SystemExit):
        queue_reflow.extract(corpus, "data/c.pdf", tmp_path / "one.sqlite")


def test_a_job_reads_with_the_line_recognizer_it_was_given():
    assert queue_reflow.job("a", "data/a.pdf", "1", [])["env"] == {"TYPESET_LINE_OCR": "state/models/lineocr/run1/best.pt"}
    assert "run2" in queue_reflow.job("a", "data/a.pdf", "1", [], line_ocr="run2")["env"]["TYPESET_LINE_OCR"]
