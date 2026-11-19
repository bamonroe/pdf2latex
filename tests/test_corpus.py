"""Corpus database: file-name parsing, DOI matching, schema and stage bookkeeping."""
from corpus import db, names
from corpus.metadata import find_doi
from corpus.stages import set_stage, start_run, todo


def test_parse_standard_name():
    assert names.parse("1983 - Cox, Smith & Walker = A Test that Discriminates.pdf") == {
        "year": 1983, "authors": "Cox, Smith & Walker", "title": "A Test that Discriminates", "note": None}


def test_parse_notes_and_working_paper_prefix():
    n = names.parse("WP - 2002 - Castillo & Carter = Altruism (Someone's conflicted copy).pdf")
    assert (n["year"], n["title"], n["note"]) == (2002, "Altruism", "WP; Someone's conflicted copy")
    assert names.parse("2014 - Schotter & Trevino = Belief elicitation (Case Conflict).pdf")["note"] == "Case Conflict"


def test_parse_other_names_and_split_authors():
    assert names.parse("csquotes.pdf") == {}
    assert names.split_authors("Andersen, Harrison, Hole & Rutstrom") == ["Andersen", "Harrison", "Hole", "Rutstrom"]
    assert names.split_authors("Hoffman, Radul and Sountsov") == ["Hoffman", "Radul", "Sountsov"]


def test_find_doi():
    assert find_doi("see https://doi.org/10.1007/s00180-019-00878-y.") == "10.1007/s00180-019-00878-y"
    assert find_doi("To cite: doi:10.1080/1350178X.2014.972140, p. 3") == "10.1080/1350178X.2014.972140"
    assert find_doi("no identifier here") is None


def test_schema_migrates_once_and_tracks_stages(tmp_path):
    path = tmp_path / "c.sqlite"
    con = db.connect(path)
    assert con.execute("PRAGMA user_version").fetchone()[0] == len(db.MIGRATIONS)
    db.connect(path)  # reopening does not re-run migrations
    with con:
        con.execute("INSERT INTO documents (sha256, size) VALUES ('ab', 1)")
        con.execute("INSERT INTO files (path, document_id, size, mtime) VALUES ('data/a.pdf', 1, 1, 0)")
    assert [r["id"] for r in todo(con, "classify")] == [1]
    run = start_run(con, "classify", "test")
    with con:
        set_stage(con, 1, "classify", "running", run_id=run)
        set_stage(con, 1, "classify", "failed", error="boom")
    row = con.execute("SELECT * FROM stages").fetchone()
    assert (row["status"], row["attempts"], row["run_id"], row["error"]) == ("failed", 1, run, "boom")
    assert todo(con, "classify") == [] and len(todo(con, "classify", retry_failed=True)) == 1
    with con:
        set_stage(con, 1, "classify", "done")
    assert todo(con, "classify", retry_failed=True) == []


def test_backup_copies_rows(tmp_path):
    con = db.connect(tmp_path / "c.sqlite")
    with con:
        con.execute("INSERT INTO documents (sha256, size) VALUES ('ab', 1)")
    db.backup(con, tmp_path / "copy.sqlite")
    assert db.connect(tmp_path / "copy.sqlite").execute("SELECT COUNT(*) FROM documents").fetchone()[0] == 1
