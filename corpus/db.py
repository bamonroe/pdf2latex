"""SQLite store for the corpus: schema, migrations and connection.

A document is a distinct PDF byte stream (SHA-256); a file is a path where one was found, so duplicate
copies share a document. Metadata is kept per source so conflicting values are preserved. Processing
state is one row per (document, page, stage), with page 0 meaning the whole document.
"""
import os
import sqlite3
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_PATH = ROOT / "state" / "corpus.sqlite"
STATUSES = ("pending", "running", "done", "failed", "skipped")

MIGRATIONS = [
    # 1: initial schema
    f"""
    CREATE TABLE documents (
        id          INTEGER PRIMARY KEY,
        sha256      TEXT NOT NULL UNIQUE,
        size        INTEGER NOT NULL,
        pages       INTEGER,
        encrypted   INTEGER,
        kind        TEXT,               -- digital | scanned | mixed | error (from classify)
        first_seen  TEXT NOT NULL DEFAULT (datetime('now')),
        updated     TEXT NOT NULL DEFAULT (datetime('now'))
    );
    CREATE TABLE files (
        path         TEXT PRIMARY KEY,  -- relative to the repository root
        document_id  INTEGER NOT NULL REFERENCES documents(id),
        size         INTEGER NOT NULL,
        mtime        REAL NOT NULL,
        name_year    INTEGER,
        name_authors TEXT,
        name_title   TEXT,
        name_note    TEXT,              -- e.g. "conflicted copy", "WP"
        missing      INTEGER NOT NULL DEFAULT 0,
        seen         TEXT NOT NULL DEFAULT (datetime('now'))
    );
    CREATE INDEX files_document ON files(document_id);
    CREATE TABLE metadata (
        document_id INTEGER NOT NULL REFERENCES documents(id),
        source      TEXT NOT NULL,      -- pdfinfo | xmp | text
        key         TEXT NOT NULL,
        value       TEXT NOT NULL,
        PRIMARY KEY (document_id, source, key)
    );
    CREATE TABLE pages (
        document_id    INTEGER NOT NULL REFERENCES documents(id),
        page           INTEGER NOT NULL,
        width_pt       REAL,
        height_pt      REAL,
        rotation       INTEGER,
        kind           TEXT,            -- digital | scan | scan-ocr | no-text | digital-over-image
        image_cover    REAL,
        words          INTEGER,
        text_visible   REAL,
        invisible_text INTEGER,
        fonts_embedded INTEGER,
        fonts          TEXT,            -- JSON list
        PRIMARY KEY (document_id, page)
    );
    CREATE TABLE runs (
        id        INTEGER PRIMARY KEY,
        stage     TEXT NOT NULL,
        tool      TEXT NOT NULL,
        version   TEXT,
        config    TEXT,                 -- JSON
        started   TEXT NOT NULL DEFAULT (datetime('now')),
        finished  TEXT,
        status    TEXT NOT NULL DEFAULT 'running'
    );
    CREATE TABLE stages (
        document_id INTEGER NOT NULL REFERENCES documents(id),
        page        INTEGER NOT NULL DEFAULT 0,
        stage       TEXT NOT NULL,      -- ingest | classify | layout:<tool> | ...
        status      TEXT NOT NULL CHECK (status IN {STATUSES!r}),
        run_id      INTEGER REFERENCES runs(id),
        attempts    INTEGER NOT NULL DEFAULT 0,
        error       TEXT,
        updated     TEXT NOT NULL DEFAULT (datetime('now')),
        PRIMARY KEY (document_id, page, stage)
    );
    CREATE INDEX stages_by_status ON stages(stage, status);
    CREATE TABLE regions (
        id            INTEGER PRIMARY KEY,
        run_id        INTEGER NOT NULL REFERENCES runs(id),
        document_id   INTEGER NOT NULL REFERENCES documents(id),
        page          INTEGER NOT NULL,
        label         TEXT NOT NULL,
        conf          REAL,
        reading_order INTEGER,
        x0 REAL NOT NULL, y0 REAL NOT NULL, x1 REAL NOT NULL, y1 REAL NOT NULL,  -- 0-1000, top-left origin
        extra         TEXT              -- JSON
    );
    CREATE INDEX regions_page ON regions(document_id, page);
    -- Best-known facts per document: the file name first, then XMP, then the PDF info dictionary.
    CREATE VIEW document_summary AS
    SELECT d.id, d.sha256, d.size, d.pages, d.kind,
        COALESCE((SELECT f.name_title FROM files f WHERE f.document_id = d.id AND f.name_title IS NOT NULL
                  ORDER BY f.missing, f.path LIMIT 1),
                 (SELECT value FROM metadata WHERE document_id = d.id AND source = 'xmp' AND key = 'title'),
                 (SELECT value FROM metadata WHERE document_id = d.id AND source = 'pdfinfo' AND key = 'title'))
            AS title,
        COALESCE((SELECT f.name_authors FROM files f WHERE f.document_id = d.id AND f.name_authors IS NOT NULL
                  ORDER BY f.missing, f.path LIMIT 1),
                 (SELECT value FROM metadata WHERE document_id = d.id AND source = 'xmp' AND key = 'creator'),
                 (SELECT value FROM metadata WHERE document_id = d.id AND source = 'pdfinfo' AND key = 'author'))
            AS authors,
        (SELECT f.name_year FROM files f WHERE f.document_id = d.id AND f.name_year IS NOT NULL
         ORDER BY f.missing, f.path LIMIT 1) AS year,
        COALESCE((SELECT value FROM metadata WHERE document_id = d.id AND source = 'xmp' AND key = 'doi'),
                 (SELECT value FROM metadata WHERE document_id = d.id AND source = 'text' AND key = 'doi')) AS doi,
        (SELECT COUNT(*) FROM files f WHERE f.document_id = d.id AND f.missing = 0) AS copies
    FROM documents d;
    """,
    # 2: works, rebuilt from documents by corpus.works
    """
    CREATE TABLE works (
        id        INTEGER PRIMARY KEY,      -- the lowest member document id
        title     TEXT,
        authors   TEXT,
        year      INTEGER,                  -- earliest version
        doi       TEXT,
        documents INTEGER NOT NULL
    );
    CREATE TABLE work_members (
        document_id INTEGER PRIMARY KEY REFERENCES documents(id),
        work_id     INTEGER NOT NULL REFERENCES works(id),
        reason      TEXT                    -- doi | title | text-doi; NULL for a work of one document
    );
    CREATE INDEX work_members_work ON work_members(work_id);
    """,
]


def path():
    return Path(os.environ.get("PDF2LATEX_DB", DEFAULT_PATH))


def connect(db_path=None):
    """Open (creating and migrating if needed) the corpus database."""
    db_path = Path(db_path or path())
    db_path.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(db_path, timeout=60)
    con.row_factory = sqlite3.Row
    con.execute("PRAGMA foreign_keys = ON")
    con.execute("PRAGMA journal_mode = WAL")
    migrate(con)
    return con


def migrate(con):
    version = con.execute("PRAGMA user_version").fetchone()[0]
    for number, script in enumerate(MIGRATIONS[version:], version + 1):
        with con:
            con.executescript(script)
            con.execute(f"PRAGMA user_version = {number}")
    return con


def backup(con, out):
    """Consistent copy of the live database to out (safe while other processes write)."""
    dest = sqlite3.connect(out)
    with dest:
        con.backup(dest)
    dest.close()
