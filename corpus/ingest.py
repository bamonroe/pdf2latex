"""Find PDFs under a directory and register files, documents and the metadata they carry."""
import hashlib
from multiprocessing import Pool
from pathlib import Path

from corpus import metadata, names
from corpus.db import ROOT
from corpus.stages import finish_run, set_stage, start_run


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def examine(path):
    """Hash and read one file; runs in a worker process."""
    out = {"path": path, "sha256": sha256(ROOT / path)}
    try:
        out["pages"], out["encrypted"], out["metadata"] = metadata.read(ROOT / path)
    except Exception as e:
        out["error"] = f"{type(e).__name__}: {e}"
    return out


def pdf_paths(directory):
    for p in sorted(Path(directory).resolve().rglob("*")):
        if p.is_file() and p.suffix.lower() == ".pdf":
            yield p.relative_to(ROOT).as_posix()


def changed(con, paths):
    """Paths that are new or whose size or modification time differ from the database."""
    known = {r["path"]: (r["size"], r["mtime"], r["missing"]) for r in con.execute("SELECT * FROM files")}
    out = []
    for path in paths:
        st = (ROOT / path).stat()
        if known.get(path) != (st.st_size, st.st_mtime, 0):
            out.append(path)
    return out


def document_id(con, sha, size):
    con.execute("INSERT INTO documents (sha256, size) VALUES (?, ?) ON CONFLICT (sha256) DO NOTHING", (sha, size))
    return con.execute("SELECT id FROM documents WHERE sha256 = ?", (sha,)).fetchone()["id"]


def store(con, rec, run_id):
    st = (ROOT / rec["path"]).stat()
    doc = document_id(con, rec["sha256"], st.st_size)
    n = names.parse(Path(rec["path"]).name)
    con.execute("""
        INSERT INTO files (path, document_id, size, mtime, name_year, name_authors, name_title, name_note)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?)
        ON CONFLICT (path) DO UPDATE SET document_id = excluded.document_id, size = excluded.size,
            mtime = excluded.mtime, name_year = excluded.name_year, name_authors = excluded.name_authors,
            name_title = excluded.name_title, name_note = excluded.name_note, missing = 0, seen = datetime('now')
    """, (rec["path"], doc, st.st_size, st.st_mtime, n.get("year"), n.get("authors"), n.get("title"), n.get("note")))
    if "error" in rec:
        set_stage(con, doc, "ingest", "failed", run_id=run_id, error=rec["error"])
        return
    con.execute("UPDATE documents SET pages = ?, encrypted = ?, updated = datetime('now') WHERE id = ?",
                (rec["pages"], int(rec["encrypted"]), doc))
    con.execute("DELETE FROM metadata WHERE document_id = ?", (doc,))
    con.executemany("INSERT INTO metadata (document_id, source, key, value) VALUES (?, ?, ?, ?)",
                    [(doc, s, k, v) for s, kv in rec["metadata"].items() for k, v in kv.items()])
    set_stage(con, doc, "ingest", "done", run_id=run_id)


def scan(con, directory, jobs=8):
    """Register new and changed PDFs under directory and flag vanished ones; returns (seen, changed, missing)."""
    paths = list(pdf_paths(directory))
    todo = changed(con, paths)
    run_id = start_run(con, "ingest", "corpus.ingest", config={"directory": str(directory)})
    with Pool(jobs) as pool:
        for rec in pool.imap_unordered(examine, todo):
            with con:
                store(con, rec, run_id)
    prefix = Path(directory).resolve().relative_to(ROOT).as_posix().rstrip("/") + "/"
    with con:
        live = set(paths)
        gone = [r["path"] for r in con.execute("SELECT path FROM files WHERE missing = 0 AND path LIKE ?",
                                               (prefix + "%",)) if r["path"] not in live]
        con.executemany("UPDATE files SET missing = 1 WHERE path = ?", [(p,) for p in gone])
    finish_run(con, run_id)
    return len(paths), len(todo), len(gone)
