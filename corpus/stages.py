"""Processing state: one run row per tool invocation and one stage row per (document, page, stage)."""
import json

DOC = 0  # page number used for document-level stages


def start_run(con, stage, tool, version=None, config=None):
    with con:
        cur = con.execute("INSERT INTO runs (stage, tool, version, config) VALUES (?, ?, ?, ?)",
                          (stage, tool, version, json.dumps(config, sort_keys=True) if config else None))
    return cur.lastrowid


def finish_run(con, run_id, status="done"):
    with con:
        con.execute("UPDATE runs SET finished = datetime('now'), status = ? WHERE id = ?", (status, run_id))


def set_stage(con, document_id, stage, status, page=DOC, run_id=None, error=None):
    """Record a stage's status; moving to 'running' counts an attempt. Call inside a transaction."""
    con.execute("""
        INSERT INTO stages (document_id, page, stage, status, run_id, attempts, error)
        VALUES (?, ?, ?, ?, ?, ?, ?)
        ON CONFLICT (document_id, page, stage) DO UPDATE SET
            status = excluded.status, run_id = COALESCE(excluded.run_id, stages.run_id),
            attempts = stages.attempts + (excluded.status = 'running'), error = excluded.error,
            updated = datetime('now')
    """, (document_id, page, stage, status, run_id, int(status == "running"), error))


def todo(con, stage, retry_failed=False):
    """Documents whose document-level stage is not done (failed ones only when retrying), with one live path."""
    skip = ("done", "skipped") if retry_failed else ("done", "skipped", "failed")
    marks = ",".join("?" * len(skip))
    return con.execute(f"""
        SELECT d.id, MIN(f.path) AS path FROM documents d JOIN files f ON f.document_id = d.id AND f.missing = 0
        WHERE NOT EXISTS (SELECT 1 FROM stages s WHERE s.document_id = d.id AND s.page = 0 AND s.stage = ?
                          AND s.status IN ({marks}))
        GROUP BY d.id ORDER BY d.id
    """, (stage, *skip)).fetchall()
