"""Moving layout results between copies of the corpus database.

A GPU queue job can't reach state/corpus.sqlite, so it works on a copy (PDF2LATEX_DB), runs `corpus.py layout` there
and `export`s what its runs added: the runs, their per-page stage rows and their regions, as JSON lines. `import_`
adds them to this database with new run ids, replacing a page's earlier regions for the same stage, as
`layout.store_page` does. Documents keep their ids, since the copy was made from this database.
"""
import json

RUN_COLUMNS = ("id", "stage", "tool", "version", "config", "started", "finished", "status")
STAGE_COLUMNS = ("document_id", "page", "stage", "status", "run_id", "attempts", "error", "updated")
REGION_COLUMNS = ("run_id", "document_id", "page", "label", "conf", "reading_order", "x0", "y0", "x1", "y1", "extra")


def last_run(con):
    """The newest run's id (0 for none): a copy's runs after it are the job's."""
    return con.execute("SELECT COALESCE(MAX(id), 0) FROM runs").fetchone()[0]


def export(con, after, out):
    """Write the runs after run id `after`, with their stage rows and regions, to the file out; the number of runs."""
    runs = con.execute(f"SELECT {', '.join(RUN_COLUMNS)} FROM runs WHERE id > ? ORDER BY id", (after,)).fetchall()
    with open(out, "w") as f:
        for run in runs:
            f.write(json.dumps({"run": dict(zip(RUN_COLUMNS, run))}) + "\n")
            for row in con.execute(f"SELECT {', '.join(STAGE_COLUMNS)} FROM stages WHERE run_id = ?", (run[0],)):
                f.write(json.dumps({"stage": dict(zip(STAGE_COLUMNS, row))}) + "\n")
            for row in con.execute(f"SELECT {', '.join(REGION_COLUMNS)} FROM regions WHERE run_id = ?", (run[0],)):
                f.write(json.dumps({"region": dict(zip(REGION_COLUMNS, row))}) + "\n")
    return len(runs)


def import_(con, path):
    """Add an export's runs, stage rows and regions; (runs, stage rows, regions) added."""
    records = [json.loads(line) for line in open(path) if line.strip()]
    ids, stage_of, counts = {}, {}, [0, 0, 0]
    with con:
        for r in (r["run"] for r in records if "run" in r):
            cur = con.execute("INSERT INTO runs (stage, tool, version, config, started, finished, status) "
                              "VALUES (?, ?, ?, ?, ?, ?, ?)", tuple(r[c] for c in RUN_COLUMNS[1:]))
            ids[r["id"]], stage_of[r["id"]] = cur.lastrowid, r["stage"]
            counts[0] += 1
        for s in (r["stage"] for r in records if "stage" in r):
            if s["page"] and s["status"] == "done":     # this page's regions are replaced, as store_page does
                con.execute("DELETE FROM regions WHERE document_id = ? AND page = ? AND run_id IN "
                            "(SELECT id FROM runs WHERE stage = ?)", (s["document_id"], s["page"], s["stage"]))
            con.execute("""
                INSERT INTO stages (document_id, page, stage, status, run_id, attempts, error, updated)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT (document_id, page, stage) DO UPDATE SET status = excluded.status,
                    run_id = excluded.run_id, attempts = stages.attempts + excluded.attempts,
                    error = excluded.error, updated = excluded.updated""",
                        (*(s[c] for c in STAGE_COLUMNS[:4]), ids[s["run_id"]], *(s[c] for c in STAGE_COLUMNS[5:])))
            counts[1] += 1
        regions = [r["region"] for r in records if "region" in r]
        con.executemany(f"INSERT INTO regions ({', '.join(REGION_COLUMNS)}) VALUES ({', '.join('?' * 11)})",
                        [(ids[g["run_id"]], *(g[c] for c in REGION_COLUMNS[1:])) for g in regions])
        counts[2] = len(regions)
    return tuple(counts)
