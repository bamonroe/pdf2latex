"""Plain-text summaries of the corpus database."""


def rows(con, sql, *args):
    return con.execute(sql, args).fetchall()


def table(title, data):
    print(title)
    for r in data:
        print("   " + "  ".join(f"{v if v is not None else '-'}" for v in tuple(r)))


def status(con):
    table("documents by kind (documents, pages):",
          rows(con, "SELECT COALESCE(kind, 'unclassified'), COUNT(*), SUM(pages) FROM documents GROUP BY 1 ORDER BY 2 DESC"))
    table("pages by kind:", rows(con, "SELECT kind, COUNT(*) FROM pages GROUP BY 1 ORDER BY 2 DESC"))
    table("stages (document level):", rows(con, """
        SELECT stage, status, COUNT(*) FROM stages WHERE page = 0 GROUP BY 1, 2 ORDER BY 1, 2"""))
    table("stages (per page):", rows(con, """
        SELECT stage, status, COUNT(*) FROM stages WHERE page > 0 GROUP BY 1, 2 ORDER BY 1, 2"""))
    table("files:", rows(con, """
        SELECT COUNT(*) || ' files', SUM(missing) || ' missing',
               (SELECT COUNT(*) FROM documents) || ' distinct documents',
               (SELECT COUNT(*) FROM document_summary WHERE copies > 1) || ' with duplicate copies',
               (SELECT COUNT(*) FROM document_summary WHERE doi IS NOT NULL) || ' with a DOI'
        FROM files"""))
    table("recent runs:", rows(con, """
        SELECT id, stage, tool, started, COALESCE(finished, '-'), status FROM runs ORDER BY id DESC LIMIT 5"""))


def find(con, query):
    """Documents matching an id, a SHA-256 prefix, or text in a path or title."""
    if query.isdigit():
        return rows(con, "SELECT * FROM document_summary WHERE id = ?", int(query))
    return rows(con, """
        SELECT DISTINCT s.* FROM document_summary s LEFT JOIN files f ON f.document_id = s.id
        WHERE s.sha256 LIKE ? || '%' OR f.path LIKE '%' || ? || '%' OR s.title LIKE '%' || ? || '%'
        ORDER BY s.id LIMIT 20""", query, query, query)


def show(con, query):
    found = find(con, query)
    if not found:
        print("no match")
    for d in found:
        print(f"[{d['id']}] {d['year'] or '-'}  {d['authors'] or '-'}  —  {d['title'] or '-'}")
        print(f"    sha256 {d['sha256'][:16]}…  {d['size']:,} bytes  {d['pages']} pages  kind {d['kind']}  doi {d['doi'] or '-'}")
        for f in rows(con, "SELECT path, missing, name_note FROM files WHERE document_id = ? ORDER BY path", d["id"]):
            print(f"    file {f['path']}{'  (missing)' if f['missing'] else ''}{'  [' + f['name_note'] + ']' if f['name_note'] else ''}")
        for m in rows(con, "SELECT source, key, value FROM metadata WHERE document_id = ? ORDER BY source, key", d["id"]):
            print(f"    {m['source']}.{m['key']}: {m['value'][:100]}")
        kinds = rows(con, "SELECT kind, COUNT(*) FROM pages WHERE document_id = ? GROUP BY kind", d["id"])
        print("    pages: " + ", ".join(f"{k} {n}" for k, n in kinds))
        for s in rows(con, "SELECT stage, status, COUNT(*) AS n, MAX(error) AS error FROM stages WHERE document_id = ? "
                           "GROUP BY stage, status", d["id"]):
            print(f"    stage {s['stage']}: {s['status']} ×{s['n']}{'  ' + s['error'][:100] if s['error'] else ''}")
        work(con, d["id"])


def work(con, document_id):
    """The other documents in this document's work, with the reason each joined."""
    for m in rows(con, """
            SELECT m.document_id, m.reason, s.year, s.title FROM work_members m JOIN document_summary s
              ON s.id = m.document_id
            WHERE m.work_id = (SELECT work_id FROM work_members WHERE document_id = ?) AND m.document_id != ?
            ORDER BY s.year, m.document_id""", document_id, document_id):
        print(f"    same work: [{m['document_id']}] {m['year'] or '-'} {m['title'] or '-'}  ({m['reason']})")


def works(con):
    table("works by size (works, documents):", rows(con, """
        SELECT documents, COUNT(*), SUM(documents) FROM works GROUP BY 1 ORDER BY 1"""))
    table("documents joined by:", rows(con, """
        SELECT reason, COUNT(*) FROM work_members WHERE reason IS NOT NULL GROUP BY 1 ORDER BY 2 DESC"""))


def flags(con):
    """Fused regions by label, and how many carry each review flag."""
    table("fused regions by label (regions, pages, flagged):", rows(con, """
        SELECT g.label, COUNT(*), COUNT(DISTINCT g.document_id || '-' || g.page),
               SUM(json_array_length(g.extra, '$.flags') > 0)
        FROM regions g JOIN runs r ON r.id = g.run_id WHERE r.stage = 'fuse' GROUP BY 1 ORDER BY 2 DESC"""))
    table("review flags (regions):", rows(con, """
        SELECT f.value, COUNT(*) FROM regions g JOIN runs r ON r.id = g.run_id, json_each(g.extra, '$.flags') f
        WHERE r.stage = 'fuse' GROUP BY 1 ORDER BY 2 DESC"""))
