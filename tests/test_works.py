"""Grouping document versions into works."""
from corpus import db, works


def corpus(tmp_path, docs):
    """docs: {id: (file name title, authors, {source: doi})}"""
    con = db.connect(tmp_path / "c.sqlite")
    with con:
        for i, (title, authors, dois) in docs.items():
            con.execute("INSERT INTO documents (id, sha256, size) VALUES (?, ?, 1)", (i, f"h{i}"))
            con.execute("INSERT INTO files (path, document_id, size, mtime, name_title, name_authors) "
                        "VALUES (?, ?, 1, 0, ?, ?)", (f"d{i}.pdf", i, title, authors))
            con.executemany("INSERT INTO metadata (document_id, source, key, value) VALUES (?, ?, 'doi', ?)",
                            [(i, s, d) for s, d in dois.items()])
    return con


def groups(con):
    works.build(con)
    out = {}
    for r in con.execute("SELECT work_id, document_id FROM work_members ORDER BY document_id"):
        out.setdefault(r[0], []).append(r[1])
    return sorted(v for v in out.values() if len(v) > 1)


def test_titles_spellings_and_parts_group_but_follow_ups_do_not(tmp_path):
    con = corpus(tmp_path, {
        1: ("Risk Aversion and Incentive Effects", "Holt & Laury", {}),
        2: ("Risk Aversion and Incentive Effects- Appendix", "Holt & Laury", {}),
        3: ("Risk Aversion and Incentive Effects - New Data without Order Effects", "Holt & Laury", {}),
        4: ("Behavioural Development Economics", "Cardenas & Carpenter", {}),
        5: ("Behavioral Development Economics", "Cardenas", {}),
        6: ("Introduction", "Smith", {}),
        7: ("Introduction", "Jones", {}),
    })
    assert groups(con) == [[1, 2], [4, 5]]


def test_issue_wide_doi_does_not_merge_different_articles(tmp_path):
    issue = {"xmp": "10.1080/1350178x.2014.972140"}
    con = corpus(tmp_path, {
        1: (None, None, issue),  # the issue cover, no file-name title
        2: ("Normative Ecological Rationality", "Hands", issue),
        3: ("Welfare Economics and Bounded Rationality", "Manzini & Mariotti", issue),
        4: ("Trust and Reciprocity", "Xiao", {"text": "10.1/abc"}),
        5: ("Trust and Reciprocity GWH", "Xiao Bicchieri", {"text": "10.1/abc"}),
        6: (None, None, {"text": "10.1/abc"}),
    })
    assert groups(con) == [[4, 5]]
    reasons = dict(con.execute("SELECT document_id, reason FROM work_members WHERE reason IS NOT NULL"))
    assert reasons == {4: "text-doi", 5: "text-doi"}
