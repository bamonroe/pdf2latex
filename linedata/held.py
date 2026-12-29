"""Papers held out of every training set, to test the readers on: held_papers.txt, one corpus path a line.

A paper is held with every copy of it (the corpus database's works), so a second PDF of a held paper is never
trained on either. The builders of training sets from corpus pages (scripts/inline-lines.py, equations.taught)
put held papers in the validation split whatever their usual split says.
"""
from pathlib import Path

PAPERS = Path(__file__).with_name("held_papers.txt")
COPIES = """SELECT b.document_id FROM work_members a JOIN work_members b ON b.work_id = a.work_id
            WHERE a.document_id = ?"""


def paths(listing=PAPERS):
    return [line.strip() for line in Path(listing).read_text().splitlines()
            if line.strip() and not line.startswith("#")]


def documents(con, listing=PAPERS):
    """The ids of the held papers' documents and of every other copy of them. A listed path the corpus does not
    know is an error: a renamed file must not quietly let its paper into training."""
    out = set()
    for path in paths(listing):
        row = con.execute("SELECT document_id FROM files WHERE path = ?", (path,)).fetchone()
        if row is None:
            raise LookupError(f"held paper not in the corpus: {path} ({listing})")
        out |= {row[0]} | {d for (d,) in con.execute(COPIES, (row[0],))}
    return out
