"""Papers held out of training (linedata/held.py)."""
import sqlite3

import pytest

from linedata import held


def corpus():
    con = sqlite3.connect(":memory:")
    con.executescript("""CREATE TABLE files (path TEXT, document_id INTEGER);
        CREATE TABLE work_members (document_id INTEGER, work_id INTEGER);
        INSERT INTO files VALUES ('data/a.pdf', 1), ('data/a copy.pdf', 2), ('data/b.pdf', 3);
        INSERT INTO work_members VALUES (1, 10), (2, 10), (3, 11);""")
    return con


def test_every_copy_of_a_held_paper_is_held(tmp_path):
    listing = tmp_path / "held.txt"
    listing.write_text("# why\ndata/a.pdf\n")
    assert held.documents(corpus(), listing) == {1, 2}


def test_a_held_paper_the_corpus_lost_is_an_error(tmp_path):
    listing = tmp_path / "held.txt"
    listing.write_text("data/renamed.pdf\n")
    with pytest.raises(LookupError):
        held.documents(corpus(), listing)


def test_the_list_names_each_paper_once():
    assert len(held.paths()) == len(set(held.paths())) > 0
