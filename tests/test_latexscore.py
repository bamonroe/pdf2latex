"""Scoring a reflowed document's LaTeX against a reference's, text and maths apart (typeset/latexscore.py)."""
import sqlite3
import json

from typeset import latexscore


def test_same_formula_written_two_ways_scores_alike():
    teacher = r"where $\operatorname{var}\left(\overline{{Y}}\right)\simeq2\pi g(0)/N$ holds"
    ours = r"where $\mathrm { var } ( \overline { Y } ) \simeq 2 \pi g ( 0 ) / N$ holds"
    s = latexscore.score(teacher, ours)
    assert s["maths"] == (1.0, 0.0) and s["text"] == (1.0, 0.0)


def test_garbled_maths_as_text_loses_maths_not_text():
    s = latexscore.score(r"so $m = 500$ draws", "so m 5 500 draws")
    assert s["text"][0] == 1.0 and s["maths"][0] == 0.0
    assert s["tokens"] == (2, 5)


def test_escaped_dollar_is_not_a_delimiter():
    got = latexscore.tokens(r"costs \$5 and $x$ then y")
    assert got == [(False, "costs"), (False, "5"), (False, "and"), (True, "x"), (False, "then"), (False, "y")]


def test_displays_tags_and_floats():
    tex = (r"\documentclass{article}\begin{document}\section*{Intro} A \[ x = 1 \tag{3} \]"
           r"\begin{figure}\includegraphics{cut.pdf}\caption{gone}\end{figure} B \end{document}")
    got = latexscore.tokens(latexscore.body(tex))
    assert got == [(False, "intro"), (False, "a"), (True, "x"), (True, "="), (True, "1"), (False, "b")]


def test_reference_keeps_body_blocks_in_reading_order():
    con = sqlite3.connect(":memory:")
    con.executescript("""CREATE TABLE runs (id INTEGER, stage TEXT);
        CREATE TABLE regions (id INTEGER, run_id INTEGER, document_id INTEGER, page INTEGER, label TEXT, extra TEXT);
        INSERT INTO runs VALUES (1, 'layout:paddle-vl');""")
    rows = [(1, 1, "header", "Running head"), (2, 1, "text", "First $a$"), (3, 1, "display_formula", " $$ b $$ "),
            (4, 1, "number", "99"), (5, 2, "text", "Other page")]
    con.executemany("INSERT INTO regions VALUES (?, 1, 7, ?, ?, ?)",
                    [(i, p, label, json.dumps({"content": c})) for i, p, label, c in rows])
    assert latexscore.reference(con, 7, {1}) == "First $a$\n\n$$ b $$"


def test_a_footnote_mark_scores_as_the_teachers():
    teacher = latexscore.tokens(r"so. $^{16}$ We")
    assert latexscore.tokens(r"so.\textsuperscript{16} We") == latexscore.tokens(r"so.\fn{16}{} We") == teacher


def test_the_teachers_sums_of_money_are_not_maths():
    def read(text):
        return latexscore.tokens(latexscore.PRICE.sub(r"\\$", text))
    assert [t for m, t in read("pay $0.95, then $0.87 and $x$ or $5$ for $1,000.") if m] == ["x", "5"]
