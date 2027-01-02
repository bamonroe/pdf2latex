"""typeset.mend: the line recognizer's slips put right."""
import pytest

from typeset import mend


@pytest.mark.parametrize("read, meant", [
    ("good Ž Isaac and Walker, 1988 . , and", "good (Isaac and Walker, 1988), and"),
    ("Palfrey Ž 1992., John Neral (1992)", "Palfrey (1992), John Neral (1992)"),
    ("as reciprocity ŽRobert Sugden, 1984 ., group", "as reciprocity (Robert Sugden, 1984), group"),
    ("rank Ž i.e., the difference) which", "rank (i.e., the difference) which"),
    ("subjects Ž7.5 percent) are", "subjects (7.5 percent) are"),
    ("Dawes et al. Ž 1987 . added", "Dawes et al. (1987) added"),
    ("(Andreoni, 1988b . . This", "(Andreoni, 1988b). This"),
    ("Studies, 54Ž 1 ., pp. 105-45, 82(5 ., pp. 11, 81(5 ), pp. 10", "Studies, 54(1), pp. 105-45, 82(5), pp. 11, 81(5), pp. 10"),
    ("See Andreoni ( 1988a) on (Smith, 1990). Then", "See Andreoni (1988a) on (Smith, 1990). Then"),
    ("who in¨ests", "who invests"),
    ("Milan Žižek wrote (see p. 3. It ends", "Milan Žižek wrote (see p. 3. It ends"),
])
def test_brackets(read, meant):
    assert mend.brackets(read) == meant


def test_words_cut_in_two_are_joined_only_where_the_document_has_them_whole():
    assert mend.rejoined(["more than pre dicted here", "as predicted, the other day", "an other day in deed"]) == \
        ["more than predicted here", "as predicted, the other day", "an other day in deed"]


def test_a_section_number_its_neighbours_contradict():
    assert mend.numbered(["I. A", "III. B", "III. Design", "V. Results", "V. Discussion", "References"]) == \
        ["I. A", "II. B", "III. Design", "IV. Results", "V. Discussion", "References"]
    assert mend.numbered(["I. A", "IV. B", "V. C"]) == ["I. A", "IV. B", "V. C"]
