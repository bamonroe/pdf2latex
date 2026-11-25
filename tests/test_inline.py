"""Maths inside prose: stretches of maths words set as one $...$ (typeset.inline)."""
from typeset import latex
from typeset.paragraphs import Paragraph, Run


def text(*runs):
    p = Paragraph(0, 0, 0, 1, 10, 12, "times")
    p.runs = list(runs)
    return latex.text(p)


def test_a_letter_its_subscript_and_a_comparison_are_one_formula():
    got = text(Run("constraint of"), Run("𝑉"), Run("0", sub=True, space=False), Run("> 0 or"), Run("𝑉"),
               Run("1", sub=True, space=False), Run("< 0 is essentially"))
    assert got == "constraint of $V_{0} > 0$ or $V_{1} < 0$ is essentially"


def test_scripts_in_a_row_are_one_group_and_styles_carry_into_maths():
    got = text(Run("where"), Run("A", bold=True), Run("∈ ℝ"), Run("m", italic=True, sup=True, space=False),
               Run("×", sup=True, space=False), Run("n", italic=True, sup=True, space=False), Run("holds"))
    assert got == r"where $\mathbf{A} \in \mathbb{R}^{m \times n}$ holds"


def test_italic_letters_are_maths_and_punctuation_stays_outside():
    got = text(Run("the function"), Run("f(x)", italic=True), Run("is smooth for"), Run("x", italic=True), Run("> 0."))
    assert got == "the function $f(x)$ is smooth for $x > 0$."


def test_numbers_footnote_marks_and_italic_words_stay_text():
    got = text(Run("In 2010, as Smith"), Run("1", sup=True, space=False), Run("showed in"), Run("et al.", italic=True))
    assert got == r"In 2010, as Smith\textsuperscript{1} showed in \textit{et al.}"


def test_commas_between_maths_stay_inside_and_stacked_scripts_get_their_own_base():
    got = text(Run("let"), Run("V(S,", italic=True), Run("R)", italic=True), Run("be"))
    assert got == "let $V(S, R)$ be"
    got = text(Run("so"), Run("γ"), Run("2", sub=True, space=False), Run("1", sup=True, space=False),
               Run("3", sub=True, space=False), Run("holds"))
    assert got == r"so $\upgamma_{2}^{1}{}_{3}$ holds"


def test_characters_no_font_has_are_dropped_from_formulas():
    assert text(Run("between"), Run("\x06∞"), Run("and")) == r"between $\infty$ and"
