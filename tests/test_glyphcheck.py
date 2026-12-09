"""equations.glyphcheck: a reading's symbols against the text layer's."""
from equations import glyphcheck as g


def test_latex_tokens_drop_structure():
    assert g.latex_tokens(r"\frac{a}{b^{2}}+\sqrt{x}_{i}") == ["a", "b", "2", "+", "x", "i"]


def test_latex_tokens_commands_and_operator_names():
    assert g.latex_tokens(r"\alpha\le\Pr(x)\mathrm{E}") == ["α", "≤", "P", "r", "(", "x", ")", "E"]


def test_latex_tokens_lone_backslash_and_unknown():
    seen = __import__("collections").Counter()
    assert g.latex_tokens("x\\", seen) == ["x"]
    assert g.latex_tokens(r"\foo", seen) == ["\\foo"] and seen["foo"] == 1


def test_pdf_tokens_normalise():
    assert g.pdf_tokens("𝑥 − ϕ . . . µ") == ["x", "-", "φ", "…", "μ"]
    assert g.pdf_tokens("x ≠ y″ ⇐⇒") == ["x", "=", "/", "y", "'", "'", "⟺"]
    assert g.pdf_tokens("√ − − − x") == ["x"]


def test_same_tokens_both_sides():
    assert g.latex_tokens(r"x\neq y''\iff\varphi\ldots") == g.pdf_tokens("x ≠ y″ ⇐⇒ ϕ...")


def test_font_char():
    assert g.font_char("X", "ABCDEF+CMEX10") == "∑"
    assert g.font_char("b", "ABCDEF+MathematicalPi-One") == "β"
    assert g.font_char("b", "Times-Roman") == "b"


def test_compare_core_ignores_delimiters_punctuation_big_operators():
    got = g.compare("f ( x ) = x i ,", r"f\left(x\right)=\sum x_{i}")
    assert got["exact"] and got["core"] == 1.0 and got["checkable"]


def test_compare_catches_a_wrong_symbol():
    got = g.compare("y = β x", r"y=\alpha x")
    assert not got["exact"] and got["missing"] == "β" and got["extra"] == "α"


def test_checkable():
    assert not g.checkable("ð x Þ")
    assert not g.checkable("x \x05 y")
    assert not g.checkable(" ")
    assert g.checkable("x + y")


def test_verdict():
    assert g.verdict("y = β x", r"y=\beta x") == "pass"
    assert g.verdict("y = β x", r"y=\alpha x") == "fail"            # a letter differs: the reading is wrong
    assert g.verdict("A ! B", r"A\succeq B") == "unclear"            # only a symbol: maybe the font's mapping
    assert g.verdict("µ i = α + K X k=1 w k", r"\mu_{i}=\alpha+\sum_{k=1}^{K}w_{k}") == "pass"
