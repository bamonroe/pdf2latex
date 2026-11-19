"""Synthetic equations: trees, canonical LaTeX, the generator and the renderer."""
import shutil

import pytest

from equations import build, pools
from equations.generate import MAX_TOKENS, MIN_TOKENS, equation
from equations.latex import latex, symbol, tokens
from equations.render import STYLES, render
from equations.tree import (Accent, BigOp, Cases, Fenced, Frac, Func, Matrix, Row, Scripts, Space, Style,
                            Sym, Text, row)

x, i, n = Sym("x"), Sym("i"), Sym("n")


def test_canonical_spelling():
    assert latex(Scripts(x, i, Sym("2"))) == "x _ { i } ^ { 2 }"
    assert latex(Scripts(x, i, Sym("′"))) == "x ' _ { i }"                     # a prime goes first
    assert latex(Frac(Sym("1"), n)) == "\\frac { 1 } { n }"
    assert latex(row(BigOp("∑", row(i, Sym("="), Sym("1")), n), Scripts(x, i))) == \
        "\\sum _ { i = 1 } ^ { n } x _ { i }"
    assert latex(Fenced("(", ")", x, stretch=True)) == "\\left ( x \\right )"
    assert latex(Fenced("{", "", x, stretch=True)) == "\\left \\{ x \\right ."
    assert latex(row(Func("lim", row(n, Sym("→"), Sym("∞"))), x)) == "\\lim _ { n \\rightarrow \\infty } x"
    assert latex(Accent("hat", Sym("θ"))) == "\\hat { \\theta }"
    assert latex(Accent("hat", row(x, i))) == "\\widehat { x i }"
    assert latex(Style("bold", Sym("X"))) == "\\mathbf { X }" and latex(Style("bold", Sym("β"))) == "\\boldsymbol { \\beta }"
    assert latex(row(Sym("Δ", upright=True), Sym("Δ"), Sym("d", upright=True))) == "\\Delta \\varDelta \\mathrm { d }"
    assert latex(row(Space("quad"), Text("if"), Sym("…"))) == "\\quad \\text { if } \\ldots"


def test_tables():
    assert latex(Matrix(((x, n), (i, Sym("1"))), "[")) == "\\begin{bmatrix} x & n \\\\ i & 1 \\end{bmatrix}"
    assert latex(Cases(((x, Text("if")), (n, Text("otherwise"))))) == \
        "\\begin{cases} x & \\text { if } \\\\ n & \\text { otherwise } \\end{cases}"


def test_every_pool_symbol_has_a_command():
    for pool in (pools.LATIN, pools.GREEK, pools.INDICES, pools.RELATIONS, pools.BINOPS, pools.ORDINARY,
                 pools.BIG_OPS):
        for c, _ in pool:
            assert symbol(Sym(c))
    assert all(symbol(Sym(c)) for c in pools.rare_relations())


def test_the_generator_is_seeded_and_bounded():
    assert all(equation(s) == equation(s) for s in range(50))
    assert len({latex(equation(s)) for s in range(200)}) == 200
    assert all(MIN_TOKENS <= len(tokens(equation(s))) <= MAX_TOKENS for s in range(300))
    assert build.look("train", 7) == build.look("train", 7)


@pytest.mark.skipif(not shutil.which("pdflatex") or not shutil.which("pdftoppm"), reason="needs pdfLaTeX and poppler")
def test_generated_equations_compile_in_every_style():
    sources = [latex(equation(s)) for s in range(300)]
    images = render(sources, "cm", 10, 100)
    assert all(images), [s for s, im in zip(sources, images) if im is None][:3]
    for style in STYLES:
        assert all(render(sources[:40], style, 11, 100))


@pytest.mark.skipif(not shutil.which("pdflatex"), reason="needs pdfLaTeX")
def test_a_bad_equation_is_dropped_alone():
    images = render(["x", "\\frac{", "y"], "cm", 10, 100)
    assert images[0] and images[1] is None and images[2]


def test_rows_flatten():
    assert row(x, None, row(i, n)) == Row((x, i, n)) and row(x) == x
