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
    braced = Fenced("{", "", Cases(((x, Text("if")),)))      # as the generator writes cases: one brace
    assert latex(braced) == latex(braced.body)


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


def test_starmath_spelling():
    from equations.starmath import write
    assert write(Scripts(x, i, Sym("2"))) == "{x}_{i}^{2}"
    assert write(Frac(Sym("1"), n)) == "{{1} over {n}}"
    assert write(row(BigOp("∑", row(i, Sym("="), Sym("1")), n), x)) == "sum from{i = 1} to{n} x"
    assert write(BigOp("⋃", i)) == "oper ⋃ from{i}"
    assert write(Func("max", i)) == "func max csub{i}" and write(Func("lim", i)) == "lim from{i}"
    assert write(row(Sym("φ"), Sym("ϕ"), Sym("ε"), Sym("Δ", upright=True), Sym("d", upright=True))) == \
        "%ivarphi %iphi %ivarepsilon %DELTA nitalic d"                  # LibreOffice's φ is U+03D5
    assert write(Fenced("{", "", x, stretch=True)) == "left lbrace x right none"
    assert write(row(Sym("1"), Sym("4"), Sym("."), Sym("2"), x)) == "14.2 x"
    assert write(Style("bold", Sym("X"))) == "bold nitalic {X}" and write(Style("blackboard", Sym("R"))) == "setR"
    assert write(Cases(((x, Text("if")),))) == 'matrix{alignl {x} # alignl {"if"}}'


def test_renderers_draw_different_equations_and_keep_latex_seeds():
    assert build.seed("train", "pdflatex", 5) == 5 and build.seed("val", "pdflatex", 0) == 1_000_000_000
    assert build.seed("train", "libreoffice", 5) != 5
    assert build.look("train", 3, "libreoffice")[0] in build.RENDERERS["libreoffice"][0]


def has_office():
    try:
        import uno  # noqa: F401
    except ImportError:
        return False
    return bool(shutil.which("soffice") and shutil.which("pdftoppm"))


@pytest.mark.skipif(not has_office(), reason="needs LibreOffice Math and python3-uno")
def test_libreoffice_draws_generated_equations():
    from equations import office
    from equations.starmath import write
    try:
        images = office.render([write(equation(s)) for s in range(150)], "caladea", 12, 100)
        assert all(images)
        assert office.render(["x + y", "sum from"], "liberation", 12, 100)[1] is None   # a parse error is dropped
    finally:
        office.close()


@pytest.mark.skipif(not shutil.which("fc-match"), reason="needs fontconfig and the typewriter faces")
def test_the_typewriter_types_generated_equations_reproducibly():
    from equations import typewriter
    trees = [equation(s) for s in range(120)]
    for style in typewriter.FONTS:
        assert all(typewriter.render(trees, style, 10 if style == "gothic" else 12, 150))
    again = typewriter.render(trees[:5], "courier", 12, 200)
    assert [a.tobytes() for a in again] == [b.tobytes() for b in typewriter.render(trees[:5], "courier", 12, 200)]


@pytest.mark.skipif(not shutil.which("fc-match"), reason="needs fontconfig and the typewriter faces")
def test_typed_scripts_roll_half_a_line():
    from equations import typewriter
    plain, sub, frac = typewriter.render([x, Scripts(x, i), Frac(x, n)], "courier", 12, 300)
    assert sub.height - plain.height >= 0.6 * 300 / 12          # half a line at six lines an inch, less ink
    assert frac.height > 2 * plain.height


@pytest.mark.skipif(not shutil.which("pdflatex"), reason="needs pdfLaTeX")
def test_hot_metal_draws_the_canonical_latex_in_every_face():
    from equations import hotmetal
    sources = [latex(equation(s)) for s in range(60)]
    for style in hotmetal.STYLES:
        assert all(hotmetal.render(sources, style, 10, 100))
    small, display = hotmetal.render(["\\sum _ { i } x"], "century", 10, 300)[0], \
        render(["\\sum _ { i } x"], "cm", 10, 300)[0]
    assert small.height < display.height                     # sums are text-sized


def test_a_typist_without_a_1_key_types_l():
    import random
    from equations.machine import Typist
    t = Typist("Nimbus Mono PS", 12, 300, random.Random(0))
    struck = []
    t.typed = lambda ch, *a: struck.append(ch)
    t.no_one = True
    t.key("1")
    t.no_one = False
    t.key("1")
    assert struck == ["l", "1"]


def test_underlines_are_typed_or_ruled():
    from equations import typewriter
    from equations.parse import parse
    tree = parse(r"\underline{v} \leq \underline{x + y}")
    assert latex(tree) == r"\underline { v } \leq \underline { x + y }"
    assert all(im is not None for im in typewriter.render([tree], "courier", 12, 300))


def test_a_typist_lines_up_several_lines_at_their_relations(monkeypatch):
    from equations import typewriter
    from equations.parse import parse
    monkeypatch.setattr(typewriter, "NOTE_MARK", 0.0)          # a raised mark after the line would make it taller
    two = typewriter.render([parse(r"\begin{aligned} a &= b + c \\ &= d \end{aligned}")], "courier", 12, 300)[0]
    one = typewriter.render([parse(r"a = b + c")], "courier", 12, 300)[0]
    assert two.height > 1.6 * one.height and two.width < 1.1 * one.width       # the lines overlap


def test_the_grammar_draws_displays_of_several_lines():
    from equations.tree import Lines
    trees = [equation(s) for s in range(400)]
    assert 5 <= sum(isinstance(t, Lines) for t in trees) <= 40


def test_a_typist_underlines_words_types_circles_and_marks_without_labelling_them(monkeypatch):
    from equations import typewriter
    from equations.parse import parse
    tree = parse(r"a \cdot b = c \text{ if and only if } x > 0")
    plain = typewriter.render([tree], "courier", 12, 300)[0]
    for k in ("UNDERLINED", "CIRCLED_DOT", "NOTE_MARK", "SPECKS"):
        monkeypatch.setattr(typewriter, k, 1.0)
    marked = typewriter.render([tree], "courier", 12, 300)[0]
    assert marked.width > plain.width                           # the mark typed after it
    assert typewriter.write(tree) is tree                       # the label is the tree's own, mark and all left out


def test_a_teacher_reading_matches_its_own_drawing_better_than_another():
    from equations import render, taught
    a, b = render.render([r"x^{2} + y^{2} = 1", r"\int_{0}^{1} f ( t ) d t"], "cm", 12, 300)
    a_times = render.render([r"x^{2} + y^{2} = 1"], "times", 11, 300)[0]
    assert taught.match(a, a_times) > taught.THRESHOLD > taught.match(a, b)


def test_full_grammar_draws_the_long_tail():
    """The full grammar spells in LaTeX and reaches symbols the plain grammar never draws (\\cdots, floors ...)."""
    from equations.generate import equation as draw
    from equations.latex import tokens as spell
    plain = {t for s in range(400) for t in spell(draw(s))}
    full = {t for s in range(400) for t in spell(draw(s, full=True))}
    assert len(full) > len(plain) + 40
    assert {"\\cdots", "\\binom", "!"} <= full - plain
