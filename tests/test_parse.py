"""Reading people's LaTeX into equation trees, and real display lines out of papers."""
import json

import pytest

from equations.arxiv import candidates, displays, lines, read
from equations.generate import equation
from equations.latex import latex
from equations.parse import Unsupported, parse
from equations.starmath import write
from equations.tree import Lines, Sym


def test_canonical_latex_reads_back_to_itself():
    for s in range(300):
        canon = latex(equation(s))
        assert latex(parse(canon)) == canon


@pytest.mark.parametrize("written, canon", [
    (r"\mathrm{pr}\{X(t+1) = j | X(t) = i\} = p_{ij}.", r"\mathrm { p r } \{ X ( t + 1 ) = j | X ( t ) = i \} = p _ { i j } ."),
    (r"\hat\theta=\arg\max_\theta \sum_{i=1}^n\log f(x_i)", r"\hat { \theta } = \arg \max _ { \theta } \sum _ { i = 1 } ^ { n } \log f ( x _ { i } )"),
    (r"{\bf x}' \Sigma^{-1} {\bf x}", r"\mathbf { x } ' \Sigma ^ { - 1 } \mathbf { x }"),
    (r"f(x)=\begin{cases}1 & x>0\\ 0&\text{otherwise}\end{cases}",
     r"f ( x ) = \begin{cases} 1 & x > 0 \\ 0 & \text { otherwise } \end{cases}"),
    (r"\left(\frac ab\right)^2 \le \sqrt[3]{x} \label{eq:1}", r"\left ( \frac { a } { b } \right ) ^ { 2 } \leq \sqrt [ 3 ] { x }"),
    (r"x^\prime \neq \bigl( y \bigr)", r"x ' \ne ( y )"),
    (r"{a+b \over 2}", r"\frac { a + b } { 2 }"),
    (r"\int_{\underline v}^{\bar v} p", r"\int _ { \underline { v } } ^ { \bar { v } } p"),
    (r"\left(\begin{array}{cc} 1 & x \\ y & 2 \end{array}\right)",
     r"\left ( \begin{matrix} 1 & x \\ y & 2 \end{matrix} \right )"),
])
def test_people_s_latex_reads_to_the_canonical_spelling(written, canon):
    assert latex(parse(written)) == canon


@pytest.mark.parametrize("written", [r"\begin{array}{rcl} a & = & b \\ & = & c \end{array}", r"\E[X]", r"\mathfrak{\alpha}", r"x_1_2", r"\mathbb{xy}", r"\text{if $x$ is}$", r"{x"])
def test_what_the_tree_cannot_say_is_left_out(written):
    with pytest.raises(Unsupported):
        parse(written)


@pytest.mark.parametrize("written, canonical", [
    (r"\binom{n}{k} = {n \choose k}", r"\binom { n } { k } = \binom { n } { k }"),
    (r"a \stackrel{d}{=} b", r"a \overset { d } { = } b"),
    (r"\underset{x \to 0}{\overset{n}{X}}", r"\underset { x \rightarrow 0 } { \overset { n } { X } }"),
    (r"\underbrace{a+b}_{n}", r"\underbrace { a + b } _ { n }"),
    (r"\sum_{\substack{i<j \\ j<k}} x", r"\sum _ { \substack { i < j \\ j < k } } x"),
    (r"\mathfrak{g} \mathsf{A}", r"\mathfrak { g } \mathsf { A }"),
    (r"x \coloneqq \norm{y}", r"x : = \| y \|"),
    (r"f = 0 \text{ (if $x>0$),} \text{\rm and}", r"f = 0 \text { (if } x > 0 \text { ), } \text { and }"),
])
def test_newer_constructs_read_in_one_spelling(written, canonical):
    assert latex(parse(written)) == canonical


def test_displays_split_into_lines_without_alignment():
    text = r"see \begin{align} a &= b \\ &\leq c + d \label{x} \end{align} and \[ y = \begin{pmatrix} 1 & 2 \\ 3 & 4 \end{pmatrix} \]"
    found = [line for _, body in displays(text) for line in lines(body)]
    assert [read(line)[0] for line in found] == [
        "a = b", r"\leq c + d", r"y = \begin{pmatrix} 1 & 2 \\ 3 & 4 \end{pmatrix}"]


def test_a_display_of_several_lines_is_also_kept_whole():
    text = r"\begin{eqnarray} x & = & a \\[2pt] & & + b_1 \nonumber \end{eqnarray} \[ \begin{aligned} c &= d \end{aligned} \]"
    found = [read(line)[0] for env, body in displays(text) for line in candidates(env, body)]
    assert found == ["x = a", "+ b _ { 1 }", r"\begin{aligned} x & = a \\ & + b _ { 1 } \end{aligned}", "c = d"]


def test_several_lines_round_trip_through_every_writer():
    tree = parse(r"\begin{aligned} 0 &= X'(t) \\ &\quad - u(v) & o_5 &= b \end{aligned}")
    assert isinstance(tree, Lines) and [len(r) for r in tree.rows] == [2, 4]
    assert latex(parse(latex(tree))) == latex(tree)
    assert write(tree).startswith("matrix{alignr {0} # alignl {{} = ")
    assert write(parse(r"\begin{gathered} a = b \\ c \end{gathered}")).startswith("stack{")


def test_starmath_gives_lone_brackets_and_relations_what_they_need():
    assert write(parse(r"= ( a")) == r"{} = \( a"
    assert write(parse(r"a \leq")) == "a <= {}"
    assert write(Sym("=")) == "{} ="


def test_several_line_displays_get_a_source_of_their_own(tmp_path):
    from equations.arxiv import several
    rows = [{"source": r"\begin{aligned} a & = b \\ & = c \end{aligned}", "latex": "x"}, {"source": "a = b", "latex": "y"}]
    for split in ("train", "val"):
        (tmp_path / f"{split}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    assert several(tmp_path) == {"several_train": 1, "several_val": 1}
    assert json.loads((tmp_path / "several" / "train.jsonl").read_text())["latex"] == "x"


def test_a_carried_on_line_loses_its_indent():
    assert read(r"\qquad - 2 F_i(b) \,")[0] == r"- 2 F _ { i } ( b )"
