"""Line data: text-layer lines and their flags, maths marking, the page check, splits, crop boxes."""
from PIL import Image

from layoutbench import degrade
from linedata import crop, gate, mathfonts, split, textlayer

XML = """<page width="600.000000" height="800.000000">
<line xMin="50" yMin="100" xMax="400" yMax="112"><word xMin="0">The</word><word xMin="0">&amp;</word><word xMin="0">ﬁrst</word></line>
<line xMin="50" yMin="120" xMax="400" yMax="132"><word xMin="0">Let</word><word xMin="0">x</word><word xMin="0">\x02</word></line>
<line xMin="50" yMin="140" xMax="60" yMax="300"><word xMin="0">vertical</word></line>
<line xMin="50" yMin="320" xMax="400" yMax="332"><word xMin="0">base</word></line>
<line xMin="300" yMin="316" xMax="320" yMax="326"><word xMin="0">2</word></line>
</page>"""


def test_text_layer_lines_are_cleaned_and_flagged():
    [(w, h, lines)] = textlayer.pages(XML)
    assert (w, h) == (600, 800)
    assert [(l.text, l.drop, l.unmapped) for l in lines] == [
        ("The & first", None, False), ("Let x \x02", None, True), ("vertical", "vertical", False),
        ("base", "overlap", False), ("2", "overlap", False)]


def test_maths_comes_from_fonts_unmapped_glyphs_characters_and_formula_regions():
    [(_, _, lines)] = textlayer.pages(XML)
    mathfonts.mark(lines, [])
    assert [l.math for l in lines] == [False, True, False, False, False]
    mathfonts.mark(lines, [(100, 98, 120, 114)])        # a maths-font run inside the first line
    assert lines[0].math
    line = textlayer.Line((50, 100, 400, 112), "1 2 3")
    mathfonts.mark([line], [(0, 90, 600, 200)])        # a display-formula region around the line
    assert line.math and mathfonts.math_char("α") and not mathfonts.math_char("a")


def test_maths_runs_are_scaled_to_points_with_fonts_shared_across_pages():
    xml = ('<page number="3" position="absolute" top="0" left="0" height="1200" width="900">'
           '<fontspec id="0" size="16" family="ABC+CMR10"/><fontspec id="1" size="16" family="ABC+CMMI10"/>'
           '<text top="150" left="300" width="30" height="15" font="1"><i>x</i></text>'
           '<text top="150" left="0" width="30" height="15" font="0">a</text></page>'
           '<page number="4" position="absolute" top="0" left="0" height="1200" width="900">'
           '<text top="0" left="0" width="9" height="9" font="1">y</text></page>')
    runs = mathfonts.math_runs(xml, {3: 600.0, 4: 600.0})
    assert runs == {3: [(200.0, 100.0, 220.0, 110.0)], 4: [(0.0, 0.0, 6.0, 6.0)]}


def test_page_check_ignores_reading_order_and_maths():
    ref = "Column one says this.\nColumn two says that."
    assert gate.recall(ref, "Column two says that. Column one says this.") > 0.9  # only the joins differ
    assert gate.recall(ref, "Cqlumn qne sqys thjs.") < 0.5
    assert gate.check([textlayer.Line((0, 0, 1, 1), "x", math=True)], None) == 1.0  # nothing to check


def test_splits_are_fixed_by_work_and_mostly_train():
    names = [split.split(w) for w in range(2000)]
    assert names == [split.split(w) for w in range(2000)]
    assert 0.85 < names.count("train") / 2000 < 0.95 and names.count("val") and names.count("test")


def test_crop_boxes_add_margins_inside_the_image():
    assert crop.pixel_box((100, 100, 200, 110), (1250, 1250), (600, 600)) == (197, 203, 428, 235)
    assert crop.pixel_box((0, 0, 600, 10), (1250, 1250), (600, 600))[::2] == (0, 1250)


def test_line_damage_scales_specks_and_never_tilts():
    p = degrade.line_profile(degrade.PROFILES["heavy"], (2550, 66))
    assert (p.tilt, p.border, p.specks, p.blobs) == (0.0, False, 24, 1)
    img = Image.new("L", (300, 40), 255)
    assert degrade.degrade_line(img, "heavy", 7).tobytes() == degrade.degrade_line(img, "heavy", 7).tobytes()


def test_elsevier_mismapped_maths_counts_as_unmapped():
    assert textlayer.unmapped("uðx inf ÞpI") and not textlayer.unmapped("naïve café — 5%")


def test_a_page_tesseract_cannot_read_in_time_fails_alone(monkeypatch):
    def slow(*a, **k):
        raise gate.subprocess.TimeoutExpired("tesseract", 1)
    monkeypatch.setattr(gate.subprocess, "run", slow)
    assert gate.tesseract(Image.new("L", (10, 10))) == ""
    assert gate.check([textlayer.Line((0, 0, 1, 1), "plain words here")], Image.new("L", (10, 10))) == 0.0


def test_inline_split_cuts_the_teachers_paragraph_into_lines():
    """The teacher's paragraph (hyphens rejoined, maths in $...$) cut at the recognizer's line ends."""
    from linedata.inline import split
    teacher = "(i) Environment: There are $N>1$ subject agents. Each $i$ knows the values $V_k$ for all $k$."
    lines = ["(i) Environment: There are N >1 sub-", "ject agents. Each i knows the", "values V ik for all k."]
    assert split(teacher, lines) == [
        (lines[0], "(i) Environment: There are $N>1$ sub-"),
        (lines[1], "ject agents. Each $i$ knows the"),
        (lines[2], "values $V_k$ for all $k$.")]


def test_inline_split_drops_a_formula_broken_over_lines_and_lines_past_the_end():
    from linedata.inline import split
    teacher = "We know that. Hence $e^i = (V_i, N)$ holds"
    lines = ["We know that. Hence e =", "(Vi , N) holds", "Initially, each agent knows"]
    assert split(teacher, lines) == [None, None, None]
    teacher = "Some words here and $x$ there"
    assert split(teacher, ["Some words here", "and x there", "more text the teacher left out"]) == [
        ("Some words here", "Some words here"), ("and x there", "and $x$ there"), None]
    assert split("", ["a line"]) is None


def test_inline_as_latex_sets_text_in_text_and_punctuation_before_it():
    from linedata.inline import as_latex
    assert as_latex("payment is 0 to $i$.") == r"\text { payment is 0 to } i ."
    assert as_latex("If $i>1$, the") == r"\text { If } i > 1 , \text { the }"
    assert as_latex("a {brace} here") is None
