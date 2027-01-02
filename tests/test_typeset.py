"""Typesetting: font mapping, paragraphs from text-layer blocks, the LaTeX, the fit log, and a page end to end."""
import shutil
import subprocess

import pytest

from typeset import build, fonts, latex, paragraphs, source
from lineocr import pagelines

XML = """<page width="300.000000" height="400.000000">
<flow><block xMin="20" yMin="20" xMax="280" yMax="70">
<line xMin="35" yMin="20" xMax="280" yMax="32"><word xMin="35" yMin="20" xMax="80" yMax="32">First</word><word xMin="90" yMin="20" xMax="280" yMax="32">exam-</word></line>
<line xMin="20" yMin="32" xMax="280" yMax="44"><word xMin="20" yMin="32" xMax="60" yMax="44">ple</word><word xMin="70" yMin="32" xMax="280" yMax="44">text</word></line>
<line xMin="20" yMin="44" xMax="150" yMax="56"><word xMin="20" yMin="44" xMax="150" yMax="56">ends.</word></line>
<line xMin="35" yMin="56" xMax="200" yMax="68"><word xMin="35" yMin="56" xMax="120" yMax="68">Second</word><word xMin="125" yMin="56" xMax="200" yMax="68">one</word></line>
</block></flow></page>"""


def test_fonts_map_by_name_with_their_style():
    assert fonts.family("ABCDEF+TimesNewRomanPS-BoldMT") == "times" and fonts.style("TimesNewRomanPS-BoldMT") == (True, False)
    assert fonts.family("CMR10") == "lm-roman" and fonts.style("CMTI10") == (False, True)
    assert fonts.family("Helvetica-Oblique") == "helvetica" and fonts.style("Helvetica-Oblique")[1]
    assert fonts.family("CMMI10") is None and fonts.style("CMMI10") == (False, True)    # maths italic letters
    assert fonts.style("AdvOT596495f2.B") == (True, False)                              # Elsevier's names


def test_blocks_split_at_indents_and_join_broken_words():
    w, h, blocks = source.text_layer(XML)
    for word in (w for b in blocks for l in b.lines for w in l.words):
        word.font = source.Font("Times-Roman", 10.0, "#000000")
    ps = paragraphs.paragraphs(blocks[0])
    assert [p.lines for p in ps] == [3, 1]
    first = ps[0]
    assert first.indent == pytest.approx(15) and first.x == 20 and first.skip == pytest.approx(12)
    assert " ".join(r.text for r in first.runs) == "First example text ends."
    assert first.baseline == pytest.approx(32 - 0.2 * 12) and not first.runs_on


def test_styles_become_runs_and_text_is_escaped():
    p = paragraphs.Paragraph(0, 10, 100, 1, 10, 12, "times", runs=[
        paragraphs.Run("50% of"), paragraphs.Run("x_1", italic=True), paragraphs.Run("6", sup=True, space=False), paragraphs.Run("2", sub=True, space=False)])
    assert latex.text(p) == r"50\% of \textit{x\_1}\textsuperscript{6}\textsubscript{2}"
    assert latex.escape("a\x14bc") == "abc"
    assert latex.shape(p).endswith(r"\relax")       # or a page number after it joins the setting


def test_fit_log_lines_are_read_back_even_when_wrapped():
    ps = [paragraphs.Paragraph(0, 0, 100, 3, 10.0, 12, "times")]
    log = "FIT 0 5 3 3 950 9.\n5pt\nother"
    got = build.fits(log, ps)[0]
    assert got["width"] == 0.95 and got["lines"] == 3 and got["shrink"] == pytest.approx(1 - 9.5 * 72 / 72.27 / 10, abs=1e-3)


@pytest.mark.skipif(not shutil.which("lualatex"), reason="needs LuaLaTeX")
def test_a_page_typesets_and_reads_back(tmp_path):
    (tmp_path / "in.tex").write_text(r"""\documentclass{article}\usepackage{fontspec}\setmainfont{Nimbus Roman}
\begin{document}\section*{A heading}Some \textbf{bold} words and a paragraph long enough to wrap across a
line or two, so that the typesetter has to fit it back into its box on the page.\end{document}""")
    subprocess.run(["lualatex", "-interaction=nonstopmode", "in.tex"], cwd=tmp_path, capture_output=True, timeout=300)
    made, fits, log, _ = build.typeset_page(tmp_path / "in.pdf", 1, tmp_path / "out")
    assert made and all(f["lines"] == f["target"] for f in fits)
    text = subprocess.run(["pdftotext", str(made), "-"], capture_output=True, text=True).stdout
    assert "A heading" in text and "bold" in text and r"\textbf{bold}" in made.with_suffix(".tex").read_text()


def test_a_reading_is_set_only_when_it_closes():
    from typeset import readings
    assert readings.balanced(r"\frac { a } { b } = \left ( x \right )")
    assert readings.balanced(r"\begin{aligned} a & = b \\ & = c \end{aligned}")
    assert not readings.balanced(r"\frac { a } { b")
    assert not readings.balanced(r"\left ( x")
    assert not readings.balanced(r"\begin{aligned} a \end{cases}")
    put = readings.display("x = 1", (100, 200, 300, 240), 10, 792)
    assert put.startswith(r"\put(200.00,") and r"$\displaystyle x = 1$" in put


def test_a_block_goes_with_the_region_that_holds_it():
    from typeset.formulas import region_of
    regions = [(0, 0, 100, 50), (0, 60, 100, 120)]
    assert region_of((10, 70, 90, 110), regions) == 1
    assert region_of((200, 200, 300, 300), regions) is None


def test_a_region_drawn_twice_is_kept_once():
    from typeset.formulas import EMPTY, distinct
    regions = [(0, 0, 100, 50), (2, 0, 100, 51), (0, 60, 100, 120), (0, 60, 50, 120)]
    assert distinct(regions) == [(0, 0, 100, 50), EMPTY, (0, 60, 100, 120), (0, 60, 50, 120)]


def test_a_paragraphs_lines_inside_a_region_go_with_the_region():
    from typeset.formulas import lines_in
    from typeset.source import Block, Line
    prose, maths = Line((0, 0, 100, 10), []), Line((20, 30, 80, 45), [])
    rest, held = lines_in(Block((0, 0, 100, 45), [prose, maths]), [(10, 25, 90, 50)])
    assert rest.lines == [prose] and rest.box == (0, 0, 100, 10)
    assert held[0].lines == [maths]
    alone, none = lines_in(Block((0, 0, 100, 10), [prose]), [(10, 25, 90, 50)])
    assert alone.lines == [prose] and none == {}


def test_a_padded_maths_word_does_not_pull_its_line_down():
    # Word PDFs give Cambria Math words boxes ~3.5 times their size: the line box runs far below the text
    text, maths = source.Font("Calibri", 10.7, "#000000"), source.Font("CambriaMath", 10.7, "#000000")
    prose = [source.Word("a", (0, 196.4, 5, 211.2), text), source.Word("constraint", (8, 196.4, 50, 211.2), text)]
    sym = source.Word("V", (52, 196.4, 58, 234.9), maths)
    line = source.Line((0, 196.4, 58, 234.9), prose + [sym])
    assert paragraphs.baseline(line) == pytest.approx(211.2 - 0.2 * 14.8)
    place = paragraphs.placements([line])
    assert place[id(sym)][0] is None                  # on the line, not a subscript


def test_maths_letters_named_twice_are_halved_only_where_the_page_doubles_them_all():
    def page(*texts):
        return [source.Block((0, 0, 1, 1), [source.Line((0, 0, 1, 1), [source.Word(t, (0, 0, 1, 1)) for t in texts])])]
    doubled = page("𝑉𝑉0", "𝑥𝑥𝑥𝑥", "2𝑟𝑟", "of")
    source.undouble(doubled)
    assert [w.text for w in doubled[0].lines[0].words] == ["𝑉0", "𝑥𝑥", "2𝑟", "of"]
    single = page("𝑉0", "𝑥𝑥", "2𝑟", "𝑦")
    source.undouble(single)
    assert [w.text for w in single[0].lines[0].words] == ["𝑉0", "𝑥𝑥", "2𝑟", "𝑦"]


def test_a_padded_subscript_is_sized_by_its_box_and_lowered():
    text = source.Font("Times", 10.67, "#000000")    # poppler gives the maths the prose font
    prose = [source.Word("of", (250, 196.4, 259, 211.2), text)]
    v = source.Word("𝑉", (262, 197.4, 268.9, 234.9), text)
    zero = source.Word("0", (267.4, 202.5, 272.0, 229.8), text)
    line = source.Line((250, 196.4, 272, 234.9), prose + [v, zero])
    place = paragraphs.placements([line])
    assert place[id(v)][0] is None and place[id(zero)][0] == "sub"
    assert paragraphs.word_baseline(v) == pytest.approx(207.84, abs=0.5)


def test_graphics_go_under_the_text_masked_where_a_figure_sits():
    from typeset import graphics
    page = source.Page(1, 300, 400)
    under = graphics.layer(page, "d.pdf", [("f.pdf", (10, 20, 110, 70))], [(10, 20, 110, 70)])
    assert under[0] == r"\put(0.00,0.00){\includegraphics{d.pdf}}"
    assert under[1].startswith(r"\put(10.00,330.00){\textcolor{white}{\rule{100.00bp}{50.00bp}")
    assert under[2] == r"\put(10.00,330.00){\includegraphics{f.pdf}}"
    assert graphics.layer(page, None, [], []) == []


@pytest.mark.skipif(not (shutil.which("lualatex") and shutil.which("gs")), reason="needs LuaLaTeX and Ghostscript")
def test_a_page_keeps_its_rules_and_its_figure_with_the_figure_text_once(tmp_path):
    (tmp_path / "in.tex").write_text(r"""\documentclass{article}
\usepackage[paperwidth=300bp,paperheight=400bp,margin=20bp]{geometry}\usepackage{fontspec}\setmainfont{Nimbus Roman}
\pagestyle{empty}\begin{document}Body text above the rule.\par\rule{200bp}{2bp}\par\vspace{20bp}
\fbox{\parbox{150bp}{Inside the figure}}\par\vspace{20bp}Body text below.\end{document}""")
    subprocess.run(["lualatex", "-interaction=nonstopmode", "in.tex"], cwd=tmp_path, capture_output=True, timeout=300)
    pg = source.read(tmp_path / "in.pdf", 1)
    inside = next(b for b in pg.blocks if "Inside" in " ".join(w.text for l in b.lines for w in l.words))
    x0, y0, x1, y1 = inside.box
    box = tuple(v * 1000 / s for v, s in ((x0 - 8, 300), (y0 - 8, 400), (x1 + 8, 300), (y1 + 8, 400)))
    made, _, _, _ = build.typeset_page(tmp_path / "in.pdf", 1, tmp_path / "out", figures=[box])
    tex = made.with_suffix(".tex").read_text()
    assert made and r"\includegraphics{page-001-drawings.pdf}" in tex and "page-001-figure-1.pdf" in tex
    assert "Inside" not in tex and "Body text below" in tex
    figure = tmp_path / "out" / "page-001-figure-1.pdf"
    info = subprocess.run(["pdfinfo", "-box", str(figure)], capture_output=True, text=True).stdout
    assert "CropBox:             0.00     0.00" in info          # its own box, not the page's shifted
    assert "Inside the" in subprocess.run(["pdftotext", str(figure), "-"], capture_output=True, text=True).stdout
    drawn = subprocess.run(["pdftotext", str(tmp_path / "out" / "page-001-drawings.pdf"), "-"], capture_output=True, text=True).stdout
    assert not drawn.strip()                                    # the drawings have no text


def test_the_teachers_formulas_go_to_the_regions_they_cover_made_canonical():
    from typeset import teacher
    assert teacher.clean(r"\[ \frac{a}{b}=c \tag{3} \]") == r"\frac { a } { b } = c"
    assert teacher.clean(r"$$x^2$$") == r"x ^ { 2 }"
    regions = [(100, 100, 400, 150), (100, 300, 400, 350), (0, 0, 0, 0)]
    found = [((110, 95, 390, 155), r"a=b"),          # covers most of the first region
             ((100, 300, 160, 350), r"c=d"),         # a fifth of the second: not its reading
             ((90, 90, 410, 160), r"e=f")]           # the first again, covering more of it: wins
    assert teacher.matched(regions, found) == {0: "e = f"}
    assert teacher.matched([], found) == {}


def test_a_scans_lines_become_words_at_their_place_and_size():
    from typeset import scanned
    font = 20 * pagelines.FONT_BOX / pagelines.CROP_BOX         # the crop framed CROP_BOX ink heights, the font FONT_BOX
    assert scanned.font_box((0, 0, 100, 30)) == pytest.approx((10, 15 - font / 2, 90, 15 + font / 2))
    ws = scanned.words("ab cd", (0, 10, 50, 24.8))
    assert [w.text for w in ws] == ["ab", "cd"] and ws[1].box[0] == pytest.approx(30)
    assert ws[0].font.size == pytest.approx(14.8 / scanned.BOX_SIZE)
    assert scanned.words("  ", (0, 0, 10, 10)) == []
    snapped = scanned.snapped([(0, 0, 10, 10), (0, 20, 10, 32), (0, 40, 10, 49), (0, 60, 10, 90)])
    assert [round(b[3] - b[1]) for b in snapped] == [12, 12, 12, 30]                # to the (upper) median; not the tall one
    got = {"angle": 0, "width": 1000, "height": 2000,
           "blocks": [[{"box": [0, 0, 1000, 30], "text": "Hello world"}], [{"box": [0, 100, 500, 130], "text": ""}]]}
    page = scanned.to_page(3, 500, 1000, got)
    assert page.number == 3 and len(page.blocks) == 1                              # a block of empty lines is gone
    half = 5 * pagelines.FONT_BOX / pagelines.CROP_BOX                               # half a point per pixel
    assert page.blocks[0].lines[0].box == pytest.approx((5, 7.5 - half, 495, 7.5 + half))


def _item(text, x, top, width=400, lines=1, indent=0.0, runs_on=False, kind="para"):
    from typeset import reflow
    p = paragraphs.Paragraph(x, top + 12, width, lines, 12.0, 24.0, "times", indent=indent, runs_on=runs_on)
    return reflow.Item(kind, reflow.para_box(p), text, para=p)


def test_reflow_joins_a_manuscripts_lines_and_starts_paragraphs_where_they_are_indented():
    from typeset import reflow
    texts = [_item("New paragraph", 108, 100, 360), _item("goes on.", 72, 124, 200),
             _item("Second one", 108, 148, 360), _item("ends.", 72, 172, 100)]
    out = reflow.joined(texts)
    assert [t.body for t in out] == ["New paragraph goes on.", "Second one ends."]
    nxt = reflow.joined([_item("over the break", 72, 80, 400), _item("Then new", 108, 104, 360)])
    assert nxt[0].continues and not nxt[1].continues


def test_reflow_puts_floats_in_their_column_and_displays_in_their_paragraph():
    from typeset import reflow
    left, right = _item("left text", 72, 100, 200), _item("right text", 300, 100, 200)
    later = _item("left below", 72, 400, 200)
    fig = reflow.Item("figure", (80, 200, 260, 380), "f.pdf", caption="Figure 1")
    assert [i.body for i in reflow.ordered([left, later, right], [fig])] == ["left text", "f.pdf", "left below", "right text"]
    eq = reflow.Item("display", (100, 140, 400, 160), "x = 1", tag="2")
    tex = reflow.body([_item("where", 72, 100), eq, _item("and so", 72, 170)], 400)
    assert tex == "where\n\\begin{equation*}\nx = 1 \\tag{2}\n\\end{equation*}\nand so"
    assert reflow.label_of((0, 0, 10, 10), [("title", (0, 0, 20, 20))]) == "title"
    assert reflow.label_of((0, 0, 10, 10), [("title", (5, 5, 20, 20))]) == "plain text"


def _note_item(runs, top, size, page=1):
    from typeset import reflow
    p = paragraphs.Paragraph(72, top + size, 400, 1, size, size * 1.2, "times", runs=runs)
    return reflow.Item("para", reflow.para_box(p), " ".join(r.text for r in runs), para=p, page=page)


def test_footnotes_are_told_from_running_feet_by_place_size_and_mark():
    from typeset import footnotes
    R = paragraphs.Run
    body = [_note_item([R("Body text")], 100, 10)]
    dropped = [_note_item([R("Running head of the journal")], 20, 8),            # too high on the page
               _note_item([R("3", sup=True), R("A raised mark.")], 600, 8),
               _note_item([R("4 A typed mark.")], 620, 8),
               _note_item([R("goes on here")], 630, 8),                           # the one before going on
               _note_item([R("5")], 640, 5), _note_item([R("A mark on its own.")], 641, 8),
               _note_item([R("12")], 760, 8)]                                     # a page number: no text
    got = footnotes.notes(1, dropped, body, 792)
    assert [(n.mark, n.body) for n in got] == [("3", "A raised mark."), ("4", "A typed mark."), ("", "goes on here"),
                                                ("5", "A mark on its own.")]


def test_footnotes_the_detector_calls_text_are_told_from_body_and_references():
    from typeset import footnotes
    R = paragraphs.Run
    body = _note_item([R("Body text, the most of the page. " * 9)], 100, 10)
    body.body = r"Body text.\textsuperscript{6} And more."
    six, more = _note_item([R("6 One concern")], 600, 10), _note_item([R("goes on here")], 620, 8)
    last = _note_item([R("12 percent of them did")], 640, 10)                    # a number, not a mark in the text
    assert footnotes.among([body, six, more], [], 792) == [six, more]
    assert footnotes.among([body, six, last], [], 792) == []                     # text under it: not at the foot
    assert [n.mark for n in footnotes.notes(1, [six, more], [body], 792, [six, more])] == ["6", ""]
    small = [_note_item([R(f"{k} Smith J. A paper.")], 500 + 20 * k, 8) for k in (1, 2, 3)]
    assert footnotes.among([body, *small], [], 792) == small
    title = _note_item([R("References")], 500, 10)
    title.kind = "heading"
    assert footnotes.among([body, title, *small], [], 792) == []
    dotted = _note_item([R("2. Smith J. A paper.")], 600, 8)
    assert footnotes.among([body, dotted], [], 792) == []


def test_footnotes_go_at_their_marks_or_at_the_end_of_their_page():
    from typeset import footnotes
    first = _note_item([], 100, 10, page=1)
    first.body = r"Before.\textcolor[HTML]{0000FF}{\textsuperscript{7}} After."
    second = _note_item([], 100, 10, page=2)
    second.body = "No mark here."
    found = [footnotes.Note(2, "7", "Seven."), footnotes.Note(2, "", "and more."), footnotes.Note(2, "8", "Eight.")]
    assert footnotes.place([first, second], found) == []
    assert first.body == r"Before.\fn{7}{Seven. and more.} After."           # on the page before, mark kept
    assert second.body == r"No mark here.\fntext{8}{Eight.}"


def _table_page():
    from typeset.source import Block, Font, Line, Page, Word
    f, small = Font("Times-Roman", 10, "#000000"), Font("Times-Roman", 6, "#000000")
    def w(text, x, y, font=f):
        return Word(text, (x, y, x + 6 * len(text), y + (10 if font is f else 6)), font)
    rows = [[w("Group", 100, 100), w("Both", 205, 100), w("columns", 233, 100)],          # a header over two
            [w("Mean", 100, 120), w("1.5", 200, 120), w("2.5", 270, 120), w("a", 288, 120, small)],
            [w("Count", 100, 140), w("10", 200, 140), w("12", 270, 140)],
            [w("Note:", 100, 170), w("all", 136, 170), w("pairs.", 158, 170)]]
    return Page(1, 612, 792, [Block((100, 100, 330, 180), [Line((100, y, 330, y + 10), r) for r, y in
                                                               zip(rows, (100, 120, 140, 170))])])


def test_tables_are_set_as_tabulars_with_spans_rules_and_notes():
    from PIL import Image, ImageDraw
    from typeset import tables
    img = Image.new("L", (612, 792), 255)
    draw = ImageDraw.Draw(img)
    for y in (95, 115, 155):                                           # top rule, under the header, bottom rule
        draw.line((100, y, 330, y), fill=0)
    tex = tables.from_words(_table_page(), (98, 92, 332, 182), img)
    assert tex.startswith("\\begin{tabular}{lcc}\n\\toprule\nGroup & \\multicolumn{2}{c}{Both columns} \\\\\n\\midrule")
    assert "Mean & 1.5 & 2.5\\textsuperscript{a} \\\\" in tex
    assert tex.endswith("\\bottomrule\n\\end{tabular}\\par{\\footnotesize Note: all pairs.}")


def test_the_teachers_html_tables_become_tabulars():
    from typeset import tables
    got = tables.from_html("<table><tr><td>Model</td><td colspan=2>$ \\hat{p} $ and q</td></tr>"
                           "<tr><td>A &amp; B</td><td>0.5</td></tr></table>")
    assert got == ("\\begin{tabular}{lcc}\n\\toprule\nModel & \\multicolumn{2}{c}{$\\hat{p}$ and q} \\\\\n\\midrule\n"
                   "A \\& B & 0.5 &  \\\\\n\\bottomrule\n\\end{tabular}")
    assert tables.from_html("<table><tr><td>one cell</td></tr></table>") is None


def test_maths_takes_the_papers_own_maths_fonts_before_its_text_family():
    assert fonts.maths_family([("ABCDEF+CMMI10", 40), ("NimbusRomNo9L-Regu", 900)], "times") == "lm-roman"
    assert fonts.maths_family([("RMTMI", 30), ("t1-gul-regular", 800)], "times") == "times"
    assert fonts.maths_family([("TimesNewRomanPSMT", 900)], "times") == "times"
    assert fonts.maths_package("times") == r"\usepackage{txfonts}"
    assert fonts.maths_package("lm-roman") == ""


def test_scanned_sideways_regions():
    """A margin stamp running up the page (tall and narrow) is left out; a line of text or a column is kept."""
    from typeset.scanned import sideways
    w, h = 2550, 3300                                   # a letter page at 300 dpi
    assert sideways((963, 321, 984, 684), w, h)         # Hastings 1970's "Downloaded from ..." stamp
    assert not sideways((90, 258, 845, 341), w, h)      # a paragraph
    assert not sideways((90, 100, 480, 900), w, h)      # one column of two


def test_scanned_thin_lines():
    """Bands a third of a line tall between real lines are false lines; the real ones are kept."""
    from typeset.scanned import thin
    boxes = [(63, 461, 460, 465), (65, 462, 461, 475), (54, 474, 454, 478), (53, 475, 461, 488),
             (54, 487, 461, 491), (53, 487, 461, 501), (53, 502, 97, 510)]   # Hastings 1970 page 9
    assert thin(boxes) == [True, False, True, False, True, False, False]
    assert thin([]) == []


def test_running_lines_repeat_at_page_edges():
    """A one-line paragraph at a page's edge that recurs on another page, or a bare page number, is running."""
    from types import SimpleNamespace as P
    from typeset import running
    run = lambda t: [P(text=t)]  # noqa: E731
    def para(text, top, lines=1):
        return P(runs=run(text), lines=lines, top=top)
    box = lambda p: (0, p.top, 100, p.top + 10 * p.lines)  # noqa: E731
    one = [para("168 The American Statistician, August 1992, Vol. 46, No. 3", 750), para("Thus, by taking", 100, 9)]
    two = [para("The American Statistician, August 1992, Vol. 46, No. 3 169", 752), para("can be obtained", 90, 9),
           para("7", 20)]
    three = [para("A heading that is only here", 760), para("text", 100, 9), para("a line mid-page", 400)]
    pages = [running.edges(ps, box, 792) for ps in (one, two, three)]
    got = running.running(pages)
    assert {id(one[0]), id(two[0]), id(two[2])} == got


def test_scanned_inline_maths():
    from typeset import inline, latex, paragraphs, scanmaths, scanned
    from typeset.source import Block, Line
    got = r"\text { If we choose } x _ { k } \in B _ { k } \text { for } k = 1 , 2 \text { then } S . \text { , the }"
    assert scanmaths.parts(got) == [(False, "If we choose"), (True, r"x _ { k } \in B _ { k }"), (False, "for"),
                                    (True, "k = 1 , 2"), (False, "then"), (True, "S ."), (False, ", the")]
    assert scanmaths.parts(r"\text { a } , \text { b }") == [(False, "a,"), (False, "b")]
    assert scanmaths.trusted(r"\text { Hello world }", "Hello world") is None            # no maths: the recognizer's
    assert scanmaths.trusted(r"\text { Let } x = 1", "Let x 5 1") is not None
    assert scanmaths.trusted(r"\text { Something else } y", "Let x 5 1") is None           # the reader lost its way
    assert scanmaths.trusted(r"\text { Let ( x } ) ~ b e }", "Let (x) be") is None          # a \text closed early
    assert scanmaths.trusted(r"\text { states 0, 1,\ldots, S and } y", "states 0, 1, S and y") is None
    assert scanmaths.trusted(r"\text { Let } ^ { c } x", "Let c x") is None                 # a script on nothing
    assert scanmaths.line_points(60, scanned.BOX_SIZE) > 0
    spelled = lambda latex, text: scanmaths.joined(scanmaths.trusted(latex, text) or [(False, text)])  # noqa: E731
    assert spelled(r"\text { PART 4: } I n s t r u c t i o n s :", "PART 4: Instructions:") == r"\text { PART 4: Instructions: }"
    assert spelled(r"W r i t e k = 2", "Write k 5 2") == r"\text { Write } k = 2"
    assert spelled(r"\text { every } R - m o d u l e", "every R-module") == r"\text { every } R \text { -module }"
    for name in ("z y x", "B d D", r"R _ { s p a c e }", "a n n _ { K }"):        # maths, or a name with a script
        assert scanmaths.unspelled(name, "zyx BdD Rspace ann") == [(True, name)]
    assert scanmaths.trusted(r"\text { Let it be } \qquad", "Let it be") is None           # only space: no maths
    got = scanmaths.trusted(r"\text { some kindness. } ^ { 1 6 } \text { Given } ", "some kindness. 16 Given")
    assert got == [(False, "some kindness."), (scanmaths.MARK, "16"), (False, "Given")]
    assert scanmaths.joined(got) == r"\text { some kindness. } ^ { 1 6 } \text { Given }"
    assert scanmaths.joined(scanmaths.based([(False, "K. LAURY"), (True, r"^ { \dagger }")])) == (
        r"\text { K. LAURY } ^ { \dagger }")
    assert scanmaths.based([(False, "risk z"), (True, "_ { 1 }")]) == [(False, "risk"), (True, "z _ { 1 }")]
    assert scanmaths.based([(True, "^ { 2 }"), (True, "x")])[0] == (True, "^ { 2 }")            # no text beside it
    line = Line((0, 0, 300, 14.8), scanned.words("", (0, 0, 300, 14.8), got))
    assert latex.text(paragraphs.paragraph([line], None)) == r"some kindness.\textsuperscript{16} Given"
    module = scanned.words("", (0, 0, 300, 14.8), [(False, "every"), (True, "R"), (False, "-module is")])
    assert latex.text(paragraphs.paragraph([Line((0, 0, 300, 14.8), module)], None)) == "every $R$-module is"
    ws = scanned.words("ignored", (0, 0, 100, 14.8), scanmaths.parts(r"\text { Let } x _ { k } \text { be. }"))
    assert [w.text for w in ws] == ["Let", "x _ { k }", "be."] and ws[1].latex == "x _ { k }" and not ws[0].latex
    p = paragraphs.paragraph([Line((0, 0, 100, 14.8), ws)], None)
    assert latex.text(p) == "Let $x _ { k }$ be."
    assert inline.given(inline.Word("S .", None, True, "latex")) == ("$S$", ".")


def test_a_teacher_table_cell_over_two_rows_keeps_the_columns_under_their_headings():
    from typeset import tables
    got = tables.from_html("<table><tr><td rowspan=2>Condition</td><td colspan=2>Round</td></tr>"
                           "<tr><td>1</td><td>All</td></tr><tr><td>Rank</td><td>32.7</td><td>12.55</td></tr></table>")
    assert got == ("\\begin{tabular}{lcc}\n\\toprule\nCondition & \\multicolumn{2}{c}{Round} \\\\\n & 1 & All \\\\\n"
                   "\\midrule\nRank & 32.7 & 12.55 \\\\\n\\bottomrule\n\\end{tabular}")
    last = tables.filled([[("a", 1, 1), ("b", 1, 2)], [("c", 1, 1)]])
    assert last == [[("a", 1), ("b", 1)], [("c", 1), ("", 1)]]


def test_footnote_marks_read_as_plain_numbers():
    from typeset import footnotes
    body = "the public good. 3 If 3 of them paid."
    assert footnotes.bare(body, "3", "N") == r"the public good.\fn{3}{N} If 3 of them paid."
    assert footnotes.bare("lowest payment. $5$ If", "5", "N") == r"lowest payment.\fn{5}{N} If"
    assert footnotes.bare("(Andreoni, 1993). 10 This", "10", "N") == r"(Andreoni, 1993).\fn{10}{N} This"
    assert footnotes.bare("One. 3 If. Two. 3 But", "3", "N") is None             # which of them?
    assert footnotes.bare("in round 3 of it", "3", "N") is None
    page = _note_item([], 100, 10)
    page.body = "No mark; the page ends in a counterpro-"
    assert footnotes.place([page], [footnotes.Note(1, "4", "Four.")]) == []
    assert page.body == r"No mark; the page ends in a\fntext{4}{Four.} counterpro-"


def test_a_raised_one_read_as_a_speck_marks_the_first_footnote():
    from typeset import footnotes
    R = paragraphs.Run
    body, note = _note_item([R("Large sums.")], 100, 10), _note_item([R("' See Andreoni.")], 600, 8)
    footnotes.first_marked([body, note])
    assert note.body == "' See Andreoni."                                         # no raised 1 on the page
    body.body = r"Large sums.\textsuperscript{1}"
    footnotes.first_marked([body, note])
    assert note.body == "1 See Andreoni." and footnotes.marked(note.para)[0] == "1"


def test_scanned_numbers_and_references_are_not_maths():
    from typeset import scanmaths
    assert scanmaths.numerals("[ 1 9 9 3 ]", "Holt [1993] and") == "[1993]"
    assert scanmaths.numerals("1 9 8 8 b , 3 7 ( 3 )", "December 1988b, 37(3), pp.") == "1988b, 37(3)"
    assert scanmaths.numerals("7 - 1 0", "rounds 7-10 the") == "7-10"
    assert scanmaths.numerals("3 4 7 - 6 9 .", "347-69") == "347-69."
    assert scanmaths.numerals("z = 3", "z = 3") is None and scanmaths.numerals("- 1", "-1") is None
    assert scanmaths.numerals("1 2", "the 1.2 and 123") is None
    assert scanmaths.trusted(r"\text { Experiments } \gamma", "Experiments?") is None
    assert scanmaths.trusted(r"\text { the map } T : W \rightarrow W", "the map T: W ? W") is not None
    assert scanmaths.trusted(r"\text { Review, June 1989, } x ( 3 ) \text { , pp. 335-84. }",
                             "Review, June 1989, 79(3), pp. 335-84.") is None


def test_parts_of_a_paragraph_join_over_a_hyphen_and_references_stay_apart():
    from typeset import reflow
    assert reflow.run_on("the counterpro-", "posals, again") == "the counterproposals, again"
    assert reflow.run_on("on reciproc-", "Ity.") == "on reciprocity."
    assert reflow.run_on("the Pareto-", "Nash case") == "the Pareto- Nash case"
    def entry(top, hang):
        p = paragraphs.Paragraph(72, top + 10, 200, 2, 10, 12, "times", hang=hang, runs=[paragraphs.Run("Entry")])
        return reflow.Item("para", reflow.para_box(p), "Entry", para=p)
    new = paragraphs.Paragraph(72, 60, 200, 1, 10, 12, "times", indent=10, runs=[paragraphs.Run("Indented")])
    new = reflow.Item("para", reflow.para_box(new), "Indented", para=new)
    assert len(reflow.joined([new, entry(100, 0), entry(124, 0)])) == 2
    assert len(reflow.joined([new, entry(100, 9), entry(124, 9)])) == 3


def test_an_upright_word_is_the_recognizers():
    from typeset import scanmaths
    assert scanmaths.upright(r"\mathrm { E v i d e n c e } ^ { \infty }", "Experimental Evidence.” Mimeo,") == "Evidence.”"
    assert scanmaths.upright(r"\mathrm { P r o b - }", "Gardner, Roy. “Prob-") == "Prob-"
    assert scanmaths.upright(r"\mathrm { V a r }", "the Var of") is None
    assert scanmaths.upright(r"\mathrm { E v i d e n c e }", "nothing like it") is None


def test_a_numbers_digits_are_set_together():
    from typeset import scanmaths
    assert scanmaths.tight("z = 3 . 7 7 2") == "z = 3.772"
    assert scanmaths.tight(r"x _ { 1 2 } + 3 , 4") == r"x _ { 12 } + 3 , 4"
    assert scanmaths.tight(r"8 ' '") == "8 ''" and scanmaths.tight(r"x ' ^ { 2 }") == r"x '^ { 2 }"


def test_a_dropped_note_as_large_as_the_text_is_told_by_its_mark():
    from typeset import footnotes
    R = paragraphs.Run
    body = _note_item([R("By James Andreoni"), R("*", sup=True)], 100, 10)
    body.body = r"By James Andreoni\textsuperscript{*}"
    note = _note_item([R("*Department of Economics.")], 600, 10)
    assert [(n.mark, n.body) for n in footnotes.notes(1, [note], [body], 792)] == [("*", "Department of Economics.")]
    assert footnotes.notes(1, [note], [_note_item([R("Body text")], 100, 10)], 792) == []
    apart = _note_item([R("*"), R("Department of Economics.")], 600, 8)
    number = _note_item([R("89 I")], 760, 8)
    assert [(n.mark, n.body) for n in footnotes.notes(1, [apart, number], [body], 792)] == \
        [("*", "Department of Economics.")]


def test_a_formulas_picture_is_cut_at_the_spaces_around_it():
    from PIL import Image, ImageDraw
    from typeset import rescue
    img = Image.new("L", (1000, 200), 255)
    draw = ImageDraw.Draw(img)
    for x0, x1 in ((100, 200), (230, 300), (308, 400), (430, 600)):     # a word, a formula in two parts, a word
        draw.rectangle((x0, 80, x1, 110), fill=0)
    points = lambda *px: tuple(v * 72 / 300 for v in px)  # noqa: E731
    for left, right in ((230, 400), (212, 385), (250, 425)):              # its place worked out right, and a little off
        x0, _, x1, _ = rescue.snug(img, points(left, 70, right, 120))
        assert (round(x0 * 300 / 72), round(x1 * 300 / 72)) == (228, 403)


def test_pieces_that_do_not_compile_are_found_one_run_each():
    from typeset import rescue
    asked = []
    def compile_tex(tex):                       # a log that stops at the first piece with "bad" in it
        asked.append(tex)
        log = ""
        for part in tex.split(r"\typeout{")[1:]:
            log += part.split("}")[0] + "\n"
            if "bad" in part:
                return log + "! Double superscript.\n"
        return log
    tex = r"\documentclass{article}\begin{document}x\end{document}"
    assert rescue.refused(tex, ["$a$", "$bad$", "$b$", "$bad$", "$c bad$"], compile_tex) == {"$bad$", "$c bad$"}
    assert len(asked) == 2
    assert rescue.refused(tex, ["$a$"], lambda t: "! no such package") == set()


def test_a_refused_formula_is_set_as_its_picture_and_flagged():
    from typeset import latexscore, rescue
    R = paragraphs.Run
    p = paragraphs.Paragraph(0, 10, 100, 1, 10, 12, "times", runs=[
        R("when"), R("x ^ { 2 } ^ { 3 } ,", latex=True, picture=r"\unread{page-001-inline-1.pdf}{3.5bp}"), R("holds")])
    assert latex.text(p) == r"when \unread{page-001-inline-1.pdf}{3.5bp} holds"
    tex = rescue.header("\\usepackage{xcolor}\n\\begin{document}\n" + latex.text(p) + "\n\\end{document}\n",
                        [rescue.flag(1, "inline formula", "x ^ { 2 }\n^ { 3 }")])
    assert rescue.flags(tex) == ["page 1, inline formula, refused: x ^ { 2 } ^ { 3 }"]
    assert tex.index(r"\newcommand\unread") < tex.index(r"\begin{document}")
    assert latexscore.body(tex).split() == ["when", "holds"]


@pytest.mark.skipif(not shutil.which("lualatex"), reason="needs TeX")
def test_tex_names_the_formula_it_refuses(tmp_path):
    from typeset import rescue
    tex = "\\documentclass{article}\n\\usepackage{amsmath}\n\\begin{document}x\\end{document}"
    good, bad = [r"$x^{2}$", "\\[\nx = 1\n\\]", r"\begin{tabular}{cc}a & b\end{tabular}"], \
        [r"$x^{2}^{3}$", r"$\left( x$", r"$\text{ a $", r"\begin{tabular}{c}a & b\end{tabular}", "$\\nosuch$"]
    got = rescue.refused(tex, [good[0], *bad, *good[1:]], lambda t: build.compile_tex(t, tmp_path / "t.pdf"))
    assert got == set(bad)
