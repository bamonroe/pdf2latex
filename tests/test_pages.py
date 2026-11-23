"""Detector-cut training crops: papers as page content, pages' colours, and boxes matched to displays."""
import numpy as np
from PIL import Image

from equations import detected, pages, papers


def test_a_paper_reads_as_headings_prose_and_whole_displays():
    text = ("\\section{Intro}\nLet $x$ be real \\cite{a}.\nWe have\n\\begin{align} a &= b \\\\ c &= d \\end{align}\n"
            "and so on for every case here.\n\\begin{figure}x\\end{figure}")
    items = papers.content(text)
    assert items[0] == ("heading", "Intro")
    assert items[1] == ("text", "Let $x$ be real. We have")
    assert items[2] == ("display", "\\begin{aligned} a & = b \\\\ c & = d \\end{aligned}")
    assert items[3] == ("text", "and so on for every case here.")


def test_a_display_joins_the_paragraph_before_it():
    body = pages.body([("text", "We have"), ("display", "a = b"), ("text", "so done")], numbered=False)
    assert body == "We have\n\\begin{equation*}{\\color{eq1}a = b}\\end{equation*}\nso done\n\n"


def test_each_displays_ink_is_found_by_its_colour():
    a = np.full((100, 200, 3), 255, np.uint8)
    a[10:20, 20:60] = (1, 0, pages.BLUE)
    a[50:70, 100:180] = (2, 0, pages.BLUE)
    a[80:90, 0:10] = 0                      # black text and numbers are no display's
    found = pages.displays_on(Image.fromarray(a))
    assert found == {1: ((100.0, 100.0, 300.0, 200.0), 400), 2: ((500.0, 500.0, 900.0, 700.0), 1600)}


def test_a_box_is_labelled_with_the_displays_wholly_inside_it():
    displays = {1: [(100, 100, 300, 150), 0], 2: [(100, 160, 300, 200), 0], 3: [(100, 500, 300, 560), 0]}
    assert detected.held((100, 100, 300, 200), displays) == ("ok", [1, 2])
    assert detected.held((100, 100, 300, 180), displays) == ("cut", [])
    assert detected.held((100, 300, 300, 400), displays) == ("none", [])


def test_displays_boxed_together_are_one_aligned_label():
    assert detected.joined(["a = b"]) == "a = b"
    two = detected.joined(["a = b", "\\begin{aligned} c & = d \\\\ e & = f \\end{aligned}"])
    assert two == "\\begin{aligned} a = b \\\\ c & = d \\\\ e & = f \\end{aligned}"


def test_only_crops_of_several_lines_are_copied_to_the_long_set(tmp_path):
    import io, json, tarfile
    from equations import pageset
    from equations.build import add
    (tmp_path / "src" / "train").mkdir(parents=True)
    (tmp_path / "src" / "val").mkdir()
    with tarfile.open(tmp_path / "src" / "train" / "0.tar", "w") as tar:
        for key, latex in (("a", "x = y"), ("b", "\\begin{aligned} x \\\\ y \\end{aligned}")):
            add(tar, f"{key}.png", b"png")
            add(tar, f"{key}.json", json.dumps({"latex": latex}).encode())
    assert pageset.longer(tmp_path / "src", tmp_path / "out") == {"train": 1}
    with tarfile.open(tmp_path / "out" / "train" / "0.tar") as tar:
        assert tar.getnames() == ["b.png", "b.json"]
