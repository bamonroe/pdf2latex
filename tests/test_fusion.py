"""Fusing detector regions with text lines, and the speck filter that cleans scans for the line tool."""
import numpy as np

from layoutbench.fusion import fuse
from layoutbench.tools.despeckle import despeckle

LINES = [[100, 100, 500, 110], [100, 115, 480, 125], [100, 130, 300, 140]]


def test_text_region_takes_x_edges_from_ink_lines_and_y_from_the_detector():
    (r,) = fuse([("plain text", 0.9, [97, 98, 503, 143])], LINES)
    assert r.box == [100, 98, 500, 143] and r.flags == [] and r.lines == [0, 1, 2]


def test_exact_lines_set_every_edge_but_a_far_ink_edge_is_only_flagged():
    (r,) = fuse([("plain text", 0.9, [97, 98, 503, 143])], LINES, lines_are="exact")
    assert r.box == [100, 100, 500, 140]
    stretched = LINES[:2] + [[100, 130, 560, 140]]  # a blot drags the last line's right edge out
    (r,) = fuse([("plain text", 0.9, [97, 98, 503, 143])], stretched)
    assert r.box[2] == 503 and r.flags == ["extent"]


def test_flags_for_empty_regions_leftover_lines_gaps_splits_and_label_clashes():
    regions = fuse([("plain text", 0.9, [97, 98, 503, 128]), ("title", 0.5, [98, 99, 502, 127]),
                    ("plain text", 0.8, [600, 600, 900, 700]), ("plain text", 0.7, [97, 129, 303, 141])],
                   LINES + [[100, 300, 400, 310], [100, 312, 380, 322]], blocks=[0, 0, 0, 1, 1])
    by_box = {tuple(r.box[:2]): r for r in regions}
    assert by_box[(100, 98)].flags == ["overlap"] and by_box[(100, 98)].alt == "title"
    assert by_box[(100, 129)].flags == ["split"]  # one line cut from the paragraph above, same block
    assert by_box[(600, 600)].flags == ["no-lines"]
    left = [r for r in regions if "lines-only" in r.flags]
    assert len(left) == 1 and left[0].box == [100, 300, 400, 322] and left[0].label == "text"
    (gappy,) = fuse([("plain text", 0.9, [97, 98, 503, 400])], [LINES[0], [100, 380, 500, 390]])
    assert gappy.flags == ["gap"]


def test_despeckle_removes_small_clusters_only():
    page = np.full((60, 60), 255, dtype=np.uint8)
    page[5:8, 5:8] = 0        # 9-pixel speck
    page[20:40, 20:40] = 0    # 400-pixel glyph
    out = despeckle(page, size=30)
    assert out[5:8, 5:8].min() == 255 and out[20:40, 20:40].max() == 0
    assert (page[5:8, 5:8] == 0).all()  # the input is not modified


def test_a_region_inside_another_regions_line_is_not_flagged_empty():
    formula, number = ("isolate_formula", 0.9, [100, 99, 450, 112]), ("formula_caption", 0.8, [470, 101, 499, 109])
    regions = fuse([formula, number], [[100, 100, 500, 110]], lines_are="exact")
    assert [r.flags for r in regions] == [[], []] and regions[0].lines == [0]


def test_abandon_regions_become_header_footer_or_footnote_by_position():
    regions = fuse([("abandon", 0.9, [100, 40, 300, 50]), ("plain text", 0.9, [100, 100, 900, 700]),
                    ("abandon", 0.8, [100, 800, 900, 860]), ("abandon", 0.8, [100, 950, 200, 960]),
                    ("abandon", 0.7, [920, 300, 990, 400])], [], lines_are="exact")
    assert {tuple(r.box): r.label for r in regions} == {
        (100, 40, 300, 50): "header", (100, 100, 900, 700): "plain text", (100, 800, 900, 860): "footnote",
        (100, 950, 200, 960): "footer", (920, 300, 990, 400): "abandon"}
    assert all(r.alt == "abandon" for r in regions if r.label in ("header", "footer", "footnote"))


def test_adjudication_policies():
    from layoutbench.adjudicate import apply
    regions = [{"label": "plain text", "flags": []}, {"label": "footer", "flags": ["extent"]}]
    answers = {0: "footnote", 1: "noise"}
    assert [r["label"] for r in apply(regions, answers, "fused")] == ["plain text", "footer"]
    assert [r["label"] for r in apply(regions, answers, "all")] == ["footnote", "noise"]
    assert [r["label"] for r in apply(regions, answers, "unless-noise")] == ["footnote", "footer"]
    assert [r["label"] for r in apply(regions, answers, "flagged")] == ["plain text", "noise"]
