"""Review sets for the review desk (reviews/)."""
import json

import pytest

from reviews import equations, recreated, sets, versus


def a_set(root, notes=None):
    (root / "eq").mkdir()
    (root / "eq" / "1.png").write_bytes(b"png")
    items = [sets.item(1, "doc 5", "ink 0.5", [("1.png", "paper")], [("LaTeX", "x ^ { 2 }", True)]),
             sets.item(2, "doc 6", "", [("1.png", "paper")], [("LaTeX", "y", True)])]
    sets.write("eq", "T", "Right?", ("right", "wrong"), ("bold lost",), items, root)
    if notes:
        (root / "eq" / "notes.json").write_text(json.dumps(notes))


def test_a_set_names_the_images_it_holds(tmp_path):
    a_set(tmp_path)
    body = json.loads((tmp_path / "eq" / "items.json").read_text())
    assert body["choices"] == ["right", "wrong"]
    assert body["items"][0]["texts"] == [{"label": "LaTeX", "text": "x ^ { 2 }", "editable": True}]
    with pytest.raises(FileNotFoundError):
        sets.write("eq", "T", "", (), (), [sets.item(3, images=[("gone.png", "")])], tmp_path)
    with pytest.raises(ValueError):
        sets.directory("../eq", tmp_path)


def test_the_summary_tells_verdicts_tags_and_corrections(tmp_path):
    a_set(tmp_path, {"1": {"verdict": "wrong", "tags": ["bold lost"], "note": "theta",
                           "corrections": {"0": "\\boldsymbol { x } ^ { 2 }"}},
                     "2": {"verdict": "right", "tags": [], "note": "", "corrections": {"0": "y"}}})
    lines = sets.summary("eq", tmp_path)
    assert lines[:3] == ["T: 2 of 2 judged", "verdicts: wrong 1, right 1", "tags: bold lost 1"]
    assert lines[3] == "#1 wrong [bold lost] theta\n    corrected LaTeX: \\boldsymbol { x } ^ { 2 }"
    assert lines[4] == "#2 right"


def test_flagged_readings_come_lowest_ink_first(tmp_path):
    rows = [{"document": 7, "page": 2, "equations_ink": {"0": 0.9, "1": 0.4, "2": 0.6},
             "equations_readings": {"0": "a", "1": "b", "2": "c"}, "equations_review": {"1": "b", "2": "c"}},
            {"document": 8, "page": 1}]
    (tmp_path / "results.jsonl").write_text("\n".join(map(json.dumps, rows)) + "\n")
    assert equations.readings(tmp_path / "results.jsonl") == [(0.4, 7, 2, 1, "b"), (0.6, 7, 2, 2, "c")]
    assert [r[-1] for r in equations.readings(tmp_path / "results.jsonl", every=True)] == ["b", "c", "a"]


def test_only_readings_that_differ_beyond_spacing_are_compared(tmp_path):
    def sample(name, readings):
        d = tmp_path / name
        d.mkdir()
        row = {"document": 7, "page": 2, "equations_ink": {"0": 0.9, "1": 0.4, "2": 0.6}, "equations_readings": readings}
        (d / "results.jsonl").write_text(json.dumps(row) + "\n")
        return d
    old = sample("old", {"0": "a + b", "1": "x", "2": "y"})
    new = sample("new", {"0": "a+b", "1": "x^2", "2": "z"})
    assert versus.differing(old, new) == [(0.4, 7, 2, 1, "x", "x^2"), (0.6, 7, 2, 2, "y", "z")]


def test_recreated_pages_come_worst_first_and_skip_failed_compiles(tmp_path):
    rows = [{"document": 1, "page": 2, "compiled": True, "ink": 0.9, "words": 1.0},
            {"document": 1, "page": 3, "compiled": False},
            {"document": 4, "page": 5, "compiled": True, "ink": 0.5, "words": 0.8, "maths_ink": 0.7}]
    (tmp_path / "results.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    got = recreated.pages(tmp_path)
    assert [(r["document"], r["page"]) for r in got] == [(4, 5), (1, 2)]
    assert recreated.info(got[0]) == "ink overlap 0.50, words read back 0.80, maths ink 0.70"
