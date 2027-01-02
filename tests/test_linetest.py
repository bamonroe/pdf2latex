"""The held-out line test (linedata/linetest.py)."""
from linedata import linetest


def row(key, target, maths=True):
    return {"id": key, "crop": f"{key}.png", "read": "", "target": target, "maths": maths}


def test_failed_lines_stay_in_only_as_corrected():
    rows = [row("1-1-9-0", "so $x$ is"), row("1-1-9-1", "so $y$ is"), row("2-1-9-0", "so $z$ is"),
            row("2-1-9-1", "plain words", maths=False)]
    got = linetest.items(rows, {"1-1-9-0"}, {"1-1-9-1": "so $y_1$ is"}, lambda crop: 10.0)
    assert [(i["id"], i["document"], i["fixed"]) for i in got] == [("1-1-9-0", 1, False), ("1-1-9-1", 1, True),
                                                                  ("2-1-9-1", 2, False)]
    assert "y _ { 1 }" in got[1]["latex"]


def test_a_wrong_word_is_not_a_maths_error():
    item = {"latex": r"\text { so } x _ { 1 } \text { is }"}
    right, word, sub = (linetest.marks(item, r) for r in (
        item["latex"], r"\text { sq } x _ { 1 } \text { is }", r"\text { so } x _ { 2 } \text { is }"))
    assert right["exact"] and right["same"] and right["errors"] == 0 and not word["same"]
    as_text = linetest.marks(item, r"\text { so } x _ { 1 } i s")
    assert as_text["same"] and not as_text["exact"]           # the characters are right, which are maths is not
    assert not word["exact"] and word["maths"] and word["errors"] == 1
    assert not sub["maths"] and sub["errors"] == 1


def test_the_interval_resamples_papers():
    items = [{"document": d} for d in (1, 1, 1, 2)]
    wrong, right = ({"exact": e, "maths": e, "same": e, "errors": not e, "tokens": 1} for e in (False, True))
    low, high = linetest.interval(items, [wrong] * 4, [right, right, right, wrong], "exact")
    assert (low, high) == (0.0, 1.0)          # one paper gains wholly, the other not at all
    assert linetest.interval(items, [wrong] * 4, [wrong] * 4, "exact") == (0.0, 0.0)
