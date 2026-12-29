"""Kept readings of the held-out test's lines (linedata/linereadings.py)."""
import pytest

from linedata import linereadings


def items(n):
    return [{"id": str(k), "points": 10.0} for k in range(n)]


def test_only_new_lines_are_missing_and_order_is_kept(tmp_path):
    path = tmp_path / "read.jsonl"
    linereadings.add(items(3), ["a", "b", "c"], path, "m")
    with open(path, "a") as f:
        f.write('{"id": "3')                                   # a write cut short by a stop
    new = linereadings.missing(items(5), path, "m")
    assert [i["id"] for i in new] == ["3", "4"]
    linereadings.add(new, ["d", "e"], path, "m")
    assert linereadings.readings(items(5)[::-1], path, "m") == ["e", "d", "c", "b", "a"]
    assert len(linereadings.missing(items(5), path, "other checkpoint")) == 5


def test_a_reading_short_is_an_error_and_so_is_scoring_unread_lines(tmp_path):
    path = tmp_path / "read.jsonl"
    with pytest.raises(ValueError):
        linereadings.add(items(2), ["a"], path, "m")
    assert not path.exists()
    with pytest.raises(LookupError):
        linereadings.readings(items(2), path, "m")
