"""Kept readings of the held-out test's lines (linedata/linereadings.py)."""
import pytest

from linedata import linereadings


def items(n):
    return [{"id": str(k), "points": 10.0, "crop": f"{k}.png"} for k in range(n)]


def test_only_new_lines_are_read_and_order_is_kept(tmp_path):
    seen = []

    def read(batch):
        seen.extend(i["id"] for i in batch)
        return ["x _ { " + i["id"] + " }" for i in batch]
    path, quiet = tmp_path / "read.jsonl", lambda m: None
    linereadings.readings(items(60), path, "a", read, quiet)
    with open(path, "a") as f:
        f.write('{"id": "6')                       # a write cut short by a stop
    seen.clear()
    got = linereadings.readings(items(100), path, "a", read, quiet)
    assert sorted(seen, key=int) == [str(k) for k in range(60, 100)]
    assert got == ["x _ { " + str(k) + " }" for k in range(100)]
    seen.clear()
    linereadings.readings(items(3), path, "b", read, quiet)          # another checkpoint reads them again
    assert len(seen) == 3


def test_a_batch_missing_a_reading_is_an_error(tmp_path):
    with pytest.raises(ValueError):
        linereadings.readings(items(2), tmp_path / "read.jsonl", "a", lambda b: ["x"], lambda m: None)
