"""typeset.remember: readings kept between runs."""
from PIL import Image

from typeset import remember


def test_answers_are_asked_for_once(tmp_path, monkeypatch):
    model, asked = tmp_path / "m.pt", []
    model.write_bytes(b"weights")
    def ask(indices):
        asked.append(indices)
        return [f"answer {i}" for i in indices]
    monkeypatch.delenv("TYPESET_READINGS", raising=False)
    remember.answers("lines", model, ["a"], ask)
    monkeypatch.setenv("TYPESET_READINGS", str(tmp_path / "kept"))
    assert remember.answers("lines", model, ["a", "b"], ask) == ["answer 0", "answer 1"]
    assert remember.answers("lines", model, ["b", "c"], ask) == ["answer 1", "answer 1"]
    assert asked == [[0], [0, 1], [1]]       # nothing kept without the folder; then only what is new


def test_keys_tell_images_and_sizes_apart():
    a, b = Image.new("L", (4, 2), 0), Image.new("L", (2, 4), 0)
    assert len({remember.key(a, 10), remember.key(b, 10), remember.key(a, 11)}) == 3
    assert remember.key(a, 10) == remember.key(a.copy(), 10)
