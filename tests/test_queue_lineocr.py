"""scripts/queue-lineocr.py: the chunks' jobs."""
import importlib.util
import json
from pathlib import Path

spec = importlib.util.spec_from_file_location("queue_lineocr", Path(__file__).parents[1] / "scripts/queue-lineocr.py")
queue = importlib.util.module_from_spec(spec)
spec.loader.exec_module(queue)


def test_only_the_first_chunk_starts_from_another_run():
    args = ["--init", "run1", "--steps", "40"]
    first, later = queue.job("run2", 20, 0, args), queue.job("run2", 40, 20, args)
    assert first["command"][4:] == ["--init", "/init/run1.pt", "--steps", "40", "--stop-at", "20"]
    assert later["command"][4:] == ["--steps", "40", "--stop-at", "40"]
    assert [m["target"] for m in first["mounts"]] == ["/code", "/data", "/out", "/init"]
    assert later["mounts"][-1] == {"volume": "pdf2latex-lineocr-run2", "path": "20", "target": "/prev"}


def test_only_paragraphs_without_maths_are_compared():
    read = "\n".join(json.dumps({"id": i, "lines": [{"text": "the rec-"}, {"text": "ord is"}]}) for i in "abc")
    got = queue.paragraphs(read, {"a": "the record  is", "b": "the $ x $ is"})
    assert got == {"a": ("the record is", "the record is")}
