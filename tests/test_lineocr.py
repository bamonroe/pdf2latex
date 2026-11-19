"""Line recognizer: labels, the character set, batching, metrics, and (where torch is installed) the model."""
import io
import json
import tarfile

import numpy as np
import pytest
from PIL import Image, ImageDraw

from lineocr import charset, data, metrics, shards


def test_labels_are_normalized_but_keep_what_looks_different():
    assert charset.normalize("été​  a b‐c “q”") == "été a b-c “q”"
    assert not charset.plain({"math": True, "unmapped": False})


def test_charset_encodes_and_ctc_decodes():
    cs = charset.Charset.from_counts({"a": 60, "b": 60, "z": 3})
    assert len(cs) == 3 and not cs.covers("az")
    a, b = cs.encode("ab")
    assert cs.decode([a, a, 0, a, b, b, 0]) == "aab"


def test_batches_group_similar_widths_within_budget():
    items = [(str(w), np.zeros((data.HEIGHT, w), np.float32), [1], "x") for w in (100, 900, 120, 880, 110)]
    got = list(data.batches(items, 2000))
    assert all(len(b) * max(it[1].shape[1] for it in b) <= 2000 for b in got)
    assert sorted(it[0] for it in got[0]) == ["100", "110", "120"]
    images, widths, targets, lengths, texts, keys = data.collate(got[0])
    assert images.shape == (3, 1, data.HEIGHT, 120) and targets == [1, 1, 1]


def test_lines_read_from_a_shard_skip_maths_and_uncovered_text(tmp_path):
    (tmp_path / "val").mkdir()
    img = Image.new("L", (400, 60), 255)
    ImageDraw.Draw(img).text((10, 20), "ab ab", fill=0)
    buf = io.BytesIO()
    img.save(buf, "PNG")
    with tarfile.open(tmp_path / "val" / "1.tar", "w") as tar:
        for key, meta in [("1-0001-000", {"text": "ab ab", "math": False, "unmapped": False}),
                          ("1-0001-001", {"text": "ab", "math": True, "unmapped": False}),
                          ("1-0001-002", {"text": "abz", "math": False, "unmapped": False})]:
            for name, blob in [(key + ".png", buf.getvalue()), (key + ".json", json.dumps(meta).encode())]:
                info = tarfile.TarInfo(name)
                info.size = len(blob)
                tar.addfile(info, io.BytesIO(blob))
    assert [k for k, *_ in shards.samples(tmp_path / "val" / "1.tar", images=False)] == ["1-0001-000", "1-0001-001", "1-0001-002"]
    cs = charset.Charset("ab ")
    got = list(data.lines(tmp_path, "val", cs, damage="heavy"))
    assert [(k, t) for k, _, _, t in got] == [("1-0001-000", "ab ab")]
    again = list(data.lines(tmp_path, "val", cs, damage="heavy"))
    assert got[0][1].shape[0] == data.HEIGHT and np.array_equal(got[0][1], again[0][1])


def test_error_rates():
    r = metrics.Rates()
    r.add("the cat", "the cut")
    r.add("ok", "ok")
    assert r.summary() == {"lines": 2, "cer": round(1 / 9, 4), "wer": round(1 / 3, 4), "exact": 0.5}


def test_model_gives_a_frame_per_four_columns():
    torch = pytest.importorskip("torch")
    from lineocr.model import LineOCR
    model = LineOCR(10, dim=32, layers=1, heads=2).eval()
    logp, frames = model(torch.zeros(2, 1, data.HEIGHT, 64), [64, 40])
    assert logp.shape == (2, 16, 10) and frames.tolist() == [16, 10]
