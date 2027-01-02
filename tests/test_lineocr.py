"""Line recognizer: labels, the character set, batching, metrics, and (where torch is installed) the model."""
import io
import json
import tarfile

import numpy as np
import pytest
from PIL import Image, ImageDraw

from common import metrics, shards
from lineocr import charset, data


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
    (tmp_path / "val").rename(tmp_path / "train")
    meta = {"text": "ab ab", "math": False, "unmapped": False, "repeat": 3}
    with tarfile.open(tmp_path / "train" / "1.tar", "w") as tar:
        for name, blob in [("1-0001-000.png", buf.getvalue()), ("1-0001-000.json", json.dumps(meta).encode())]:
            info = tarfile.TarInfo(name)
            info.size = len(blob)
            tar.addfile(info, io.BytesIO(blob))
    assert len(list(data.lines(tmp_path, "train", cs, shuffle=True))) == 3 and len(list(data.lines(tmp_path, "train", cs))) == 1
    assert got[0][1].shape[0] == data.HEIGHT and np.array_equal(got[0][1], again[0][1])


def test_a_line_ending_in_a_broken_word_is_read_more_often():
    from lineocr import data
    assert data.BROKEN.search("will come increas-") and not data.BROKEN.search("pages 10-") and not data.BROKEN.search("a-b")


def test_error_rates():
    r = metrics.Rates()
    r.add("the cat", "the cut")
    r.add("ok", "ok")
    assert r.summary() == {"lines": 2, "cer": round(1 / 9, 4), "wer": round(1 / 3, 4), "exact": 0.5}


def test_weights_are_adopted_by_character():
    torch = pytest.importorskip("torch")
    from lineocr import train
    from lineocr.model import LineOCR
    old, new = (LineOCR(n, dim=32, layers=1, heads=2) for n in (4, 3))
    fresh = new.out.bias[2].item()
    train.adopt(new, charset.Charset("cz"), {"chars": list("abc"), "model": old.state_dict()})
    assert torch.equal(new.out.weight[1], old.out.weight[3]) and torch.equal(new.out.weight[0], old.out.weight[0])
    assert new.out.bias[2].item() == fresh and torch.equal(new.project.weight, old.project.weight)


def test_model_gives_a_frame_per_four_columns():
    torch = pytest.importorskip("torch")
    from lineocr.model import LineOCR
    model = LineOCR(10, dim=32, layers=1, heads=2).eval()
    logp, frames = model(torch.zeros(2, 1, data.HEIGHT, 64), [64, 40])
    assert logp.shape == (2, 16, 10) and frames.tolist() == [16, 10]


def page_of_lines(tilt=0.0):
    """A white page with three ruled-off 'lines' of block letters, and a speck far off to the right."""
    img = Image.new("L", (1200, 600), 255)
    d = ImageDraw.Draw(img)
    for row, y in enumerate((100, 200, 300)):
        for k in range(12):
            x = 100 + 70 * k
            d.rectangle([x, y, x + 40, y + 30], fill=0)          # x-height body
            if k % 3 == 0:
                d.rectangle([x, y - 15, x + 8, y], fill=0)       # an ascender
    d.rectangle([1150, 205, 1152, 207], fill=0)                  # a speck
    d.rectangle([100, 420, 1000, 424], fill=0)                   # a rule
    return img.rotate(tilt, resample=Image.BICUBIC, fillcolor=255) if tilt else img


def test_line_finder_straightens_and_frames_lines_like_training_crops():
    from lineocr import pagelines
    img = page_of_lines(1.0)
    assert abs(pagelines.tilt(img) - 1.0) <= 0.2
    _, _, lines = pagelines.find(page_of_lines(), [("plain text", (50, 100, 950, 800)), ("figure", (0, 0, 1000, 1000))])
    assert len(lines) == 3                                       # the rule is no line; the figure is skipped
    x0, y0, x1, y1 = lines[1]
    ink = 46                                                     # ascender top to body bottom
    assert abs((y1 - y0) - (1 + 2 * 0.25) * pagelines.CROP_BOX * ink) < 10
    assert x1 < 1100                                             # the speck is not part of the line


def test_regions_merge_when_they_overlap_and_read_by_column():
    from lineocr import pagelines
    assert pagelines.merged([(0, 0, 10, 10), (5, 5, 20, 20), (30, 30, 40, 40)]) == [[0, 0, 20, 20], [30, 30, 40, 40]]
    left, right, wide = (50, 300, 480, 600), (520, 200, 950, 600), (50, 100, 950, 150)
    assert pagelines.reading_order([right, left, wide]) == [wide, left, right]


def test_a_rule_is_one_unbroken_stroke_and_bold_type_is_not():
    import numpy as np
    from lineocr import pagelines
    mask = np.zeros((3, 100), bool)
    mask[0, 5:95] = True                                   # a rule
    mask[1, :] = True
    mask[1, ::10] = False                                  # a row of close bold letters: as much ink, in pieces
    assert pagelines.rules(mask).tolist() == [True, False, False]


def test_lines_side_by_side_in_close_columns_are_not_one_line_found_twice():
    from lineocr import pagelines
    left, right = (100, 50, 1035, 140), (1030, 52, 1900, 142)   # padding overlaps by 5 pixels
    assert not pagelines.overlaps(left, right)
    assert pagelines.overlaps(left, (400, 55, 1200, 145))       # the same line in two overlapping regions


def test_line_data_takes_named_glyphs_only_when_none_are_left():
    from types import SimpleNamespace as NS
    from linedata import glyphnames, textlayer
    lines = [textlayer.Line((10.0, 20.0, 200.0, 30.0), "\x11 x"), textlayer.Line((10.0, 40.0, 200.0, 50.0), "plain")]
    lines[0].unmapped, lines[0].math = True, True
    page = NS(blocks=[NS(lines=[NS(box=(10.0, 20.0, 200.0, 30.0), words=[NS(text=")"), NS(text="x")])])])
    assert glyphnames.named("doc.pdf", 1, lines, read=lambda pdf, page_: page) == (1, 0)
    assert (lines[0].text, lines[0].unmapped) == (") x", False)
    assert lines[1].text == "plain"
