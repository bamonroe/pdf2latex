"""linedata.labels: the text layers' wrong labels put right or refused."""
import json
import tarfile
from collections import Counter
from io import BytesIO

import pytest

from common.shards import samples
from linedata import labels

WORDS = Counter({"the": 900, "recursive": 50, "construction": 90, "an": 500, "analytical": 60, "view": 90, "of": 900,
                 "case": 90, "first": 400, "field": 300, "treatments": 90, "miller": 40, "and": 900, "are": 900,
                 "a": 900, "statement": 90, "restatement": 60, "industrial": 40})


@pytest.mark.parametrize("read, meant", [
    ("T HE R ECURSIVE C ONSTRUCTION : All of the", "THE RECURSIVE CONSTRUCTION: All of the"),
    ("A N A NALYTICAL V IEW OF I NDUSTRIAL", "AN ANALYTICAL VIEW OF INDUSTRIAL"),
    ("M ILLER , L., D. E. M EYER , AND", "MILLER, L., D. E. MEYER, AND"),
    ("A N THE V IEW I N", "AN THE VIEW IN"),
    ("A CASE OF THE", "A CASE OF THE"),
    ("T HE VIEW OF A CASE", "THE VIEW OF A CASE"),
    ("E LISABET", None),
    ("The fi rst f ield of", "The first field of"),
    ("All treatm ents", None),
    ("clear that a re-", "clear that a re-"),
    ("not a re-statement of", "not a re-statement of"),
])
def test_labels_are_mended_or_refused(read, meant):
    assert labels.mended(read, WORDS) == meant


def _tar(path, texts):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(path, "w") as tar:
        for n, t in enumerate(texts):
            meta = json.dumps({"text": t, "math": False, "unmapped": False}).encode()
            for name, data in ((f"1-{n}.png", b"png"), (f"1-{n}.json", meta)):
                info = tarfile.TarInfo(name)
                info.size = len(data)
                tar.addfile(info, BytesIO(data))


def test_a_shard_is_linked_rewritten_or_left_out(tmp_path):
    sound, cut, bad = (tmp_path / f"{n}.tar" for n in (1, 2, 3))
    _tar(sound, ["Slavoj Žižek wrote"] * 30)
    _tar(cut, ["T HE CASE", "treatm ents", "The fi rst"])
    _tar(bad, ["effects Ž Smith, 1991 . ."] * 30)
    out = tmp_path / "out"
    assert labels.clean_shard(sound, out / "1.tar", WORDS)["documents_kept"] == 1
    assert (out / "1.tar").samefile(sound)
    assert labels.clean_shard(cut, out / "2.tar", WORDS) == Counter(documents_changed=1, lines_mended=2, lines_refused=1)
    assert [(m["text"], m.get("repeat")) for _, _, m in samples(out / "2.tar")] == [("THE CASE", 4), ("The first", None)]
    assert labels.clean_shard(bad, out / "3.tar", WORDS)["documents_left_out"] == 1 and not (out / "3.tar").exists()


def test_a_text_layer_that_drops_line_end_hyphens_is_known():
    words = Counter({"treated": 90, "increasing": 200, "the": 900, "view": 90})
    broken = ["the increas", "ing view", "the"] * 5
    assert labels.unhyphened(broken, words)
    assert not labels.unhyphened([t.replace("increas", "increas-") for t in broken], words)
    assert not labels.unhyphened(["the view", "the increasing", "view"] * 5, words)
