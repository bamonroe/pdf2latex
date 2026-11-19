"""The equation test sets: well formed, and every label compiles."""
import shutil
from pathlib import Path

import pytest

from eqbench.crops import load

SETS = sorted(Path(__file__).resolve().parents[1].glob("eqbench/sets/*.jsonl"))


@pytest.mark.parametrize("path", SETS, ids=lambda p: p.stem)
def test_sets_are_well_formed(path):
    entries = load(path)
    assert len({e["id"] for e in entries}) == len(entries)
    for e in entries:
        assert {"id", "pdf", "page", "box", "latex"} <= set(e)
        x0, y0, x1, y1 = e["box"]
        assert 0 <= x0 < x1 <= 1000 and 0 <= y0 < y1 <= 1000


@pytest.mark.skipif(not shutil.which("pdflatex"), reason="needs pdfLaTeX")
@pytest.mark.parametrize("path", SETS, ids=lambda p: p.stem)
def test_every_label_compiles(path):
    from equations.render import render
    entries = load(path)
    images = render([e["latex"] for e in entries], "cm", 10, 72)
    assert [e["id"] for e, im in zip(entries, images) if im is None] == []
