"""The equation reader's tokens, scaling and model shapes, and the test-set score."""
import numpy as np
import pytest
from PIL import Image

from eqbench.score import Score, loose
from eqreader import vocab as V
from eqreader.data import EM, MIXES, bare_array, STRIDE, batches, collate, em_pixels, prepare, rounds


def test_tokens_round_trip_and_spell_out_text():
    latex = r"f ( x ) = 1 \quad \text { if x is odd } , \frac { a } { b }"
    tokens = V.tokenize(latex)
    assert "odd" not in tokens and V.SPACE in tokens and "\\frac" in tokens
    assert V.detokenize(tokens) == latex


def test_vocab_leaves_out_unknown_tokens():
    vocab = V.Vocab([*V.SPECIAL, "x", "=", "1"])
    assert vocab.decode(vocab.encode("x = 1") + [V.EOS, 3]) == "x = 1"
    assert vocab.encode("x = 2") is None


def test_scaling_puts_the_em_at_em_pixels():
    assert em_pixels({"renderer": "pdflatex", "size": 10, "dpi": 288}) == 40
    assert em_pixels({"renderer": "typewriter", "size": 10, "dpi": 72}) == 12
    x = prepare(Image.new("L", (100, 40), 255), EM / 40, pad=2)
    assert x.shape == (round(40 * EM / 40) + 4, round(100 * EM / 40) + 4) and x.max() == 0


def test_batches_keep_to_the_budget_and_collate_pads_to_the_stride():
    items = [(k, np.ones((20 + k, 50 + 10 * k), np.float32), [3] * (k + 1), "") for k in range(30)]
    for b in batches(items, 20000):
        images, sizes, tokens, _, _ = collate(b)
        assert len(b) == 1 or len(b) * max(h for h, _ in sizes) * max(w for _, w in sizes) <= 20000
        assert images.shape[2] % STRIDE == 0 and images.shape[3] % STRIDE == 0
        assert (tokens[:, 0] == V.BOS).all()


def test_model_reads_a_batch():
    torch = pytest.importorskip("torch")
    from eqreader.model import EquationReader
    model = EquationReader(10, dim=32, enc_layers=1, dec_layers=1, heads=2, max_len=12).eval()
    images = torch.zeros(2, 1, 32, 64)
    logits = model(images, [(32, 64), (24, 40)], torch.ones(2, 5, dtype=torch.long))
    assert logits.shape == (2, 5, 10)
    assert all(len(r) <= 11 for r in model.greedy(images, [(32, 64), (24, 40)]))


def test_loose_tokens_ignore_spelling():
    assert loose(r"\mathrm{pr}\{X \le j\}") == loose(r"\mathrm { p r } \left\{ X \leq j \right\}")
    s = Score()
    s.add("a + b", "a + b")
    s.add("a + b", "a - b")
    assert s.summary() == {"equations": 2, "ter": round(1 / 6, 4), "exact": 0.5}


def test_mixes_read_real_equations_twice_as_often():
    assert rounds([1, 1, 2, 2]) == [0, 1, 2, 3, 2, 3]
    weights = [w for _, w in MIXES["real"].values()]
    assert sum(w for w in weights if w == 2) == 2 * sum(w for w in weights if w == 1)


def test_batches_keep_to_a_token_budget():
    items = [(k, np.ones((20, 50), np.float32), [3] * 98, "") for k in range(10)]
    assert all(len(b) <= 3 for b in batches(items, 10 ** 9, tokens=300))


def test_bare_arrays_are_left_out_but_fenced_matrices_kept():
    assert bare_array(r"\begin{matrix} a & = & b \\ & = & c \end{matrix}")
    assert not bare_array(r"A = \left ( \begin{matrix} 1 & 0 \\ 0 & 1 \end{matrix} \right )")
    assert not bare_array(r"A = \begin{pmatrix} 1 \end{pmatrix}")


def test_a_warm_start_carries_weights_over_token_by_token(tmp_path):
    torch = pytest.importorskip("torch")
    from eqreader.model import EquationReader
    from eqreader.train import warm_start
    old = EquationReader(5, dim=32, enc_layers=1, dec_layers=1, heads=2)
    torch.save({"model": old.state_dict(), "tokens": ["<pad>", "<s>", "</s>", "a", "b"]}, tmp_path / "old.pt")
    new = EquationReader(6, dim=32, enc_layers=1, dec_layers=1, heads=2)
    warm_start(new, V.Vocab(["<pad>", "<s>", "</s>", "b", "&", "a"]), tmp_path / "old.pt")
    assert torch.equal(new.embed.weight[5], old.embed.weight[3]) and torch.equal(new.embed.weight[3], old.embed.weight[4])
    assert torch.equal(new.place.weight, old.place.weight)


def test_a_warm_start_keeps_its_models_size_unless_told(tmp_path):
    torch = pytest.importorskip("torch")
    from eqreader.model import EquationReader
    from eqreader.train import DEFAULTS, shape
    old = EquationReader(5, dim=32, enc_layers=1, dec_layers=3, heads=2)
    torch.save({"model_config": old.config}, tmp_path / "old.pt")
    unset = {**DEFAULTS, "dim": None, "enc_layers": None, "dec_layers": None, "heads": None}
    assert shape({**unset, "init": str(tmp_path / "old.pt")}) == {"dim": 32, "enc_layers": 1, "dec_layers": 3, "heads": 2}
    assert shape({**unset, "init": str(tmp_path / "old.pt"), "dim": 64})["dim"] == 64
    assert shape(unset)["dim"] == DEFAULTS["dim"]


def test_a_reading_caught_in_a_loop_is_cut_to_one_copy():
    pytest.importorskip("torch")
    from eqreader.model import looping
    assert looping([1, 5, 6, 7, 8, 9]) is None
    assert looping([1, 5] + [7] * 6) == 3
    row = [1, 5] + [7, 8, 9, 10] * 3
    assert row[:looping(row)] == [1, 5, 7, 8, 9, 10]
    assert looping([1, 5, 6, 5, 6]) is None


def test_labels_lose_the_spacing_a_crop_cannot_show():
    from eqreader.data import trim
    assert trim(r"\quad - 2 F \,") == "- 2 F"
    assert trim(r"\begin{aligned} a & = b \\ & \quad + c \end{aligned}") == r"\begin{aligned} a & = b \\ & \quad + c \end{aligned}"


def test_a_one_line_reading_loses_its_aligned_wrapper():
    assert V.one_line(r"\begin{aligned} a & = b \end{aligned}") == "a = b"
    two = r"\begin{aligned} a & = b \\ & = c \end{aligned}"
    assert V.one_line(two) == two
    assert V.one_line(r"\begin{aligned} A = \begin{pmatrix} 1 & 2 \\ 3 & 4 \end{pmatrix} \end{aligned}") == \
        r"A = \begin{pmatrix} 1 & 2 \\ 3 & 4 \end{pmatrix}"


def test_an_environment_is_one_loose_token():
    assert loose(r"\begin{aligned} a \end{aligned}") == [r"\begin{aligned}", "a", r"\end{aligned}"]


def test_a_training_crop_is_framed_like_a_test_crop():
    import random
    from eqreader import scan
    eq = Image.new("L", (120, 30), 255)
    eq.paste(0, (10, 5, 110, 25))
    line = Image.new("L", (300, 20), 0)
    tall = [scan.surround(eq, random.Random(i), [line], EM) for i in range(40)]
    assert all(t.width >= eq.width + 2 and t.height >= eq.height + 2 for t in tall)
    clipped = [t for t in tall if min(t.getpixel((x, 0)) for x in range(t.width)) == 0]
    assert 5 < len(clipped) < 35                      # a line above now and then, its ink at the edge
    assert scan.scanned(eq, 7, [line], EM).tobytes() == scan.scanned(eq, 7, [line], EM).tobytes()
    grey = [scan.texture(eq, random.Random(i)) for i in range(20)]
    assert any(min(g.getdata()) > 0 or max(g.getdata()) < 255 for g in grey)   # grey paper or ink


def test_a_space_outside_text_is_read_as_a_tie():
    from eqreader import vocab as V
    tokens = ["\\mathrm", "{", "p", "a", "y", V.SPACE, "i", "f", "}"]
    assert V.detokenize(tokens) == "\\mathrm { p a y ~ i f }"
