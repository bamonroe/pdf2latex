"""Naming glyphs the text layer left without Unicode: glyph names, fixed encodings, decoding, misreads."""
import shutil

import pytest

from glyphs import decode, encodings, names, pdffonts
from typeset import source

needs_tex = pytest.mark.skipif(not shutil.which("kpsewhich"), reason="needs TeX Live's glyph lists")


@needs_tex
def test_glyph_names_read_as_their_fonts_name_them():
    assert names.unicode("summationdisplay") == "∑" and names.unicode("parenleftbigg") == "("
    assert names.unicode("uni2264") == "≤" and names.unicode("u1D6FC") == "\U0001d6fc"
    assert names.unicode("epsilon1", tex=True) == "ϵ"                 # TeX's \epsilon, lunate
    assert names.unicode("phi", tex=True) == "ϕ" and names.unicode("phi") == "φ"   # the lists disagree
    assert names.tex_font("ABCDEF+CMMI10") and not names.tex_font("Times-Roman")


def test_fixed_encodings():
    assert encodings.SYMBOL[0xB3] == "≥" and encodings.SYMBOL[0x61] == "α" and len(encodings.SYMBOL) == 191
    assert encodings.CMSY[0x14] == "≤" and encodings.CMSY[0x6B] == "‖" and encodings.CMSY[0x41] == "\U0001d49c"
    assert encodings.CMMI[0x0B] == "α" and encodings.fixed("XYZ+SymbolMT") is encodings.SYMBOL


@needs_tex
def test_unnamed_characters_are_named_by_font():
    assert decode.char("", "SymbolMT", {}) == "≥"               # symbolic font: U+F000 + code
    assert decode.char("\x14", "ABCDEF+CMSY10", {}) == "≤"
    assert decode.char("", "TimesLTStd-Roman", {}) == "A"             # a text font flagged symbolic
    assert decode.char("", "ptmr8r", {}) == "—"
    assert decode.char("\x05", "X+TeX-RBLMI", {"X+TeX-RBLMI": {5: "Delta1"}}) == "Δ"
    assert decode.text("a\x14b", "CMSY10", {}) == ("a≤b", 1, 0)


@needs_tex
def test_maths_codes_poppler_wrote_bare_are_corrected_only_where_it_guessed():
    assert decode.misread("k", "CMSY10", {}) == "‖"                    # ‖ at the code of k
    assert decode.misread("{", "CMSY10", {}) is None                        # the font has a brace: it is one
    assert decode.misread("k", "CMSY10", {"CMSY10": {}, "": {"CMSY10"}}) is None   # its own ToUnicode: trusted
    assert decode.misread("k", "Times-Roman", {}) is None                   # text fonts are left alone


def test_negation_slashes_compose_with_their_symbol():
    line = source.Line((0, 0, 1, 1), [source.Word(t, (0, 0, 1, 1)) for t in ("β", "̸", "=", "x")])
    source.join_negations(line)
    assert [w.text for w in line.words] == ["β", "≠", "x"]


def test_differences_arrays_give_glyph_names():
    assert pdffonts.differences({"/Differences": [1, "/alpha", "/beta", 40, "/parenleft"]}) == {1: "alpha", 2: "beta", 40: "parenleft"}


def test_letters_in_maths_alphabet_fonts_become_those_alphabets():
    from glyphs import alphabets
    assert alphabets.convert("FH", "X+EUFM10") == "\U0001d509ℌ"           # 𝔉 ℌ
    assert alphabets.convert("Rk", "X+MSBM10") == "ℝk"                    # ℝ; its lower case is other symbols
    assert alphabets.convert("M", "Y+CMSY10") == "ℳ" and alphabets.convert("x", "Times-Italic") == "x"
