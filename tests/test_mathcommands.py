"""Maths characters as native LaTeX commands: the generated table, letters by rule, and every command alone."""
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import pytest

from typeset import latex, mathcommands, paragraphs

ROOT = Path(__file__).resolve().parents[1]
needs_tex = pytest.mark.skipif(not shutil.which("lualatex"), reason="needs LuaLaTeX")


def test_symbols_and_letters_become_commands():
    m = mathcommands.command
    assert (m("\u2264"), m("\u227f"), m("\u2211"), m("\u2208"), m("\u221a")) == ("\\leq", "\\succsim", "\\sum", "\\in", "\\surd")
    assert (m("\u03b1", True), m("\u03b1"), m("\u0394", True), m("\u0394")) == ("\\alpha", "\\upalpha", "\\varDelta", "\\Delta")
    assert all(m(c) for c in "ΓΔΘΛΞΠΣΦΨΩ") and m("Λ") == "\\Lambda"     # Unicode spells it LAMDA
    assert (m("\u03c6", True), m("\u03d5", True), m("\u03f5", True)) == ("\\varphi", "\\phi", "\\epsilon")
    assert (m("\U0001d509"), m("\u211d"), m("\u2133"), m("\U0001d431"), m("\U0001d465")) == \
        ("\\mathfrak{F}", "\\mathbb{R}", "\\mathcal{M}", "\\mathbf{x}", "x")
    assert m("e") is None and m("\u2014") is None                  # text stays text


def test_runs_write_maths_mode_commands():
    assert latex.run(paragraphs.Run("x \u2264 \u03b1\u2208\u211d", italic=True)) == r"\textit{x $\leq$ $\alpha\in\mathbb{R}$}"
    assert latex.run(paragraphs.Run("\u2211", display=True)) == r"$\displaystyle \sum$"


@needs_tex
def test_the_table_is_current():
    assert subprocess.run([sys.executable, str(ROOT / "scripts" / "maths-commands.py"), "--check"]).returncode == 0


@needs_tex
def test_every_command_typesets_alone():
    cmds = sorted(set(mathcommands.symbols().values()) | set(mathcommands.SPECIAL.values()))
    doc = ("\\documentclass{article}\\usepackage{" + ",".join(mathcommands.PACKAGES) + "}\\begin{document}\n"
           + "".join(f"$x{c}$\\par\n" for c in cmds) + "\\end{document}\n")
    with tempfile.TemporaryDirectory() as tmp:
        (Path(tmp) / "a.tex").write_text(doc)
        subprocess.run(["lualatex", "-interaction=nonstopmode", "a.tex"], cwd=tmp, capture_output=True, timeout=300)
        log = (Path(tmp) / "a.log").read_text(errors="replace")
    bad = [cmds[int(n) - 2] for n in re.findall(r"^l\.(\d+)", log, re.M) if 0 <= int(n) - 2 < len(cmds)]
    assert not bad
