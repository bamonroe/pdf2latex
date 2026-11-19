"""Drawing equations with pdfLaTeX: a batch is one document with each equation on its own page cut to its
ink (the preview package), rasterised with pdftoppm. The looks vary by maths font (Computer Modern, Times,
Palatino), point size and resolution. An equation that does not compile is dropped: the batch is halved
until the bad one is alone."""
import subprocess
import tempfile
from pathlib import Path

from PIL import Image, ImageOps

STYLES = {
    "cm": "",
    "times": "\\usepackage{mathptmx}",
    "palatino": "\\usepackage{mathpazo}",
    "txfonts": "\\usepackage{txfonts}",
    "pxfonts": "\\usepackage{pxfonts}",
}
SIZES = (10, 11, 12)
PREAMBLE = r"""\documentclass[%dpt]{article}
\usepackage{amsmath,amssymb,upgreek}
%s
\usepackage[active,tightpage]{preview}
\setlength\PreviewBorder{2pt}
\pagestyle{empty}
\begin{document}
"""
BORDER = 4          # pixels of white kept round the ink


def document(equations, style, size, styles=None):
    body = "".join(f"\\begin{{preview}}$\\displaystyle {e}$\\end{{preview}}\n" for e in equations)
    return PREAMBLE % (size, (styles or STYLES)[style]) + body + "\\end{document}\n"


def compile_pdf(tex, workdir):
    """The PDF of a LaTeX source, or None if it has an error."""
    src = Path(workdir) / "eq.tex"
    src.write_text(tex)
    done = subprocess.run(["pdflatex", "-interaction=nonstopmode", "-halt-on-error", "eq.tex"], cwd=workdir,
                          capture_output=True, timeout=120)
    pdf = Path(workdir) / "eq.pdf"
    return pdf if done.returncode == 0 and pdf.exists() else None


def trim(img):
    """The image cut to its ink, with BORDER pixels of white round it."""
    box = ImageOps.invert(img).point(lambda v: 255 if v > 64 else 0).getbbox()
    if not box:
        return img
    return img.crop((max(0, box[0] - BORDER), max(0, box[1] - BORDER),
                     min(img.width, box[2] + BORDER), min(img.height, box[3] + BORDER)))


def rasterise(pdf, dpi, workdir):
    """The PDF's pages as greyscale images, trimmed to their ink with a small border."""
    prefix = Path(workdir) / "page"
    subprocess.run(["pdftoppm", "-r", str(dpi), "-gray", "-png", str(pdf), str(prefix)], check=True, timeout=300)
    out = []
    for png in sorted(Path(workdir).glob("page-*.png"), key=lambda p: int(p.stem.split("-")[1])):
        out.append(trim(Image.open(png).convert("L")))
        png.unlink()
    return out


def render(equations, style="cm", size=10, dpi=300, styles=None):
    """[image or None] for each LaTeX equation: None where it does not compile. styles maps style names
    to preamble lines (default STYLES)."""
    if not equations:
        return []
    with tempfile.TemporaryDirectory(prefix="eq-") as tmp:
        pdf = compile_pdf(document(equations, style, size, styles), tmp)
        if pdf is not None:
            images = rasterise(pdf, dpi, tmp)
            if len(images) == len(equations):
                return images
    if len(equations) == 1:
        return [None]
    half = len(equations) // 2
    return render(equations[:half], style, size, dpi, styles) + render(equations[half:], style, size, dpi, styles)
