#!/usr/bin/env bash
# Exercise the actual PDF, OCR, TeX, and task tracker tools inside the image.
set -euo pipefail

root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$root"
scripts/todo.sh validate

scratch="$(mktemp -d)"
trap 'rm -rf -- "$scratch"' EXIT
cd "$scratch"
cat > sample.tex <<'TEX'
\documentclass{article}
\usepackage{pgfplots}
\pgfplotsset{compat=1.18}
\begin{document}
Layout check.
\begin{tikzpicture}
\begin{axis}
\addplot coordinates {(0,0) (1,1)};
\end{axis}
\end{tikzpicture}
\end{document}
TEX
latexmk -pdf -interaction=nonstopmode -halt-on-error -latexoption=-no-shell-escape sample.tex > latex.log || {
    tail -n 40 latex.log >&2
    exit 1
}
pdfinfo sample.pdf | grep -E '^Pages: +1$'
pdftotext sample.pdf extracted.txt
grep -F 'Layout check.' extracted.txt
pdftoppm -r 200 -png -singlefile sample.pdf page
tesseract page.png ocr -l eng 2>ocr.log
grep -Fi 'Layout check' ocr.txt
gs -q -dSAFER -dNOPAUSE -dBATCH -sDEVICE=pgmraw -r36 -dFILTERTEXT -sOutputFile=notext.pgm sample.pdf
unpaper --overwrite --layout none --no-deskew page.png cleaned.pgm >/dev/null 2>&1
test -s cleaned.pgm
/opt/doclayout-yolo/bin/python "$root/layoutbench/tools/doclayout_yolo_worker.py" page.png | grep -F '"label"'
# Paddle's GPU build imports only with a GPU, so without one just check PaddleOCR and its models are there.
/opt/paddle/bin/python -I -c "from importlib.metadata import version; print('paddleocr', version('paddleocr'))"
test -s /opt/models/paddlex/official_models/PaddleOCR-VL-1.6/model.safetensors
/opt/vllm/bin/python -I -c "from importlib.metadata import version; print('vllm', version('vllm'), 'flash-attn', version('flash-attn'))"
python3 "$root/scripts/page-kind.py" sample.pdf --out kinds.jsonl | grep -F "'digital': 1"
python3 - "$root" <<'PY'
import sys

import numpy as np
import pytest
from PIL import Image
from pypdf import PdfReader

sys.path.insert(0, sys.argv[1])
from layoutbench.tools.despeckle import despeckle

assert Image.open("page.png").width > 0
assert despeckle(np.asarray(Image.open("page.png").convert("L"))).shape[0] > 0
assert "Layout check." in PdfReader("sample.pdf").pages[0].extract_text()
PY
printf 'Development toolchain smoke test passed.\n'
