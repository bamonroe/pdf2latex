FROM debian:trixie-slim@sha256:a72b4433de1cf7d6bae0c4cee74d0547f58601a643b3375f070c51600d63b6b2

RUN apt-get update \
    && apt-get install -y --no-install-recommends \
        ca-certificates git \
        python3 python3-pil python3-pypdf python3-pytest python3-venv \
        ghostscript poppler-utils tesseract-ocr tesseract-ocr-eng unpaper \
        latexmk texlive-latex-extra texlive-pictures \
    && rm -rf /var/lib/apt/lists/*

ENV HOME=/tmp PYTHONDONTWRITEBYTECODE=1
WORKDIR /workspace
CMD ["bash"]
