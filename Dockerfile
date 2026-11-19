FROM debian:trixie-slim@sha256:a72b4433de1cf7d6bae0c4cee74d0547f58601a643b3375f070c51600d63b6b2

RUN apt-get update \
    && apt-get install -y --no-install-recommends \
        ca-certificates git libgl1 libglib2.0-0 \
        python3 python3-pil python3-pypdf python3-pytest python3-venv \
        ghostscript poppler-utils tesseract-ocr tesseract-ocr-eng unpaper \
        latexmk texlive-latex-extra texlive-pictures \
    && rm -rf /var/lib/apt/lists/*

# Layout detectors live in their own virtual environments so their dependencies cannot clash; weights are
# fetched at build time at a pinned revision because container runs have no network. PyPI's torch is the
# CUDA 13 build: it uses the GPU when the container gets one (DEV_GPU=1) and the CPU otherwise.
ARG DOCLAYOUT_YOLO_REVISION=8c3299a30b8ff29a1503c4431b035b93220f7b11
RUN python3 -m venv /opt/doclayout-yolo \
    && /opt/doclayout-yolo/bin/pip install --no-cache-dir torch==2.15.0 torchvision==0.29.2 \
        doclayout-yolo==0.0.4 huggingface-hub==2.4.0 \
    && /opt/doclayout-yolo/bin/python -c "from huggingface_hub import hf_hub_download; \
hf_hub_download('juliozhao/DocLayout-YOLO-DocStructBench', 'doclayout_yolo_docstructbench_imgsz1024.pt', \
revision='${DOCLAYOUT_YOLO_REVISION}', local_dir='/opt/models/doclayout-yolo')" \
    && rm -rf /opt/models/doclayout-yolo/.cache

# Array tools for the project's own image code (speck removal before Tesseract). A separate layer after
# the detectors so adding it did not invalidate their multi-gigabyte layers.
RUN apt-get update \
    && apt-get install -y --no-install-recommends python3-numpy python3-scipy \
    && rm -rf /var/lib/apt/lists/*

ENV HOME=/tmp PYTHONDONTWRITEBYTECODE=1
WORKDIR /workspace
CMD ["bash"]
