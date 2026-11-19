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

# PaddleOCR (PP-StructureV3 and PaddleOCR-VL), benchmarked against DocLayout-YOLO and Tesseract. Paddle's GPU
# build comes from its own CUDA 12.6 index (the driver's CUDA 13 runs it) and cannot be imported without a
# GPU, so the models (about 4 GB) are fetched straight from Hugging Face at the revisions pinned in
# docker/paddle-models.txt into PaddleX's cache layout; everything else is frozen in
# docker/paddle-requirements.txt.
COPY docker/paddle-requirements.txt docker/paddle-models.txt /tmp/
RUN python3 -m venv /opt/paddle \
    && /opt/paddle/bin/pip install --no-cache-dir paddlepaddle-gpu==3.3.1 \
        --index-url https://www.paddlepaddle.org.cn/packages/stable/cu126/ \
    && /opt/paddle/bin/pip install --no-cache-dir -r /tmp/paddle-requirements.txt \
    && grep -v '^#' /tmp/paddle-models.txt | while read -r name revision; do \
        /opt/paddle/bin/python -c "import sys; from huggingface_hub import snapshot_download; \
snapshot_download('PaddlePaddle/' + sys.argv[1], revision=sys.argv[2], \
local_dir='/opt/models/paddlex/official_models/' + sys.argv[1])" "$name" "$revision" || exit 1; done \
    && rm -rf /tmp/paddle-requirements.txt /tmp/paddle-models.txt /tmp/.cache /opt/models/paddlex/official_models/*/.cache
# PaddleX's vLLM server reads text for PaddleOCR-VL about nine times faster than Paddle in-process (about 2 s a
# page on the benchmark). It needs torch 2.8 and vLLM 0.10.2, so it gets its own environment, frozen in
# docker/vllm-requirements.txt, plus flash-attn's release wheel pinned by hash. Triton compiles kernels when the
# server starts, so the image needs a C compiler and Python's headers.
COPY docker/vllm-requirements.txt /tmp/
ARG FLASH_ATTN_WHEEL=https://github.com/Dao-AILab/flash-attention/releases/download/v2.8.3/flash_attn-2.8.3%2Bcu12torch2.8cxx11abiTRUE-cp313-cp313-linux_x86_64.whl
ARG FLASH_ATTN_SHA256=7dd8c64a414130c82d83a472f5498c1b899fba37a30e2a793a7a4dc5dd61a062
RUN apt-get update \
    && apt-get install -y --no-install-recommends gcc libc6-dev python3-dev \
    && rm -rf /var/lib/apt/lists/* \
    && python3 -m venv /opt/vllm \
    && /opt/vllm/bin/pip install --no-cache-dir -r /tmp/vllm-requirements.txt \
    && python3 -c "import sys, urllib.request; urllib.request.urlretrieve(sys.argv[1], sys.argv[2])" \
        "$FLASH_ATTN_WHEEL" /tmp/flash_attn-2.8.3+cu12torch2.8cxx11abiTRUE-cp313-cp313-linux_x86_64.whl \
    && echo "$FLASH_ATTN_SHA256  /tmp/flash_attn-2.8.3+cu12torch2.8cxx11abiTRUE-cp313-cp313-linux_x86_64.whl" | sha256sum -c \
    && /opt/vllm/bin/pip install --no-cache-dir --no-deps /tmp/flash_attn-*.whl \
    && rm -rf /tmp/vllm-requirements.txt /tmp/flash_attn-*.whl /tmp/.cache

# PaddleX writes scratch files under its cache, which container runs (the host's UID) cannot do in /opt, so
# its cache is under /tmp and layoutbench/tools/paddle_worker.py links the baked-in models into it.
ENV PADDLE_PDX_CACHE_HOME=/tmp/paddlex PADDLE_MODELS=/opt/models/paddlex/official_models \
    PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK=True

# The typesetter (typeset/) compiles with LuaLaTeX, for Unicode text and system fonts by name (the URW fonts
# Ghostscript brings, metric twins of Times, Helvetica, Courier and Palatino); its font loader, luaotfload, is
# in texlive-luatex. A late layer, so adding it does not rebuild the model environments above.
RUN apt-get update \
    && apt-get install -y --no-install-recommends texlive-luatex \
    && rm -rf /var/lib/apt/lists/*

# Synthetic equations (equations/) are drawn in several maths fonts so the reader does not learn Computer Modern
# alone: Times and Palatino (mathptmx, mathpazo, txfonts, pxfonts), rsfs's script capitals and the TeX Gyre
# maths fonts are in texlive-fonts-recommended.
RUN apt-get update \
    && apt-get install -y --no-install-recommends texlive-fonts-recommended \
    && rm -rf /var/lib/apt/lists/*

# LibreOffice Math draws the synthetic equations as Word and OpenOffice equations look (equations/starmath.py),
# headless; Liberation (Times and Arial metrics), DejaVu, Caladea (Cambria metrics) and STIX vary its fonts.
RUN apt-get update \
    && apt-get install -y --no-install-recommends libreoffice-math-nogui python3-uno fonts-liberation2 fonts-dejavu-core \
        fonts-crosextra-caladea fonts-stix \
    && rm -rf /var/lib/apt/lists/*

ENV HOME=/tmp PYTHONDONTWRITEBYTECODE=1
WORKDIR /workspace
CMD ["bash"]
