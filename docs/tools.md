# Tools & build pipelines

## Development image

[`Dockerfile`](../Dockerfile) defines the CPU toolchain used by
[`scripts/dev.sh`](../scripts/dev.sh). See the [README](../README.md) for the
build, smoke test, and shell commands.

| Tool | Use |
|---|---|
| Python, pypdf, Pillow, NumPy, SciPy, pytest | Inspect PDF pages and images, remove specks from scans, develop the pipeline, and test it |
| Poppler | Inspect page geometry, extract embedded text, and render pages to images |
| DocLayout-YOLO (DocStructBench weights) | Detect labelled layout regions; isolated in `/opt/doclayout-yolo` with its weights fetched at build time |
| PaddleOCR 3.7 (PP-StructureV3, PaddleOCR-VL) | Whole-page parsing for the layout benchmark (regions, reading order, text, LaTeX formulas, HTML tables); isolated in `/opt/paddle` with Paddle's CUDA 12.6 GPU build, the rest frozen in `docker/paddle-requirements.txt`, and its models (about 4 GB) fetched at build time at the revisions in `docker/paddle-models.txt` |
| unpaper | Remove specks and dark borders from scanned pages before layout analysis (benchmark only: its speck filter takes over 10 s a page, so corpus runs use `layoutbench/tools/despeckle.py`) |
| Ghostscript | Render pages without their text layer (`-dFILTERTEXT`) to tell hidden OCR text from visible text |
| Tesseract (English) | Run a baseline OCR pass on page images |
| TeX Live, latexmk, TikZ/PGFPlots | Compile LaTeX and generate native vector plots |

Only the Dockerfile and the two `docker/paddle-*.txt` pin files are sent as build context. The build pulls the Debian base
and packages, but container runs have no network access. They use the host UID
and GID, mount the checkout at `/workspace` for editing, and mount `data/`
read-only when present. The PDF library is never baked into the image.

Docker is the default. With rootless Podman, set `CONTAINER_ENGINE=podman` for
both build and run. Add new tool dependencies to the Dockerfile rather than
installing them on the host. The base image is pinned by digest; Debian package
updates can still change subsequent builds. Each layout detector gets its own
virtual environment under `/opt` so their dependencies cannot clash, with
package versions and model weights pinned in the Dockerfile and downloaded at
build time; runs stay offline. PyPI's PyTorch is the CUDA 13 build, which
also runs on the CPU. With PaddleOCR (about 7 GB of packages, most of them
CUDA libraries, and 4 GB of models) the image is about 19 GB. PaddleX itself would
fetch the latest models at first use, so the build fetches them at pinned
revisions instead; Paddle's GPU build cannot be imported without a GPU, so
PaddleOCR runs need `DEV_GPU=1` and the smoke check only checks it is installed. PaddleX writes scratch files under its cache, so its cache is `/tmp/paddlex`, with the image's models linked in by the worker. With `DEV_GPU=1`,
`scripts/dev.sh` passes `--gpus all` (Docker) or `--device nvidia.com/gpu=all`
(Podman), which needs the NVIDIA container toolkit on the host. The GPU is
shared with the local LLM and speech services; DocLayout-YOLO needs only a few
hundred MB of it, but PaddleOCR-VL takes about 10 GB.

`scripts/check-dev.sh` compiles a synthetic PGFPlots document, extracts and
renders its text with Poppler, OCRs the rendered page, and checks Python library
imports and task-list validation. It does not use any corpus files.

The layout pilot uses a small standard-library Python client on the host to
send page images directly to Ollama at `127.0.0.1:11434`, without a proxy.
PDF rendering and LaTeX compilation still run in the offline container.
Generated review files and model responses under `testing/layout/` are ignored
by Git.
