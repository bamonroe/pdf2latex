# Tools & build pipelines

## Development image

[`Dockerfile`](../Dockerfile) defines the CPU toolchain used by
[`scripts/dev.sh`](../scripts/dev.sh). See the [README](../README.md) for the
build, smoke test, and shell commands.

| Tool | Use |
|---|---|
| Python, pypdf, Pillow, pytest | Inspect PDF pages and images, develop the pipeline, and test it |
| Poppler | Inspect page geometry, extract embedded text, and render pages to images |
| Tesseract (English) | Run a baseline OCR pass on page images |
| TeX Live, latexmk, TikZ/PGFPlots | Compile LaTeX and generate native vector plots |

Only the Dockerfile is sent as build context. The build pulls the Debian base
and packages, but container runs have no network access. They use the host UID
and GID, mount the checkout at `/workspace` for editing, and mount `data/`
read-only when present. The PDF library is never baked into the image.

Docker is the default. With rootless Podman, set `CONTAINER_ENGINE=podman` for
both build and run. Add new tool dependencies to the Dockerfile rather than
installing them on the host. The base image is pinned by digest; Debian package
updates can still change subsequent builds. Model runtimes, weights, and GPU
support are intentionally deferred until a layout baseline is selected.

`scripts/check-dev.sh` compiles a synthetic PGFPlots document, extracts and
renders its text with Poppler, OCRs the rendered page, and checks Python library
imports and task-list validation. It does not use any corpus files.
