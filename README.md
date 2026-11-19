# pdf2latex

Reconstruct academic papers from PDFs, especially scans. The goal is two outputs: a faithful, searchable PDF with vector text, equations, and graphics wherever possible, and editable LaTeX that an AI can read as structured source. The LaTeX should compile into the reconstructed PDF; it need not match the author's original source.

There is no converter to build or run yet. See [the architecture](docs/architecture.md) for the proposed pipeline and [the task list](TODO.toml) for planned work.

## Development container

From the root of a Git checkout, with Bash and Docker available:

```sh
scripts/dev.sh build                         # build the image
scripts/dev.sh run scripts/check-dev.sh      # verify the toolchain
scripts/dev.sh run                           # open a shell inside the container
```

Run other commands inside that shell or pass them after `scripts/dev.sh run`.
See [tools and build pipelines](docs/tools.md) for included tools, isolation,
and the Podman fallback.

## Layout review pilot

With the development image built and local Ollama serving `default:labeller`,
run from the checkout root:

```sh
python3 scripts/layout-pilot.py 'data/2020 - Monroe = The statistical power of individual-level risk preference estimation.pdf' testing/layout/statistical-power-2020
```

Each `page-NNN/review.pdf` has the model input, the predicted boxes, and the
boxes overlaid on the input. See [the review format](docs/architecture.md#qwen-layout-review-pilot).
Use a fresh output directory for a new paper or fresh first-pass predictions.
To review all first-pass boxes without overwriting them, rerun the command
with `--pass2` before the PDF path. Revised reviews and per-box changes are
saved under `testing/layout/statistical-power-2020/pass2/`.

For a single-page visible-grid experiment:

```sh
python3 scripts/layout-grid.py testing/layout/statistical-power-2020/page-001
```

It saves the 10 mm cell pass and selected 2 mm edge refinements under
`grid-pilot/page-001/`, leaving the first-pass reviews unchanged.

## Page kinds

To classify every page of the corpus as born digital or scanned:

```sh
scripts/dev.sh run python3 scripts/page-kind.py data --out testing/pagekind/corpus.jsonl --jobs 24
```

It writes one JSON line per PDF, with each page's kind and the signals behind
it, and prints document and page counts. The whole library takes about two
minutes. See [page kinds](docs/architecture.md#page-kinds) for the rules.

Run the unit tests with `scripts/dev.sh run python3 -m pytest -q tests`.

## Project task tracker

```sh
scripts/dev.sh run scripts/todo.sh list
scripts/dev.sh run scripts/todo.sh validate
scripts/dev.sh run scripts/todo.sh stats
```

See [CLAUDE.md](CLAUDE.md) for the documentation map and working practices.
