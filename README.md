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
Set `DEV_GPU=1` to give the container the NVIDIA GPU, for example
`DEV_GPU=1 scripts/dev.sh run …`; layout detectors then accept `--device cuda`.
See [tools and build pipelines](docs/tools.md) for included tools, isolation,
and the Podman fallback.

## Layout review pilot

With the development image built and local Ollama serving `default:labeller`,
run from the checkout root:

```sh
python3 scripts/layout-pilot.py 'data/2020 - Monroe = The statistical power of individual-level risk preference estimation.pdf' scratch/layout/statistical-power-2020
```

Each `page-NNN/review.pdf` has the model input, the predicted boxes, and the
boxes overlaid on the input. See [the review format](docs/architecture.md#qwen-layout-review-pilot).
Use a fresh output directory for a new paper or fresh first-pass predictions.
To review all first-pass boxes without overwriting them, rerun the command
with `--pass2` before the PDF path. Revised reviews and per-box changes are
saved under `scratch/layout/statistical-power-2020/pass2/`.

For a single-page visible-grid experiment:

```sh
python3 scripts/layout-grid.py scratch/layout/statistical-power-2020/page-001
```

It saves the 10 mm cell pass and selected 2 mm edge refinements under
`grid-pilot/page-001/`, leaving the first-pass reviews unchanged.

## Fetching scanned papers

`scripts/fetch-pjm.py` downloads a year-stratified sample of the Pacific Journal of Mathematics' scanned
back issues (1951–1996, free from MSP) into `data/pjm/YEAR/`, one request every 6 seconds; then register them
with `corpus.py scan` below. Non-commercial use only; never redistribute them.

```sh
python3 scripts/fetch-pjm.py --per-year 4             # the pilot: 4 papers a year, 184 in all
python3 scripts/fetch-pjm.py --per-year 20 --seed 1    # more; files already fetched are skipped
```

The owner's own maths and economics textbooks (42 PDFs from their Dropbox `Books` folder, one copy of each) are in
`data/books/`, for training only like everything in `data/`: never shared or redistributed.

## Corpus database

`state/corpus.sqlite` records every PDF in `data/`, what is known about it, and
how far each document and page has been processed. It is not in Git; back it
up with the command below. Typical use, from the checkout root:

```sh
scripts/dev.sh run python3 scripts/corpus.py scan --jobs 24      # register new or changed PDFs
scripts/dev.sh run python3 scripts/corpus.py classify --jobs 24  # page kinds for unclassified documents
DEV_GPU=1 scripts/dev.sh run python3 scripts/corpus.py layout --jobs 10  # DocLayout-YOLO boxes for every page
scripts/dev.sh run python3 scripts/corpus.py layout --tool tesseract --jobs 24  # Tesseract lines on scanned pages
scripts/dev.sh run python3 scripts/corpus.py layout --tool pdftotext --jobs 8   # text-layer lines on digital pages
DEV_GPU=1 scripts/dev.sh run python3 scripts/corpus.py layout --tool paddle-vl --jobs 4 \
    --after 2026-11-19T22:00-05:00 --until 2026-11-20T07:00-05:00  # PaddleOCR-VL teacher on scanned pages, overnight
scripts/dev.sh run python3 scripts/corpus.py fuse                # combine detector regions and text lines, flag disagreements
scripts/dev.sh run python3 scripts/corpus.py works               # regroup versions of one paper into works
scripts/dev.sh run python3 scripts/corpus.py status              # counts by kind and processing stage
scripts/dev.sh run python3 scripts/corpus.py show Hastings       # one document: files, metadata, pages, stages
scripts/dev.sh run python3 scripts/corpus.py sql "SELECT * FROM document_summary LIMIT 5"
scripts/dev.sh run python3 scripts/corpus.py backup state/corpus-backup.sqlite
```

`scan` only re-reads files whose size or modification time changed and flags
files that disappeared; `classify` skips finished documents and `layout` skips
finished pages, so all three are safe to rerun or interrupt. Add
`--retry-failed` to retry failed documents or pages. `works` rebuilds the
grouping from scratch, so rerun it after a `scan`; `show` lists a document's
other versions. `layout` runs DocLayout-YOLO
on the GPU by default (about 45 minutes for the whole library on an RTX 2000
Ada); pass `--device cpu` without `DEV_GPU=1`, and `--limit N` to do only N
pages. Tesseract takes about 20 minutes for the scanned pages with 20
processes; pdftotext about a minute. `--tool paddle-vl` reads the scanned
pages with PaddleOCR-VL through a vLLM server started for the run (about
2.5 seconds a page, so about 6½ hours), storing each block's text, LaTeX or
HTML. It first waits until the GPU has about 10.5 GB free, so it never
pushes another program out, but while it runs that memory is taken. `--after` and
`--until` (ISO times with their UTC offset) hold the start and stop starting
new pages, so it can run overnight a night at a time; the next run picks up
where the last stopped. `--pages FILE` runs a tool on just the pages listed
in FILE, one `DOCUMENT PAGE` per line, of any kind. That is how the teacher
was tried on born-digital pages, for example the typesetter's maths sample:

```sh
python3 -c "import json; [print(r['document'], r['page']) for r in map(json.loads, open('scratch/typeset/mgraphics/results.jsonl'))]" > scratch/typeset/maths-40-pages.txt
DEV_GPU=1 scripts/dev.sh run python3 scripts/corpus.py layout --tool paddle-vl --pages scratch/typeset/maths-40-pages.txt
```

Several tools can run at once. `fuse`
works on the pages whose layout runs are done (about 90 pages a second), so
rerun it after more layout pages finish; it prints fused regions by label
and how many carry each review flag. Its
log goes to standard error, so redirect it for a long run, for example to
`state/logs/`. Set
`PDF2LATEX_DB` to use another database file. See
[the corpus database](docs/architecture.md#corpus-database) for the schema.

GPU layout runs go through the GPU queue. `scripts/queue-corpus.py` (on the host) runs DocLayout-YOLO or the
PaddleOCR-VL teacher as queue jobs on the pages of one `data/` folder still to do. Each job works on its own copy
of the database and exports what its run added, and `pull` imports finished jobs' results into
`state/corpus.sqlite`:

```sh
python3 scripts/queue-corpus.py submit paddle-vl --dir pjm --pages-per-job 2500   # about an hour a job
python3 scripts/queue-corpus.py submit paddle-vl --dir pjm --limit 20             # a trial job first
python3 scripts/queue-corpus.py submit paddle-vl --dir books --digital-formula-pages --pages-per-job 700  # born-digital pages with displays
python3 scripts/queue-corpus.py submit doclayout-yolo --dir pjm --pages-per-job 20000
python3 scripts/queue-corpus.py pull paddle-vl     # import every finished job not imported yet (safe to rerun)
```

Both tools' jobs can be queued at once: a submit replaces only its own tool's page lists.

The jobs run in the dev image, built by the queue's builder into its registry as
`pickle.bam.net:5000/pdf2latex-dev:<date>` (`IMAGE` in the script) from a folder holding the `Dockerfile` as
`Containerfile` and the three `docker/*.txt` files it copies: `gpuq build DIR pickle.bam.net:5000/pdf2latex-dev:<date>`. Underneath, `corpus.py last-run`,
`export --after RUN FILE` and `import FILE` move a copy's layout runs, with their stage rows and regions, into
another database under new run ids.

## Page kinds

To classify every page of the corpus as born digital or scanned:

```sh
scripts/dev.sh run python3 scripts/page-kind.py data --out scratch/pagekind/corpus.jsonl --jobs 24
```

It writes one JSON line per PDF, with each page's kind and the signals behind
it, and prints document and page counts. `scripts/corpus.py classify` stores
the same results in the corpus database. The whole library takes about two
minutes. See [page kinds](docs/architecture.md#page-kinds) for the rules.

## Layout benchmark

Make synthetic scans of born-digital pages, with matching ground truth, for
each degradation profile (`clean`, `light`, `heavy`):

```sh
scripts/dev.sh run python3 scripts/synth-scan.py 'data/2020 - Monroe = The statistical power of individual-level risk preference estimation.pdf' --pages 6,8,9,11,14,19 --profile heavy --out scratch/bench/scans/heavy
# two more papers in other looks (labelled too, layoutbench/labels/):
scripts/dev.sh run python3 scripts/synth-scan.py 'data/2018 - Harrison, Hofmeyr, Kincaid, Ross & Swarthout = Addiction and Intertemporal Risk Attitudes.pdf' --pages 5,9,22 --profile heavy --out scratch/bench/scans2/heavy
scripts/dev.sh run python3 scripts/synth-scan.py 'data/2021 - Lau & Yoo = Structural Estiamtion of Higher Order Risk Attitudes.pdf' --pages 4,8,20 --profile heavy --out scratch/bench/scans2-lau/heavy
```

Then score layout tools on one or more of those directories:

```sh
scripts/dev.sh run python3 scripts/layout-baseline.py scratch/bench/scans/clean scratch/bench/scans/heavy --tools tesseract,unpaper30+tesseract,doclayout-yolo
```

Tools are `tesseract`, `doclayout-yolo`, either one prefixed with
`unpaper30+` (or `unpaper4+` for Tesseract) to clean the page first,
`despeckle30+tesseract` (the fast speck filter the corpus runs use), and
`fusion` (DocLayout-YOLO regions fused with `unpaper30+tesseract` lines,
scored as `region` with and `confirmed` without the regions only Tesseract
found). `paddle-structure` and `paddle-vl` run PaddleOCR's PP-StructureV3 and
PaddleOCR-VL pipelines (one GPU worker per tool, so give the container the
GPU with `DEV_GPU=1`) and also save each page's Markdown under
`<tool>/md/`. `paddle-vl` starts a vLLM server for the run (about a minute) and
stops it afterwards; set `PADDLE_VL_SERVER` to the URL of one already running
(start one with `python3 -m layoutbench.tools.vllm_server`), or to
`in-process` to skip vLLM. For pages with hand labels in `layoutbench/labels/`, it also prints
how many lines each labelled tool classes correctly and its confusions. Each
tool's boxes are cached under the scan directory, and the command prints
edge error, missed lines and empty boxes per page and pooled. See
[the layout benchmark](docs/architecture.md#layout-benchmark).

To measure whether the vision model improves fused labels, run on the host
(it talks to Ollama; answers are cached under each scan directory):

```sh
python3 scripts/adjudicate-bench.py scratch/bench/scans/clean scratch/bench/scans/heavy
python3 scripts/adjudicate-corpus.py state/adjudicate --limit 500   # the corpus's doubtful scan regions, stored as a run
```

It needs `fusion` results from `layout-baseline.py` first and prints line
label accuracy for several policies of accepting the model's answers.

To score each tool's text against the PDF's own text (needs
`despeckle30+tesseract` results, and PaddleOCR results if wanted):

```sh
scripts/dev.sh run python3 -m layoutbench.textscore scratch/bench/scans/clean scratch/bench/scans/heavy
```

Run the unit tests with `scripts/dev.sh run python3 -m pytest -q tests`.

## Line data

To build line-recognition training data (line crops and their exact text)
from the born-digital pages; it needs the corpus database's `classify`,
`layout` (DocLayout-YOLO) and `works` stages:

```sh
scripts/dev.sh run python3 scripts/line-data.py build --jobs 20 2> state/logs/line-data.log
scripts/dev.sh run python3 scripts/line-data.py summary   # lines kept and dropped, by split and reason
```

It writes `state/lines/v1/` (about 10 GB; deleted 2026-11-23 to save space, so run this again before training), one tar per document, and skips
documents already built, so it can be interrupted and rerun. `--limit N`
builds at most N documents, `--documents 12,40` only those, and `--out DIR`
writes elsewhere. To rebuild a document, delete its tar. What is kept, flagged
and dropped is described in
[line data](docs/architecture.md#line-data).

## Line recognizer

To train the lean line recognizer on the line data (from random
initialization), and to score it beside Tesseract:

```sh
DEV_GPU=1 scripts/dev.sh run /opt/doclayout-yolo/bin/python scripts/line-ocr.py train \
    --until 2026-11-19T21:30-05:00 > state/logs/lineocr-run1.log 2>&1
DEV_GPU=1 scripts/dev.sh run /opt/doclayout-yolo/bin/python scripts/line-ocr.py score --tesseract
```

The recognizer learns from its labels' mistakes too, so train on the cleaned copy
(`state/lines/v1-clean`), and on the GPU queue, in jobs of 15,000 steps:

```sh
scripts/dev.sh run python3 scripts/line-data.py clean      # about a minute
python3 scripts/queue-lineocr.py stage                     # push code, data and run1's weights
python3 scripts/queue-lineocr.py submit run2 --until 120000 -- --init run1 --steps 120000 --lr 3e-4
python3 scripts/queue-lineocr.py pull run2                 # the newest finished chunk
python3 scripts/queue-lineocr.py compare run1 run2         # one CPU job: both read the test split and the held-out papers' paragraphs
python3 scripts/queue-lineocr.py compared run1 run2        # when it has ended: both runs' scores
```

`train` writes `state/models/lineocr/run1/` (`--out DIR` for another run):
`log.jsonl` with validation error rates every 5,000 steps, `last.pt`, and
`best.pt`. It resumes from `last.pt` when run again, and stops after
`--steps` (600,000) or at `--until` (a time with its UTC offset). `--gpu-mib`
caps its GPU memory (1024), `--workers` sets the data processes (10), `--dim` and `--layers` the transformer's width and depth for a new run (256, 4), and
`--budget` sets the pixel columns per batch (20,000). `score` reads
`best.pt` (`--model FILE`) on 1,500 test lines per damage profile
(`--split`, `--lines`). `--tesseract` adds Tesseract's rates on the same crops,
and `--cpu` runs the model on the CPU. To read the layout benchmark's
scanned pages (lines found by its own line finder, and the true lines) and
score them beside Tesseract and PaddleOCR:

```sh
scripts/dev.sh run /opt/doclayout-yolo/bin/python scripts/line-ocr.py bench \
    scratch/bench/scans/clean scratch/bench/scans/light scratch/bench/scans/heavy
```

It needs each scan directory's `doclayout-yolo` and `despeckle30` outputs
(from `scripts/layout-baseline.py`), and runs on the CPU. `read-pages --manifest
FILE` reads whole scanned pages for the typesetter. Each JSON line in gives a
page image (300 dpi) and its layout regions. Each line out gives the lines
found in each text region and their text. The typesetter's `--scanned` calls
it for you. The design is in
[line recognizer](docs/architecture.md#line-recognizer).

Scanned lines with their inline maths, from the teacher's paragraph readings
([inline maths lines](docs/architecture.md#inline-maths-lines)):

```sh
scripts/dev.sh run python3 scripts/inline-lines.py cases --pages 200 --name inline-v1
CASES=inline-v1 JOBS=4 systemd-run --user --unit=codex-inline --working-directory=$PWD --setenv=CASES --setenv=JOBS \
  scripts/judge-taught.sh gpt-6.1-terra-high - -   # judge them all, waiting out Codex's limit
```

`cases` samples scanned pages whose teacher text has `$...$` maths, spread
over papers. It cuts and reads each paragraph's lines on the CPU
(`line-ocr.py region-lines`) and lines the teacher's reading up with them. It
writes `state/inline/NAME/` (`crops/`; `lines.jsonl`, every kept line) and the
judge's cases, `state/judges/NAME.jsonl`, which hold the lines with maths.
`python3 scripts/inline-lines.py keep --judge gpt-6.1-terra-high` (in the dev
container) writes the training set `state/equations/inline-v1`. It holds the
maths lines passed so far and the maths-free lines, each as one canonical LaTeX
line with its text in `\text{...}`. Rerun it, then `queue-train.py stage`, to
add the lines Codex passes later. The equation reader trains on it in the
`inline1` mix (run22).

To test readers on lines from papers no training set may hold
(`linedata/held_papers.txt`), and compare two on the same lines:

```sh
scripts/dev.sh run python3 scripts/inline-lines.py cases --held --pages 300 --name inline-held-v1
systemd-run --user --unit=held-test --working-directory=$PWD --setenv=JOBS=4 --setenv=PATH="$PATH" \
  scripts/held-test.sh inline-held-v1 gpt-6.1-terra-high gpt-6.2-sol-high run22/10000 run23/10000   # once, on the host
python3 scripts/queue-lines.py run23/10000 run24/10000    # later readers: read the lines on the GPU queue
scripts/dev.sh run python3 scripts/inline-lines.py compare run23 run24
scripts/dev.sh run python3 scripts/inline-lines.py compare run23 run24 --typeset   # as the typesetter sets them
```

`held-test.sh` has Codex judge the maths lines, a stronger Codex model correct
the failed ones and the judge check those, waiting out Codex's usage limit. It
then builds the test (`state/inline/NAME/test.jsonl`) and compares the two
readers; its log is `state/logs/held-test-NAME.log`. `compare` prints each
reader's scores and the difference with its 95% interval.
`queue-lines.py` keeps each line's reading, so a grown test
reads only its new lines; `compare --maths` scores only the lines with maths.

## Typesetting pages as LaTeX

To typeset born-digital pages as LaTeX, with each block of text a paragraph
fitted to its place, and score them against the original:

```sh
scripts/dev.sh run python3 scripts/typeset.py page paper.pdf 6,8 --out scratch/typeset
scripts/dev.sh run python3 scripts/typeset.py sample --pages 40   # random corpus pages, summarized
scripts/dev.sh run python3 scripts/typeset.py sample --maths 3    # pages with 3+ display formulas
scripts/dev.sh run python3 scripts/typeset.py sample --maths 3 --equations   # formulas read as LaTeX
```

`page` writes `page-NNN.tex` and `page-NNN.pdf` for each page (1-based) into
`--out` (default `scratch/typeset`), prints the scores, and writes
`overlay-NNN.png`: the original's ink in red, ours in blue, both in black.
Beside them are the graphics the `.tex` includes, cut from the original:
`page-NNN-drawings.pdf` (rules, lines and images; everything but the text)
and `page-NNN-figure-K.pdf` (each figure, with its text). Figures come from the
layout detector's regions in the corpus database, so a PDF outside the corpus
gets the drawings only. To compile a `.tex` yourself, keep it beside its graphics.
`sample` typesets `--pages` random born-digital corpus pages, one per
document (`--seed`, `--jobs`), into `scratch/typeset/sample` and summarizes
them; it needs the corpus database. `--maths K` takes only pages with at least
K display formulas, which are also scored on their own (`maths_ink`).

`--equations [MODEL]` (either command) reads each display formula with the
equation reader (default `state/models/eqreader/run21/last.pt`, run on the CPU
in `/opt/doclayout-yolo`'s Python) and sets its LaTeX in place of the placed
pieces whenever it compiles; `sample` reports how many formulas were set as
read LaTeX and how many are flagged to review (their ink matches the
original's poorly; listed in `results.jsonl` as `equations_review`). `page` takes the
formula boxes from the corpus database, so its PDF must be a corpus file.

To reflow pages into one ordinary LaTeX document instead (not placed where
they were):

```sh
scripts/dev.sh run python3 scripts/typeset.py reflow paper.pdf 12-16 --out scratch/reflow
scripts/dev.sh run python3 scripts/typeset.py reflow paper.pdf 3,5-7 --equations --teacher
```

`reflow` writes `document.tex` and `document.pdf` into `--out` (default
`scratch/reflow`), with the figure, table and unread-formula cuts beside them.

If the document does not compile, the formulas and tables TeX refuses are set as pictures of
the original, an inline one in a red frame, and the rest stays LaTeX. `reflow` prints each
(`set as a picture: page 7, ...`), and `document.tex` opens with a `% PICTURE` comment for
each, giving its page and the reading refused, so you can correct it by hand. An inline
picture's sides are worked out from the spaces in the line, so now and then one is a word
too wide or short. If anything else is wrong, the PDF is made past the errors, and `reflow`
prints them (`compiled with errors: ...`).
It prints how many of the original's words came back in order. It needs the
layout detector's regions from the corpus database, so its PDF must be a corpus
file.

Where the teacher (PaddleOCR-VL) has read the pages, `reflow` also prints a
LaTeX-to-LaTeX score against its reading. The score gives text words and maths
tokens apart: how many of each came back in order, and the share of ours that
isn't in the teacher's. Use it on scans, where the words score compares against
the scan's own OCR layer, which garbles maths. To score a document already made:

```sh
scripts/dev.sh run python3 scripts/typeset.py score paper.pdf 1-13 scratch/reflow/document.tex
```
- **Structure:** headings become `\section*`, paragraphs come in reading
  order, and display formulas become `equation*` with their number as a
  `\tag`.
- **Floats:** figures are cuts of the original, with their captions, pinned
  where they were. Tables are LaTeX tabulars (booktabs rules, spanning
  headers, superscript marks) built from the text layer, or from the
  teacher's reading with `--teacher` where it read them. A table with much
  maths, or one whose rows don't line up, stays a cut.
- **Footnotes:** set as `\footnote`s at their marks, keeping the original's
  numbers (a page range rarely starts at footnote 1). On scanned pages too, including
  those the layout detector takes for body text.
- **Dropped:** running heads and page numbers (the rest of the detector's
  `abandon` regions) are left out.
- **Options:** `--equations`, `--teacher` and `--scanned` work as for `page`.

`--scanned` (either command) typesets scanned pages. Their text is read by
our line recognizer (`state/models/lineocr/run1/best.pt`, on the CPU) in the
layout detector's regions from the corpus database. For `sample`, it picks
random scanned pages rather than born-digital ones (`--jobs 4` is plenty: each
page runs its own recognizer). Scans get no drawings layer, since that would be
the whole scan, but their figures are still cut out. Every word is set in
roman, since the recognizer reads no bold or italic. Each line is also read by
the equation reader trained on scanned lines (`state/models/eqreader/run23/last.pt`),
whose reading replaces the recognizer's where it finds maths in the line, so
inline maths comes out as `$...$`; that adds about half a second a line. `--lines MODEL`
reads the lines with another checkpoint instead, to compare runs. Add `--equations` to read
their display formulas. The words score compares against the text layer, so
it is 0 on a scan without an OCR layer.

A whole scanned paper takes several minutes of eight cores, so it runs as a CPU job
on the queue, from the committed code (run on the host):

```sh
python3 scripts/queue-reflow.py submit "data/paper.pdf" 1-14 --name paper   # prints the job's id
python3 scripts/queue-reflow.py pull paper                                  # when it has ended, to scratch/reflow/paper
# --line-ocr run2 reads the text with another run of the line recognizer (the job sets TYPESET_LINE_OCR, which typeset.py obeys)
```

It reflows with `--scanned --equations --teacher`; put other options after `--`.
`reflow.log` beside the document has the scores.
The job also brings back the models' raw readings in `readings/`. After a change to
the typesetter's rules, set `TYPESET_READINGS` to that folder and `reflow` rebuilds the
paper in seconds, reading nothing again (the code must see the same page images and models):

```sh
scripts/dev.sh run env TYPESET_READINGS=scratch/reflow/paper/readings python3 scripts/typeset.py \
    reflow "data/paper.pdf" 1-14 --scanned --equations --teacher --out scratch/reflow/paper
```

`--teacher` (either command, with or without `--equations`) sets each display
formula from PaddleOCR-VL's LaTeX first, on pages where the teacher has run
(`corpus.py layout --tool paddle-vl`). A formula whose teacher LaTeX doesn't
compile falls back to the reader's. `results.jsonl` records each formula's
source in `equations_source`, and `sample` counts them. To compare the two on
the review desk, run the same sample with and without `--teacher` and make a
`versus` set from the two folders (see the review desk below).

Maths characters are written as amsmath/amssymb commands from
`typeset/maths_commands.tsv`. To regenerate that table from unicode-math's,
for example after a TeX Live update, or to check it is current:

```sh
scripts/dev.sh run python3 scripts/maths-commands.py           # rewrite the table
scripts/dev.sh run python3 scripts/maths-commands.py --check   # exit 1 if it is stale
``` Compiling uses LuaLaTeX, whose font cache
is kept in `state/cache/texmf-var`. How it works and what the scores mean is
in [typesetting](docs/architecture.md#typesetting).

## Synthetic equations

To print and draw a few random equations, and to build the synthetic
equation dataset the equation reader trains on:

```sh
scripts/dev.sh run python3 scripts/equations.py sample --count 10 --style times   # LaTeX printed, PNGs in scratch/equations
scripts/dev.sh run python3 scripts/equations.py build --split train --count 200000 --jobs 8
scripts/dev.sh run python3 scripts/equations.py build --split val --count 2000
scripts/dev.sh run python3 scripts/equations.py sample --renderer libreoffice --style caladea   # Word-like
scripts/dev.sh run python3 scripts/equations.py build --renderer libreoffice --count 100000 --jobs 10
scripts/dev.sh run python3 scripts/equations.py sample --renderer typewriter --style courier   # typed, 1950s-70s
scripts/dev.sh run python3 scripts/equations.py build --renderer typewriter --count 100000 --jobs 8
scripts/dev.sh run python3 scripts/equations.py sample --renderer hotmetal --style century   # old journals
scripts/dev.sh run python3 scripts/equations.py build --renderer hotmetal --count 100000 --jobs 8
```

`--full` (on `sample` and `build`) draws from the full grammar: the same shapes and common symbols, plus every
symbol of the maths symbol table (`typeset/maths_commands.tsv`) in a long tail at small weights, floor and ceiling
brackets, `\cdots` runs, binomials, factorials, slashes, set braces, under- and overbraces, wide accents, and the
bold-Greek, roman, fraktur, sans and mono alphabets, so the reader sees every symbol it may be asked for in every
look. A renderer that cannot draw an equation leaves it out (the typewriter no longer types a "?" for a symbol
none of its fonts has).

Sets are built as CPU jobs on the GPU queue with `scripts/queue-sets.py` (on the host; needs `gpuq`): one job per
renderer in the slim renderer image (`docker/render/Containerfile`, built on Pickle with `gpuq build docker/render
pickle.bam.net:5000/pdf2latex-render:TAG`), each leaving its set in the `pdf2latex-sets` volume at `<name>`
(the code goes to `pdf2latex-code` at `render/`):

```sh
python3 scripts/queue-sets.py submit full --count 100000 -- --full   # full-<renderer>-v1, train and val
python3 scripts/queue-sets.py pull full                              # to state/equations/full-<renderer>-v1
```

`--renderer` is `pdflatex` (the default), `hotmetal`, which draws them as
pre-1980 journals set maths in metal type (small sums, larger scripts, slanted
≤ and ≥, Century and other old faces), `libreoffice`, which draws the
equations with LibreOffice Math as Word and OpenOffice equations look, or
`typewriter`, which types them as on an office typewriter with symbols
overstruck, typed from a symbol element or drawn in by hand.
`build` writes 1,000-equation tars to `state/equations/v1/<split>/`, or
`state/equations/libreoffice-v1/<split>/` for LibreOffice and
`state/equations/typewriter-v2/<split>/` for the typewriter and
`state/equations/hotmetal-v1/<split>/` for hot metal (`--out`), prints
one JSON line per shard, and skips shards already built, so an interrupted
build resumes. `--style` is a font: `cm`, `times`, `palatino`, `txfonts` or
`pxfonts` for pdfLaTeX; `liberation`, `caladea`, `dejavu`, `stix`, `century`
or `charter` for LibreOffice; `courier`, `liberation`, `gothic` or `prestige`
for the typewriter; `century`, `bookman`, `utopia`, `modern`, `times` or
`upright` (Times with roman letters) for
hot metal. How equations are generated and written
is in [synthetic equations](docs/architecture.md#synthetic-equations).

Real equations come from papers' LaTeX: download RedPajama's arXiv files
(the list is in `https://data.together.xyz/redpajama-data-1T/v1.0.0/urls.txt`;
about 800 MB each) into `state/arxiv/rp-sample/`, pull out the display lines
the equation tree can say, and draw them in each look:

```sh
scripts/dev.sh run python3 scripts/equations.py arxiv --out state/arxiv/equations-v1 state/arxiv/rp-sample/shard*.jsonl
for r in pdflatex hotmetal libreoffice typewriter; do
  scripts/dev.sh run python3 scripts/equations.py build --source state/arxiv/equations-v1 --renderer $r --count 100000 --jobs 8
  scripts/dev.sh run python3 scripts/equations.py build --source state/arxiv/equations-v1 --renderer $r --split val --count 2000
done                                            # to state/equations/arxiv-<renderer>-v1/
```

The sets the reader trains on now are rebuilt by the recipes in `scripts/datasets/` (each runs from anywhere
and logs to `state/logs/`): `arxiv-v3.sh` (250,000 lines per look from `state/arxiv/equations-v2`),
`several-v1.sh`, `typewriter-v2.sh`, `pages-v1.sh` (needs the GPU) and `pages-long-v1.sh`.

`arxiv` also copies the whole several-line displays to `OUT/several/`, a source of their own, so they can be
drawn more often than their share of all lines (`scripts/datasets/several-v1.sh` style, for each renderer):

```sh
scripts/dev.sh run python3 scripts/equations.py build --source state/arxiv/equations-v3/several --renderer typewriter \
    --count 34000 --jobs 6 --out state/equations/several-typewriter-v1
```

Detector-cut crops (see [detector-cut crops](docs/architecture.md#detector-cut-crops)) set papers as whole
pages, box their equations with the layout detector and label each box with the true LaTeX of the displays
inside it. They need the GPU for the detector; check a sample on the review desk before training on them:

```sh
DEV_GPU=1 scripts/dev.sh run python3 scripts/equations.py pages --shard state/arxiv/rp-sample/shard0.jsonl \
    --count 60000 > state/logs/pages-v1-train.log 2>&1                  # to state/equations/pages-v1/train/
DEV_GPU=1 scripts/dev.sh run python3 scripts/equations.py pages --shard state/arxiv/rp-sample/shard3.jsonl \
    --split val --count 2000
scripts/dev.sh run python3 scripts/review.py pages state/equations/pages-v1 --count 60
scripts/dev.sh run python3 scripts/equations.py pages-long      # its crops of 2+ lines, to pages-long-v1
```

## Equation test set

The equation reader's test set is display equations from scanned old papers,
with checked LaTeX, in `eqbench/sets/` (see
[equation test set](docs/architecture.md#equation-test-set)):

```sh
scripts/dev.sh run python3 scripts/equation-bench.py crops --name hastings-1970     # crops to state/eqbench/hastings-1970/
scripts/dev.sh run python3 scripts/equation-bench.py detect --document 59 --name X  # draft a new set from the layout's boxes
```

The larger judged test (`scripts/judged-bench.py`) adds the held-out scanned crops of the teacher's sets (672 crops
in all) and has a big model judge each reading right or wrong, so equivalent LaTeX isn't counted as errors:

```sh
scripts/dev.sh run python3 scripts/judged-bench.py build                       # crops to state/jbench/
scripts/dev.sh run /opt/doclayout-yolo/bin/python scripts/judged-bench.py read \
    --model run21=state/models/eqreader/run21/last.pt --cpu                    # a model's readings
scripts/judged-bench.py judge run10 run21 --jobs 24                            # DeepSeek on each (host; cached)
scripts/judged-bench.py score run10 run21                                      # share right per stratum, 95% interval
```

## Equation reader

The equation reader (see [equation reader](docs/architecture.md#equation-reader))
trains on the synthetic equations and is scored on them and on the test sets:

```sh
DEV_GPU=1 scripts/dev.sh run /opt/doclayout-yolo/bin/python scripts/equation-reader.py train \
    > state/logs/eqreader-run1.log 2>&1                                     # to state/models/eqreader/run1/
DEV_GPU=1 scripts/dev.sh run /opt/doclayout-yolo/bin/python scripts/equation-reader.py score
scripts/dev.sh run /opt/doclayout-yolo/bin/python scripts/equation-reader.py read --cpu crop.png
```

Training on the GPU queue (`gpu_queue`, the owner's one queue for both GPUs) goes in short chunks, so the queue
can stop between them for other work and resume on either GPU. `scripts/queue-train.py` (on the host; needs `gpuq`)
pushes the code to the `pdf2latex-code` volume (`train/`), the training sets of the `grammar`, `long` and
`taught3` mixes and the test sets to `pdf2latex-data` (`state/`, never written by a job) and run6's checkpoint to
`pdf2latex-run6` (`local/`); each run has its own volume, `pdf2latex-<run>`, with each chunk's output at `/<step>`,
so dropping a run is deleting its volume. It then submits chained jobs of `--chunk` steps (1,000 by default), each resuming the last one's
output, in the public PyTorch image and tagged `personal`:

```sh
python3 scripts/queue-train.py stage                     # again after changing the code or the sets
python3 scripts/queue-train.py submit run13a --chunks 10 --init run6 -- --mix grammar --dim 512 \
    --enc-layers 8 --dec-layers 8 --lr 3e-4 --warmup 2000 --steps 10000 --gpu-mib 5000
python3 scripts/queue-train.py submit run13a --chunks 10  # ten more, same options
python3 scripts/queue-train.py submit run13b --chunks 10 --init run13a/2000 -- --lr 1e-4 ...  # a new run from a chunk
python3 scripts/queue-train.py pull run13a                # newest finished chunk to state/models/eqreader/run13a
```

`--init` takes a staged run (its `best.pt`) or `RUN/STEP`, a finished chunk (its `last.pt`): the new run gets
its weights and a fresh optimizer, so its own `--lr` and schedule apply (a resumed run keeps the checkpoint's).
Jobs run alone on a runner; `--share` declares their size (9 cores, 16 GB RAM, 6 GB VRAM) so they may share one, and
`--runner pickle` (or `potato`) pins them to one machine. Chunks are `resumable` queue jobs: `gpuq move ID [RUNNER]` stops one (SIGTERM), it saves `last.pt`
and carries on from there on the other machine; it also saves every 20 minutes (`--save-minutes`), so a lost runner costs
at most that much. Chunks don't evaluate themselves (`--eval-every 0`): `submit` adds a score job after every chunk
ending on a multiple of `--score-every` (2,000), validating on the run's own mix, which runs on whichever GPU is free
while the next chunk trains (`--score-every 0` makes the chunks evaluate in place, as before; evaluating 250 of each of
taught3full's 15 sets in place took 80 minutes a time on pickle, against 35 for the 1,000 steps). `score RUN/STEP` (a chunk in the volume) or `score RUN` (a local run in
`state/models/eqreader`, its `--file`, `last.pt` by default, pushed first) scores a model on the test sets as a
queue job, the same as `equation-reader.py score --mix long --count 50` (`--mix` picks the sets it validates on, long by default so models compare alike, and `--count` how many of each; the test sets are read whole), into the run's volume at `scores/<step>-<file>/score.json` (`scores/local-last` for a local run), which
`gpuq pull pdf2latex-<run> scores/<step>-<file> state/scores/<run>-<step>` fetches. `train --deep-init 1` starts a new deep reader with its
residual projections shrunk by 1/sqrt(2 × layers), and `--accumulate N` sets the batches per optimizer step (4).

`train` saves `last.pt` every `--save-every` steps (1,000) and stops at `--stop-at` (a chunk's end) without
changing the learning-rate schedule, which `--steps` sets.

`train` resumes `last.pt` when it is there and stops at `--steps` or
`--until TIME`; `--mix real` (the default) trains on the grammar's and the real
equations, `--mix grammar` on the grammar's only (a resumed run keeps its own);
`--mix lines` on those and on whole several-line displays (`several-<renderer>-v1`); `--mix pages` on those and, for a third of its crops, the detector-cut page crops (`pages-v1`); `--mix long` on those and, weighted up, their crops of two lines or more (`pages-long-v1`); `--mix wide` as `long` with the real equations of `equations-v4` (`arxiv-<renderer>-v4`, `several-<renderer>-v2`, built by `scripts/datasets/arxiv-v4.sh`) in place of the older ones; `--mix both` as `long` with the older and the `equations-v4` real equations side by side, each at half the real share; `--mix taught` as `long` with the judge-passed teacher readings of the corpus's own scanned crops (`taught-terra-v1`) for a fifteenth of its crops; `--mix taught2` the same from the rebuilt teacher set (`taught-terra-v2`) for an eighth; `--mix taught2x` the same for a fifth; `--mix taught3` the same from `taught-terra-v3` (with the Pacific Journal pilot) for an eighth; `--mix longfull` as `long` with the full grammar's sets (`full-<renderer>-v1`, built by `scripts/queue-sets.py submit full -- --full`) in the grammar's place, and `--mix taught3full` the same with `taught-terra-v3` for an eighth; `--dim`, `--enc-layers`, `--dec-layers` and `--heads` set a new run's size (left unset, an `--init` run keeps its checkpoint's size; otherwise 256 wide, 4+4 layers, 8.9M parameters; run13 is 512 wide with 8+8, 61M, and needs `--gpu-mib 5000`); `--init FILE` starts a new run from another run's checkpoint
(its weights carried over token by token, new tokens learned from scratch);
`--budget` (pixels) and `--token-budget` (padded tokens) size its batches; `read` takes crops cut from 300 dpi pages of 10 point text.

## Review desk

The review desk (see [review desk](docs/architecture.md#review-desk)) is a web page,
<http://review.bam> on the tailnet, for judging model output one item after
another: a verdict key (1 right, 2 wrong, 3 unsure), tag keys for what is wrong,
a note, and the LaTeX to correct in place. Every change is saved at once. Run it,
make a set from a typeset sample, and read the notes:

```sh
docker compose -f reviewdesk/compose.yaml up -d --build      # the server, on 127.0.0.1:8575
scripts/dev.sh run python3 scripts/review.py equations scratch/typeset/eq-40   # set eq-40: flagged readings
scripts/dev.sh run python3 scripts/review.py equations scratch/typeset/eq-40 --all   # every reading
scripts/dev.sh run python3 scripts/review.py versus scratch/typeset/eq-40b scratch/typeset/eq-40-run6   # old vs new reader
scripts/dev.sh run python3 scripts/review.py recreated scratch/typeset/eq-40-inline --name eq-40-pages   # whole pages, ours beside the paper
DEV_GPU=1 scripts/dev.sh run /opt/doclayout-yolo/bin/python scripts/review.py models davidson-marschak-1958 \
    --model old=state/models/eqreader/run3/best.pt --model new=state/models/eqreader/run6/best.pt   # models side by side
scripts/dev.sh run /opt/doclayout-yolo/bin/python scripts/review.py models cox-roberson-smith-1982 --cpu \
    --model run10=state/models/eqreader/run10/best.pt --model run21=state/models/eqreader/run21/last.pt \
    --only p05-1 p06-1 --name cox-run10-vs-run21   # just some equations of the set
scripts/dev.sh run python3 scripts/review.py list
scripts/dev.sh run python3 scripts/review.py notes eq-40
```

Caddy (`/etc/caddy/Caddyfile`) proxies `review.bam` to the server, and the
tailnet's DNS (`/services/headscale/headscale_data/extra-records.json`) names it.

## Model judges

`scripts/judge-readings.py` (run on the host: it calls the `codex` and `claude` CLIs, and OpenCode Zen's API with the key in `~/.local/share/opencode/auth.json`) scores
big vision models as judges of equation readings against your review-desk verdicts, to learn
whether one can catch a reading's errors in your place:

```sh
scripts/judge-readings.py cases                                  # every judged reading, to state/judges/cases.jsonl
scripts/judge-readings.py run --judge gpt-6.2-sol-high --jobs 4  # ask a judge about each (answers cached)
scripts/judge-readings.py score                                  # each judge's agreement with you, per set
```

Judges: `gpt-6.2-sol-high`, `gpt-6-luna` (Codex), `claude-opus-5-5`, `claude-sonnet-5-5`, `claude-haiku-5-5` (the `claude` CLI, on the owner's subscription), and `zen-qwen3.6-plus`, `zen-kimi-k3`, `zen-gemini-3.8-flash`, `zen-deepseek-v4.1-flash` (Zen; its free variant is rate-limited too hard to judge). `taught` unpacks the teacher's kept readings (`taught-v1`) into `state/judges/taught.jsonl`, spread over papers; `run --cases taught` judges them and `passed --judge NAME` lists what a judge passed. `keep --judge NAME` copies the readings it passed into a training set (`state/equations/taught-terra-v1`), which `equation-reader.py train --mix taught` adds to `long`'s mix. `fix --fixer NAME --judge NAME [--limit N]` has a Codex model correct the readings a judge failed, from the crop and the judge's critique, into `state/judges/fixed-<fixer>.jsonl` (canonical LaTeX; answers cached in `state/judges/<fixer>-fix/`); judge those with `run --cases fixed-<fixer>` and `passed --cases fixed-<fixer>`, and `keep --fixed fixed-<fixer>` adds the passed corrections to the training set (tagged `fixed_by`). (A batch from a few books is built with `scripts/equations.py taught --out SET --since-run N --val-by-page`, so validation holds out pages, not whole books.) Born-digital pages' readings are first checked against the page's own text layer: `scripts/dev.sh run python3 scripts/glyph-check.py sample --n 400` checks a sample and summarises it, `glyph-check.py all --dir books` checks every reading (`state/glyphcheck/all.jsonl`, about 20 minutes for 32,000), `glyph-check.py verdicts` marks each pass, fail or unchecked by book trust (`state/glyphcheck/verdicts.json`), and `scripts/equations.py taught --digital --verdicts state/glyphcheck/verdicts.json --out SET --since-run N --val-by-page` builds the set without the failed ones. `taught --root SET --name NAME` makes a new teacher batch's cases under its own name (`state/judges/NAME.jsonl`), and `passed`/`keep --cases NAME` work on them. `scripts/judge-taught.sh JUDGE TAUGHT_ROOT KEPT_ROOT` does it all unattended (`CASES=NAME` picks the case set, `JOBS=N` the judge's parallel calls; with `FIXED="fixed-<fixer> ..."` it also keeps the passed corrections, each only on the crop it corrected): it judges until every reading is answered, waiting out Codex's usage limit (a one-word probe every 15 minutes) or, for other judges, 15 minutes whenever a pass answers nothing new, then keeps the passed ones; train on them through the GPU queue (`queue-train.py`). Start it detached, e.g. `CASES=taught-pjm2 JOBS=4 systemd-run --user --unit=deepseek-judge --working-directory=$PWD --setenv=CASES --setenv=JOBS scripts/judge-taught.sh zen-deepseek-v4.1-flash state/equations/taught-pjm2-v1 state/equations/taught-deepseek-pjm2-v1`; its log is `state/logs/judge-<cases>-<judge>.log`. To train on a batch while it is still being judged, `scripts/refresh-taught.sh UNIT JUDGE CASES TAUGHT_ROOT KEPT_ROOT [SECONDS]` (detached too, e.g. `systemd-run --user --unit=taught-refresh --working-directory=$PWD scripts/refresh-taught.sh deepseek-judge zen-deepseek-v4.1-flash taught-pjm2 state/equations/taught-pjm2-v1 state/equations/taught-deepseek-pjm2-v1`) rebuilds the kept set from what the judge has passed every hour and pushes it to the queue's data volume, so a reader training on it (run18 on `--mix taught4full`) takes the new readings at its next chunk; it stops after pushing the judge's final set (log `state/logs/refresh-<cases>-<judge>.log`). Codex judges also include `gpt-6.2-astra-high` and `gpt-6.1-terra-high`. A judge sees the crop and one reading, never your call or the other reading. `score`
counts the wrong readings it passed (the costly miss) and the right ones it failed.

## Project task tracker

```sh
scripts/dev.sh run scripts/todo.sh list
scripts/dev.sh run scripts/todo.sh validate
scripts/dev.sh run scripts/todo.sh stats
```

See [CLAUDE.md](CLAUDE.md) for the documentation map and working practices.
