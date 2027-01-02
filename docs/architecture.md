# Architecture

## Proposed conversion pipeline

Each pass should produce inspectable output that can be evaluated on its own. Keep
source page numbers, coordinates, and region IDs through to the generated LaTeX.

1. **Ingest pages.** Accept born-digital PDFs and scans. Preserve page dimensions
   and rotation (including A4 and US Letter); retain any usable PDF text and vector
   content alongside rendered pages.
2. **Detect and label regions.** Locate bounding boxes and classify body text,
   titles and headings, headers and footers, footnotes, equations, figures, plots,
   tables, captions, and marginal notes. Record reading order separately from
   physical placement so both can be reconstructed.
3. **Recognize region content.** Extract embedded text when usable and run OCR on
   scanned regions. Use equation recognition to recover structured math, including
   symbols and grouping, and use figure-specific passes to recover labels, axes,
   legends, and plotted marks. Keep uncertainty tied to the source region.
4. **Generate LaTeX.** Assemble recognized content and page geometry into an
   editable, compilable document. Keep prose in reading order and equations as
   semantic LaTeX, with page-positioning details separate from the content as far
   as practical. Use real PDF text and vector drawing commands rather than
   flattening pages into images. Recreate plots in PGFPlots/TikZ or a comparable
   native LaTeX library where there is enough evidence. A PDF may not contain the
   original plot data: label digitized values as estimates and fall back to a
   figure crop when a native reconstruction would require guessing.
5. **Measure fidelity.** Compare the compiled output to the original. Score
   region labels and coordinates, reading order, text accuracy, equation
   accuracy, plot reconstruction, and page placement separately so a good visual
   match cannot conceal wrong content. Check that text is extractable from the
   compiled PDF and can be read in order from the LaTeX, and report which regions
   still depend on raster assets. A full-page image with hidden OCR does not count
   as a reconstruction.

## Local corpus and page-layout training

The owner's academic PDF library lives in `data/` (1,167 PDF files at initial
inventory, not necessarily 1,167 distinct papers). Git ignores the corpus.
Keep the original PDFs intact; a page manifest can reference each original by
document ID and page number. Render individual pages on demand or cache them
if profiling shows a benefit. Record the render settings and coordinate
transform so box predictions can be mapped back to PDF coordinates.

Train one shared layout detector with pages as examples, not a separate model
per page. Its first target is a set of bounding boxes and region classes;
evaluate reading order separately. The raw PDFs are inputs, not layout labels:
start with predictions from an existing detector, then hand-check a small,
representative benchmark. Use the first 100 labeled pages to refine the
annotation rules and evaluate the baseline, not as the full training set.
Group duplicate copies and versions of a paper before assigning splits, and
keep every page and synthetic scan of a paper in the same split. Include real
scans in evaluation if available. Preserve page order for later document-level
work such as linking captions or continuing text across pages.

## Corpus database

The `corpus/` package keeps everything known about the library in SQLite at
`state/corpus.sqlite`: a single file, no server, standard-library access, and
enough for one user's corpus of a few thousand PDFs. Writes happen in the
parent process while workers only read PDFs, so there is one writer. The
schema is versioned with `PRAGMA user_version` and migrated on open
(`db.py`); add a new entry to `MIGRATIONS` rather than editing an old one.

- **documents**: one row per distinct byte stream, keyed by SHA-256, so a
  file copied or renamed is one document. Page count and document kind.
- **files**: every path where a document was found, with its size and
  modification time (to detect changes), the year, authors, title and note
  parsed from the `YEAR - Authors = Title (note).pdf` naming convention
  (`names.py`), and a `missing` flag for files that vanished.
- **metadata**: key/value pairs per source, so conflicting values are kept:
  `pdfinfo` (the info dictionary), `xmp`, and `text` (a DOI printed on the
  first two pages).
- **pages**: per-page geometry and the page-kind signals and result.
- **runs** and **stages**: each tool invocation is a run (tool, version,
  configuration, start, end); each (document, page, stage) has a status of
  pending, running, done, failed or skipped, with attempts and the last
  error. Page 0 means the whole document. Commands select work by stage
  status, so they resume after an interruption.
- **regions**: layout boxes from any run, in 0–1000 units of the page as
  displayed (after `/Rotate`), origin top left, with label and confidence.
  A page's regions for a stage are replaced when that stage is rerun.
  Stage `layout:paddle-vl` (PaddleOCR-VL as a teacher, on scanned pages only)
  stores the parsed blocks instead of the detector's boxes: no confidence,
  `reading_order` from 0, and `extra = {content}` holding the block's text,
  LaTeX (formulas) or HTML (tables). It waits until the GPU has room for the
  vLLM server's half of the card plus 2.5 GB for the client, and never pushes
  another program out; see
  [model strategy](#model-strategy-and-repeatability).
- **document_summary** (view): best-known title, authors, year and DOI, taking
  the file name first, then XMP, then the info dictionary.

On the first full scan: 1,167 files, 1,155 distinct documents (12 with
duplicate copies), 770 with a parsed year and 338 with a DOI. A DOI found in
the page text is a hint, not an identity: different versions of one paper
share it (useful for grouping), but articles in one journal issue can pick
up a neighbour's DOI from a cover page.

### Fusion

`scripts/corpus.py fuse` (`corpus/fuse.py`) combines each page's
DocLayout-YOLO regions with its text lines, using `layoutbench/fusion.py`, as
stage `fuse` (per page; resumable, so rerun it once more layout pages are
done). Lines come from pdftotext on born-digital pages and from Tesseract on
scans; pages with neither (vector drawings, blank pages) are fused without
lines. A line's source block is the pdftotext block or Tesseract paragraph
holding most of it. Fused regions are stored in **regions** with
`extra = {flags, alt, lines, sources}`. The rules and flags are described in
the module docstring and the benchmark results under
[Layout benchmark](#layout-benchmark). The flags are the review queue for
the vision model: `no-lines`, `extent`, `gap`, `split`, `overlap` and
`lines-only`.

First full run (2026-11-19), after DocLayout-YOLO on all 47,828 pages (63
minutes on the GPU), pdftotext on the 37,254 digital pages and Tesseract on
the 9,190 scanned ones, none failing: 600,699 fused regions, of which 97,219
(16%) carry a flag, on 32,413 pages. Flagged shares by page kind: digital
13%, scan 19%, scan-ocr 16%, no-text 81% (no lines to confirm anything).
Most common flags: `no-lines` 28,769, `extent` 23,863, `lines-only` 18,255,
`split` 16,217, `overlap` 13,557, `gap` 4,196. Their top and bottom edges on scans are the
detector's (snapping them to the ink was tried and did not help; see the layout benchmark).

### Works

A work is one paper in all its versions: working paper and published
version, other scans, annotated copies, appendices and excerpts.
`corpus/works.py` rebuilds **works** and **work_members** from scratch each
time (`scripts/corpus.py works`); a work's id is its lowest document id, and
every document belongs to exactly one work. Documents are joined by, with
the reason stored on each member:

- `doi`: the same DOI in XMP metadata;
- `text-doi`: the same DOI printed on the first two pages;
- `title`: the same normalised file-name title (case, accents, punctuation
  and words such as "annotated" ignored), when the title has 30 or more
  characters or the authors share a surname, so two chapters both called
  "Introduction" stay apart;
- `title-similar`: a shared author surname and titles whose word sets
  overlap by 85% after folding British spellings and dropping articles;
- `part`: a shared author surname and one title extending the other with a
  word that names a part (appendix, table, chapter, page, supplement…), so an
  appendix joins its paper but a follow-up such as Holt and Laury's 2005
  "…New Data without Order Effects" does not join their 2002 paper.

A DOI only joins two titled documents whose titles overlap by 60%, and joins
an untitled document only when every titled document carrying that DOI
agrees (and, for a text DOI, only when two documents carry it): all the
articles of one 2014 special issue carry the issue's DOI, even in XMP.
Metadata titles are not used because many are tool names ("ACDSee print
job"). On the current corpus: 1,081 works, 137 documents sharing a work with
at least one other version.

### Layout runs

`corpus/layout.py` runs a layout tool over every classified page it applies
to as stage `layout:<tool>`, one stage row per page plus the document row,
which is done once every page is and failed if any page failed. A pool of
processes prepares chunks of pages while the parent stores the results; at
most three chunks per process wait unstored. Scanned pages go first. The
tools, in `corpus/layout_tools.py`:

- **doclayout-yolo** (every page): the pool renders chunks of eight pages to
  grayscale PGM at 150 dpi and one long-lived detector process, fed image
  paths on standard input, answers one JSON line per page. 150 dpi gives the
  same boxes as 300 dpi within one unit (the detector resizes to 1,024
  pixels); 100 dpi did not (a 65-unit miss on one page). A detector crash
  fails only its chunk and starts a fresh detector. Confidence threshold 0.2,
  as in the benchmark. About 19 pages a second on the RTX 2000 Ada.
- **tesseract** (scan and scan-ocr pages): each pool process renders at 300
  dpi, removes dark clusters of up to 30 pixels (`layoutbench/tools/despeckle.py`,
  content not moved) and stores Tesseract's block, paragraph and line boxes.
  unpaper's equivalent filter took over 10 seconds a page on library scans;
  this one takes 0.1 seconds and scores the same on the benchmark. About 8
  pages a second with 20 processes.
- **pdftotext** (digital and digital-over-image pages): block and line boxes
  from the text layer, one `pdftotext -bbox-layout` call per 32 pages.
  `pdftotext` reports the unrotated page size but coordinates in the rotated
  frame, so width and height are swapped for pages turned 90 or 270 degrees.

The run's configuration (dpi, threshold, cleaning, weights revision, device)
and tool versions are stored on its row in **runs**. Tesseract and
pdftotext regions have no confidence.

GPU layout runs go through the GPU queue (`scripts/queue-corpus.py`), whose jobs can't reach the database: each
job runs `corpus.py layout --pages LIST` on a copy (`PDF2LATEX_DB`) and `corpus/transfer.py` exports the runs it
added, with their stage rows and regions, as JSON lines; importing them gives the runs new ids and replaces each
page's earlier regions for that stage, as storing them directly does. Documents keep their ids, since every copy
is made from this database (so documents must not be renumbered while jobs are out).

## Page kinds

Decide per page, not per document, whether a page is born digital or scanned.
Publishers often add a born-digital cover page to a scanned paper, and the
`Creator`/`Producer` metadata is blank or misleading for about 40% of the
corpus, so metadata is at most a hint. [`scripts/page-kind.py`](../scripts/page-kind.py)
(logic in `corpus/pagekind.py`) reads three signals from the PDF itself:

1. **Image cover.** The share of the page covered by images drawn at 100 ppi or
   more, from `pdfimages -list`. A scan is one image (or a few tiles) covering
   at least 70% of the page; a born-digital raster figure covers part of it.
2. **Text layer.** Words per page from `pdftotext`, plus font embedding and
   render-mode-3 text from pypdf. These are recorded but not decisive: OCR
   tools hide text in different ways (ABBYY places it under the image,
   OCRmyPDF uses embedded fonts).
3. **Visible text.** For a page with both a full-page image and text, render it
   with Ghostscript at 36 dpi with and without `-dFILTERTEXT` and measure the
   share of the page's ink that disappears. Born-digital text accounts for
   about all of it; a hidden OCR layer for almost none. On the corpus the
   ratio is bimodal, below 0.4 or above 0.6, and the cut-off is 0.6.

The kinds are `digital` (text, no full-page image), `no-text` (no text, no
full-page image: vector-only or blank), `scan` (full-page image, no text),
`scan-ocr` (full-page image with a hidden text layer) and
`digital-over-image` (visible text over a full-page image, which is rare and
needs review). A document is `scanned` when every page but at most one is a
scan, otherwise `mixed` if it has any scanned page.

Route each page by kind. On born-digital pages the PDF's own line, word,
font and vector geometry is exact and is trusted outright; detectors add
region labels and grouping. On scanned pages, clean the image (threshold,
despeckle, deskew) and fuse the boxes from several detectors and Tesseract,
with an existing OCR layer as one lower-weight vote. Fuse by matching boxes
across tools rather than averaging them, since tools disagree on granularity.
Calibrate each tool's weight on synthetic scans of born-digital pages, where
the geometry is known exactly. A vision-language model only adjudicates what
the tools disagree on (one block or two, which label), plus reading order and
a final side-by-side check; it does not produce coordinates.

## Layout benchmark

`layoutbench/` scores layout tools against exact geometry. Ground truth is the
`pdftotext -bbox-layout` lines of a born-digital page (`truth.py`).
`degrade.py` turns a 300 dpi render into a synthetic scan, deterministically
per page, with three profiles: `clean` (render only), `light` (0.3° tilt,
blur, grey noise, dust, JPEG) and `heavy` (1° tilt, more blur and noise,
dense dust and blots, a dark gutter and top edge, 1-bit threshold). Tilt is the
only step that moves content, so ground-truth boxes are rotated with the page
and replaced by their enclosing boxes. `scoring.py` compares each tool box
with the union of the lines whose centres it holds, and counts missed lines
and boxes with no line. Runners in `tools/` return boxes at each granularity
a tool offers; a detector that needs its own Python environment runs as a
worker script under that environment's interpreter and returns JSON.

Findings on six pages of one paper:

- Tesseract layout analysis on a clean render misses no lines, with left and
  right edges within about 2 units of the 0–1000 frame. That matches ink
  snapping of the vision model's boxes, without the model.
- On heavy scans, dust next to a short last line of a paragraph extends the
  line toward the margin. Cleaning with unpaper first (speck filter 30 pixels,
  no deskew or re-centring, so coordinates do not move) brings light scans to
  clean-page accuracy and heavy scans to no missed lines, apart from a few
  boxes stretched by period-sized blots.
- Aggressive cleaning also removes i-dots and punctuation. Use the cleaned
  image for layout only; OCR reads the original.
- DocLayout-YOLO (DocStructBench weights, unchanged) misses at most 1 of 251
  lines on clean, light and heavy scans with no cleaning, with edges within
  about 2–6 units, at about 7 seconds a page on the CPU. It is robust to dust
  but not to dark borders, which a figure box can absorb. Its labels are the
  weak part: section headings come back as `title`, and footnotes share the
  `abandon` class with headers, footers and page numbers. Labels of the same
  boxes agree between clean and degraded scans about 72% of the time.
- Speed, on 100 library pages at 300 dpi (50 born digital, 50 scanned) with
  the model loaded once: 0.19 s a page on the RTX 2000 Ada GPU, of which about
  0.09 s is decoding the PNG; 0.55 s a page on the CPU as 8 processes × 4
  threads; 0.97 s as one 32-thread process. GPU and CPU find the same boxes
  with the same labels, with edges differing by at most 0.02 units, but no two
  devices or thread counts agree bit for bit. Repeatability tests for
  detectors therefore compare within a tolerance.
- Speck removal with a connected-component filter
  (`layoutbench/tools/despeckle.py`, clusters of at most 30 dark pixels)
  scores the same as unpaper's speck filter on light and heavy scans in
  0.1 instead of over 10 seconds a page.
- Tesseract line boxes hug the ink: their tops and bottoms sit a consistent
  4.5 units inside pdftotext's font-height boxes (left edges agree within
  0.3). That is a convention, not noise, so fusion takes only left and right
  edges from Tesseract.
- Fusing DocLayout-YOLO regions with Tesseract lines (`layoutbench/fusion.py`,
  `fusion` in `scripts/layout-baseline.py`): with the regions found only by
  Tesseract left out, edge RMS falls from 3.0 to 1.9 (left) and 2.5 to 1.3
  (right) on light scans and from 6.5 to 3.5 and 4.2 to 2.2 on heavy scans;
  top and bottom are unchanged, and duplicate detections drop out (57 boxes
  instead of 60–61). The Tesseract-only regions recover the one line the
  detector misses on heavy scans, but also turn a dark page edge and a
  blot-stretched line into false regions, so they are flagged `lines-only`
  rather than trusted.
- Snapping fused text regions' tops and bottoms to the despeckled ink
  (tried 2026-11-29, not kept): the truth is the text layer's font boxes,
  and how far a font box reaches beyond a region's ink varies with what its
  first and last lines hold (capitals, descenders): about half a line's inked
  height above and two thirds below, but with a spread of a third of a line
  (3 units), worse than the detector's own edges (top RMS 1.9, 2.8 and 4.8
  units clean, light and heavy). The detector's own offset is no constant
  either: its regions sit 2 to 4 units inside the font boxes on Monroe's pages
  but 1 to 2 outside on Harrison's and Lau & Yoo's, so neither a snap nor a
  fixed correction is applied; the detector's tops and bottoms stand.
- Asking about the corpus's doubtful scan regions (`layoutbench/doubtful.py`,
  `scripts/adjudicate-corpus.py`, on the host): the same one-box question,
  only for regions of the kinds fusion gets wrong (low plain text set closer
  than the page's body, leftover `abandon`, `lines-only`, `overlap`; 13,283
  regions on 2026-11-29), answers cached beside the crops and stored as an
  `adjudicate` run (a region row per answer, its label the class, `extra`
  naming the region it answers and its old label). The labeller answers in
  3–4 s a box now. A pilot of 30 low plain-text regions chosen by position
  alone were all body (textbook paragraphs), so low regions are asked only
  when their lines are set closer than 0.9 of the page's body text; of 40 such,
  it called 18 footnotes, 16 body, and 6 other, and the ones checked by eye
  were right.
- Region classes (`layoutbench/labels/`): every pdftotext block of the six
  pages is labelled by eye (body, heading, header, footer, footnote,
  caption, table), and a tool's label for each line is that of the region
  holding its centre. DocLayout-YOLO gets 76% of lines right on every
  profile; all of its errors on clean and light scans are `abandon`, which
  it uses for headers, footers and footnotes alike. Splitting `abandon` by
  position in fusion (above the body: header; the lowest short region below
  it: footer; the rest below it: footnote) brings clean and light scans to
  100% and heavy scans to 90%, where the remaining errors are footnotes the
  detector calls body text. The rule was tuned on these six pages of one
  paper; on six pages of two more papers labelled 2026-11-29 (Harrison et
  al. 2018 and Lau & Yoo 2021, 213 lines, `harrison-2018.toml` and
  `lau-yoo-2021.toml`) it holds: DocLayout-YOLO 77% strict on every
  profile, fusion 100% clean and light and 95% heavy (7 footnote lines the
  detector calls body text, 3 footer lines).
- Asking the vision model (`default:labeller`, no thinking) which class a
  fused region is (`layoutbench/adjudicate.py`, `scripts/adjudicate-bench.py`):
  with every box numbered on one page, it called every box "header" on 7
  of 18 pages and lost to fusion everywhere. Asked one box at a time (the
  full page width from a quarter page above to a quarter page below, only
  that box outlined, its vertical position in the prompt) it is right
  almost always: taking every answer except "noise" (it calls the
  publisher's logo footer noise) keeps clean scans at 100% of lines and
  lifts heavy scans from 90% to 98%, fixing the footnotes the detector calls
  body text. Asking only about flagged regions does not help, because those
  footnotes are not flagged. Each question takes about 16 seconds on the
  shared GPU, so the whole corpus (600,699 regions) is out of reach; it has
  to be aimed at regions whose label is in doubt.
- So the tools complement each other: DocLayout-YOLO for region extent and
  coarse labels, Tesseract for line geometry and text, and the PDF itself on
  born-digital pages. Distinguishing footnotes, headers and headings needs
  position, font and text cues on top of either.
- PaddleOCR 3.7 (`layoutbench/tools/paddle_pages.py`, 2026-11-19), both whole-page
  pipelines on the GPU, scored as `block` (their parsed blocks); their `region`
  boxes include nested and page-wide boxes, so those edge errors are not
  comparable:
  - PP-StructureV3 (about 5 s a page): block edges are worse than fusion's
    (clean x0 5.6 against 2.2) and on heavy scans it drops a table and a
    header (20 of 251 lines missed). Labels are 98% right on clean, 96% on
    light and 81% on heavy scans. Its PP-OCRv5 text drops the spaces between
    words on light scans (21% of words, though 98% of characters) and reads
    specks as accents in formulas. It is not better than what we have.
  - PaddleOCR-VL 1.6 (the 0.9B vision-language model, about 18 s a page and
    about 10 GB of GPU memory) reads text far better than Tesseract
    (`layoutbench/textscore.py`, letters and digits recovered in order):
    clean 99.8% against 99.2%, heavy 99.7% against 97.9%; 97% of words on
    heavy scans against 91%. Its heavy-scan "extra" words are mostly a
    figure's numbers, which the PDF has no text for. Its LaTeX for inline
    maths on heavy scans is clean (`$H_{0}: \phi = \eta = 1$`). Labels: 98%
    clean, 97% light, 94% heavy (fusion: 100, 100, 90); every clean error is
    a page number it calls `number`, which the label map leaves as
    `abandon`. Block edges are like DocLayout-YOLO's (x0 5.7, y1 2.7 clean).
    In-process it takes about 18 s a page. With PaddleX's vLLM server
    reading the text (`layoutbench/tools/vllm_server.py`, the default) it
    takes about 2 s a page with the same scores and 119 of 120 blocks read
    identically; more workers do not help, since one keeps the GPU about
    90% busy. That is about 5 hours for the 9,190 scanned pages and about
    27 hours for the whole corpus. The server holds about 8 GB of GPU memory
    and the worker about 2 GB more.

## Qwen layout review pilot

Send a small sample of pages from two Monroe papers to a self-hosted Qwen vision
model and ask for labeled bounding boxes in a fixed, top-left-origin coordinate
system. Save the raw response, validated JSON, and generated LaTeX alongside each
review PDF under `scratch/layout/`. Flag invalid boxes rather than silently
correcting them.

Produce one three-page review PDF per source page, with identical page dimensions:

1. The exact rendered image sent to Qwen.
2. A LaTeX/TikZ drawing of the predicted boxes and labels on a blank page.
3. The same TikZ boxes and labels overlaid on the input image, with transparent
   boxes so the underlying content stays visible.

Reuse the same drawing and coordinate transform for pages 2 and 3 so the overlay
shows how the predictions align, not a second interpretation of the output.
The feedback pass sends that overlay, the clean input, and the numbered boxes
back to the model. It can revise coordinates only, not add, remove, or relabel
regions. Keep first-pass reviews unchanged and save revised reviews and
before/after coordinates in a separate `pass2/` directory.

Findings on six pages of one born-digital paper, scored against `pdftotext`
line boxes: without thinking, the model's coordinates were usable only on
images of about 1758×2665 pixels (2× the pilot's 144 dpi). At 3× and 4× it
drifted or rescaled its 0–1000 frame, and on very wide strips it shifted x.
Two full-width strips cut at blank rows of a 3× render missed 1 of 251 lines
against 20 for the whole page at 2×. Snapping each box to the ink inside it
brought every edge to within about 2 units of the 0–1000 frame. The model is
reliable about what a block is and unreliable about where its edges are,
which is why it adjudicates rather than draws coordinates (see
[page kinds](#page-kinds)).

## Line data

`scripts/line-data.py` (`linedata/`) turns the corpus's born-digital pages into
training data for a line recognizer of our own: an image of one line and its
exact text. It reads the corpus database but does not write to it, and builds
one document at a time, so it resumes after an interruption.

- **Lines and text** come from the text layer (`pdftotext -bbox-layout`),
  with escapes and typographic ligatures undone. Lines are dropped when they
  are empty, vertical, outside 3–40 pt tall, over 300 characters, or overlap
  another line by more than a third of the shorter one's height (superscripts
  and stacked maths that pdftotext split apart). Rotated pages (1.4%) are
  skipped.
- **Maths** is flagged, not dropped, since its plain text is not the label to
  learn. A line is maths when it has a maths symbol or Greek letter, when a run in
  a maths font (pdftohtml's font for each run: TeX's math italic, symbol and
  extension fonts, AMS, Symbol, fonts named Math) or a DocLayout-YOLO
  display-formula region overlaps it, or when it is **unmapped**. Unmapped
  means it holds glyphs its font gave no real Unicode value, or the Latin-1
  letters ð Þ þ ¼ ½ ¾ that Elsevier's maths fonts of the 2000s use for
  brackets and signs. Maths lines are to be labelled with LaTeX by the teacher.
- **The page check:** Tesseract reads the clean render, and at least 80% of
  the plain-text lines' letter-and-digit trigrams must appear in its reading.
  Counting trigrams ignores reading order, on which Tesseract and the text
  layer disagree on sound pages (two columns, tables, running heads). Sound
  pages score 0.87 and up. Pages that fail are dropped whole: sideways tables,
  and Elsevier maths whose mapping garbles most of the page. The check is per
  page, not per line, so lines Tesseract misreads stay in. The model has to
  learn more than Tesseract knows.
- **Crops** are cut from a 300 dpi greyscale render, widened by a quarter of
  the line's height above and below and half of it at each end, and stored
  clean as PNG. Scan damage is applied when the trainer loads a crop
  (`layoutbench.degrade.degrade_line`): the benchmark's profiles without tilt
  or border, with specks and blots scaled to the crop's share of a page, and
  seeded per crop so a run can be repeated.
- **Maths glyphs named** (`linedata/glyphnames.py`, from 2026-11-29, line
  data version 2): on pages with a maths or unmapped line, the page is read
  again through `typeset.source`, which names unnamed characters and
  misread maths glyphs from each word's font (`glyphs/`, [maths
  symbols](#maths-symbols)) and undoes Word's doubled maths letters (𝑉𝑉 for
  𝑉); a line takes that text when it holds no unnamed character and is about
  as long (within 15%). An unmapped line so named is a labelled maths line.
  On six maths-heavy documents, 289 lines were named and 29 stayed unmapped.
- **Splits** are by work (`linedata/split.py`, a hash of the work id): 90%
  train, 5% validation, 5% test, so every version of a paper is in one split.
- **Output:** `state/lines/v1/<split>/<document id>.tar`, one per document, in
  WebDataset layout: `<document>-<page>-<line>.png` and `.json` (text, maths
  and unmapped flags, box in 0–1000 page units, crop in pixels, dpi,
  provenance). `index.jsonl` has a line per document: lines kept and dropped
  by reason, and the pages that failed the check.

On a trial of 12 papers (313 pages): 15,852 lines kept, of which 3,293 are maths
(1,438 unmapped); 1,304 dropped as overlapping, 377 for failing the page check,
and 281 for shape. About 1.5 s a page per process, and about 8 KB a line.

The full build (2026-11-19, 971 documents, 70 minutes with 20 processes, 12 GB):
1.34 million plain-text lines and 278,000 maths lines (46,000 of them unmapped);
1,105 pages (3%) failed the page check. Train has 1.4 million lines, validation
109,000 and test 64,000. A page Tesseract cannot read in five minutes fails the
check alone (one page of document 705). Nearly all the 67,000 lines dropped for
height are plot markers and axis labels under 3 pt, in a few figure-heavy papers.

**Cleaned labels** (`linedata/labels.py`, `line-data.py clean`, 2027-01-02): the
page check passes a page whose text layer is right but for a few characters, and
run1 learned those slips and made them on scans. `state/lines/v1-clean` is v1 with
them mended; unchanged documents are hard links. Over all splits:

- Small capitals cut after their large first letter ("T HE R ECURSIVE", in about
  100 papers) and words cut at a ligature ("fi rst") are joined where the data's own
  word counts show one word: 1,929 lines. Lines with small capitals so mended are
  read four times an epoch (`repeat`), each with its own damage.
- 241 lines are refused: words cut elsewhere ("treatm ents"), and cut small
  capitals of unknown names with nothing in the line to confirm the cut.
- Five papers (documents 240, 245, 246, 263 and 280; 5,217 lines) whose font gives
  brackets as "Ž" and "." are left out whole, since a line with only the closing
  bracket cannot be told from a sound one.
- Eight papers (documents 596, 773, 776, 782, 790, 933, 1001 and 1017; 6,669 lines)
  whose text layer drops the hyphen of a word broken over two lines are left out
  too. Run2, trained with them, dropped it on 1 scanned line in 11 that should end in
  one. Lines that do end in one are now read three times an epoch (`HYPHENED`).

## Line recognizer

`lineocr/` is the lean line recognizer of our own (`scripts/line-ocr.py`): a
line crop in, its text out. It is trained from random initialization on the
[line data](#line-data), within the resident budget (at most 1 GB of GPU
memory, usable on the CPU).

- **Model** (`lineocr/model.py`, 4.4 million parameters, 18 MB): the crop is
  scaled to 40 pixels tall. Six small convolution layers (the first strided,
  so no full-size activations are kept) take it to one 256-wide feature per
  four pixel columns. Four transformer layers (4 heads, a depthwise
  convolution for position, so there is no maximum length) let each column
  see the whole line. A linear layer then scores each character and CTC's
  blank, decoded greedily. CTC fits plain text, which reads left to right.
  LaTeX for maths does not (a fraction stacks), so maths will get an
  autoregressive decoder on the same encoder once the teacher's labels exist.
- **Characters** (`lineocr/charset.py`): labels are normalized: composed
  accents, one kind of space, invisible characters gone, and the look-alike
  hyphens made one. Quotes, dashes and symbols stay as written. The set is
  every character used at least 50 times in the plain training lines: 148
  characters, covering 99.997% of the text. Lines with any other character are
  left out.
- **Training** (`lineocr/train.py`): only plain lines (not maths, not
  unmapped), with a damage profile drawn per crop and epoch (clean 20%, light
  40%, heavy 40%). Batches group lines of similar width up to 20,000 pixel
  columns, about 0.6 GB of GPU memory. The process is capped at 1 GB of
  allocator memory so it can share the card with the local LLM and speech
  services. AdamW at 1e-3, with a 2,000-step warm-up and a cosine decay, in
  bfloat16. Every 5,000 steps it scores 1,500 fixed validation lines at each
  profile and saves `last.pt`, plus `best.pt` when it scores best. A stopped
  run resumes from `last.pt`, with the shards in a new order. A new run may start
  from another's weights (`--init`); characters the two sets share keep their rows
  of the last layer. On the queue it trains in chunk jobs (`scripts/queue-lineocr.py`).
- **Scoring** (`lineocr/score.py`): character and word error rates and exact
  lines, per profile, on a fixed sample of a split. Tesseract reads the same
  damaged 300 dpi crops as single lines for comparison.
- **Environment:** it runs in the DocLayout-YOLO environment's torch
  (`/opt/doclayout-yolo`) rather than one of its own, since container runs
  have no network and that torch is already pinned there.

- **Pages** (`lineocr/pagelines.py`): to read a scanned page, it is first
  straightened. The tilt is the angle, within 2°, at which the rows of ink
  are sharpest, and the benchmark's tilts are found to within 0.1°. Lines
  are then found in DocLayout-YOLO's text-bearing regions, with overlapping
  regions merged, read top to bottom and column by column between
  full-width regions. A line's core is its busy rows, mostly the x-height.
  It is grown through the ink above and below in the core's own columns,
  so specks don't stretch it.
  - Cores under 0.45 of a typical line are joined to a neighbour, and those
    over 1.75 are cut at their faintest row. The typical height is measured
    again after the joining. A paragraph thick with inline maths (dots,
    primes, bars, scripts) has so many specks that the first median was a
    third of a line. Every line of Hastings 1970's page 7 was cut in two and
    read as nonsense ("Ull8Dl w8 Ildv" for "then we may"). With the second
    measure, the paper's word score rose from 0.391 to 0.447. On the line
    benchmark, the junk read from found lines fell (heavy scans 17.1% to
    13.5%), and heavy scans' words went from 98.9% to 98.5%.
  - Rules and solid bars are not lines. A rule
  is a row inked across 70% of its region in one unbroken stroke: heavy
  type set close fills as much of a row, but in pieces. A line found in two
  overlapping regions is kept once; it must share more width with the
  other than its height, since lines side by side in close columns overlap
  by their padding alone. The crop
  is framed as a training crop would have been: training crops come from
  the text layer's line box, the font's full height, about 1.7 times the
  ink's, plus padding, so they show slivers of the neighbouring lines. A
  crop framed tightly to the ink alone was misread at the wrong scale (i
  as 1, w as W), and one framed at 1.7 ink heights read text too small on
  other fonts: crops are framed at 1.3 (`CROP_BOX`, see the benchmark below).
- **Reading pages for the typesetter** (`lineocr/pageread.py`,
  `line-ocr.py read-pages`): each text region's lines and their text, as
  JSON ([typesetting](#typesetting), scanned pages).
- **Lines of given regions** (`lineocr/regionlines.py`,
  `line-ocr.py region-lines`): each region's lines found on its own, not
  merged with overlapping ones, their crops saved and read. These are for
  [inline maths lines](#inline-maths-lines).
- **Benchmark** (`lineocr/bench.py`, `line-ocr.py bench`): the layout
  benchmark's scanned pages, scored as `layoutbench/textscore.py` scores the
  other tools. Each page is read twice: from the lines the finder finds,
  and from the true line boxes, which scores the reader apart from line
  finding.

A 600-step smoke run reached 10% character error on validation, at about 600
lines a second on the GPU.

### Inline maths lines

The line recognizer reads plain text, so a scan's inline maths comes out as
words (`x 1,.., x n` for $x_1, \ldots, x_N$). The teacher (PaddleOCR-VL) reads
whole paragraphs on scans with their inline maths in `$...$`: about 700,000
formulas in 132,000 paragraphs of the corpus's scans. `scripts/inline-lines.py`
turns them into line targets: a scanned text line's crop and its reading,
text and `$...$` maths together.

- **Lining up** (`linedata/inline.py`): the line finder cuts the teacher's
  paragraph region into lines and the recognizer reads them. The two readings
  are matched on letters, digits and a few symbols (LaTeX commands and script
  marks taken out of the maths), and the teacher's paragraph is cut at each
  line's end.
  - A cut inside a word is a hyphenated word (the teacher rejoins those); the
    line's part gets the hyphen back.
  - A cut inside a formula drops the two lines around it, since LaTeX can't be
    cut there.
  - Lines the teacher left out at the end are dropped.
  - A line whose piece is under 0.7 alike its own reading is dropped.
  - On a 1982 scan (Smith, page 17), 78 of 87 lines were kept.
- **Judging:** lines with maths go to a Codex judge (`judge-readings.py`'s
  line prompt, cases with `"kind": "line"`). Maths-free lines are kept
  unjudged when the recognizer's reading is 0.95 alike the teacher's.
- **Training** (`inline-lines.py keep`, `linedata.inline.as_latex`): each
  line becomes one canonical LaTeX line for the equation reader, which already
  spells `\text{...}` a character at a time. Text goes in `\text`, maths is
  canonical, and leading punctuation sits before the `\text`, since the
  grammar takes no `\text` that starts with it. Lines with text LaTeX would
  need escaped are dropped.
  - A line's size comes from the line finder's framing, as the typesetter's
    scanned lines do.
  - Lines from papers held out of the teacher sets (the judged test's crops)
    are the validation split.
  - First set (2026-12-13, 10,367 of the 13,920 maths lines judged): 18,981
    train and 252 validation lines. Every token is already in run21's
    vocabulary, and every line fits the reader's 1,600-pixel width.
  - run22 (from run21's step 10,000, run21's recipe) trains on `inline1`:
    `taught7` with these lines at weight 8.
  - Second set (2026-12-14, 13,225 judged, 10,408 passed, 695 left waiting
    on Codex's usage limit): 20,908 train and 274 validation lines.
    run23 is run22 again on it (from run21's step 10,000, the same recipe),
    so the two differ only in the passed lines.
- **Held-out test** (`inline-held-v1`, from 2026-12-29): the validation split
  has 274 lines, of which the queue's scoring reads 50, too few to tell two
  runs apart.
  - **Held papers** (`linedata/held_papers.txt`, `linedata/held.py`): the 78
    scanned papers with inline maths that no reader had trained on by run23,
    28 of the owner's and 50 from the Pacific Journal of Mathematics. Copies
    of trained papers are left out. The builders of training sets put these
    papers, and every copy of them, in validation, never in training.
  - **Hard lines stay in:** Codex fails about a fifth of the teacher's maths
    lines, and a test of only the passed ones would be the easy ones. A
    stronger Codex model corrects the failed lines and the judge judges
    them again (`judge-readings.py fix --cases`).
  - **Comparing** (`linedata/linetest.py`, `inline-lines.py compare`): two
    readers on the same lines, by whole line exact, its maths exact and
    token error. The 95% intervals resample papers, not lines, since lines
    of one paper share its type and notation.
  - **run22 against run23** (2026-12-29), on the 1,375 maths lines Codex had
    passed when its judging stopped (2,142 of 3,799 judged, no failed line
    corrected yet, so an easier test than planned):

    | lines                   | papers | run22 exact | run23 exact | difference, 95% interval |
    |-------------------------|--------|-------------|-------------|--------------------------|
    | maths, all 1,375        | 73     | 0.627       | 0.647       | +0.020 [+0.008, +0.031]  |
    | maths, Pacific J. 1,247 | 49     | 0.654       | 0.674       | +0.019 [+0.007, +0.031]  |
    | maths, the owner's, 128 | 24     | 0.359       | 0.383       | +0.023 [-0.015, +0.064]  |
    | plain text, 5,837       | 77     | 0.892       | 0.884       | -0.008 [-0.012, -0.005]  |

    (Read on the GPU queue. A first reading on the CPU gave the maths lines
    0.623 and 0.643.) run23 is a little better at maths, which the 50-line
    validation (74% for both) could not show, and a little worse at plain
    text. Exact counts a spacing command or `\left` as an error, so it
    understates both.

    After the typesetter's own rule for taking a reading (`scanmaths.trusted`),
    run23 gets 27 more maths lines right (882 against 855) and 27 fewer plain
    ones (5,161 against 5,188):
    - About a third of the 30 plain lines only run23 loses are right: it sets
      a lone `x`, `S` or `c` as maths that the teacher left as text.
    - About as many only set a bracket, a year or a number as maths.
    - The rest are damage, mostly an ordinary word set as maths
      (`I n s t r u c t i o n s`).
    - On the owner's papers run23 is 3 maths lines up and 15 plain ones
      down.
  - **run23 reads the typesetter's lines from 2027-01-02.** The rule now makes
    words spelled out as maths text again (`scanmaths.unspelled`, see
    [Typesetting](#typesetting)), and the same readings were scored again as
    the typesetter sets them (`compare --typeset`), also by their characters
    alone, whichever of them are maths:

    | lines set right         | run22 exact | run23 exact | run22 characters | run23 characters |
    |-------------------------|-------------|-------------|------------------|------------------|
    | maths, 1,375            | 863         | 889         | 1,013            | 1,029            |
    | plain text, 5,837       | 5,198       | 5,175       | 5,378            | 5,376            |

    - On plain text the two read the same characters. The 23 exact lines
      between them are nearly all what is called maths: of the 25 lines only
      run23 loses, about 14 set a lone variable as maths, rightly, where the
      teacher left it as text; most others a bracket, a year or a number.
    - The words rule was written looking at these lines, so its own small gain (4 to
      6 maths lines, 8 to 11 plain) is not a held-out result.
    - **Footnote marks** (2027-01-02, after the table): on the owner's papers
      the typesetter kept fewer exact maths lines than run23 read, since it
      refused every line with a raised footnote number (a script on nothing).
      Taking them (`scanmaths.based`) gives run23 56 of the owner's 128
      maths lines against 36, and run22 52 against 33; the Pacific Journal's
      go from 853 to 855 and plain lines don't change. 18 of the 20 are
      footnote marks, so this is text set right more than formulas. Most of
      the owner's remaining misses are the reader's own: of 128 lines it read
      36 with no maths at all, and left 10 or so with a `\text` badly closed.
  - Its limits: a line is in it only if the teacher's reading lined up with
    ours, so lines both lost, and formulas broken over two lines, are not
    tested. The maths-free lines are the ones the recognizer and the teacher
    agreed on.

run1 trained the full 600,000 steps (2026-11-19/20); its best checkpoint (step
570,000) reads the test lines at 0.12% character error and 97.6% exact clean,
0.15% and 96.0% heavy, against Tesseract's 12.3% and 72%, 14.3% and 33% on the
same damaged crops (`state/logs/lineocr-run1-score.log`).

On the benchmark (rerun 2026-11-29 with run1's best checkpoint and today's line
finder), the share of the page's words recovered in order:

| scans | found lines | true lines | Tesseract | PaddleOCR-VL (11-19) |
|-------|-------------|------------|-----------|--------------|
| clean | 99.4%       | 99.4%      | 96.5%     | 97.8%        |
| light | 98.9%       | 99.4%      | 96.4%     | 97.8%        |
| heavy | 97.6%       | 99.1%      | 91.3%     | 97.4%        |

(the step-75,000 checkpoint had 99.0%, 96.7% and 91.0% from found lines.) Its
extra words (12–19%) are mostly from a figure page, where it reads labels and
marks the page's text does not hold.

Six pages of one paper per profile was too few to tune the finder on, so
2026-11-29 added three pages each of two more papers in other looks
(`scratch/bench/scans2`: Harrison et al. 2018, Word and Times, pages 5, 9 and
22; `scratch/bench/scans2-lau`: Lau & Yoo 2021, LaTeX and Computer Modern, pages
4, 8 and 20; built by `synth-scan.py` and `layout-baseline.py` as above):

| scans | Harrison found | true | Tesseract | Lau & Yoo found | true | Tesseract |
|-------|------|------|------|------|------|------|
| clean | 97.7% | 97.6% | 85.3% | 96.9% | 99.6% | 93.9% |
| light | 98.2% | 97.5% | 89.9% | 97.0% | 99.7% | 95.4% |
| heavy | 95.6% | 97.5% | 87.4% | 93.2% | 99.6% | 87.2% |

They showed the tilt finder wrong: it said 0° for Lau & Yoo's pages tilted
0.3°, which cut their lines across (88.7% of words from found lines). The
unturned page, not being resampled, stayed sharper than every turned one and
won; the tilt is now measured on the ink mask turned with NEAREST at every
angle, the middle of a run of equal scores taken (at a quarter of the
resolution, ±0.1° moves no pixel). Every one of the 30 benchmark pages now gets
its exact tilt (the first paper's had been off by 0.1° at times). On the 20
real scans of `sample --scanned` the words read back rose on the pages with a
text layer to check against (0.672 to 0.686, 0.888 to 0.909) and the median ink
held (0.828), while the worst tenth's ink fell from 0.747 to 0.723: ink compares
level typeset lines with the tilted original, so it does not judge a tilt.
Lau & Yoo's heavy scans still lost 6% of words to line finding: their crops were
framed 1.37 times as tall as the true ones, so the text was read too small.
A crop had been framed as if the font box were 1.7 ink heights (measured on
Monroe's pages); framing at 1.2 to 1.35 read best on all three papers, so crops
are now framed at `CROP_BOX` 1.3 while the typesetter keeps `FONT_BOX` 1.7 for
a line's size (2026-11-29). Words from found lines:

| scans | Monroe | Harrison | Lau & Yoo |
|-------|--------|----------|-----------|
| clean | 99.4% (99.4%) | 98.5% (97.7%) | 99.6% (96.9%) |
| light | 99.4% (98.9%) | 99.0% (98.2%) | 99.4% (97.0%) |
| heavy | 99.1% (97.6%) | 98.5% (95.6%) | 98.9% (93.2%) |

(at 1.35; 1.7 in brackets.) Found lines now read about as well as the true
ones. On the 20 real scans the words read back rose from a median of 0.670 to
0.729, and the worst tenth's ink from 0.723 to 0.750.

Variants side by side (2026-11-30, the rebuilt line data, 100,000 steps each on one schedule): a 384-wide
transformer (8.4 million parameters, `--dim 384`) against the 256-wide one (4.4 million) reads no better:
validation character error 0.27% clean and 0.66% heavy for both, exact lines 94.6% and 95.2% clean; on the
benchmark's three papers their words from found lines are within 0.2 points everywhere. The width stays 256.
(`state/models/lineocr/base256` and `wide384`; run1, 600,000 steps on the old data, remains the reader.)

## Maths symbols

`glyphs/` names the maths symbols a born-digital page's text layer leaves
wrong. On a sample of 150 corpus pages, poppler left about 3,400
characters unnamed: control codes, private-use characters, or U+FFFD
instead of ≤, ∈, ∑ or ε. These come from fonts with no Unicode map: TeX's
maths fonts, Symbol fonts, Times fonts in old TeX encodings, and MathType.
Other symbols poppler wrote as the bare code of a maths font's glyph, such
as "k" for TeX's double bar ‖, "h" and "i" for ⟨ ⟩, "0" for a prime, and
"P" or "X" for ∑.

- **Glyph names** (`glyphs/pdffonts.py`): each font's code-to-name map comes
  from what the PDF says, either its `/Differences` or the encoding in its
  embedded Type 1 program (TeX's fonts carry one).
- **Fixed encodings** (`glyphs/encodings.py`) cover fonts that name
  nothing: Adobe Symbol (also MathType's and Microsoft's, whose codes come as
  U+F000 plus the code), and TeX's CMSY and CMMI.
- **Names to Unicode** (`glyphs/names.py`): Adobe's glyph list and TeX's,
  both shipped with TeX Live. They disagree on some names (TeX's `phi` is ϕ,
  Adobe's φ), so TeX fonts read TeX's list first. Size variants
  (`summationdisplay`, `parenleftbigg`) are their base symbol.
- **Which font a character is in** (`typeset/source.py`): a word can mix
  fonts, as ε in maths italic beside } in the symbol font does, and
  poppler drops characters it cannot name from its font runs. So an
  unnamed character's candidate fonts come from the runs and the PDF's own
  drawing commands near the word (`pypdf`), maths fonts first. A
  candidate's reading wins when the text pypdf decodes for a drawing in that
  font, near the word, contains it.
- **Bare codes** are corrected only in maths fonts without their own
  ToUnicode map, and only where the font doesn't contain poppler's
  character at any code (a "{" in the symbol font is its brace).
- **Negation:** TeX draws ≠ and ∉ as a slash laid over the symbol, which
  the text layer gives first; the two are composed into one character.
- **Maths alphabets** (`glyphs/alphabets.py`): a letter set in a Fraktur
  font (EUFM), a blackboard font (MSBM), or as a capital in TeX's symbol
  font or RSFS, is that alphabet's letter (𝔉, ℝ, ℳ), whatever the font's
  Unicode map says. Those maps often give the plain letter.

Still wrong: symbols whose own Unicode map is broken (a summation sign
mapped to a Chinese character), and Word equations exported as drawn
curves, which leave nothing to decode. Those need a recognizer.

On the same 150 pages this leaves 1,106 unnamed characters. 985 of them
are one 2007 paper set in bitmap fonts whose glyph names are meaningless:
its whole text layer needs OCR. The rest are mostly MathType and Elsevier
subsets with private encodings. On 40 typeset pages, 5 characters had no
glyph in any installed font. The decoder serves the typesetter so far. The
line data (`linedata/`) still flags such lines as unmapped, and could use it
when rebuilt.

## Typesetting

`typeset/` (`scripts/typeset.py`) is the first pass at generating LaTeX:
each block of text becomes a paragraph in a box at its place on the page,
fitted until it has as many lines as the original. It is deterministic, with
no language model: what a page needs (where each paragraph sits, its font,
size, spacing, bold, italic and colour) is measured, and the LaTeX follows
from it by rule. Born-digital pages are read from their text layer, and
scanned pages by our line recognizer (from 2026-11-29; see scanned pages below).

- **Source** (`typeset/source.py`): the text layer's blocks, lines and words
  with their boxes (`pdftotext -bbox-layout`). Each word gets the font of
  the text run holding it (`pdftohtml -xml`): the PDF's font name, size and
  colour.
- **Fonts** (`typeset/fonts.py`): a font's name decides its family, and
  whether it is bold or italic. Each family maps to an installed font with
  the same metrics where there is one: the URW fonts Ghostscript brings
  (Nimbus Roman for Times, Nimbus Sans for Helvetica and other sans faces,
  Nimbus Mono, P052 for Palatino, C059 for Century Schoolbook), and Latin
  Modern for TeX's Computer Modern. Any other face is set in Nimbus Roman.
  Maths fonts' letters take the text's family, but a maths italic font sets its
  letters in italic; `$...$` maths is set in maths fonts like the page's own
  (`txfonts`, `pxfonts` or Computer Modern, see Fonts under maths below). Greek and maths characters come from the Latin Modern
  Math fallback.
- **Paragraphs** (`typeset/paragraphs.py`): a block splits into paragraphs
  where a line starts in from, or out from, the block's commonest left
  edge (an indented first line, or a hanging indent). Words broken across
  lines are joined. Each paragraph has:
  - its box: left edge, first baseline, width. A line's baseline comes from
    its ordinary words, not its box: Word PDFs give Cambria Math words boxes
    about 3.5 times their size, which stretch the line's box far below the
    text, so such a padded word is placed from its top instead (on the 40
    maths pages, mean ink overlap went from 0.853 to 0.882; the worst page,
    document 986 page 39, from 0.44 to 0.85). A padded word's own size is
    its box over Cambria Math's full extent (3.51 sizes) and its baseline
    0.95 sizes below its top, since poppler may give it the prose font's
    size; so its subscripts are found. The same PDFs name each maths letter
    twice in their text ("𝑉𝑉" for one 𝑉): `source.undouble` halves them on
    a page where every run of a repeated maths letter is of even length.
    The words-read-back score drops a little on such a page, as it
    compares against the doubled text layer.
  - its line count, size and line spacing
  - its shape: indent, hanging indent, ragged right, or a full last line
    that runs on into the next block
  - its words as runs of one style. Each character takes the style of the
    font run it falls in, so a word mixing fonts, like "ϕ(F" in maths
    italic and roman, is split where the style changes. A word much
    smaller than its line, with its baseline raised or lowered, is a
    superscript or subscript. Words closer than about an eighth of the size
    are joined with no space, since poppler splits maths into many small
    pieces.
- **LaTeX** (`typeset/latex.py`): one LuaLaTeX document per page, at the
  page's size with no margins. Each paragraph is placed by
  `\AddToShipoutPictureFG` with its first baseline on the original's, and
  set by `\fitpara`:
  - **Too many lines:** it narrows the letters a percent at a time, down to
    85%, then shrinks the font.
  - **Too few lines:** it widens them, up to 115%, until one more step
    would add a line.
  - **Line spacing never changes,** so every line keeps the original's
    height and baseline.
  - **What this corrects:** mostly a substitute font being wider or
    narrower than the original. The fit is logged, and `typeset/build.py`
    reads it back.
- **Maths as LaTeX commands** (`typeset/mathcommands.py`): maths
  characters are written as the native commands of amsmath, amssymb and
  upgreek, in maths mode, not as Unicode. ≤ is `$\leq$`, ≿ `$\succsim$`,
  ∑ `$\sum$` (`\displaystyle` when drawn at display size), ℝ
  `$\mathbb{R}$`, 𝔉 `$\mathfrak{F}$`, ℳ `$\mathcal{M}$`, 𝐱
  `$\mathbf{x}$`, and 𝑥 `$x$`.
  - **Symbols** come from `typeset/maths_commands.tsv`, which
    `scripts/maths-commands.py` generates from unicode-math's table of
    every Unicode maths character and its command name. It keeps the
    symbols (not letters, accents or punctuation) whose command those
    packages actually define, checked by compiling a probe: 315 of them.
  - **Letters** follow rules:
    - Greek by name: italic α is `\alpha` and upright `\upalpha`; italic
      Δ is `\varDelta` and upright `\Delta`.
    - ϕ is `\phi` and φ is `\varphi`, as unicode-math pairs them.
    - The maths alphabets by their Unicode names.
  - **Exceptions:** √ alone is `\surd`, the double bar is `\|`, and
    primes are `'`. ∘, ∇ and ⋯ are `\circ`, `\nabla` and `\cdots`, which
    unicode-math names otherwise. The ellipsis … is left out: in prose it is
    text.
  - **Tests** check the table is current and that every command typesets
    alone.
  - **Fonts:** maths renders in TeX's maths fonts, chosen per page to look
    like the paper's (`fonts.maths_family`): by the maths fonts it uses
    (CMMI and kin: Computer Modern; txfonts, MathTime, Symbol, STIX: Times-like
    `txfonts`; pxfonts: Palatino-like `pxfonts`), else by its commonest text
    family, so a Times paper set by pdfTeX with Computer Modern maths keeps it.
    On the 40 maths pages (2026-11-29, `--equations`) this lifted the median
    formula ink from 0.910 to 0.925 and cut readings flagged to review from 41
    to 33 of 151; whole-page ink is unchanged and words read back fell 0.0035
    on average (wider inline maths fits some lines differently). Their glyphs get
    Unicode maps (`glyphtounicode` through `luatex85`), so the symbols can
    be copied back out of the PDF.
  - The `mathrsfs` script fonts aren't in the image, so script capitals are
    `\mathcal`.
- **Maths inside prose** (`typeset/inline.py`): a paragraph's runs are
  split into words, and each stretch of maths words is set as one `$...$`,
  so "𝑉", a subscript "0", ">", "0" is `$V_{0} > 0$`, not `$V$` and
  `\textsubscript{0}`:
  - **Surely maths:** a word with a maths character or an operator
    (= < > +), or an italic one whose letters stand alone (x, f(x)).
  - **Maths beside maths:** numbers, brackets, single letters and scripts
    join a stretch they touch; alone they stay text, as do footnote marks
    and italic words like "et al.".
  - **Inside the formula:** scripts in a row are one group, a symbol with
    both gets each once (a second subscript gets an empty base), commas
    between maths stay inside (V(S, R)), and a full stop goes after it.
  - **Cost:** until 2026-11-29 maths was set in Computer Modern beside a
    Times-like text font, so a Times paper's inline maths overlapped its ink a
    little less (40 maths pages: two lost 0.03); it now takes the page's maths
    look (see Fonts above). The LaTeX is right as maths, which comes first.
- **Display formulas** (`typeset/formulas.py`) are not reflowed. A block
  counts as one when it lies mostly inside one of DocLayout-YOLO's
  display-formula regions (when the corpus database has them), or when most
  of its letters are in maths fonts. Each of its words, split by style, is
  placed at its own left edge and size, on its line's baseline (or its own,
  if it is a script). That keeps limits under operators and stacked scripts
  where they were. Italic Greek uses Unicode's maths-italic letters, since
  italic text fonts have no Greek.
- **Read formulas** (`typeset/readings.py`, `--equations`, from
  2026-11-21): each display-formula region is cut from the page at 300 dpi
  and read by the equation reader (run21 since 2026-12-10, run10 from 2026-12-04, run6 before) at its pieces' median size. A
  reading is set as a display, scaled to the width of the region's ink
  (0.6–1.6 times, since the original's maths font and spacing are not ours)
  and centred on it. A region is read only if no other region covers more
  than 30% of it (the detector sometimes boxes two displays and one of them
  again). A reading is set whenever its braces, `\left`/`\right` and
  environments close and it compiles (found by halving when the page does
  not); the placed pieces are only for regions with no usable reading.
  Decided 2026-11-21: the maths being right matters far more than the ink
  matching, so ink does not choose (an ink test had refused correct
  readings for their thinner font, leaving pieces that lack fraction bars
  and overbars); a reading whose ink overlaps the original's less than 0.85
  is only flagged to review (`build.REVIEW`, the bench rows'
  `equations_review`; every set reading is in `equations_readings`).
  Two boxes sharing 80% of their union are one region drawn twice and kept
  once (`formulas.distinct`, so both are not left unread), and a text
  block's lines inside a region go with the region (`formulas.lines_in`:
  the text layer sometimes runs a display into the paragraph above, which
  set its words a second time under the reading). Both were found on the
  review desk, 2026-11-21: on the 40 pages, 152 of 160 formulas are now set
  as read LaTeX and maths_ink is 0.900 (from 0.860).
- **Scanned pages** (`typeset/scanned.py`, `--scanned`, from 2026-11-29):
  - **Reading:** the page is drawn at 300 dpi and read by
    `line-ocr.py read-pages` (`lineocr/pageread.py`, in the torch
    environment). That runs the line finder (`pagelines.find_blocks`: the
    lines of each text region, so each region becomes a block) and the
    recognizer.
  - **Building the source:** the output becomes the same blocks, lines and
    words the text layer gives.
    - A line's box is its crop's font box, its centre turned back by the
      page's tilt, with its size kept: the enclosing box of a long turned
      line would be far taller.
    - The words share the line's width by their characters.
    - Every word is in the default roman font: the recognizer reads no
      bold or italic.
  - **Size:** the finder's font box is about 1.48 times the font size. That
    is the median over 11 born-digital pages run through the finder, from
    0.92 to 1.6.
    - Within a block, line heights within 0.7–1.4 of the median are set to
      it, since a line's ink height varies with its letters.
    - The page size is the rendered image's, the page as displayed. On a
      page with `/Rotate`, pdftotext gives the unrotated size, which put a
      spread's text in the wrong place.
  - **Inline maths** (`typeset/scanmaths.py`, from 2026-12-13): every line
    is read again by the equation reader trained on scanned lines (run23,
    `--mix inline1`; run22 until 2027-01-02), cut from the straightened page at the box the
    recognizer read and read at the size its height gives, all of a page's
    lines in one call (about half a second a line on the CPU).
    - The reading is text in `\text { ... }` with maths between. A line
      takes it only when it holds maths and its letters and digits are at
      least 0.5 alike the recognizer's; otherwise the recognizer's reading
      stays, since the reader has seen far fewer lines of prose and a
      reader lost on a line reads something else entirely.
    - A word the reader spelled out as maths (`I n s t r u c t i o n s`) is
      made text again, and the line's real maths kept (`unspelled`): three
      or more single letters in a row outside braces that the recognizer
      read as whole words, each of four letters or more (not all capitals)
      or a common short one (`if`, `for`). Shorter ones stay, being as
      likely products or names (`z y x`, `B d D`), as do those with a script.
    - A script on nothing is put right where it can be (`based`). A raised
      number, `*` or `†` beside text is a footnote mark, made a small raised
      word like a born-digital page's, so it is set `\textsuperscript{8}` and
      reflow can hang its footnote there. Any other script takes the lone
      letter or number before it as its base ("risk z" and `_ { 1 }`). A line
      with neither is still refused.
    - Digits, brackets and commas alone (`[ 1 9 9 3 ]`, `7 - 1 0`) are text
      where the recognizer reads the same (`numerals`): years, citations and
      page ranges. A line of a reference list (`CITED`: pages, a month and
      year), or holding a question, whose mark the reader has no symbol for
      and reads as a letter, stays the recognizer's. With these, run23's
      exact maths lines on the held-out test go from 911 to 917 of 1,375
      and plain ones from 5,175 to 5,183 of 5,837 (2027-01-02). An ordinary
      word alone in `\mathrm` is the recognizer's too (`upright`), and a
      number's digits are written together (`tight`: `3.772`).
    - Each formula becomes one word carrying its LaTeX (`source.Word.latex`),
      a run of its own (`Run.latex`), set as it is in `$...$`
      (`typeset.inline.given`), with the punctuation it ends with set after
      it. Punctuation alone between two stretches of text joins the text.
  - **Scored against the teacher** (`typeset/latexscore.py`, from
    2026-12-19), since the words score compares against the scan's own OCR
    layer, which garbles maths ('m 5 500'), so correct inline maths loses.
    - The reference is the teacher's reading of the pages, its blocks in its
      reading order, with running heads, page numbers, margin text and
      formula numbers left out as reflow leaves them out.
    - Both sides are split into text words (lower case) and maths tokens.
      Maths is made canonical where the grammar can say it, then braces,
      `\left`/`\right`, sizes, fonts, spacing and `\tag` go, so two ways of
      writing one formula score alike. Floats (cuts of the original) and
      escaped `\$` don't count.
    - The score is the share of the reference's text words, maths tokens and
      both recovered in order, and the share of ours not in it (extra).
      `reflow` prints it; `typeset.py score` scores a document already made.
    - The teacher is not ground truth, and the reader learned from its
      readings, so the score leans toward the teacher's own mistakes.

    Reflowed with `--scanned --equations` (2026-12-19):

    | paper, inline maths by   | text  | maths | all   | maths extra |
    |--------------------------|-------|-------|-------|-------------|
    | Hastings, none           | 0.985 | 0.386 | 0.698 | 0.167       |
    | Hastings, run22          | 0.977 | 0.779 | 0.866 | 0.155       |
    | Hastings, run23          | 0.977 | 0.780 | 0.866 | 0.155       |
    | Casella & George, none   | 0.944 | 0.520 | 0.812 | 0.115       |
    | Casella & George, run22  | 0.918 | 0.822 | 0.881 | 0.163       |
    | Casella & George, run23  | 0.918 | 0.829 | 0.883 | 0.156       |

    Inline maths doubles the maths recovered on Hastings and lifts Casella &
    George's from 0.52 to 0.82, which the words score had marked as a loss.
    **Both papers are in run22's and run23's training lines** (`inline-v1`:
    45 lines of Casella & George, 68 of Hastings's two copies; found
    2026-12-29), so these gains may flatter the readers. Judge readers on
    the [held-out lines](#inline-maths-lines) instead.
    Text drops a little (0.01 to 0.03), from words taken into maths. run23
    is level with run22.
  - **Left out** (`typeset.scanned`), since the recognizer reads both as
    nonsense that ended up in paragraphs, headings and footnotes:
    - regions over three times taller than wide: sideways text, like the
      "Downloaded from …" stamp up the margin of every Hastings 1970 page;
    - false lines: bands under 0.45 of a block's usual line height (its
      upper quartile, since a block can have a false line between every
      pair of real ones) that the finder finds between real lines.
  - **Graphics:** scans get no drawings layer, which would be the whole
    scan, but their figures are cut out as on born-digital pages.
  - **Equations** (`--equations`): a scan's formulas are read at the
    page's body size (`build.scan_body`, the median size of all its text),
    not their own lines' sizes as on born-digital pages. A formula's line
    heights on a scan are its ink's, which on Hastings 1970 ran from 2 to 27
    points on one page; read at 2 points, a crop was blown up five times and
    the reader ran for over ten minutes on the CPU without finishing.
  - **Results:** on 20 random scanned pages (`sample --scanned`), all
    compiled. Ink was 0.830 at the median, 0.747 in the worst tenth.
    - The finder first gave 0.816 and 0.640. Its worst page (0.46, Smith &
      Walker 1993, page 6) is set in heavy, close type. That fills 70% of
      some pixel rows, which the finder took for rules and blanked,
      cutting every line in two. Its two columns' padded line boxes also
      touched, so lines side by side were dropped as one line found twice.
      With both fixed (see Pages, under the line recognizer), the page
      gives 0.77.
    - That page's table is still read as running text.
- **Reflowing mode** (`typeset/reflow.py`, `typeset.py reflow`, from
  2026-11-29): the same reading as the placed mode (`build.prepare`)
  written as an ordinary article over a page range.
  - **Labels:** each paragraph takes the label of the detector region that
    holds half of it.
    - `title` becomes `\section*`, and `abandon` is left out. That covers
      running heads and page numbers, but not footnotes, which the detector
      labels `abandon` too.
    - **Running lines** (`typeset/running.py`): a one-line paragraph within
      12% of the page's top or bottom is left out, whatever its label, when
      it is a bare page number, or when its letters are 0.8 alike such a
      line on another page. Running heads and feet repeat; headings don't.
      This catches the feet the detector labels `plain text` ("168 The
      American Statistician, …" on Casella & George 1992, read into the
      sentence above it), and keeps the feet it labels `abandon` out of the
      footnotes, where "170 The American …" had passed for footnote 170.
    - **Footnotes** (`typeset/footnotes.py`): an `abandon` paragraph is a
      footnote when it starts in the lower half of the page, is set smaller
      than the page's commonest size (or has its mark raised in the page's
      text), and starts with its mark. The mark is
      a raised number or note symbol, one typed before the first word, or a
      block of just the mark before it (the text layer often splits a raised
      mark off). An unmarked paragraph like it goes on with the footnote
      before it.
      - It is set as `\fn{mark}{text}` at the raised mark in the text, on its
        page or the pages before. This keeps the original's numbers.
      - If no mark is found, for instance because it was read into a
        formula, the footnote goes at the end of its page's last paragraph
        with `\fntext`. Before that, a mark read as a plain number after a
        sentence or clause ("the public good. 3 If") is taken, if only one
        place on its page could be it (`bare`). A scan's first footnote
        whose raised 1 was read as a speck ("' See Andreoni") is found by
        the raised 1 in the text (`first_marked`).
      - **Footnotes the detector calls plain text** (`among`, from
        2027-01-02), about a third of scans' footnotes, by the
        teacher's labels: a marked paragraph in the lower half at the foot of its
        column counts when it is set smaller (or closer) than the page's
        text, or its mark stands raised in that text. Reference lists look
        the same, so marks with a full stop, and small numbered paragraphs
        under a heading or under more of their kind, stay text.
      - Checked on 2027-01-02 on born-digital pages against the teacher's
        footnote labels: no body text taken in 34 pages without footnotes;
        of 38 pages mostly with a footnote labelled text, 56 blocks found
        and 9 missed (mostly marks in a block beside their text).
      - On two scanned pages (Croson & Buchan 1999 p5, Andreoni 1995 p3) all
        five footnotes came out of the text, four to their marks and one,
        its mark unread, to the page's end. The score against the teacher
        (`latexscore`) falls a little for it (text 0.877 to 0.853 on the
        first), only since it counts words in order and the teacher reads a
        footnote at its column's foot: put there, ours score 0.877 again.
      - On Smith's "Theory and experiment" (pages 6–8), all six footnotes
        went to their marks, and words read back rose from 0.856 to 0.879.
    - **Scans' slips** (`typeset/mend.py`, scanned documents only): brackets
      read as `Ž` and a full stop (five Elsevier and Kluwer papers among the
      recognizer's training data draw them in a font poppler gives so: 1,360
      of its 530,561 training lines), words cut at a line's end whose hyphen it missed
      ("pre dicted", when the document has "predicted" and no other
      "dicted"), and a section number its neighbours contradict ("V."
      between "III." and "V.").
    - A paragraph with a hanging indent (an entry of a reference list) is
      never joined to the next. A page's first paragraph that starts in
      lower case always goes on with the last page's.
    - Figure and table captions go to the nearest float of their kind,
      within three line spacings.
    - An equation number (`formula_caption`) becomes the `\tag` of the
      display on its row.
  - **Formulas and floats:**
    - Displays are their readings in `equation*`. An unread one is a cut
      of the original.
    - **Pictures for what TeX refuses** (`typeset/rescue.py`, from 2027-01-02):
      one misread formula used to stop a whole paper (Markowitz 1952 and
      McCloskey 1996, both on "8 ' '").
      - Only when the document fails to compile, every formula, display and
        tabular is set alone, one after another, in one run that stops at its
        first error. The last one announced in the log is refused, and the run
        goes on from the next: one run more than there are bad ones.
      - A refused display or table falls back to its cut. A refused inline
        formula is cut from its line (`\unread`, framed in red). Its place is
        only estimated from the characters before it, so its sides move to the
        nearest spaces in the page's ink. On 44 sampled formulas of three
        papers about five cuts were a word off or short.
      - If it still fails, it is compiled past its errors: a document with
        errors beats none.
    - Figures and tables are `[H]` floats, so the reading order holds.
      Figures are cuts of the original.
    - **Tables** (`typeset/tables.py`) are tabulars where one can be made,
      else cuts:
      - With `--teacher`, the teacher's HTML table, where it read the
        region, comes first. Its `$...$` maths is kept and `colspan` becomes
        `\multicolumn`.
      - Otherwise the table is built from the text layer's words in the
        region. Words are grouped into rows by their middles. A gap of
        0.9 of the size or more starts a cell.
      - Columns are the stretches covered by the cells of the fullest rows,
        so a header over two columns doesn't join them; it becomes a
        `\multicolumn`. Small raised words are superscripts.
      - Horizontal rules are dark pixel rows of the drawn page that span 0.6
        of the table and are at most 2.5 pt tall. They become `\toprule`,
        `\midrule` and `\bottomrule` between the rows around them.
        Single-cell rows under the last rule are the table's notes, set
        under it.
      - A table stays a cut when over 0.35 of its letters are in maths fonts,
        since built-up fractions don't come back as words. It also stays a
        cut when over 0.4 of its rows are a single cell.
      - On 12 random born-digital pages with tables, all compiled. Six got
        tabulars and one maths table stayed a cut. Two pages had no text
        layer, and on three the region's words made no grid.
    - A float or display goes before the first paragraph of its column that
      starts below its top.
  - **Joining paragraphs:** the text layer gives each line of a
    double-spaced manuscript as a block of its own, so paragraphs are
    joined at page level.
    - **Within a page:** a paragraph is joined to the next when that one
      starts flush with the column's left edge, within two line spacings
      below, and either the first one's last line is full or the page's
      paragraphs start indented. A ragged-right manuscript's lines are
      never full.
    - **Across a page break:** a page's first paragraph, flush left on an
      indented page, goes on with the last page's last paragraph, past any
      float in between.
    - **Displays:** text after a display that starts flush left stays in
      the display's paragraph.
  - **Fonts and measure:** the article's size (10, 11 or 12 pt), line
    spacing, family and margins come from the commonest paragraph and the
    content's extent.
  - **Results:**
    - On five pages of a double-spaced manuscript (Harrison et al. 2018,
      pages 12–16), 0.942 of the words came back in order, against the
      original's text with its running heads and footnotes.
    - On three maths pages (Lau & Yoo 2021, pages 12–14, with
      `--equations --teacher`), the numbered displays came out as
      `equation*` with `\tag`s, and 0.808 of the words came back in order:
      displays are now LaTeX, which reads back differently.
- **Teacher formulas** (`typeset/teacher.py`, `--teacher`, from
  2026-11-29): PaddleOCR-VL's `display_formula` blocks (stage
  `layout:paddle-vl`), matched to the detector's regions.
  - **Matching:** a teacher block is a region's reading if it covers at
    least half the region, and each block goes to the region it covers
    most.
  - **Cleaning:** its display wrappers, `\tag` and `\label` are removed,
    and it is made canonical (`equations.papers.canonical`) where the
    grammar can say it, so the reader's checks apply. Otherwise it is kept
    as written.
  - **Choosing:** the teacher's reading is preferred, and the reader's is
    the fallback when the teacher's doesn't compile. Each formula's source
    is recorded.
  - **Pilot** (the 40 maths pages, the teacher run on just those pages):
    - 132 of the 153 formulas set came from the teacher. Formula ink was
      0.908 at the median (0.910 reader only), and 0.697 in the worst
      tenth (0.677). 37 were flagged to review, against 41.
    - Teacher and reader agree on 48 formulas and differ on 82. The
      teacher writes more font commands (`\mathrm`, `\mathbf`, `\pmb`),
      sometimes around a whole formula, and gets some letters the reader
      misses (A for Λ).
    - Ink can't say which is right, so the 82 differences are on the
      review desk (set `teacher-vs-reader`). Whether the teacher becomes
      the default, and whether it runs over all born-digital pages
      (about 26 hours), waits on that judgement.
- **Graphics** (`typeset/graphics.py`, from 2026-11-29) are taken from the
  original rather than redrawn, and set under the text:
  - **Drawings:** the page with its text filtered out by Ghostscript
    (`-dFILTERTEXT`): rules, table lines, boxes, vector drawings and
    images, as `page-NNN-drawings.pdf` at full page size.
  - **Figures:** each region DocLayout-YOLO calls a figure is cut from the
    original, text and all, into `page-NNN-figure-K.pdf` (Ghostscript with
    a page offset) and set at its place. The text layer's lines inside it
    are not typeset again, so axis labels and the like keep their own
    fonts and places.
  - **Masks:** a white box covers each figure, and each display formula
    set from a reading, so the drawings' copy of a figure or the
    original's fraction bars don't show under them. A formula left as
    placed pieces keeps the original's bars, which its pieces lack.
  - **Crop boxes:** Ghostscript runs with `-dModifiesPageSize`, so it
    doesn't carry over the original's crop box. LuaTeX places a graphic
    by its crop box, and the text layer uses the media box, so a carried
    over (or shifted) crop box moved the graphics off their places.
  - **Why not redraw them:** a figure in LaTeX is an included graphic
    anyway. Rules as `\hline` and the like belong to a reflowing mode that
    knows tables, not to this one, which matches the page.
  - **Effect** (`sample`, 40 pages): ink rose from 0.839 to 0.909 at the
    median and from 0.581 to 0.824 in the worst tenth; words read back
    were unchanged. On the 40 maths pages with read formulas, ink rose from
    0.887 to 0.898 and maths_ink from 0.895 to 0.910. No page scored worse.
- **Scores** (`typeset/compare.py`): both pages are rendered at 100 dpi.
  - **ink** is the harmonic mean of the share of our ink within 2 pixels of
    the original's, and the reverse.
  - **words** is the share of the original's words read back from our PDF
    in order, both read in poppler's reading order.
  - **maths_ink** is the same ink score, counted only inside the
    display-formula regions.
  - An overlay image shows the original's ink in red, ours in blue, and
    both in black.
  - The words score compares against poppler's own text, so it counts
    corrected symbols (𝔉 for F, ∥ for k) as mismatches. For maths, the
    ink scores are the fair ones.

On 40 random born-digital pages (`typeset.py sample`, 2026-11-19), all
compiled, in about a second a page:

| score  | median | worst tenth | best tenth |
|--------|--------|-------------|------------|
| ink    | 0.863  | 0.646       | 0.932      |
| words  | 0.995  | 0.927       | 1.000      |
| extra  | 0.006  | 0.147       | 0.000      |

Of 1,110 paragraphs, 42 were narrowed, 59 widened and 7 shrunk; 23 ended
short and 1 still overflowed. Since then, with scripts, joined maths pieces
and placed formulas, the same sample scores ink 0.865 and words 0.996.

On 40 equation-heavy pages (`sample --maths 3`, at least three display
formulas each, 2026-11-19), here is ink overlap inside the formulas at each
step:

| step                                       | median | worst tenth |
|--------------------------------------------|--------|-------------|
| formulas reflowed as paragraphs            | 0.800  | 0.394       |
| words placed where they were               | 0.890  | 0.746       |
| plus each character styled by its own font | 0.895  | 0.753       |

The whole pages score ink 0.879. With maths as native commands rather
than Unicode, formula ink is 0.899 (worst tenth 0.749), and every page
compiles.

With the formulas read by the equation reader (2026-11-21, same 40 pages,
`--equations`): 133 of 153 formulas set as read LaTeX, 39 of them flagged to
review (formula ink 0.860; while ink still chose, 104 were set and formula
ink was 0.929, worst tenth 0.785, against 0.899 and 0.749 without),
whole-page ink 0.880 both ways, words 0.973 against 0.978 (a read
formula's text comes back in TeX's maths fonts). The placed pieces still
score 0.95–0.99 on most formulas, being the original's own glyphs where they
were, but lack fraction bars and are not LaTeX; readings score 0.8–0.97,
lighter than the original in TeX's thinner maths font.

Ink is the weaker score, for three reasons:
- **Line breaks:** reflowed paragraphs break lines in other places than
  the original, so the right words sit a word along.
- **Drawings and images aren't set yet:** rules, figures, logos and plots
  cost recall. On cover pages and figure pages recall falls to about half.
- **Substitute fonts:** a face set in a substitute font differs glyph by
  glyph.

**Still to do:**
- rules and vector drawings, including fraction bars, which the placed
  formulas lack
- figures as image crops
- display equations' LaTeX for scanned pages (born-digital pages read them:
  see read formulas above)
- scanned pages, through the line finder and recognizer, which needs it to
  report bold and italic
- a reflowing output mode, with sections and paragraphs in reading order,
  built from the same content

## Synthetic equations

Training data for the equation reader (see the plan under
[model strategy](#model-strategy-and-repeatability)). The answer is always
canonical LaTeX; the look varies, so the reader learns maths rather than one
typesetter.

- **Trees** (`equations/tree.py`): an equation is a tree of what it is
  (symbols as Unicode, scripts, fractions, roots, big operators, functions,
  fences, accents and underlines, styled letters, words, spaces, matrices,
  cases), not of
  how LaTeX spells it. Every renderer draws the same tree: pdfLaTeX (as TeX
  and as hot-metal journals), LibreOffice Math and a simulated typewriter.
- **Canonical LaTeX** (`equations/latex.py`): one spelling per construct.
  Scripts are always braced, subscript first, with a prime before both
  (`x ' _ { i }`); fractions are `\frac`; growing fences are `\left`/`\right`
  (an empty side is `.`); an accent over more than one symbol is the wide
  form; bold is `\mathbf`, or `\boldsymbol` for Greek; symbols and letters are
  the commands of `typeset/mathcommands.py` (capital Greek upright unless
  italic, as `\varDelta`). Tokens are joined by single spaces; a `\text`
  argument is one token. Cases are `\begin{cases}` alone: the tree's brace
  round them is the environment's own. (Sets built before 2026-11-20 wrote a
  second `\{` before it and drew two braces; the reader skips those, about
  one equation in a thousand.)
- **The grammar** (`equations/generate.py`, symbol pools in
  `equations/pools.py`): a left side, a relation and a right side of terms
  joined by binary operators, each term a few factors (variables with
  indices and powers, a leading number, fences, function calls, fractions,
  sums, products and integrals, roots); now and then a chain of relations, a
  condition after a quad (`i = 1, …, n`), cases, a matrix, or a display of
  two to four lines (one in 13 equations is drawn so, about 3% kept under the
  length cap): a derivation whose lines start "=" under the first line's
  relation, a long right side carried on after a quad, a system of
  equations, or centred lines. Several lines are one tree node, `Lines`
  (rows of cells, aligned right, left, right... like amsmath's `aligned`),
  written as one `aligned` environment in LaTeX, a matrix of `alignr`/`alignl`
  cells (or a `stack` when no line has an alignment point) in StarMath, and
  typed by the typist spacing over to line the cells up (added 2026-11-20:
  the test papers' several-line displays, never seen in training, came out
  as runs of `\quad`). Nesting is at
  most three deep. Sums and integrals bind their index or variable, which
  their bodies then use. Letters, relations and operators are weighted
  towards statistics and applied maths; 2% of relations come from the whole
  symbol table. Equations run 3 to 160 tokens (median about 50). An
  equation's seed fixes it.
- **Drawing** (`equations/render.py`): a batch of equations is one pdfLaTeX
  document, each on its own page cut to its ink (`preview`), rasterised by
  pdftoppm and trimmed to the ink with 4 pixels of white. Fonts: Computer
  Modern, Times (`mathptmx`, `txfonts`) and Palatino (`mathpazo`,
  `pxfonts`), at 10–12 pt and 150–400 dpi. A batch that does not compile is
  halved until the bad equation is alone and dropped; none of the first
  2,000 failed.
- **Hot metal** (`equations/hotmetal.py`), for journals set in Monotype
  before about 1980, as Hastings (1970) in Biometrika: the same pdfLaTeX
  drawing with another preamble, so the canonical LaTeX compiles unchanged.
  Letters and digits come from an old journal text face through `mathastext`
  (italic): Century Schoolbook, Bookman or Utopia, or Computer Modern (which
  descends from Monotype Modern 8A) or Times; and `upright`, Times with the
  letters set roman (`mathastext` without `italic`), as some phototypeset
  journals set maths (Cox, Roberson & Smith 1982). Monotype habits are TeX
  redefinitions: sums, products and big set operators are text-sized with
  their limits stacked over and under; integrals stay full size, as Hastings
  prints them (checked against the test set's crops); scripts are larger (8 on 10 point, not 7); `\leq` and `\geq` draw
  slanted (⩽ ⩾). Fourier's New Century maths (`fouriernc`) would be closer but
  is not in the image's TeX Live. None of 300 equations failed in any face.
- **LibreOffice Math** (`equations/starmath.py`, `equations/office.py`), for
  the look of Word and OpenOffice equations: their spacing, script sizes and
  big operators differ visibly from TeX's. The tree is written in StarMath,
  LibreOffice's formula language; the answer is still the LaTeX. Symbols
  StarMath has no name for are written as the character itself;
  LibreOffice's `%phi` is ϕ and `%varphi` is φ, the other way round from
  TeX, so Greek is mapped by code point; limits under max, min and sup use
  `func max csub{…}`. Each worker process runs one headless LibreOffice
  (25.2) with its own profile, driven through UNO (`python3-uno`): the
  formula and the fonts are set on one Math document, which is exported as a
  PDF without title, source text or frame (`math_pdf_Export` with
  `TitleRow`, `FormulaText` and `Border` off in its filter data; the same
  settings in the user profile are ignored by the export). The formula is
  found on a 24 dpi render of the A4 page and only that region drawn at full
  resolution, since drawing the whole page at 300 dpi took 0.4 seconds
  against 8 ms for the export. A formula LibreOffice cannot parse draws an
  inverted question mark and is dropped. Fonts for letters, numbers and
  words: Liberation Serif (LibreOffice's default), Caladea (Cambria's
  metrics, as Word), DejaVu Serif, STIX, C059 (Century Schoolbook, common in
  older journals) and Bitstream Charter; symbols stay in OpenSymbol. About
  9 formulas a second per process; none of the first 2,000 failed.
- **Typewriter** (`equations/typewriter.py` lays out, `equations/machine.py`
  is the typist, `equations/hand.py` the pen shapes, `equations/ink.py` the
  marks), for typed reports and theses of the 1950s–70s. Every mark sits in a
  fixed-pitch cell (10 or 12 characters an inch) and the platen rolls in half
  lines (a line is 1/6 inch), so scripts are full size, half a line up or
  down, and a fraction's parts sit on half-line steps above and below a bar of
  underscores, hyphens or a ruled line. Keys are printable ASCII. Anything
  else is overstruck from keys where a typist would (≠ as `=` and `/`, ≤ as
  `<` over `_`, ± as `+` over `_`), typed from a symbol element in a sans face
  if the typist has one, or lettered by hand: a STIX glyph slanted, turned and
  inked as pen work. Tall fences, large sums, products and integrals,
  radicals, braces and wide accents are pen strokes (smoothed, wobbling),
  left whole cells wide as a typist leaves blank cells to draw in. An
  underline is underscores struck in the body's cells (always under one
  letter), or else a ruled line. Strikes
  vary in darkness, sit a little off their cell, are mottled by the ribbon,
  and with a worn or fresh ribbon fill in; bold is struck twice, slightly
  apart. About three typists in ten have an old machine with no 1 key and
  type a lower-case l for it (added 2026-11-20 when the typewritten test
  paper's 1s were read as l). The typewriter sets were redrawn with it as
  `typewriter-v2` and `arxiv-typewriter-v2` (200,000 real lines); the v1
  sets lack it.
  From the owner's review of the typed 1958 report, typists also (from
  2026-11-29, `equations/typewriter.py`): underline a quarter of the words in
  equations for emphasis, type four in ten product dots as a small raised
  circle (the degree key), type a footnote mark after one equation in twelve
  (`*/`, `1/`, raised a half line; the label leaves it out, as the reader
  should), and leave one to three period-sized specks on three copies in ten.
  The typewriter sets were redrawn with them (`typewriter-v2`,
  `arxiv-typewriter-v4`, `several-typewriter-v2`).
  These habits are drawn per equation from a generator seeded by the
  equation and its look, so a drawing is reproducible. Faces: Nimbus Mono PS
  (Courier), Liberation Mono, DejaVu Sans Mono (Letter Gothic-like) and Latin
  Modern Mono (Prestige Elite-like). No external program runs: about 9 ms an
  equation. Davidson & Marschak (1958), a typed report, is the test paper
  for this look; Hastings (1970) was set in hot metal.
- **Dataset** (`equations/build.py`): `<root>/<split>/<k>.tar`, one root per
  renderer (`state/equations/v1` for pdfLaTeX, `state/equations/libreoffice-v1`,
  `state/equations/typewriter-v2`, `state/equations/hotmetal-v1`),
  1,000 equations each, in the line data's WebDataset layout (`<seed>.png`
  and `<seed>.json` with the LaTeX, renderer, font, size and resolution, and
  for LibreOffice the StarMath source). Validation seeds start at 10⁹, and
  LibreOffice's seeds 2×10⁹, the typewriter's 3×10⁹ and hot metal's 4×10⁹
  further on, so the renderers draw different
  equations. Each batch of 50 shares one look, drawn from
  its own seed, so shards rebuild identically and a build resumes by
  skipping finished shards. Images are clean: damage is added at load time,
  as for the line data. A pdfLaTeX shard takes about 33 seconds in one
  process and about 9 MB; a LibreOffice shard about 2 minutes; a typewriter
  shard about 20 seconds.
- **Real equations** (`equations/parse.py`, `equations/arxiv.py`): the
  grammar's equations have the right shapes but no real structure (symbols
  picked at random), so real display lines from papers' LaTeX are drawn too.
  The source is RedPajama-Data-1T's arXiv subset (100 free JSONL files of
  about 800 MB, `https://data.together.xyz/redpajama-data-1T/v1.0.0/`,
  used under arXiv's terms for research and not redistributed): each paper's
  LaTeX body after its first section, comments gone, argument-free
  `\newcommand`/`\def` macros expanded and the preamble dropped. Displays
  (equation, align, gather, multline, eqnarray, `\[...\]`, `$$...$$`) are
  split into lines at top-level `\\` (aligned, split and gathered too) with
  the `&` marks dropped, and a display of two to four lines is also kept
  whole, as one `aligned` environment (eqnarray's three columns made two),
  since a page's displays are cut both ways (from `state/arxiv/equations-v3`
  on: four files, 1,976,703 training lines, of which 139,532 whole displays;
  these are also copied to `equations-v3/several/` and drawn a quarter a
  renderer, 34,000 each, as `state/equations/several-<renderer>-v1`, so the
  `lines` mix can show them more often than their 7% share). The parser
  reads each line into an equation tree:
  symbols by command and the usual aliases, scripts and primes, fractions,
  roots, big operators and limits, named functions, `\left`/`\right` and
  `\big` fences, accents, styles (also old `{\bf x}`), `\text`, spacing,
  matrices (an `array` as a bare matrix), cases and plain TeX's `\over`;
  and from 2026-11-29 (`equations-v4`) `\binom` and `\choose`, `\overset`,
  `\underset` and `\stackrel`, `\underbrace` and `\overbrace` with their labels,
  `\substack`, `\mathfrak` (letters), `\mathsf`, `\mathtt`, `\pmb`,
  `\mathbbm`/`\mathds`, `\coloneqq` (as `: =`), the macros `\norm` and `\abs`,
  and words with maths in them (`\text{if $x>0$}` becomes words, the maths,
  words; style and size commands in the words dropped), which together had
  left out about 9% of the lines of a 1,500-paper sample. LibreOffice
  Math and the typewriter cannot draw fraktur (nor the typewriter sans or
  mono letters), so those lines are drawn only by pdfLaTeX and hot metal.
  Anything else (other author macros, arrays laying out lines)
  leaves the line out rather than drawn wrong; labels,
  tags and sizes are dropped. A line is kept at 3 to 200 canonical tokens,
  each canonical form once. Papers go to validation by a hash of their id
  (2%), and lines are stored in an order shuffled by a hash of the line.
  Two files (27,151 papers, 1,419,862 display lines) gave 802,579 training
  and 16,218 validation lines (`state/arxiv/equations-v1/`, with
  `summary.json` counting why lines were left out; it predates arrays and
  `\over`, which come with the next extraction). The canonical LaTeX of a
  generated equation reads back to itself, which a test checks.
  Real lines often start or end with a relation and hold brackets that do
  not pair up (a long equation split over lines), so StarMath writes a lone
  bracket escaped (`\(`, `\lline`) and gives a relation with nothing on one
  side an empty group (`{} =`); LibreOffice still fails on about 6% of them,
  which the build leaves out. `build --source` draws them in any look into
  `state/equations/arxiv-<renderer>-v1/`; each build process indexes the
  source's lines by byte offset and reads only those it draws (holding all
  1.8 million parsed lines in each of eight processes ran the machine out of
  memory on 2026-11-20); renderer k of the four draws from
  line k × lines / 4 on, so each draws different lines. Built 2026-11-19/20
  at 200,000 training and 2,000 validation lines a renderer (the whole of
  each renderer's quarter): pdfLaTeX and hot metal drew 98.9% (the rest fail
  to compile), the typewriter all of them, LibreOffice 92.4%.

### Detector-cut crops

Decided 2026-11-21, at the owner's suggestion: the reader should train on crops cut the way it will meet
them, by the layout detector, rather than on tight renders framed by guesswork (eqreader/scan.py's fake
neighbours and margins, a four-line cap). So `equations/pages.py` sets a RedPajama paper's headings, prose
(inline maths kept where the tree can say it) and whole displays (`equations/papers.py`, any number of
lines) as pages in our own template, varying the maths font, size, columns, margins and line spacing; the
paper's own preamble is not used, since arXiv papers rarely compile without their private packages.

Each document is compiled twice from one source, identical but for colour: in black for the detector and
the crops, and with display k's maths in the exact colour (k, 0, 200), drawn without antialiasing, which
gives each display's ink box on its page. DocLayout-YOLO boxes the black pages (150 dpi, as the corpus),
and each `isolate_formula` box is cut at 300 dpi with eqbench.crops' padding, exactly as the typesetter
cuts a real page's (`equations/detected.py`). A box's label is every display whose ink lies inside the
cut (97%), in reading order, several joined as one aligned environment; a box cutting through a display
(3% to 97% inside) or holding none is left out and counted. `equations/pageset.py` runs this a chunk of
48 papers at a time: the papers set in parallel, their pages boxed by one detector process, the crops
written as one tar (`renderer: "page"`). The loader gives page crops the print's texture only
(`eqreader.data.textured`), their margins and neighbours being real.

The length limits rose with them: the loader keeps crops up to 960 pixels high (about eight lines) and
600 tokens, and the model reads up to 640 (`max_len`; a warm start carries the old run's positions
over). On a first 48 validation papers: 537 displays, 533 boxes labelled, 23 cutting a display; 1.3% of
labels are over the old 256 tokens, the longest about 400.

`pages-v1` (2026-11-21, `scripts/datasets/pages-v1.sh`): 60,583 training crops from 7,248 of shard0's papers
and 2,248 validation crops from 240 of shard3's, about 80 seconds a chunk; 4% of boxes cut a display and
under 1% hold none.

Long equations are few: 81% of the validation crops are one line, 11% two, 8% three or more. Scored by
line count on those 2,248 crops (2026-11-22), run3 left lines out of 40 of the 171 crops of three lines
or more (TER 12.8% at three lines, 23.3% at five or more); run5 at about 25k steps, warm-started on
`--mix pages` at lr 1.25e-4, left out 16 (4.8%, 8.1%), and about level on one-line crops. The scanned
test sets have only 25 equations of two lines or more, too few to show it. So `pages-long-v1`
(`scripts/equations.py pages-long`: 12,067 training and 428 validation crops of two lines or more,
copied from `pages-v1`) and `--mix long`, which adds them at weight 4, raise the long crops' share of
training from about 6% to about 20%.

run6 (2026-11-22/23: `--mix long`, warm-started from run5 at step 45,000, lr 1.25e-4, warm-up 500, 50k steps,
about 0.72 s a step) is the reader since: on the page val crops it left lines out of 13 of the 171 crops
of three lines or more (TER 1.8% at one line, 2.8% at two, 5.4% at three, 9.8% at four, 4.7% at five or more;
77% exact overall against run3's 70%); on the scans it dropped no lines, level with run3 on the 25
multi-line equations (6.0% vs 5.8%) and on 1982 (4.9% vs 5.0%), 1970 2.7% vs 2.4%, 1958 5.3% vs 4.0%
(typewriter conventions, see the `equation-typewriter-conventions` task).

**Teacher-labelled corpus crops** (`equations/taught.py`, `equations.py taught`,
2026-11-29, waiting on the teacher's run over the scanned pages): each of the
teacher's display formulas on a scanned page, cut as a test crop is, labelled
with its LaTeX made canonical (when the grammar can say it), and kept only when
that LaTeX, drawn in Computer Modern and in Times and scaled to the crop's ink
box, overlaps the crop's ink at F1 0.7 or more (within 4% of the box's height).
On the test sets, whose labels are known, that keeps half the true labels and
3% of other equations' (0.6 would keep 70% and 14%); it cannot catch a reading
one symbol off. A crop's size is the page's median Tesseract line height over
1.15; test-set documents are left out, and 2% of documents (by a hash) go to
validation. `--since-run N` takes only readings from teacher runs after run N (a new batch as its own set,
beside sets already judged) and `--jobs` reads pages in that many processes, the database work done first in
the parent. `--val-by-page` holds out 2% of pages rather than of documents, for a batch of a few books
(the five scanned textbooks, 2026-12-09: by document, Keeney and Raiffa's 618 equations were all held out).

**Glyph check** (`equations/glyphcheck.py`, `scripts/glyph-check.py`, 2026-12-09). On born-digital pages the
teacher's readings are checked against the text layer before any judge: the words whose centres fall in a
reading's box (`typeset.source`, maths glyphs named, each character read in its own font so TeX's extension
fonts' letters are big operators and Symbol-layout fonts' letters are Greek) give the symbols the page draws, the
LaTeX gives the symbols it would draw (structure, scripts, braces and spacing dropped), and the two are compared
as multisets of letters, digits, Greek and operators (delimiters, punctuation and big operators left out, since
some books draw those as paths or pieces). Text layers vary by book far more than readings do: on the 32,225
readings of the textbooks' 9,586 born-digital formula pages, Bayes Rules and the LibreTexts probability text
matched 97%, while books set in Pearson's, Elsevier's (Advent) or Springer's MathTime maths fonts matched under 20%,
their symbols at private codes. So a book is trusted only when 70% of its checkable readings (30 at least) match;
19 of 35 were, holding 15,000 readings. In a trusted book a reading passes when its symbols match and fails when a
letter or digit differs (a font seldom turns one letter into another); a difference in other symbols alone is
unclear (a radical as *, ‖ as &, a lost prime) and, like every reading in an untrusted book, left to the judge.
Of 20 failures read by hand, about 16 were the teacher's (a Ψ, Θ or Δ invented, θ read as Θ, ξψ as xy, \3 for $3,
stray CJK characters); the rest a capital Greek letter the text layer lost. Result: 12,769 pass, 1,197 fail and
18,259 unchecked. `equations.py taught --digital --verdicts state/glyphcheck/verdicts.json` builds the teacher set
from the born-digital readings without the failed ones, each crop's metadata noting its verdict (`glyphs`). Built 2026-11-30 from the 4,208 scanned pages the teacher had read
(`taught-v1`): 3,229 kept, 2,112 unlike their crops. Ten kept ones checked by
eye: six or seven right, one with a Σ the print does not have, one with its
words run together in `\mathrm` ("isadditive"), and bold letters or a
citation mark that are doubtful. Errors that small pass any ink check, so the
set is not in a training mix: labels wrong a third of the time would teach
wrong maths. It could serve where a human checks them (the review desk) or
once the teacher's errors can be caught another way.

run7 (2026-11-29/30: `--mix wide`, the real equations of `equations-v4` with the newer constructs and the
typewriter's 1958 habits, warm-started from run6, lr 1.25e-4, warm-up 500, 50k steps, about 0.9 s a step
beside the line recognizer and the teacher) against run6, token error and share exact on the test sets:

| set | run6 | run7 |
|-----|------|------|
| corpus-reviewed | 4.1%, 53% | 4.5%, 47% |
| cox-roberson-smith-1982 | 4.9%, 44% | 5.9%, 35% |
| davidson-marschak-1958 | 5.4%, 47% | 4.7%, 45% |
| geman-geman-1984 | 8.8%, 40% | 8.3%, 43% |
| hastings-1970 | 2.7%, 48% | 3.3%, 40% |
| tian-word | 12.6%, 47% | 8.7%, 45% |

Its mean token error is lower (5.9% against 6.4%), mostly from the Word-era scan, but it reads fewer
equations exactly on five sets of six and is worse on the hot-metal and born-digital ones, so run6 stays the
default; its test scores swung by up to 4 points between checkpoints 5,000 steps apart.

run8 (2026-12-02/03: `--mix both`, the older and the `equations-v4` real equations side by side, warm-started
from run6 at lr 6e-5, warm-up 500, 60k steps) did not keep run6's strengths either: at 60k steps token error
and share exact were corpus-reviewed 4.3%, 47%; 1982 5.4%, 38%; 1958 4.6%, 45%; 1984 8.9%, 34%;
1970 3.6%, 45%; Word-era 10.7%, 45% (mean token error 6.2% against run6's 6.4%, fewer exact on five sets of
six). Neither run7 nor run8 beat run6, so more synthetic real-LaTeX data is not what the reader lacks; run6 stays
the default, and the next lever is real scanned crops (the teacher's, filtered by a judge: `equation-judge`).

run9 (2026-12-03: `--mix taught`, long's mix plus `taught-terra-v1` at weight 2, a fifteenth of the
crops, warm-started from run6 at lr 6e-5, warm-up 500, 30k steps) trains on the teacher's readings that
Codex's gpt-6.1-terra (high effort) passed as exactly the crop: 2,800 of `taught-v1`'s 3,229 (87%; it let
through one wrong reading of the owner's 23 and failed 19 of 52 right ones, the strictest of the judges tried:
`README.md#model-judges`). These crops are real scans, so they are damaged a second time like every crop;
a fifteenth over 30k steps is about fourteen passes over them.
At 5k steps it beat run6 on every test set (token error and share exact: corpus-reviewed 3.8%, 53%; 1982
4.3%, 50%; 1958 4.1%, 61%; 1984 8.9%, 40%; 1970 2.1%, 60%; Word-era 5.9%, 55%), but by 30k it had drifted:
corpus-reviewed 4.7%, 53%; 1982 7.4%, 31%; 1958 5.5%, 63%; 1984 8.5%, 43%; 1970 2.5%, 62%; Word-era 7.2%, 47%
(mean token error 6.0% against 6.4%, the 1982 set much worse). Too many passes over too few crops; best.pt is
chosen on the synthetic validation, which kept improving, so the good 5k weights were not kept. run6 stays.
The teacher's set was rebuilt from all 9,184 scanned pages (`taught-v2`, 2026-12-03: 9,314 kept of 14,442,
from 256 papers) for run10 (`--mix taught2`, an eighth of crops, 10k steps: about three passes).
run10 (2026-12-04, warm-started from run6 at lr 6e-5, warm-up 500, 10k steps, on Terra's 7,874 passes of
`taught-v2`) is the default since 2026-12-04 (`run10/last.pt`, the 10k weights; its best.pt is the 5k ones, chosen
on the synthetic validation). Token error and share exact at 10k against run6: corpus-reviewed 4.2%, 55% (4.1%,
53%); 1982 4.8%, 46% (4.9%, 44%); 1958 3.5%, 74% (5.4%, 47%); 1984 9.1%, 40% (8.8%, 40%); 1970 2.1%, 62%
(2.7%, 48%); Word-era 7.2%, 53% (12.6%, 47%); mean token error 5.1% against 6.4%. Real scanned crops,
judge-checked, did what more synthetic data could not. Next: Terra's 1,416 failed readings corrected by Sol
(`judge-readings.py fix`) and judged again, for a larger set.
run11 (2026-12-04) is run10 with the judge-passed crops at a fifth of the mix (`--mix taught2x`) rather than an
eighth, about five passes over them. It does not help: mean token error over the six test sets 6.3% against run10's
5.2%, nearly all from the Word-era set (13.5% from 7.2%; exact 50% from 53%) and the 1982 one (5.5% from 4.8%);
corpus papers 4.1% (exact 58% from 55%), the rest within a point. An eighth stays the weight, and run10 the default.
run12 (2026-12-05) is run10 trained on `taught-terra-v3` (`--mix taught3`): Terra's passes over `taught-v3`, which
adds the teacher's readings of the Pacific Journal of Mathematics pilot (183 papers, 1951–1996, about 3,500 readings),
plus the passed Sol and Astra corrections, 12,133 crops in all against run10's 7,874. It ties run10: mean token error
5.11% against 5.15% (corpus 4.3%, 1982 4.8%, 1958 3.7%, 1984 8.8%, 1970 2.1%, Word-era 7.0%), every set within one
equation of run10. Half again as many judged real crops did not move the test sets, so run10 stays the default.

run13 (2026-12-05) is a bigger reader trained from scratch: 512 wide with 8 encoder and 8 decoder layers,
60.7M parameters against 8.9M, because run12 suggested the small reader is full (more real crops stopped helping, and
a bigger real share, run11, cost it other styles). Measured on the GPU with a training-sized batch (8 crops 64×976,
600 tokens), training needs 4.0 GB against 1.2 GB, and reading 0.6 GB against 0.2 GB. Started from nothing on `--mix long`
at lr 3e-4 (warm-up 4,000) it trained at 17 equations a second but did not learn to read: token error 98% at step
5,000 and 89% at 10,000, its loss rising from 3.86 to 4.39 (the small reader from scratch, on the grammar alone, was at
25% and 2.5 by step 5,000), so it was stopped. run13a starts again with a head start: the convolutional front end,
the same shape at any size, copied from run6 (`warm_start` now copies only the tensors whose shapes match), and the
grammar's simple equations first (`--mix grammar`, 10k steps); then `--mix long` from it, then `--mix taught3`.
On the GPU queue in 1,000-step chunks its loss fell to 3.51 and 2.94 by step 2,000, the end of the warm-up, then rose
to 3.92 and 3.99 at the full lr of 3e-4: the 61M reader is unstable at the rate the small one trains at. It was stopped
at step 4,000, and run13b starts from its step-2,000 weights with a fresh optimizer at lr 1e-4 (warm-up 500).
run13b did no better (loss 3.05 to 3.49 over 6,000 steps, token error 89%), so three short runs from nothing on
the grammar (warm-up 1,000) asked whether width or depth was to blame. At step 6,000 the small reader (256 wide,
4+4, lr 5e-4) had loss 2.15 and token error 47%; twice as wide (512, 4+4, 31M parameters, lr 3e-4) 1.90 and 39%,
the best and still 33 equations a second; twice as deep (256, 8+8, lr 3e-4) 2.61 and 67%. Depth is what slows and,
with the width, stalls the reader, so the bigger reader grows wide, not deep: the wide run goes on to 10,000 steps.
It reached token error 20% on the grammar at step 10,000 and continues as run14 on `--mix long` (lr 3e-4, warm-up
500, 500-step chunks on pickle): 39% at step 2,000 and 26% at 4,000, the scanned test sets at 15-26% (run10, after
far longer training, 2-9%). deep2 asked whether the deep 61M reader could train with a gentler recipe: from nothing
on the grammar at lr 1e-4, warm-up 6,000, 8 batches a step and `--deep-init` (residual projections shrunk by
1/sqrt(2 x layers)). It did: loss 3.01 and token error 94% at step 2,000, then 2.58 and 56% at 4,000, past where
run13a turned and ahead of the small (76%) and wide (69%) readers at that step, so the depth was a recipe problem.
At step 6,000 it was at 21% (the wide reader 39% there, and 20% only at 10,000), so the deep reader is the one carried
on (2026-12-06): run14 stopped at step 6,000 of the real crops (kept in the volume as a fallback), and run15 starts
from deep2's step 8,000 on `--mix long` with the same gentle recipe (lr 1e-4, warm-up 1,000, 8 batches a step).
The random grammar drew from short hand-picked pools (about 25 Greek letters, 30 relations, a dozen operators,
6 accents and fences), so 116 tokens real equations use (`\cdots`, `\overline`, floors, `\cosh`, `\dagger` ...)
first appeared at run15, learned only from arXiv-set crops and only as often as papers use them. The full grammar
(`equations.py build --full`, 2026-12-06) keeps the common pools and adds the rest of the symbol table and the
missing constructs at small weights; its sets (`full-<renderer>-v1`) are built as CPU jobs on the queue
(`scripts/queue-sets.py`) for the next runs' grammar share.
run15 (2026-12-06) reached step 10,000 on `--mix long` with the scanned test sets at 10.3% token error (9.8% at step
8,000: generated material alone stopped helping the scans there). run16 carried it on `--mix taught3full` (lr 6e-5,
warm-up 500, 10,000 steps; its first try came out at the default 8.9M size, so a warm start now keeps its checkpoint's
size): the scanned sets went 8.7% at step 2,000, 8.1%, 8.4%, 8.0% and 7.3% at 10,000 (Hastings 4.8%, 1958 6.8%,
Cox 8.3%, corpus 6.2%, Geman 9.7%, Word 7.9%), against run10's 5.1%, while its own validation kept falling (7.1%,
the full grammar's sets 4-12%, the teacher's passed readings 3.2%). The 61M reader had then trained about 28,000 steps
in all, far fewer than run10's line, so run17 continues it on the same mix (lr 5e-5, a 20,000-step schedule): 8.3% at
step 2,000, 8.6%, 8.2% and 7.2% at 8,000 (Hastings 2.9%, the best any reader has done there; 1958 7.0%, Cox 7.7%,
corpus 6.3%, Word 9.0%, Geman 10.2%) and 7.1% at 10,000 (Hastings 3.3%, 1958 7.2%, Cox 7.7%, corpus 7.1%, Word
8.0%, Geman 9.2%; the teacher's passed readings 2.9%), flat from 8,000, so it stops there; run10 stays the default. From run17's step 9,000 chunks only train
(`--eval-every 0`) and a separate score job (50 validation equations a set plus the scanned sets) follows every
2,000 steps, so the next chunk can train on the other GPU meanwhile. run18 (2026-12-08, from run17's step 10,000, same
recipe, 10,000 steps) adds the Pacific J. Math papers' teacher readings that DeepSeek V4.1 Flash passes
(`taught4full`), starting from the 4,606 passed by then; `scripts/refresh-taught.sh` pushes the growing set hourly
while the judge works through the 21,535 (it passed 18,099 in all, finishing during the run). The scanned sets went
7.3% at step 2,000, 7.9%, 7.3%, 6.6% and 6.5% at 10,000 (Hastings 3.1%, 1958 6.5%, Cox 8.0%, corpus 5.3%, Word
6.5%, Geman 9.4%; the Pacific J. Math readings' validation 6.5%), better than run17's 7.1% but short of run10's 5.1%,
so run10 stays the default. run19 (2026-12-08, from run18's step 10,000, same recipe, on all 18,099 passed
readings) went 7.4%, 8.1%, 7.1%, 6.5% and 6.7% at 10,000 (Hastings 3.3%, 1958 6.9%, Cox 8.5%, corpus 5.6%, Word
7.4%, Geman 8.5%): flat from run18, so more of the one journal's readings no longer help. The five scanned textbooks' teacher readings that DeepSeek passed (935
of 1,149, `taught-deepseek-books-v1`) join them in `taught5full`, at weight 1 since the set is small. run20 (2026-12-09, from run19's step 10,000, same recipe) trains on `taught6full`: that and the textbooks' born-digital readings that passed the glyph check and DeepSeek (`taught-deepseek-digital-v1`, refreshed hourly while the judge finishes), at the Pacific J. Math readings' weight 4, so the reader sees a second large real source and not one journal's typesetting alone. DeepSeek passed 17,397 of the 19,896 (17,112 train, 285 validation). The scanned sets went 7.4% at step 2,000, 6.5%, 7.3%, 7.5% and 7.4% at 10,000 (Hastings 3.3%, 1958 8.1%, Cox 10.0%, corpus 5.8%, Word 8.1%, Geman 9.2%), while the digital readings' own validation fell from 10.2% to 7.4%: the reader learns the textbooks' born-digital displays but that doesn't carry over to the old scans, which have stayed between 6.5% and 7.5% since run17, so run10 (5.1%) stays the default. Scored the same way (`queue-train.py score run10 --mix taught6full`, 2026-12-10), run10 is worse than run20 on the real readings (Pacific J. Math 13.1% against 6.3%, textbooks' scans 9.5% against 6.0%, born-digital 10.6% against 7.4%) but better on the synthetic arXiv and several-construct sets in the scan-like looks (arXiv hot metal 5.1% against 10.5%, typewriter 6.3% against 10.5%; several hot metal 5.1% against 8.3%, typewriter 6.8% against 9.9%) and on the scanned test sets (5.2% against 7.4%): the run17–20 chain, on `longfull`'s full grammar and ever more real readings, has lost the degraded synthetic looks run10 had, and those, not the real readings, are what carry over to the old scans. run21 (2026-12-10, from run10's best.pt, run20's recipe, 10k steps) trains on `taught7`: run10's own `long` mix (the grammar's four looks back on the queue) with the Terra readings at weight 4, the Pacific J. Math and born-digital textbook readings at 2 each and the scanned textbooks' at 1, real readings a quarter of the crops. The scanned sets went 5.4% at step 2,000, 6.2%, 5.7%, 6.0% and 5.9% at 10,000 (Hastings 1.8%, 1958 3.8%, Cox 8.2%, corpus 6.1%, Word 6.6%, Geman 8.9%), with the scan-like synthetic looks back at run10's level (arXiv hot metal 5.3%, typewriter 6.1%) and the real readings at or past run20's (Pacific J. Math 6.4%, scanned textbooks 4.6%, born-digital 7.6%): the best of both so far, but still short of run10's 5.2% on the scans, mostly on Cox and the corpus papers, so run10 stays the default for now. Of the 48 Cox and corpus equations where run10's and run21's readings differ, DeepSeek (judge-readings.py, zen-deepseek-v4.1-flash, each reading alone) passed both in 24 and failed both in 15; of the rest, Cox had six only run10 got right and one only run21 did, the corpus papers one each: run21's corpus gap is mostly equivalent readings scored as errors, its Cox gap real. So run21 became the default reader (2026-12-10): it reads the newer real material far better and trails run10 only on Cox's 1982 phototypesetting; the seven Cox equations only one of them read right are in the review set `cox-run10-vs-run21`, to see what that typesetting still trips it on.

## Equation test set

The equation reader is judged on scanned old papers and on the corpus's own
born-digital displays, never on rendered LaTeX, and never trains on them. A set is `eqbench/sets/<name>.jsonl`, one
display equation per line: its id (page and place in reading order, `p03-2`),
the PDF, the page, its box in 0–1000 page units and its LaTeX, with a note
where the print looks like a misprint (labels follow the print, misprints
included). Crops are cut from the page at 300 dpi with the box padded 6 units
across and 8 up and down, since the layout's boxes clip trailing commas and
exponents (`eqbench/crops.py`).

Labels are plain amsmath LaTeX (`\mathrm{var}`, `\geq`, `\left`/`\right`
only where the print grows a fence, `aligned` or `gathered` for several
lines). Scoring (`eqbench/score.py`) compares a reading with its label as
loose tokens: commands and characters, without braces, spaces, sizing
commands (`\left`, `\big`, `\limits`, spacing), alignment marks (`&`,
dropped from 2026-11-20: where a label lines up several lines is a choice
the image does not settle), an environment's `\begin{...}` and `\end{...}`
one token each, and with a few spellings of
one symbol made one (`\le`, `\leqslant` and `\leq`; `\mid` and `|`). The
score is the token error (edit distance over the label's tokens) and the share
read exactly. Crops are scaled for the reader as 10 point text unless an
entry gives its own `points`.

- **hastings-1970**: Hastings (1970), Biometrika, set in hot metal: 42
  display equations (the fused layout's 43 boxes, less one that held only the
  first line of a two-line display). Built 2026-11-19 by two independent
  transcriptions of the crops (they agreed on all 42 up to spelling), then
  each label rendered and compared with its crop by eye. The owner does not
  hand-check labels.
- **davidson-marschak-1958**: Davidson & Marschak (1958), "Experimental Tests
  of a Stochastic Decision Theory", a typewritten report (corpus document
  51): 38 display equations. The fused layout boxed 43, of which 13 were the
  typed page numbers (`-3-`), two small tables and one list line of words;
  these were dropped, as were three numbered statements whose numbers sit in
  the line. A page-by-page check found 13 displays with no box (11 on pages
  19 to 22 alone) and one box holding two equations; those boxes were drawn
  by hand, and boxes that took in an equation number were trimmed. Labels by
  two independent transcriptions (39 of 43 first crops and 14 of 15 added
  ones agreed; the rest settled by looking: typed dots on the line are
  `\ldots`, subscripts typed at full height are capitals), then rendered
  beside the crops and compared by eye, 2026-11-20. Typed `<`, `>` round a
  tuple are `\langle`, `\rangle`, and the typed ≥ (> struck over _) is
  `\geq`.
- **cox-roberson-smith-1982**: Cox, Roberson & Smith (1982), "Theory and
  Behavior of Single Object Auctions", phototypeset with upright (roman)
  maths letters and underlined lower bounds (`\underline{v}`) (corpus
  document 138): 52 display equations. The fused layout found every display;
  one box merging (3.16) and (3.17) was dropped and the box under it, which
  clipped the bracket above, redrawn. Labels by two independent
  transcriptions (48 of 53 agreed; the rest settled by looking, 2026-11-20)
  then rendered beside the crops and compared by eye. Misprints are kept and
  noted (an unbalanced bracket, j for i three times, 1 for i once).
- **tian-word**: Tian, "Mathematical Economics" lecture notes (corpus document
  1018), a Word-era scan in a heavy Times face with Equation Editor maths
  (thick bars for =, determinants as bars around a grid): 38 displays from
  pages 118 to 126, as the fused layout boxed them (two three-line boxes
  overlap the one-line boxes inside them; both are kept). Labels by two
  independent transcriptions that agreed on all 38 (2026-11-29), then
  rendered beside the crops and compared by eye; two misprints kept.
- **geman-geman-1984**: Geman & Geman (1984), IEEE PAMI, phototypeset with
  outline capitals for random fields (`\mathbb{X}`), bold italic small letters
  (`\mathbf{f}`) and a gothic-looking script for neighbourhoods, which both
  transcribers wrote `\mathcal` (corpus document 1151): 35 displays from pages
  2 to 8. The transcriptions agreed on 22 and differed on the rest only in
  how they spelled the bold and outline letters, settled by looking at the
  print; rendered beside the crops and compared by eye (2026-11-29).
  Misprints kept and noted (⊂ for ∈, − for =, a missing brace).

  run6 reads them at 12.6% and 8.8% token error, 47% and 40% exact: harder
  than the older sets, Tian's mostly in its bold Word face and determinants.
- **corpus-reviewed**: 38 display equations of 23 born-digital corpus papers
  (2000s–2020s, Word and LaTeX), the owner's review-desk set `eq-40`
  (2026-11-21): the 28 readings they judged right, as read (ids
  `d<document>-p<page>-<k>`, k the formula's place in `typeset.bench.formulas`),
  and 10 they judged wrong, transcribed by hand from the crop (2026-11-29; one
  more was the same display boxed twice). Each entry's note says which. The
  readings were run3's, so the set favours readers like it a little; even so
  run6 reads it better (2026-11-29: token error 4.1% against run3's 8.8%, 53% and 55% exact).

**The judged test** (`scripts/judged-bench.py`, 2026-12-10). The sets are 35–52 equations each, so a point between
runs is mostly noise, and token error counts an equivalent reading (the same maths written another way) as errors:
of the 15 corpus equations run10 and run21 read differently, DeepSeek passed both readings in 9. The judged test
pools 672 scanned crops: the six sets and the held-out split of the teacher's scanned sets before any judge
(Pacific J. Math `taught-pjm2-v1`, 362 crops of 16 papers; the scanned textbooks `taught-books-v1`, 17 crops held
out by page; the corpus `taught-v3`, 50 crops of 4 papers), so they include the crops the teacher or the judge got
wrong, though only those whose reading the grammar could say. Each model reads every crop (at the em its set
records), and DeepSeek (`zen-deepseek-v4.1-flash`, judge-readings.py's prompt: the crop and one reading) calls
each distinct reading right or wrong; a model's score is the share right per stratum with a 95% Wilson interval,
and two models are compared on the equations only one of them reads right. The judge passes some wrong readings
(see Model judges), so the shares run high; the comparison between models is what the test is for. First result (2026-12-10): run10 65.3% right (62–69), run21 75.4% (72–79); of the equations only one of them read right, run21 had 81 and run10 13, and on the six owner-checked sets alone 20 against 5 (Hastings 5–0, Geman 4–0, Word 6–2, Cox 2–1, corpus 2–1, 1958 1–1). Cox, where run10 had looked better by token error and by the first DeepSeek pass (six to one), is even here: that pass and this one judged the same readings apart, so a handful of verdicts either way is within the judge's own noise. run21 stays the default. run20 on the same test: 74.0% (71–77), level with run21 on the Pacific J. Math and corpus crops (81.2%, 92.0%) but behind it on the old typesetting (Cox 42.3% against 59.6%, 1958 60.5% against 68.4%); only one of the two right: run20 43, run21 53, of which Cox 3 against 12. So the judged test agrees with token error that run21's return to run10's mix brought back the old looks without losing the real readings.

## Equation reader

`eqreader/` is the lean equation reader of our own (`scripts/equation-reader.py`),
trained from random initialization on the synthetic equations: a display
equation's image in, its canonical LaTeX out.

- **Model** (`eqreader/model.py`, 8.8 million parameters, 35 MB): a
  convolutional encoder takes the whole image to one 256-wide feature per
  8 by 8 pixels; a 4-layer transformer runs over those positions, with 2-D
  sinusoidal positions (half the channels for the row, half the column, so no
  fixed image size); a 4-layer transformer decoder writes the tokens, its
  output layer tied to its token embedding. Reading is greedy, a token at a
  time, and stops when the reading is caught in a loop (a pattern of p ≤ 24 tokens
  ending it 3 times when p ≥ 4, 6 times when shorter), keeping one copy:
  run3's first 5,000 steps read two test crops as a pattern repeated to the
  length cap, which alone was 274 of 645 wrong tokens on two test sets.
- **Tokens** (`eqreader/vocab.py`): the canonical LaTeX's own tokens, except
  that `\text` arguments are spelled a character at a time (`␣` between words),
  so prose needs no word list. A token is kept when it is used at least 20
  times in the training labels; a label with any other token is left out.
- **Scale** (`eqreader/data.py`): the reader needs no dpi. Each image is
  scaled so the body text's em is 28 pixels (its point size at its dpi; a
  typewriter's 10 cpi counts as 12 point), varied by up to 20% either way in
  training, then framed with a few pixels of paper. Equations over 480 by
  1600 pixels or 256 tokens after that are left out.
- **Framing** (`eqreader/scan.py`, from 2026-11-20, run3's step 55,000): a
  test crop is cut from a padded layout box, so it holds a loose margin and
  often the clipped bottom of the prose line above or top of the line below;
  its paper is grey and its type printed thicker or softer than drawn. The
  training crops were tight, clean and white, and the reader read the clipped
  lines as maths. In training each scaled crop now gets 1–16 pixels of paper
  at the sides and 1–20 above and below; a 35% chance each of a line above
  and below, 15–60% of its height shown, 0.15–0.6 em from the equation,
  taken from 400 body-text lines of the line data (`state/lines/v1`, eight
  shards) or the last 64 equations; and now and then spread or thinned type,
  grey paper and ink, and a soft focus. Validation keeps the plain frame.
- **Training** (`eqreader/train.py`): the roots of a mix (`data.MIXES`) are
  read in turn: `grammar` is the four renderers' random-grammar sets, one
  equation from each a round (run1); `real` adds the four real-equation sets
  (`arxiv-<renderer>-v1`), two from each a round, so two thirds of what it
  reads is real maths. Batches are capped at a pixel budget and at 6,000
  padded tokens (real lines run long); a batch that still overflows the GPU
  cap is skipped and counted (`skipped` in the log) rather than ending the
  run, as run2 ended at 01:00 on 2026-11-20. A resumed run takes the
  `--budget` and `--token-budget` it is given. Each equation is damaged with the line recognizer's scan
  profiles (clean, light, heavy) seeded by the equation and epoch. Batches
  are of similar size up to 500,000 pixels; four batches make one AdamW step
  (learning rate 5e-4, warm-up, cosine decay, label smoothing 0.1, bfloat16,
  1 GB of GPU at most). Every 5,000 steps it reads 250 validation equations
  per renderer and each test set, logs token error and exact reads to
  `OUT/log.jsonl`, and keeps `best.pt` (lowest mean validation token error)
  and `last.pt`, from which a run resumes.
- Teacher LaTeX for real corpus crops, kept only when compiling it matches
  the crop, is the next data source (`TODO.toml`).
- **Runs**: run1 (grammar only, from 2026-11-19) read its synthetic
  validation equations well within 15,000 steps (8.8% token error) while
  Hastings stayed at 44%: the random grammar does not teach what real
  equations look like. run2 (the `real` mix, from 2026-11-19 23:20) reads
  Hastings far better from the start: at step 5,000, 28.7% token error and
  7 of 42 equations exact, against run1's 53.7% and none at the same step
  (and 38.4% at its best, step 30,000, where run1 was stopped). At step
  10,000 it was restarted on the redrawn typewriter sets (typists with no 1
  key) and with the typewritten test set; its validation numbers for the
  typewriter shift a little there. At step 30,000 (2026-11-20 05:45; Hastings
  18.3%, the typewritten set 31.0%, the 1982 set 39.4% token error) it moved
  to the `arxiv-<renderer>-v3` sets: 250,000 lines a renderer drawn from
  `state/arxiv/equations-v2` (four RedPajama files, 1,846,389 training lines,
  the parser reading arrays, `\over` and underlines), with the upright face
  and typists without a 1 key. Five thousand steps later the test sets had got much
  worse (Hastings 39.6%, the 1982 set 86.0%): several-line crops came out as
  bare matrices of empty cells. The new parser had read 38,000 arrays as
  matrices, many of them laying out the lines of one equation. So arrays are
  now matrices only inside `\left...\right`, the reader skips labels with a
  bare matrix or empty cells (12,695 of the v3 lines), and run2 went back to
  its step-30,000 checkpoint (the discarded one is kept as
  `step35000-matrices.pt`). Its next 5,000 steps on the filtered v3 sets gave its best
  test scores yet: Hastings 13.6%, the typewritten set 19.2% (20 of 38
  exact), the 1982 set 28.1% token error. By step 55,000 the test sets
  swung from check to check (the 1982 set 28–54%): its several-line crops,
  never seen in training, came out as runs of `\quad`. run2 stopped there
  (2026-11-20 08:45) and run3 started from its best weights (step 45,000,
  `--init`, 521 tokens, the new ones `aligned`'s) on the `lines` mix: the
  grammar's sets, the v3 real sets and the several-line sets (`several-<renderer>-v1`:
  34,000 typed, 33,413 pdfLaTeX, 33,406 hot metal and 28,876 LibreOffice
  displays, LibreOffice failing on 15% of them), for 100,000 steps. At its
  step 5,000 the several-line crops read nearly right, and with the loop
  guard the test sets were at their best: the 1982 set 12.2%, the
  typewritten set 6.1%, Hastings 10.7% token error (alignment marks
  ignored). It now and then wraps a one-line equation in `aligned`. At step
  15,000 two one-line crops read as a lone `\quad`: 1.5% of the real lines
  (a long display's carried-on lines) start with the `\quad` that indented
  them, which a crop cannot show. Spacing at a label's ends is now trimmed
  when loading (`data.trim`) and when extracting, and run3 resumed with it.
  A reading that wraps one line in `aligned` is unwrapped before scoring
  (`vocab.one_line`). At step 55,000 the test sets had stalled (the 1982
  set 10.7%, the typewritten set 7.4%, Hastings 11.8%) while validation still
  improved: the gap was in the crops, not the training. run3 resumed there
  with the scan framing (`eqreader/scan.py`, above): at step 60,000 the sets
  were at 5.9%, 4.3% and 3.0%, at step 65,000 4.5%, 7.1% and 2.0% (Hastings
  read 26% of its equations exactly at step 55,000, 52–55% after), at 34–41
  equations a second for the extra image work (27–32 while another model
  shared the GPU). run3 finished at step 100,000 (2026-11-21 03:19) with
  the test sets steady since step 60,000: the 1982 set 5.0%, the typewritten
  set 4.0%, Hastings 2.4% token error (42%, 66% and 52% read exactly), its
  own validation 4.1%; `best.pt` is step 95,000 (validation 4.0%).

## Review desk

The owner's judgements are training signal, so they get a tool of their own rather than sheets of
images on disk. `reviews/` writes a **review set** to `state/review/NAME/`: `items.json` (a question,
the verdict choices, quick tags, and items that each show images and texts, a text being editable when
the owner may correct it) and the images. `reviewdesk/` serves the sets: a small Rust (axum) server,
since this project's web servers are Rust (CLAUDE.md), and one page, `reviewdesk/static/index.html`,
holding its HTML, CSS and JavaScript. The page shows one item at a time and is driven from the keyboard
(digits for verdicts, letters for tags, arrows to move). The address names the set and item (`#NAME/ID`); with none, it
opens the first set with items left to judge. It posts each change as `{id, note}`, and the
server rewrites `notes.json` whole through a temporary file. The sets and the page are bind-mounted, so
new sets and page changes need no rebuild.

The server runs as the `pdf2latex-reviewdesk` container, on the host network (the host's Docker address
pools are used up), listening on loopback 127.0.0.1:8575. Caddy's `review.bam` block proxies to it, and
it is reachable only on the tailnet, like the other `.bam` sites.

The first set, `reviews/equations.py`, shows each display formula of a typeset sample as the paper has
it and as our page sets the reader's LaTeX (200 dpi crops), with the LaTeX to correct. Flagged readings
come first, lowest ink overlap first. The typesetter records every set reading
(`equations_readings`) for `--all`. `scripts/review.py notes` summarises what the owner said, and a
corrected LaTeX is an exact label for the reader's training or test data.

`reviews/readers.py` (`scripts/review.py models`) puts equation reader checkpoints side by side on a
scanned test set: each equation's crop, its true LaTeX and every model's reading, all drawn, with each
reading's token edits from the truth. Equations some model misreads come first, most edits first, and
the true LaTeX is editable, since a test label can be wrong too. `state/review/papers/` holds copies of
test papers for the desk to serve at `/files/papers/`.
`reviews/versus.py` (`scripts/review.py versus`) compares two readers on real pages instead: two typeset
samples of the same pages (same seed), each formula whose LaTeX differs beyond spacing shown as the paper has
it and as each sample sets it, lowest ink overlap of the newer reading first. Ink overlap cannot say which
reading is right (a reading can set nearly the same ink with a wrong symbol), so the owner does.

`reviews/recreated.py` (`scripts/review.py recreated`) shows whole recreated pages: each compiled page of a typeset
sample as the paper has it, as we set it and both inks overlaid (the paper red, ours blue, both black), with our
LaTeX, lowest ink overlap first; the owner grades each good, close or poor and tags what is off.

## Model strategy and repeatability

Run existing models locally with their published weights unchanged. If the
layout baseline falls short, consider training a task-specific detector from
random initialization on a larger labeled set. Do not fine-tune pretrained
weights. An existing model can still serve as a baseline or generate candidate
labels for review without being modified. Evaluate other passes separately:
direct PDF extraction or conventional tools may be a better fit for some.

The owner wants to own the models, and wants them lean (decided 2026-11-19): small
enough to stay resident on the shared GPU, which also runs the local LLM and
speech services, and ideally to run on the CPU. The budget for a resident model is
at most 1 GB of GPU memory, and fast enough on the CPU to be usable without the
GPU. PaddleOCR-VL reads scans far
better than anything else tried, but its 0.9B model takes about 2 GB of weights
and, served by vLLM, about 8 GB with its cache. So large existing models serve
as teachers and as the bar to beat, run in batches when the GPU is free, never as
resident parts of the pipeline. Our own models are trained from random
initialization on the corpus: born-digital pages give exact text and boxes, and
synthetic scans of them give scan-quality inputs; a teacher's output (such as
PaddleOCR-VL's LaTeX for formulas) is used only as labels, checked where possible
by rendering it and comparing it with the source crop.

Finding regions and labelling them are separate models (decided 2026-11-19).
DocLayout-YOLO finds boxes well but labels them poorly (see the layout
benchmark), so a small classifier of our own labels each found region from its
crop and its place on the page. Display equations it picks out go to an
equation reader that writes LaTeX. That reader's real target is maths that
was not typeset with TeX: Word and LibreOffice equations, web maths, and
typewritten or hand-lettered maths in old scans. Its synthetic training data
therefore pairs one LaTeX answer with several renderers (LuaLaTeX in various
maths fonts, LibreOffice Math, typewriter-style drawing). Its test set is
scanned old papers with hand-checked LaTeX, starting with Hastings (1970),
and is never trained on.

Set determinism as an acceptance criterion: the same PDF with pinned weights,
preprocessing, settings, and runtime should produce identical LaTeX and assets
on repeat runs. Use deterministic inference and stable ordering where supported,
and test repeatability separately from fidelity. Do not assume bitwise agreement
across hardware or runtime versions without verifying it.

## Repository layout

- `.claude/skills/todo/` contains the task tracker implementation.
- `scripts/` contains the command-line wrapper for project tooling, the layout
  pilots, `corpus.py`, `page-kind.py`, `synth-scan.py`, `layout-baseline.py`, `adjudicate-bench.py`,
  `line-data.py`, `line-ocr.py`, `typeset.py`, `maths-commands.py` and
  `equations.py`.
- `corpus/` contains the corpus database: schema, ingest, page kinds,
  layout runs, processing stages and reports.
- `linedata/` builds line-recognition training data from born-digital pages:
  text-layer lines, maths flags, the page check, crops and splits. It also
  lines the teacher's scanned paragraphs up with our lines (`inline.py`).
- `lineocr/` is the lean line recognizer: character set, data loading and
  damage, model, training and scoring, the page line finder, region lines
  for the teacher's paragraphs, and the benchmark on scanned pages.
- `glyphs/` names the glyphs a text layer leaves without Unicode: glyph
  names from the PDF's fonts, fixed maths and Symbol encodings, and glyph
  lists.
- `typeset/` typesets pages as LaTeX: the text layer's words and fonts,
  font mapping, paragraphs, display formulas, maths characters as LaTeX
  commands (`maths_commands.tsv`, generated), the original's drawings and
  figures (`graphics.py`), the teacher's formulas (`teacher.py`), scanned
  pages from the line recognizer (`scanned.py`, inline maths by the equation
  reader in `scanmaths.py`), the fitted LaTeX, scoring a reflow against the teacher (`latexscore.py`), the
  reflowing mode (`reflow.py`, with `footnotes.py`, `tables.py` and `rescue.py`), compiling, and scoring against the original.
- `equations/` makes synthetic display equations: equation trees, their
  canonical LaTeX and StarMath, the random grammar and its symbol pools (and the full grammar, which adds the
  whole symbol table and rarer constructs in a long tail),
  drawing with pdfLaTeX (TeX and hot-metal looks), with LibreOffice Math and as typed (layout, typist,
  pen shapes, ink), and the datasets' shards; and detector-cut crops: papers as pages (`papers`, `pages`),
  boxes matched to displays (`detected`) and their build (`pageset`).
- `eqbench/` holds the equation test sets (`sets/`), cuts their crops and
  scores readings of them.
- `eqreader/` is the lean equation reader: tokens, data loading and scaling,
  framing training crops as scanned ones, model, training and reading the test sets.
- `reviews/` writes review sets for the review desk and reads the owner's notes on them;
  `reviewdesk/` is the desk itself (Rust server, one-page front end, container).
- `state/` (not in Git) holds the corpus database, the line data and trained
  models (`state/models/`). Since 2026-11-23 it is a symlink to the NVMe btrfs subvolume
  `/mnt/nvme/@pdf2latex-state` (not snapshotted by btrbk; the SATA disk was 87% full), and
  `scripts/dev.sh` bind-mounts the link's target at `/workspace/state`. Superseded sets and runs are deleted, not
  archived (2026-11-22/23): the arXiv `v1` sets, `arxiv-typewriter-v2`, `typewriter-v1`, `arxiv/equations-v1`,
  eqreader `run1`, `run2`, `run4`, `run5`, the corpus database's pre-layout backups, the old `testing/`
  benchmark outputs and the line data `state/lines/v1` (rebuild it with `scripts/line-data.py` before
  retraining or benchmarking the line reader).
- `common/` holds what every package shares: reading the datasets' tar shards (`shards`) and edit
  distance and error rates (`metrics`).
- `scratch/` (not in Git) is throwaway output: the default `--out` of `scripts/equations.py sample` and
  `scripts/typeset.py`, and one-off checks. Nothing in it is load-bearing.
- `layoutbench/` contains the layout benchmark: ground truth, synthetic scans,
  tool runners (including speck removal and PaddleOCR), box fusion, hand
  labels, model adjudication, and box and text scoring.
- `tests/` contains pytest unit tests, run in the development image.
- `docs/` contains the detailed project documentation, indexed in `CLAUDE.md`.
