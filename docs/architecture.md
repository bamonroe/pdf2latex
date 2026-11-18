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

## Qwen layout review pilot

Send a small sample of pages from two Monroe papers to a self-hosted Qwen vision
model and ask for labeled bounding boxes in a fixed, top-left-origin coordinate
system. Save the raw response, validated JSON, and generated LaTeX alongside each
review PDF under `testing/layout/`. Flag invalid boxes rather than silently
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

## Model strategy and repeatability

Run existing models locally with their published weights unchanged. If the
layout baseline falls short, consider training a task-specific detector from
random initialization on a larger labeled set. Do not fine-tune pretrained
weights. An existing model can still serve as a baseline or generate candidate
labels for review without being modified. Evaluate other passes separately:
direct PDF extraction or conventional tools may be a better fit for some.

Set determinism as an acceptance criterion: the same PDF with pinned weights,
preprocessing, settings, and runtime should produce identical LaTeX and assets
on repeat runs. Use deterministic inference and stable ordering where supported,
and test repeatability separately from fidelity. Do not assume bitwise agreement
across hardware or runtime versions without verifying it.

## Repository layout

- `.claude/skills/todo/` contains the task tracker implementation.
- `scripts/` contains the command-line wrapper for project tooling.
- `docs/` contains the detailed project documentation, indexed in `CLAUDE.md`.
