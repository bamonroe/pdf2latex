# CLAUDE.md

Guidance for Claude Code instances working in this repository.

## Start here: the documentation map (hub-and-spoke)

This repo keeps documentation **de-duplicated** — every fact has exactly **one**
authoritative home. When you need to know or change something, go to its owner below;
don't restate a fact in a second file (link to the owner instead). This table is the
**hub**: read it first, then follow the spoke you need. The point of hub-and-spoke is that
the detail lives out in the spoke docs, so this file (and the context window) stays small —
you pull in a spoke only when the task touches it, instead of reading everything every turn.

| You want to know / change…                       | Authoritative home        |
|--------------------------------------------------|---------------------------|
| **What to do next** (active tasks only)          | `TODO.toml` (via the `todo` skill) |
| **What's already done** (completed-work archive) | `FINISHED.toml` (via the `todo` skill) |
| **How to work here** (conventions, decisions)    | `CLAUDE.md` (this file)   |
| **How the system works internally** (data flow, layout) | `docs/architecture.md` |
| **How a user runs/uses it** (setup, build & run) | `README.md`               |
| **External tools & build pipelines** (Android, deploy, device harnesses) | `docs/tools.md` |

**Two classes of fact:**

1. **Code-derived facts** (env vars, wire messages, error codes, generated lists) are
   owned by the code. Where practical, make the docs a *mirror* and add a **drift test that
   fails the build** when they fall out of sync, so a stale doc is caught mechanically
   rather than by discipline. Regenerate generated docs from their source; never
   hand-maintain a second copy a test doesn't check.
2. **Narrative facts** (status, "verified live", roadmap history) can't be tested, so they
   live in **one** place only and the update rules below keep that single copy current.

## What this project is

**pdf2latex** reconstructs editable LaTeX from PDFs. See `README.md` for the project goal and `docs/architecture.md` for the pipeline design.

## Architecture — see `docs/architecture.md`

The internals live in **`docs/architecture.md`**: data flow, key components, the repository
layout, and the load-bearing design decisions. Read it when you're changing the data path
or the core components. When you make a design decision, **record it in the owning doc** so
it isn't re-litigated later.

## Build, run & repository layout — see `docs/architecture.md` and `README.md`

The **repository layout** (every package/module and what it does) lives in
`docs/architecture.md`; **how to build and run** it lives in `README.md`. Don't restate
either here.

`scripts/dev.sh` builds and runs the development container. `scripts/check-dev.sh`
checks the toolchain inside it, and `scripts/todo.sh` runs the project task tracker.
`scripts/corpus.py` maintains the corpus database (`state/corpus.sqlite`, git-ignored): what is
known about every PDF and page, and how far each has been processed.
`scripts/adjudicate-bench.py` (run on the host, since it talks to Ollama) measures
whether the vision model's per-box answers improve fused region labels.
`scripts/adjudicate-corpus.py` (also on the host) asks it about the corpus's doubtful scan regions and stores the answers as a run.
`scripts/line-data.py` builds line-recognition training data (crops and exact text) from
the born-digital pages into `state/lines/`, and `scripts/line-ocr.py` trains and scores the lean
line recognizer on it (in `/opt/doclayout-yolo`'s Python, which has torch). `scripts/typeset.py`
typesets born-digital and scanned pages as LaTeX, each text block a paragraph fitted to its place, and scores the result, or reflows a page range into one ordinary LaTeX document (`reflow`);
`scripts/maths-commands.py` regenerates its table of maths symbols' LaTeX commands (a drift test checks it).
`scripts/equations.py` generates synthetic display equations (canonical LaTeX and their images, drawn by
pdfLaTeX in TeX and hot-metal looks, headless LibreOffice Math or a simulated typewriter) for the equation reader,
from its random grammar or from real display lines it pulls out of arXiv papers' LaTeX (RedPajama's free copy),
and crops of those papers set as pages and cut where the layout detector boxes their equations (`scripts/datasets/*.sh` rebuild the sets the reader trains on);
`scripts/equation-bench.py` cuts the crops of its test sets of scanned old papers (`eqbench/sets/`), and
`scripts/equation-reader.py` trains and scores the lean equation reader on them (in `/opt/doclayout-yolo`'s Python).
`scripts/judged-bench.py` is the larger test: those sets and the teacher's held-out scanned crops, each reading judged right or wrong by DeepSeek.
`scripts/glyph-check.py` checks the teacher's readings of born-digital formulas against the page's text layer before any judge.
`scripts/inline-lines.py` lines the teacher's scanned paragraphs (inline maths in `$...$`) up with our line finder's lines, as line targets and Codex judge cases, and compares readers on lines of held-out papers (`linedata/held_papers.txt`: never train on those).
`scripts/held-test.sh` runs that held-out test's Codex judging, corrections and comparison unattended (it uses the owner's shared Codex limit: ask first), and `scripts/queue-lines.py` reads the test's lines on the GPU queue.
`scripts/judge-readings.py` (on the host) scores big vision models (Codex, Claude, OpenCode Zen) as judges of equation readings against the owner's review-desk verdicts;
`scripts/judge-taught.sh` runs a judge over the teacher's readings unattended (waiting out Codex's usage limit) and keeps what it passes as a training set; `scripts/refresh-taught.sh` pushes that set to the queue hourly while the judge is still going.
`scripts/queue-train.py` trains the equation reader on the GPU queue in resumable 1,000-step chunk jobs; GPU work, and heavy CPU work such as reading thousands of lines with a model, goes through the queue, never straight on the host.
`scripts/queue-lineocr.py` trains the line recognizer there the same way, on the line data `line-data.py clean` has mended.
`scripts/queue-sets.py` builds synthetic equation sets as CPU jobs on the queue, in the slim renderer image (`docker/render/Containerfile`).
`scripts/queue-reflow.py` reflows a whole scanned corpus paper into one LaTeX document as a CPU job on the queue.
`scripts/queue-corpus.py` runs the corpus's GPU layout steps (DocLayout-YOLO, the PaddleOCR-VL teacher) as queue jobs on database copies and imports their results.
`scripts/fetch-pjm.py` fetches a sample of the Pacific Journal of Mathematics' free scanned back issues into `data/pjm/` for the corpus.
`scripts/review.py` makes review sets for the owner's review desk (`reviewdesk/`, a Rust server at
http://review.bam) and reads back the notes they leave; ask for judgements there, not with images on disk.
See `README.md` for usage.

## Licensing of training data

pdf2latex is a **non-commercial** personal project (owner, 2026-12-04: "I'm not selling this"). Data under
non-commercial or research-use terms (Elsevier's open-archive user licence, RedPajama's arXiv copy, Cowles and
NBER papers) may be trained on, but never redistributed; scripted fetching still follows each site's robots.txt
and access rules.

Sources checked 2026-12-04: `scripts/fetch-pjm.py` fetches Pacific Journal of Mathematics scans (1951–1996) from
MSP, whose robots.txt and pages set no limit. **Project Euclid** (policies page: no "systematic, automatic, or bulk
downloads", open access included), **NUMDAM** (no "volume substantiel" without explicit authorisation) and
**dml.cz** (no copying "a significant part of the database") must not be bulk-fetched without the site's written
permission.

## External tools & build pipelines — see `docs/tools.md`

Tooling that isn't part of this repo's own build — external build pipelines, deploy scripts,
device/emulator harnesses, and the like — is documented in **`docs/tools.md`**. That file
indexes each tool and, when the detail is large, links out to its own doc. **Keep
tool-specific setup out of this file:** add a pointer here and put the specifics in the tools
doc, so the main instructions stay small and each pipeline has one home.

For example, a project that ships an **Android app** records its whole build/test pipeline —
the containerized builder, the emulator harness, device install, store publish — in
`docs/tools.md` (or a dedicated `docs/android.md` it links), not inline here.

---

## Development style guide — technology defaults (standing preferences)

These are the owner's standing defaults for *how* things get built. They apply to every
project regardless of domain; deviate only when a project has a concrete, written reason to,
and record that reason in this file.

### Develop inside containers — Docker first, then Podman

**Do development, builds, and runs inside containers, not against the host toolchain.** A
fresh checkout should build and run through a container so the environment is reproducible
and the host stays clean.

- **Prefer Docker.** It is the default container runtime for this project — write the
  `Dockerfile`/`compose.yaml` for Docker and assume `docker`/`docker compose` in scripts and
  docs.
- **Fall back to Podman** when Docker isn't available or appropriate. Keep the setup
  Podman-compatible (rootless-friendly, no Docker-only Compose features) so `podman` /
  `podman compose` is a drop-in; note any command differences where they matter.
- Don't rely on host-installed language toolchains or services — pin them in the container so
  the build is the same everywhere.

### Web servers are written in Rust

**If this project needs a web server, write it in Rust.** Rust is the default for any HTTP /
web-server component — pick a mature async stack (e.g. `axum`/`tokio` or `actix-web`) and keep
the server code idiomatic. Use another language for the server only with a written reason
recorded here.

### Keep the code split up — no mono-files, no giant functions

**Break the project into many small pieces.** This is a hard preference: it exists to keep
the code navigable, documentable, and unit-testable.

- **No single mono-file.** Don't pour the whole project into one giant `main.rs` (or one
  huge module in any language). Split it along real boundaries into separate modules/files,
  each with a clear, single responsibility.
- **No mono-module.** Within a file, don't stack everything into one blob — break each module
  into distinct types/classes and functions with focused jobs.
- **Keep functions small — roughly 100 lines max.** If a function grows past ~100 lines,
  extract helpers. Smaller units are easier to name, document, and cover with unit tests.
- The point is navigation, documentation, and testing: a reader should find the right file by
  its name, and each unit should be small enough to test in isolation.

---

## Working practices (standing preferences — keep these in every project)

### Proceed on low-stakes decisions

When the next step is clear and low-risk, use your judgment and proceed without asking.
For example, initialize Git when bootstrapping a project that calls for version control.
Ask when the choice would materially change the outcome or carry significant risk or cost.

### Git: commit atomically, at will and frequently — and push freely

This repo is the safety net. **Commit atomically, at will, and frequently.** You have
standing authorization to commit your own work **without asking first** — don't wait to be
told, and never let work pile up uncommitted.

- **Atomic commits**: one logical change per commit. A bug fix, a feature, a doc update,
  and a refactor are separate commits — don't bundle unrelated changes. Commit the smallest
  coherent unit that builds/tests clean.
- Make the change → build/vet/test it → **commit**. Prefer many small commits over one large
  one; it keeps history bisectable and easy to revert (`git revert <sha>`).
- Write a concise **imperative** subject that says *why*, not just *what*
  (`fix: input bar behind nav bar`, `feat: read-last command`).
- **Commit before risky or large changes**, so there's always a clean point to return to.
  It's fine to commit work-in-progress on a branch; prefer a branch for anything speculative
  so the main branch stays runnable.
- **Push freely and liberally.** You have standing authorization to `git push` without
  asking first — don't let local commits sit unpushed. Push after committing (or after a
  short run of related commits); keeping the remote current is part of "done."
- Never commit secrets, databases, or build artifacts — `.gitignore` covers the routine ones.

### A feature isn't done until it's documented

**Documentation is part of the feature, not a follow-up.** Write it *during* the feature
work, or immediately after — never defer it to "later," and never ship code without it.

- Every new feature gets full user-facing documentation in `README.md` as part of the same
  work.
- Keep the single-source-of-truth spoke docs in sync in the same pass (a new command, wire
  message, config var, etc. goes in its owning doc per the map above).
- Docs land in the **same commit** as the feature (or an immediately-following commit) — a
  feature commit with no accompanying documentation is incomplete.
- Any script or command needed to build, deploy, run, back up, or operate this project
  **must be written down** — put reusable steps in a checked-in script, and reference every
  such script from both `README.md` (how an operator runs it) and this file (how it fits).
  Nothing load-bearing should live only in someone's shell history.

### `TODO.toml` (active) + `FINISHED.toml` (archive) — keep them current

`TODO.toml` (repo root) is the single source of truth for **active** work and the **journal
for what to build next**; `FINISHED.toml` is the archive of **completed** work. Splitting the
two keeps `TODO.toml` a short list of what's actually in flight instead of an ever-growing
pile of done items. Status lives in these two files only — not here and not in `README.md`
(all link to them).

Both are **TOML**, not Markdown, and each task carries structured metadata (`id`, `status`,
`level`, `parent`, `category`, `urgency`, `order`, `created`/`completed`, `tags`). `level` says how
big an item is and `parent` says what it belongs to — so **before breaking down a scope or an
epic, run `scripts/todo.sh show <id>` and read its children**; if it already has them, pick one
up instead of scoping it a second time. **Drive them through the
`todo` skill** (`scripts/todo.sh <command>`, documented in `.claude/skills/todo/SKILL.md`)
rather than hand-editing, so ids, ordering, and metadata stay consistent and the files stay
diff-friendly. The skill also answers the "how many tasks / bugs / features are left" kind
of question (`scripts/todo.sh stats`).

- **Update both in the same commit that changes the work they describe:** add proposed
  features/tests with `scripts/todo.sh add …`; drop dropped items with
  `scripts/todo.sh remove <id> --reason "…"`.
- **When a task is fully finished** (built, tested, documented), run
  `scripts/todo.sh done <id>` to move it out of `TODO.toml` and into `FINISHED.toml`,
  newest-first and dated. Don't leave completed items sitting in `TODO.toml`, and don't
  delete the history; `FINISHED.toml` only grows.
- Use `TODO.toml` to journal next steps: when you finish something and notice the next
  feature, `add` it rather than losing it. A future session reads `TODO.toml` first to know
  where to pick up, and `FINISHED.toml` to see what already shipped.
- A stale `TODO.toml`/`FINISHED.toml` means the change isn't done — same rule as the docs.
  Run `scripts/todo.sh validate` if you ever hand-edit them.
- **Project-specific per-task flags:** if this project wants boolean hints on each task (e.g.
  "needs a rebuild", "needs a staging deploy"), add them to `FLAGS` in
  `.claude/skills/todo/scripts/store.py` and document **what each one means for whoever works
  the task** here, so they're load-bearing rather than decorative. This project uses no custom flags.

### Token discipline — keep the context small

- **Read in slices, not whole files.** Use `grep`/`glob` to find the target, then `Read`
  with `offset`/`limit` around it. Only read a whole file when you genuinely need all of it.
  Never re-read a file you just edited — the edit already confirmed the new state.
- **Delegate broad searches to `Explore` subagents.** Any "where/how is X done" sweep across
  many files goes to a subagent that reads in its own context and returns just the
  conclusion, so the file dumps never land in this conversation.
- **Don't restate; link.** Point at the owning doc (per the map above) instead of pasting its
  content into a reply or a new file. This is the whole reason for hub-and-spoke.
- **Prefer targeted output.** Pipe long command output through `head`/`tail`/`grep`; don't
  cat whole logs or list huge trees.

## Project page on Buddy

This project has an interactive web page, `buddy_index.html` in the project folder,
served through the Buddy agent harness at **http://buddy.bam** (under this room's space
and name; the top page lists every room). The whole project folder is served there, so
the page's relative links are plain project paths. It is the easiest way for the owner
to view content: when they want to read, look at or download something — a document,
report, table or summary — link it from `buddy_index.html` by its path in the project
(`docs/spec.pdf`); nothing needs copying. Rooms on this project share the page, so add
your own section or page and link it rather than rewriting what others added. Scripts
run; the shared look is `/_buddy/page.css` and `/_buddy/page.js`. Design:
`/services/buddy/docs/pages.md`.
