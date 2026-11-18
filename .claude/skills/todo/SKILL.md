---
name: todo
description: >-
  Read and edit this project's task list. Use whenever the user says "add this
  to the todo", "what's next / what's on the todo", "mark X done", "edit the
  todo", "how many tasks / how many bugs are left", or otherwise wants to query
  or change TODO.toml / FINISHED.toml. The task list is TOML, not Markdown —
  drive it through this skill's CLI so ids, ordering, and metadata stay
  consistent.
---

# Todo skill

The active task list lives in **`TODO.toml`** and the completed-work archive in
**`FINISHED.toml`** at the repo root. They are the single source of truth for
what's in flight and what has shipped (see `CLAUDE.md` → documentation map).
Both are plain TOML, edited through a small dependency-free Python CLI so every
write stays diff-friendly and every task carries full metadata.

## How to run it

```sh
scripts/todo.sh <command> [options]          # operator wrapper (from repo root)
# or directly:
python3 .claude/skills/todo/scripts/todo.py <command> [options]
```

Run `scripts/todo.sh <command> --help` for a command's options.

## The schema

Each file is a document: a `[meta]` header (title, purpose, rules) then an
array of `[[task]]` tables. A task carries **more** metadata rather than less:

| Field         | Where            | Meaning                                             |
|---------------|------------------|-----------------------------------------------------|
| `id`          | both             | stable kebab-case slug (the handle for every command) |
| `title`       | both             | short one-line summary                              |
| `description` | both             | the detail                                          |
| `status`      | both             | active · in-progress · blocked (TODO) / finished (archive) |
| `level`       | both             | task · scope · epic — how big it is, and how to work it |
| `parent`      | both             | the `id` of the scope/epic this belongs to; absent if top-level |
| `category`    | both             | feature · bug · docs · refactor · test · chore     |
| `urgency`     | TODO             | low · normal · high · critical                     |
| `order`       | TODO             | manual sort key (10, 20, 30…); lower = sooner       |
| `created`     | both             | date the task was added (`YYYY-MM-DD`)             |
| `completed`   | archive          | date it shipped                                     |
| `tags`        | TODO             | freeform string list                                |

## Levels — task, scope, epic

`level` says **how big the item is and therefore what "working" it means**. It is
three-tiered, smallest first:

- **`task`** (default) — atomic and implementable as written. Just build it.
- **`scope`** — not yet implementable. Working it means **investigating the code**
  to find out what actually needs to happen, then running `add` for the concrete
  atomic `task`s it breaks into. A scope item produces **todos, not code**; close
  it with `done` once its children exist.
- **`epic`** — a large, spanning feature. It will never have hyper-defined atomic
  steps up front. When you encounter an epic, **do not try to implement the whole
  thing**: scope out the next steps and `add` child items — `scope` items where
  more investigation is needed, `task` items where the work is already clear. An
  epic usually stays active across several rounds of this, shrinking as its
  children ship.

The rule of thumb: **an epic spawns scopes, a scope spawns tasks, a task spawns
code.** When the user says "add this epic," they are asking for the big
definition to be recorded — the breakdown happens later, when it's picked up.

Set it with `add --level scope|epic` or `edit <id> --level …`; filter with
`list --level epic` and tally with `count --by level`. Tasks written before
`level` existed count as `task`.

## Parents — what an item belongs to

`level` says how big an item is; **`parent` says what it is part of.** A child
carries the `id` of the scope or epic it came out of, which is what stops the
single worst failure of the level system: **a session picking up an epic that has
already been broken down, and breaking it down again into duplicate children.**

- **Always pass `--parent` when a breakdown produces children.** Working a scope
  or an epic means `add --parent <that id> …` for each item it spawns. A child
  added without one is indistinguishable from unrelated top-level work.
- **`show <id>` names the children first.** Whoever picks up an epic is told
  how many children it already has, active and finished, and to work those
  rather than re-scope. An empty scope/epic says so too, which is the signal
  that a breakdown *is* the work.
- **`list` prints children indented under their parent**, so the tree is visible
  without asking. `--flat` turns that off; `--parent <id>` lists one item's
  children alone; `count --by parent` tallies them.
- **Only a `scope` or an `epic` may own children** — "a task spawns code" means a
  `task` with children is a contradiction, and the CLI refuses it both when you
  set the parent and when you demote a parent to `task`.
- **`parent` survives archiving**, unlike `urgency` and `order`. What an epic
  actually delivered is the question the archive should answer.
- **A parent cannot be closed out from under its children.** `done` and `remove`
  refuse while children are active; `--force` archives anyway *and detaches
  them*, so nothing is ever left pointing at an id that has gone.

Reparent with `edit <id> --parent <new>`, detach with `edit <id> --no-parent`.
`validate` fails on a parent that does not exist, one that is not allowed to own
children, a cycle, and an active child left under a finished parent.

Active tasks list most-urgent-first, then by `order`. The archive is
newest-`completed`-first.

### Project-specific per-task flags (`store.FLAGS`)

Projects often want a boolean *hint* on each task — "does this one need a full
rebuild?", "does this one need a deploy to staging?", "is this behind a feature
flag?". Add the field names to **`FLAGS`** in
`.claude/skills/todo/scripts/store.py` and the whole CLI picks them up with no
other edits: each gets a `--flag / --no-flag` option on `add` and `edit`
(default **yes** on `add`), shows up in `list`/`show`, is validated as a
boolean, and is dropped when the task is archived (like `urgency`/`order`).

```python
FLAGS = ("rebuild", "deploy_preview")   # → --rebuild/--no-rebuild, --deploy-preview/--no-deploy-preview
```

Document what each flag *means for whoever works the task* in `CLAUDE.md`, so
they're load-bearing rather than decorative. Leave `FLAGS = ()` if the project
doesn't need any.

## Commands

- **`list`** `[--finished] [--status S] [--category C] [--level L] [--parent ID]
  [--flat] [--json]` — list tasks, children indented under their parent.
- **`show <id>`** `[--json]` — print one task, its full description, and its
  children (the thing to read before re-scoping anything).
- **`stats`** `[--json]` — totals plus counts by status, category, urgency, and level
  (active) and by category (finished). This is the "how many …" answer.
- **`count`** `[--finished] [--by status|category|urgency|level]` — a raw count, or
  a grouped tally.
- **`add --title T --description D`** `[--category C] [--urgency U] [--level L]
  [--status S] [--parent ID] [--tag t …] [--id ID] [--<flag>/--no-<flag> …]` — append an
  active task. The `id` is a slug of the title (made unique) and `order`
  auto-increments unless given. `urgency` defaults to normal, `level` to `task`;
  any `store.FLAGS` default to yes.
- **`edit <id>`** `[--title|--description|--status|--level|--category|--urgency|--order
  …] [--parent ID | --no-parent] [--add-tag t] [--<flag>/--no-<flag> …]` — change
  fields on an active task.
- **`done <id>`** `[--date YYYY-MM-DD] [--force]` — move an active task into
  `FINISHED.toml`, stamped `completed` (today unless `--date`), newest-first.
  Refuses while it has active children; `--force` archives and detaches them.
- **`remove <id>`** `[--reason "…"] [--force]` — drop an active task (e.g.
  descoped). Refuses while it has children; `--force` drops and detaches them.
- **`validate`** — lint both files: required fields, unique ids, valid enum
  values, archive tasks have a `completed` date, and the `parent` tree (no
  missing parent, no `task` owning children, no cycle, no active child under a
  finished parent). Exits non-zero on any problem.

## Working rules (mirror of `CLAUDE.md`)

- When you finish a task (built, tested, documented), run **`done <id>`** in the
  same commit that completes the work — don't leave shipped items in `TODO.toml`.
- **After every `done <id>`, report back two things**: how many active tasks are
  left (`count`), and a one-sentence summary of the very next task (the top item
  from `list`) so the user always knows what's up next without asking.
- When you notice the next thing to build, **`add`** it rather than losing it —
  with `--parent` if it came out of a scope or an epic you were working.
- **Before scoping an epic or a scope, run `show <id>` and read its children.**
  If it already has them, the work is to pick one up, not to break it down again.
- Prefer the CLI over hand-editing so metadata and ordering stay consistent; if
  you do hand-edit, run **`validate`** afterward.
