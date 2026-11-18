#!/usr/bin/env python3
"""Command-line front door to the TOML task list (TODO.toml / FINISHED.toml).

Run ``python3 todo.py <command> --help`` for any command. Typical use:

    todo.py list                      # active tasks, most urgent first
    todo.py stats                     # totals by status / category / urgency
    todo.py add --title "..." --description "..." --category feature
    todo.py edit <id> --urgency high
    todo.py done <id>                 # move a task into the archive
    todo.py validate                  # lint both files

All logic lives in store.py / tomlio.py; this file is just argument parsing and
presentation. Project-specific per-task boolean hints come from `store.FLAGS`.
"""

from __future__ import annotations

import argparse
import datetime
import json
import sys

import store


# --- helpers ---------------------------------------------------------------

def _today():
    return datetime.date.today()


def _load_todo():
    path = store.todo_path()
    return path, store.load(path)


def _load_finished():
    path = store.finished_path()
    return path, store.load(path)


def _print_task(task, indent=""):
    urg = task.get("urgency", "-")
    cat = task.get("category", "-")
    status = task.get("status", "-")
    print(f"{indent}[{task.get('id','?')}] {task.get('title','')}")
    lvl = store.level_of(task)
    meta = f"{indent}    level={lvl} status={status} category={cat} urgency={urg}"
    if task.get("parent"):
        meta += f" parent={task['parent']}"
    if "order" in task:
        meta += f" order={task['order']}"
    if "completed" in task:
        meta += f" completed={task['completed']}"
    for flag in store.FLAGS:
        if flag in task:
            meta += f" {flag.replace('_', '-')}={'yes' if task[flag] else 'no'}"
    print(meta)


# --- commands --------------------------------------------------------------

def cmd_list(args):
    _, doc = (_load_finished() if args.finished else _load_todo())
    tasks = doc["tasks"]
    if args.status:
        tasks = [t for t in tasks if t.get("status") == args.status]
    if args.category:
        tasks = [t for t in tasks if t.get("category") == args.category]
    if args.level:
        tasks = [t for t in tasks if store.level_of(t) == args.level]
    if args.parent:
        tasks = [t for t in tasks if t.get("parent") == args.parent]
    if not args.finished:
        tasks = store.sort_active(tasks)
    if args.json:
        print(json.dumps(tasks, default=str, indent=2))
        return
    if not tasks:
        print("(no matching tasks)")
        return
    # Children print indented under their parent, so a list can never read as
    # though an epic has not been broken down when it has.
    if args.flat or args.finished or args.parent:
        for task in tasks:
            _print_task(task)
        return
    for parent, kids in store.as_forest(tasks):
        _print_task(parent)
        for kid in kids:
            _print_task(kid, indent="  ")


def cmd_show(args):
    _, todo = _load_todo()
    _, done = _load_finished()
    for doc in (todo, done):
        task = store.find(doc["tasks"], args.id)
        if not task:
            continue
        active = store.children(todo["tasks"], args.id)
        archived = store.children(done["tasks"], args.id)
        if args.json:
            payload = dict(task)
            payload["children"] = [t.get("id") for t in active + archived]
            print(json.dumps(payload, default=str, indent=2))
            return
        _print_task(task)
        print(f"\n{task.get('description','')}")
        # The anti-duplication affordance: whoever picks up an epic is told
        # here that it is already broken down, and into what.
        if active or archived:
            print(f"\nchildren ({len(active)} active, {len(archived)} finished)"
                  " — work these rather than re-scoping:")
            for kid in store.sort_active(active) + archived:
                _print_task(kid, indent="  ")
        elif store.level_of(task) in store.PARENT_LEVELS:
            print(f"\nno children yet — working this {store.level_of(task)} "
                  f"means adding them: add --parent {args.id}")
        return
    sys.exit(f"no task with id {args.id!r}")


def cmd_stats(args):
    _, todo = _load_todo()
    _, done = _load_finished()
    active = todo["tasks"]
    payload = {
        "active_total": len(active),
        "finished_total": len(done["tasks"]),
        "active_by_status": store.counts_by(active, "status"),
        "active_by_category": store.counts_by(active, "category"),
        "active_by_urgency": store.counts_by(active, "urgency"),
        "active_by_level": store.counts_by(active, "level"),
        "finished_by_category": store.counts_by(done["tasks"], "category"),
    }
    if args.json:
        print(json.dumps(payload, indent=2))
        return
    print(f"active tasks:   {payload['active_total']}")
    print(f"finished tasks: {payload['finished_total']}")
    for label, key in (
        ("active by status", "active_by_status"),
        ("active by category", "active_by_category"),
        ("active by urgency", "active_by_urgency"),
        ("active by level", "active_by_level"),
        ("finished by category", "finished_by_category"),
    ):
        print(f"\n{label}:")
        for name, n in payload[key].items():
            print(f"  {name:12} {n}")


def cmd_count(args):
    _, doc = (_load_finished() if args.finished else _load_todo())
    tasks = doc["tasks"]
    if args.by:
        for name, n in store.counts_by(tasks, args.by).items():
            print(f"{name:14} {n}")
    else:
        print(len(tasks))


def _check_parent(parent_id, todo, done, child_id=None):
    """Refuse a parent that does not exist, cannot own children, or is itself.

    Checked at write time rather than only in `validate`, because a typo'd
    parent silently detaches a child from its epic — which is the exact failure
    the field exists to prevent.
    """
    if parent_id == child_id:
        sys.exit(f"a task cannot be its own parent ({parent_id!r})")
    parent = store.find(todo["tasks"], parent_id) or store.find(
        done["tasks"], parent_id)
    if not parent:
        sys.exit(f"no task with id {parent_id!r} to be the parent")
    if store.level_of(parent) not in store.PARENT_LEVELS:
        sys.exit(f"[{parent_id}] is a {store.level_of(parent)}, and only "
                 f"{' or '.join(store.PARENT_LEVELS)} items own children")
    if parent.get("status") == store.STATUS_FINISHED:
        sys.exit(f"[{parent_id}] is finished — reopen it or pick another parent")


def cmd_add(args):
    path, doc = _load_todo()
    _, done = _load_finished()
    existing = [t.get("id") for t in doc["tasks"] + done["tasks"]]
    if args.parent:
        _check_parent(args.parent, doc, done)
    task = {
        "id": args.id or store.slugify(args.title, existing),
        "title": args.title,
        "description": args.description,
        "status": args.status,
        "level": args.level,
        "parent": args.parent,
        "category": args.category,
        "urgency": args.urgency,
        "order": store.next_order(doc["tasks"]),
        "created": _today(),
        "tags": args.tag or [],
    }
    for flag in store.FLAGS:
        task[flag] = getattr(args, flag)
    doc["tasks"].append(task)
    store.save_todo(doc, path)
    print(f"added [{task['id']}] {task['title']}")


def cmd_edit(args):
    path, doc = _load_todo()
    _, done = _load_finished()
    task = store.find(doc["tasks"], args.id)
    if not task:
        sys.exit(f"no active task with id {args.id!r}")
    fields = ("title", "description", "status", "level", "category", "urgency",
              "order") + store.FLAGS
    for field in fields:
        value = getattr(args, field)
        if value is not None:
            task[field] = value
    if args.parent is not None:
        # `--no-parent` arrives as the empty string: detach rather than reassign.
        if args.parent == "":
            task.pop("parent", None)
        else:
            _check_parent(args.parent, doc, done, child_id=args.id)
            task["parent"] = args.parent
    if store.level_of(task) not in store.PARENT_LEVELS:
        kids = store.children(doc["tasks"], args.id)
        if kids:
            sys.exit(f"[{args.id}] has {len(kids)} children, so it cannot be a "
                     f"{store.level_of(task)} — only "
                     f"{' or '.join(store.PARENT_LEVELS)} items own children")
    if args.add_tag:
        task.setdefault("tags", [])
        for tag in args.add_tag:
            if tag not in task["tags"]:
                task["tags"].append(tag)
    store.save_todo(doc, path)
    print(f"updated [{task['id']}]")


def cmd_done(args):
    todo_path, todo = _load_todo()
    fin_path, done = _load_finished()
    task = store.find(todo["tasks"], args.id)
    if not task:
        sys.exit(f"no active task with id {args.id!r}")
    # An epic closes when its last child does. Archiving it early strands live
    # children under a finished parent, which is what `validate` then reports.
    kids = store.children(todo["tasks"], args.id)
    if kids and not args.force:
        names = "\n".join(f"  [{k.get('id')}] {k.get('title','')}" for k in kids)
        sys.exit(f"[{args.id}] still has {len(kids)} active children:\n{names}\n"
                 "finish or remove them first, or pass --force to archive it "
                 "and detach them")
    detached = _detach(kids)
    todo["tasks"] = [t for t in todo["tasks"] if t.get("id") != args.id]
    task["status"] = store.STATUS_FINISHED
    task["completed"] = (
        datetime.date.fromisoformat(args.date) if args.date else _today()
    )
    for stray in ("order", "urgency") + store.FLAGS:
        task.pop(stray, None)
    done["tasks"].insert(0, task)  # newest first
    store.save_todo(todo, todo_path)
    store.save_finished(done, fin_path)
    print(f"finished [{task['id']}] on {task['completed']}")
    if detached:
        print(f"detached {len(detached)} child(ren): {', '.join(detached)}")


def _detach(tasks):
    """Clear `parent` on *tasks*, returning the ids that had one.

    A dropped parent must never leave a child pointing at an id that is gone —
    an orphan reads as an unrelated top-level task and is how work quietly loses
    the context that explained it.
    """
    detached = []
    for task in tasks:
        if task.pop("parent", None):
            detached.append(task.get("id"))
    return detached


def cmd_remove(args):
    path, doc = _load_todo()
    task = store.find(doc["tasks"], args.id)
    if not task:
        sys.exit(f"no active task with id {args.id!r}")
    kids = store.children(doc["tasks"], args.id)
    if kids and not args.force:
        names = "\n".join(f"  [{k.get('id')}] {k.get('title','')}" for k in kids)
        sys.exit(f"[{args.id}] has {len(kids)} children:\n{names}\n"
                 "remove them first, or pass --force to drop it and detach them")
    detached = _detach(kids)
    doc["tasks"] = [t for t in doc["tasks"] if t.get("id") != args.id]
    store.save_todo(doc, path)
    why = f" ({args.reason})" if args.reason else ""
    print(f"removed [{args.id}]{why}")
    if detached:
        print(f"detached {len(detached)} child(ren): {', '.join(detached)}")


def cmd_validate(args):
    problems = []
    seen = {}
    _, todo = _load_todo()
    _, done = _load_finished()
    everything = todo["tasks"] + done["tasks"]
    by_id = {t.get("id"): t for t in everything}
    for label, tasks, finished in (
        ("TODO", todo["tasks"], False),
        ("FINISHED", done["tasks"], True),
    ):
        for task in tasks:
            problems += _validate_task(label, task, finished, seen)
    problems += _validate_tree(todo["tasks"], everything, by_id)
    if problems:
        print("\n".join(problems))
        sys.exit(1)
    print("ok — both files validate")


def _validate_task(label, task, finished, seen):
    out = []
    tid = task.get("id")
    where = f"{label} [{tid or '?'}]"
    for field in ("id", "title", "description", "status"):
        if not task.get(field):
            out.append(f"{where}: missing {field}")
    if tid in seen:
        out.append(f"{where}: duplicate id (also in {seen[tid]})")
    elif tid:
        seen[tid] = label
    if "category" in task and task["category"] not in store.CATEGORIES:
        out.append(f"{where}: unknown category {task['category']!r}")
    if "level" in task and task["level"] not in store.LEVELS:
        out.append(f"{where}: unknown level {task['level']!r}")
    if finished:
        if task.get("status") != store.STATUS_FINISHED:
            out.append(f"{where}: archive task not marked finished")
        if not task.get("completed"):
            out.append(f"{where}: missing completed date")
    else:
        if task.get("status") not in store.STATUSES_ACTIVE:
            out.append(f"{where}: status not one of {store.STATUSES_ACTIVE}")
        if task.get("urgency") and task["urgency"] not in store.URGENCIES:
            out.append(f"{where}: unknown urgency {task['urgency']!r}")
        for flag in store.FLAGS:
            if flag in task and not isinstance(task[flag], bool):
                out.append(f"{where}: {flag} must be true or false")
    return out


def _validate_tree(active, everything, by_id):
    """The `parent` links, across both files.

    Four ways a tree goes wrong, each of which hides work rather than merely
    looking untidy: a parent that does not exist, a parent that is not allowed
    to own children, a cycle, and a finished parent still holding live children
    — the last being how an epic gets closed with its real work still open.
    """
    out = []
    for task in everything:
        parent_id = task.get("parent")
        if not parent_id:
            continue
        where = f"[{task.get('id') or '?'}]"
        parent = by_id.get(parent_id)
        if parent is None:
            out.append(f"{where}: parent {parent_id!r} does not exist")
            continue
        if store.level_of(parent) not in store.PARENT_LEVELS:
            out.append(f"{where}: parent [{parent_id}] is a "
                       f"{store.level_of(parent)}, which cannot own children")
        chain = store.ancestry(task, by_id, limit=len(by_id) + 1)
        if len(chain) != len(set(chain)):
            out.append(f"{where}: parent cycle {' -> '.join(chain)}")
    for task in active:
        parent = by_id.get(task.get("parent"))
        if parent and parent.get("status") == store.STATUS_FINISHED:
            out.append(f"[{task.get('id')}]: still active under finished parent "
                       f"[{parent.get('id')}] — reopen it or detach the child")
    return out


# --- argument parser -------------------------------------------------------

def build_parser():
    p = argparse.ArgumentParser(description="TOML task-list manager")
    sub = p.add_subparsers(dest="command", required=True)

    ls = sub.add_parser("list", help="list tasks")
    ls.add_argument("--finished", action="store_true", help="list the archive")
    ls.add_argument("--status")
    ls.add_argument("--category")
    ls.add_argument("--level", choices=store.LEVELS)
    ls.add_argument("--parent", help="only this task's children")
    ls.add_argument("--flat", action="store_true",
                    help="do not indent children under their parent")
    ls.add_argument("--json", action="store_true")
    ls.set_defaults(func=cmd_list)

    sh = sub.add_parser("show", help="show one task by id")
    sh.add_argument("id")
    sh.add_argument("--json", action="store_true")
    sh.set_defaults(func=cmd_show)

    st = sub.add_parser("stats", help="summary counts")
    st.add_argument("--json", action="store_true")
    st.set_defaults(func=cmd_stats)

    ct = sub.add_parser("count", help="count tasks, optionally grouped")
    ct.add_argument("--finished", action="store_true")
    ct.add_argument("--by",
                    choices=("status", "category", "urgency", "level", "parent"))
    ct.set_defaults(func=cmd_count)

    ad = sub.add_parser("add", help="add an active task")
    ad.add_argument("--title", required=True)
    ad.add_argument("--description", required=True)
    ad.add_argument("--level", choices=store.LEVELS, default=store.DEFAULT_LEVEL,
                    help="task (atomic) | scope (investigate, then add tasks) | "
                         "epic (large; break into scope/task children)")
    ad.add_argument("--category", choices=store.CATEGORIES, default="feature")
    ad.add_argument("--urgency", choices=store.URGENCIES, default="normal")
    ad.add_argument("--status", choices=store.STATUSES_ACTIVE, default="active")
    ad.add_argument("--id", help="explicit id (default: slug of title)")
    ad.add_argument("--parent",
                    help="the scope or epic this belongs to, by id")
    ad.add_argument("--tag", action="append")
    for flag in store.FLAGS:
        ad.add_argument(f"--{flag.replace('_', '-')}",
                        action=argparse.BooleanOptionalAction, default=True,
                        help=f"per-task hint {flag} (default: yes)")
    ad.set_defaults(func=cmd_add)

    ed = sub.add_parser("edit", help="edit an active task")
    ed.add_argument("id")
    ed.add_argument("--title")
    ed.add_argument("--description")
    ed.add_argument("--status", choices=store.STATUSES_ACTIVE)
    ed.add_argument("--level", choices=store.LEVELS)
    ed.add_argument("--category", choices=store.CATEGORIES)
    ed.add_argument("--urgency", choices=store.URGENCIES)
    ed.add_argument("--order", type=int)
    ed.add_argument("--parent",
                    help="reparent onto this scope or epic, by id")
    ed.add_argument("--no-parent", dest="parent", action="store_const",
                    const="", help="detach from its parent")
    ed.add_argument("--add-tag", action="append")
    for flag in store.FLAGS:
        ed.add_argument(f"--{flag.replace('_', '-')}",
                        action=argparse.BooleanOptionalAction, default=None,
                        help=f"set the per-task hint {flag}")
    ed.set_defaults(func=cmd_edit)

    dn = sub.add_parser("done", help="move a task to the archive")
    dn.add_argument("id")
    dn.add_argument("--date", help="completion date YYYY-MM-DD (default: today)")
    dn.add_argument("--force", action="store_true",
                    help="archive even with active children, detaching them")
    dn.set_defaults(func=cmd_done)

    rm = sub.add_parser("remove", help="drop an active task")
    rm.add_argument("id")
    rm.add_argument("--reason")
    rm.add_argument("--force", action="store_true",
                    help="drop even with children, detaching them")
    rm.set_defaults(func=cmd_remove)

    va = sub.add_parser("validate", help="lint both task files")
    va.set_defaults(func=cmd_validate)

    return p


def main(argv=None):
    args = build_parser().parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
