"""Review sets: things for the owner to judge on the review desk (reviewdesk/), and the notes they leave.

A set is a directory under state/review/ holding items.json, the images its items show, and notes.json,
which the desk writes as the owner works through it. items.json is

    {"title": str, "question": str, "choices": [str], "tags": [str],
     "items": [{"id": str, "heading": str, "info": str,
                "images": [{"src": file in the set, "caption": str}],
                "texts": [{"label": str, "text": str, "editable": bool}]}]}

choices are the verdicts a key press gives (1, 2, 3...), tags the quick marks for what is wrong, and an
editable text is one the owner may correct (a reading's LaTeX); notes.json is
{item id: {"verdict", "tags", "note", "corrections": {text index: str}, "at"}}.
"""
import json
import re
from pathlib import Path

from corpus.db import ROOT

SETS = ROOT / "state" / "review"
NAME = re.compile(r"^[a-z0-9][a-z0-9-]{0,63}$")


def directory(name, root=SETS):
    """A set's directory, refusing names the desk would not serve."""
    if not NAME.match(name):
        raise ValueError(f"set names are lower-case letters, digits and dashes: {name!r}")
    return Path(root) / name


def item(id, heading="", info="", images=(), texts=()):
    """An item: images as (file, caption) and texts as (label, text, editable)."""
    return {"id": str(id), "heading": heading, "info": info,
            "images": [{"src": src, "caption": caption} for src, caption in images],
            "texts": [{"label": label, "text": text, "editable": editable} for label, text, editable in texts]}


def write(name, title, question, choices, tags, items, root=SETS):
    """Write a set's items.json (its images are already saved in directory(name)); notes are kept."""
    path = directory(name, root)
    path.mkdir(parents=True, exist_ok=True)
    missing = [i["id"] for i in items for im in i["images"] if not (path / im["src"]).is_file()]
    if missing:
        raise FileNotFoundError(f"items {missing[:5]} show images not in {path}")
    body = {"title": title, "question": question, "choices": list(choices), "tags": list(tags),
            "items": list(items)}
    (path / "items.json").write_text(json.dumps(body, indent=1) + "\n")
    return path


def notes(name, root=SETS):
    """{item id: note} the owner has left on a set (empty before any)."""
    path = directory(name, root) / "notes.json"
    return json.loads(path.read_text()) if path.is_file() else {}


def summary(name, root=SETS):
    """Lines telling what the owner said: verdict counts, tag counts, then each noted item."""
    body = json.loads((directory(name, root) / "items.json").read_text())
    got = notes(name, root)
    lines = [f"{body['title']}: {len(got)} of {len(body['items'])} judged"]
    for label, key in (("verdicts", "verdict"), ("tags", "tags")):
        counts = {}
        for n in got.values():
            for v in ([n.get(key)] if key == "verdict" else n.get(key, [])):
                if v:
                    counts[v] = counts.get(v, 0) + 1
        lines.append(f"{label}: " + (", ".join(f"{k} {c}" for k, c in sorted(counts.items(), key=lambda kc: -kc[1])) or "none"))
    for i in body["items"]:
        n = got.get(i["id"])
        if n:
            lines.append(described(i, n))
    return lines


def described(item, note):
    """One judged item: id, verdict, tags, note, and any text the owner corrected."""
    out = f"#{item['id']} {note.get('verdict') or '-'}"
    if note.get("tags"):
        out += " [" + ", ".join(note["tags"]) + "]"
    if note.get("note"):
        out += f" {note['note']}"
    for k, text in sorted(note.get("corrections", {}).items()):
        if text != item["texts"][int(k)]["text"]:
            out += f"\n    corrected {item['texts'][int(k)]['label']}: {text}"
    return out
