#!/usr/bin/env python3
"""Score big vision models as judges of equation readings against the owner's review-desk verdicts.

Run on the host (it calls the codex and claude CLIs, which are not in the dev container):

  scripts/judge-readings.py cases                  every judged reading as a case, to state/judges/cases.jsonl
  scripts/judge-readings.py run --judge NAME [--jobs N] [--limit N]
                                                   ask a judge about every case (answers cached per case)
  scripts/judge-readings.py score                  each judge's agreement with the owner, per set

A case is one reading of one crop with the owner's call on it: right or wrong. Sets that compare two
readings (teacher-vs-reader, eq-40-readers) or two models (davidson-marschak-1958-models) give one case
per reading; items the owner left without a verdict or marked unsure are left out.
Judges: see JUDGES. Each sees the crop and the reading alone, never the owner's call or another reading.
"""
import argparse
import concurrent.futures as cf
import json
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REVIEW = ROOT / "state/review"
OUT = ROOT / "state/judges"

# per set: {verdict: {reading label: right?}}; a reading label is a key of texts by its label
TWO = {"new right": {"old": False, "new": True}, "old right": {"old": True, "new": False},
       "both right": {"old": True, "new": True}, "both wrong": {"old": False, "new": False}}
MODELS = {"all right": {"old": True, "new": True}, "newest right": {"old": False, "new": True},
          "oldest right": {"old": True, "new": False}, "none right": {"old": False, "new": False}}
SETS = {"eq-40": {"right": {"model": True}, "wrong": {"model": False}},
        "teacher-vs-reader": TWO, "eq-40-readers": TWO, "davidson-marschak-1958-models": MODELS}

PROMPT = """The attached image is a display equation cut from a scanned paper. An OCR system read it as this LaTeX:

{latex}

Is this reading exactly the mathematics in the image? Spacing commands, line breaks and alignment do not matter;
every line, symbol, subscript, superscript and term does. Look at the image line by line and symbol by symbol.
List every error you find (a line missing or added; a wrong, missing or extra symbol), saying where it is.
End with one line, exactly VERDICT: right or VERDICT: wrong.
Answer from the image only; do not run any tools."""

JUDGES = {
    "gpt-6.2-sol-high": ["codex", "exec", "--skip-git-repo-check", "-m", "gpt-6.2-sol",
                         "-c", "model_reasoning_effort=high", "-s", "read-only", "-i", "{image}", "-"],
    "gpt-6-luna": ["codex", "exec", "--skip-git-repo-check", "-m", "gpt-6-luna", "-s", "read-only",
                   "-i", "{image}", "-"],
    "claude-opus-5-5": ["claude", "-p", "--model", "claude-opus-5-5", "--allowedTools", "Read"],
}


def reading_key(label):
    """The reading a text label names: old/new for compared readers and models, model for single ones."""
    label = label.lower()
    if label.startswith("old"):
        return "old"
    if label.startswith("new"):
        return "new"
    return "model" if label.startswith("model") else None


def set_cases(name):
    """The cases of one review set: crop image, reading and the owner's call."""
    items = json.loads((REVIEW / name / "items.json").read_text())["items"]
    notes = json.loads((REVIEW / name / "notes.json").read_text())
    out = []
    for it in items:
        calls = SETS[name].get(notes.get(it["id"], {}).get("verdict", ""))
        if not calls:
            continue
        image = REVIEW / name / it["images"][0]["src"]
        for t in it["texts"]:
            key = reading_key(t["label"])
            if key in calls:
                out.append({"id": f"{name}/{it['id']}/{key}", "set": name, "image": str(image),
                            "latex": t["text"], "owner": "right" if calls[key] else "wrong",
                            "note": notes[it["id"]].get("note", "")})
    return out


def cases():
    OUT.mkdir(parents=True, exist_ok=True)
    rows = [c for name in SETS for c in set_cases(name)]
    (OUT / "cases.jsonl").write_text("".join(json.dumps(c) + "\n" for c in rows))
    print(f"{len(rows)} cases, {sum(c['owner'] == 'wrong' for c in rows)} wrong")


def ask(judge, case):
    """One judge's answer on one case: its text and verdict (cached in state/judges/<judge>/)."""
    path = OUT / judge / (case["id"].replace("/", "__") + ".json")
    if path.exists():
        return json.loads(path.read_text())
    prompt = PROMPT.format(latex=case["latex"])
    cmd = [a.replace("{image}", case["image"]) for a in JUDGES[judge]]
    if judge.startswith("claude"):
        prompt = f"Read the image at {case['image']}.\n\n" + prompt
    r = subprocess.run(cmd, input=prompt, capture_output=True, text=True, timeout=900)
    text = r.stdout + r.stderr
    found = re.findall(r"^[\s*#>]*VERDICT:\s*\**\s*(right|wrong)\W*$", text, re.I | re.M)  # its own line
    ans = {"verdict": found[-1].lower() if found else None, "answer": text[-4000:]}
    if ans["verdict"]:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(ans))
    return ans


def run(judge, jobs, limit):
    rows = [json.loads(line) for line in (OUT / "cases.jsonl").read_text().splitlines()][:limit or None]
    with cf.ThreadPoolExecutor(jobs) as ex:
        futures = {ex.submit(ask, judge, c): c for c in rows}
        for i, f in enumerate(cf.as_completed(futures), 1):
            c, a = futures[f], f.result()
            print(f"{i}/{len(rows)} {c['id']} owner {c['owner']} judge {a['verdict']}", flush=True)


def score():
    rows = [json.loads(line) for line in (OUT / "cases.jsonl").read_text().splitlines()]
    for judge in JUDGES:
        got = {c["id"]: json.loads(p.read_text())["verdict"] for c in rows
               if (p := OUT / judge / (c["id"].replace("/", "__") + ".json")).exists()}
        if not got:
            continue
        print(f"== {judge}: {len(got)} of {len(rows)} answered")
        for name in [*SETS, "all"]:
            sub = [c for c in rows if c["id"] in got and name in ("all", c["set"])]
            if sub:
                print("  " + tally(name, sub, got))


def tally(name, sub, got):
    """Agreement, and the two kinds of miss: a wrong reading passed (the costly one) and a right one failed."""
    agree = sum(got[c["id"]] == c["owner"] for c in sub)
    passed = sum(c["owner"] == "wrong" and got[c["id"]] == "right" for c in sub)
    failed = sum(c["owner"] == "right" and got[c["id"]] == "wrong" for c in sub)
    wrong = sum(c["owner"] == "wrong" for c in sub)
    return (f"{name}: agrees on {agree}/{len(sub)}; passed {passed} of {wrong} wrong readings; "
            f"failed {failed} of {len(sub) - wrong} right ones")


def main(argv):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = p.add_subparsers(dest="command", required=True)
    sub.add_parser("cases")
    r = sub.add_parser("run")
    r.add_argument("--judge", required=True, choices=list(JUDGES))
    r.add_argument("--jobs", type=int, default=4)
    r.add_argument("--limit", type=int, default=0)
    sub.add_parser("score")
    a = p.parse_args(argv)
    if a.command == "cases":
        cases()
    elif a.command == "run":
        run(a.judge, a.jobs, a.limit)
    else:
        score()


if __name__ == "__main__":
    main(sys.argv[1:])
