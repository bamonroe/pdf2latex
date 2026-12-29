#!/usr/bin/env python3
"""Score big vision models as judges of equation readings against the owner's review-desk verdicts.

Run on the host (it calls the codex, claude and opencode CLIs, which are not in the dev container):

  scripts/judge-readings.py cases                  every judged reading as a case, to state/judges/cases.jsonl
  scripts/judge-readings.py run --judge NAME [--jobs N] [--limit N]
                                                   ask a judge about every case (answers cached per case)
  scripts/judge-readings.py score                  each judge's agreement with the owner, per set
  scripts/judge-readings.py taught | passed --judge NAME | keep --judge NAME [--out ROOT]
                                                   the teacher's readings as cases, those a judge passed,
                                                   and a training set of them (state/equations/taught-terra-v1)

A case is one reading of one crop with the owner's call on it: right or wrong. Sets that compare two
readings (teacher-vs-reader, eq-40-readers) or two models (davidson-marschak-1958-models) give one case
per reading; items the owner left without a verdict or marked unsure are left out.
Judges: see JUDGES. Each sees the crop and the reading alone, never the owner's call or another reading.
"""
import argparse
import concurrent.futures as cf
import itertools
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

LINE = """The attached image is one line of text cut from a scanned paper. An OCR system read it as this text, with
its mathematics in LaTeX between dollar signs:

{latex}

Is this reading exactly the line in the image? Every word, number and punctuation mark must be there as printed
(a word hyphenated at the line's end keeps its hyphen; straight or curly quotes do not matter). Every piece of
mathematics, down to a single italic letter, must be set between dollar signs, and each formula must be exactly
the one printed: every symbol, subscript, superscript, accent and bar. Spacing does not matter, nor does a mark
in a word of the text written as plain text (weak* for weak$^*$), or a bare number in the text, inside dollar
signs or not.
List every error you find, saying where it is.
End with one line, exactly VERDICT: right or VERDICT: wrong.
Answer from the image only; do not run any tools."""

JUDGES = {
    "gpt-6.2-sol-high": ["codex", "exec", "--skip-git-repo-check", "-m", "gpt-6.2-sol",
                         "-c", "model_reasoning_effort=high", "-s", "read-only", "-i", "{image}", "-"],
    "gpt-6-luna": ["codex", "exec", "--skip-git-repo-check", "-m", "gpt-6-luna", "-s", "read-only",
                   "-i", "{image}", "-"],
    "gpt-6.2-astra-high": ["codex", "exec", "--skip-git-repo-check", "-m", "gpt-6.2-astra",
                           "-c", "model_reasoning_effort=high", "-s", "read-only", "-i", "{image}", "-"],
    "gpt-6.1-terra-high": ["codex", "exec", "--skip-git-repo-check", "-m", "gpt-6.1-terra",
                           "-c", "model_reasoning_effort=high", "-s", "read-only", "-i", "{image}", "-"],
    "claude-opus-5-5": ["claude", "-p", "--model", "claude-opus-5-5", "--allowedTools", "Read"],
    "claude-sonnet-5-5": ["claude", "-p", "--model", "claude-sonnet-5-5", "--allowedTools", "Read"],
    "claude-haiku-5-5": ["claude", "-p", "--model", "claude-haiku-5-5", "--allowedTools", "Read"],
}
for _m in ("qwen3.6-plus", "kimi-k3", "gemini-3.8-flash", "deepseek-v4.1-flash"):            # OpenCode Zen's vision models, called
    JUDGES["zen-" + _m] = _m                                            # on its API directly (zen_answer)
ZEN = "https://opencode.ai/zen/v1/chat/completions"
ZEN_AUTH = Path.home() / ".local/share/opencode/auth.json"             # the key opencode stores
SHARDS = 16                 # train tars of a kept set (the reader reads each worker its own)
ANSI = re.compile(r"\x1b\[[0-9;]*m")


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
        ans = json.loads(path.read_text())
        if ans.get("latex", case["latex"]) == case["latex"]:      # a rebuilt set may read a crop anew
            return ans
    prompt = (LINE if case.get("kind") == "line" else PROMPT).format(latex=case["latex"])
    case = {**case, "image": str(ROOT / case["image"])}                  # a path in the project, or absolute
    cmd = [a.replace("{image}", case["image"]) for a in JUDGES[judge]] if isinstance(JUDGES[judge], list) else []
    if judge.startswith("claude"):
        prompt = f"Read the image at {case['image']}.\n\n" + prompt
    if judge.startswith("zen-"):
        text = zen_answer(JUDGES[judge], case["image"], prompt)
    else:
        r = subprocess.run(cmd, input=prompt, capture_output=True, text=True, timeout=900)
        text = ANSI.sub("", r.stdout + r.stderr)
    found = re.findall(r"^[\s*#>]*VERDICT:\s*\**\s*(right|wrong)\W*$", text, re.I | re.M)  # its own line
    ans = {"verdict": found[-1].lower() if found else None, "answer": text[-4000:], "latex": case["latex"]}
    if ans["verdict"]:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(ans))
    return ans


def zen_answer(model, image, prompt):
    """A Zen model's answer to the prompt about the image (OpenAI-style chat, the image inline)."""
    import base64
    import urllib.request
    key = json.loads(ZEN_AUTH.read_text())["opencode"]["key"]
    data = base64.b64encode(Path(image).read_bytes()).decode()
    body = {"model": model, "messages": [{"role": "user", "content": [
        {"type": "image_url", "image_url": {"url": "data:image/png;base64," + data}},
        {"type": "text", "text": prompt}]}]}
    req = urllib.request.Request(ZEN, json.dumps(body).encode(), {
        "Authorization": "Bearer " + key, "Content-Type": "application/json", "User-Agent": "judge-readings/1.0"})
    try:
        with urllib.request.urlopen(req, timeout=600) as r:
            return json.load(r)["choices"][0]["message"]["content"] or ""
    except Exception as e:                       # an error is no verdict, so it is not cached
        return f"error: {e}"


def taught(root, limit, name="taught"):
    """The teacher's kept readings (taught-v1) as cases with no owner call: crops to state/judges/taught/,
    cases to state/judges/taught.jsonl (or NAME's), spread over the documents (one per document in turn) so a pilot
    of the first N sees many papers."""
    sys.path.insert(0, str(ROOT))
    from common.shards import samples, shards
    by_doc = {}
    for split in ("train", "val"):
        for tar in shards(ROOT / root, split):
            for key, png, meta in samples(tar):
                by_doc.setdefault(meta["document"], []).append((split, key, png, meta))
    rows, crops = [], OUT / name
    crops.mkdir(parents=True, exist_ok=True)
    for group in itertools.zip_longest(*by_doc.values()):
        for split, key, png, meta in filter(None, group):
            (crops / f"{key}.png").write_bytes(png)
            rows.append({"id": f"{name}/{key}", "set": f"taught-{split}", "image": str(crops / f"{key}.png"),
                         "latex": meta["latex"], "owner": None, "note": ""})
    (OUT / f"{name}.jsonl").write_text("".join(json.dumps(c) + "\n" for c in rows[:limit or None]))
    print(f"{len(rows[:limit or None])} cases from {len(by_doc)} documents")


def run(judge, jobs, limit, cases="cases"):
    rows = [json.loads(line) for line in (OUT / f"{cases}.jsonl").read_text().splitlines()][:limit or None]
    with cf.ThreadPoolExecutor(jobs) as ex:
        futures = {ex.submit(ask, judge, c): c for c in rows}
        for i, f in enumerate(cf.as_completed(futures), 1):
            c, a = futures[f], f.result()
            print(f"{i}/{len(rows)} {c['id']} owner {c['owner']} judge {a['verdict']}", flush=True)


def passed(judge, cases="taught"):
    """The readings of a case file (taught, or a fixer's fixed-<fixer>) a judge passed, of those it answered."""
    rows = [json.loads(line) for line in (OUT / f"{cases}.jsonl").read_text().splitlines()]
    got = {c["id"]: json.loads(p.read_text())["verdict"] for c in rows
           if (p := OUT / judge / (c["id"].replace("/", "__") + ".json")).exists()}
    ok = sorted(k.split("/", 1)[1] for k, v in got.items() if v == "right")
    (OUT / f"{cases}-passed-{judge}.txt").write_text("".join(k + "\n" for k in ok))
    print(f"{judge}: {len(got)} of {len(rows)} answered, {len(ok)} passed "
          f"(keys in state/judges/{cases}-passed-{judge}.txt)")


def keep(judge, root, out, fixed=(), cases="taught"):
    """A copy of the teacher's set (root) with only the readings the judge passed, in the same layout
    (out/<split>/<n>.tar), for the reader to train on (eqreader.data.MIXES["taught"]); with fixed (case files
    of fixers' corrections), also the failed readings whose correction the judge passed, as corrected."""
    import tarfile
    import io
    sys.path.insert(0, str(ROOT))
    from common.shards import samples, shards
    ok = set((OUT / f"{cases}-passed-{judge}.txt").read_text().split())
    better = {}                                          # key: (corrected LaTeX, fixer, the reading it corrected)
    for name in fixed:
        good = set((OUT / f"{name}-passed-{judge}.txt").read_text().split())
        for line in (OUT / f"{name}.jsonl").read_text().splitlines():
            c = json.loads(line)
            key = c["id"].split("/", 1)[1]
            if key in good and key not in ok:
                better.setdefault(key, (c["latex"], name.removeprefix("fixed-"), c.get("teacher_latex")))
    counts = {}
    for split in ("train", "val"):
        (ROOT / out / split).mkdir(parents=True, exist_ok=True)
        n = SHARDS if split == "train" else 1          # train: enough shards that each reader worker has some
        dst = [tarfile.open(ROOT / out / split / f"{i}.tar", "w") for i in range(n)]
        for tar in shards(ROOT / root, split):
            for key, png, meta in samples(tar):
                if key in better and better[key][2] in (None, meta["latex"]):   # same crop as was corrected
                    meta = {**meta, "latex": better[key][0], "fixed_by": better[key][1]}
                elif key not in ok:
                    continue
                d = dst[counts.get(split, 0) % n]
                for name, data in ((f"{key}.png", png), (f"{key}.json", json.dumps({**meta, "judge": judge}).encode())):
                    info = tarfile.TarInfo(name)
                    info.size = len(data)
                    d.addfile(info, io.BytesIO(data))
                counts[split] = counts.get(split, 0) + 1
        for d in dst:
            d.close()
    print(f"{out}: {counts}")


FIX = """The attached image is a display equation cut from a scanned paper. An OCR system read it as this LaTeX:

{latex}

A reviewer compared the reading with the image and found these problems:

{critique}

Write the LaTeX that is exactly the mathematics in the image. Check each problem against the image yourself
and change only what the image shows to be wrong; keep the rest of the reading as it is. Use plain LaTeX maths
(no $ signs, no \\begin{{equation}}); several lines go in \\begin{{aligned}} ... \\end{{aligned}} with \\\\ between them.
End with the corrected LaTeX alone in one ```latex fenced block.
Answer from the image only; do not run any tools."""

FIX_LINE = """The attached image is one line of text cut from a scanned paper. An OCR system read it as this text, with
its mathematics in LaTeX between dollar signs:

{latex}

A reviewer compared the reading with the image and found these problems:

{critique}

Write exactly the line in the image. Check each problem against the image yourself and change only what the image
shows to be wrong; keep the rest of the reading as it is. Every word, number and punctuation mark must be there as
printed (a word hyphenated at the line's end keeps its hyphen; a word misprinted stays misprinted), and every piece
of mathematics, down to a single italic letter, in LaTeX between single dollar signs.
End with the corrected line alone, on one line, in one ```latex fenced block.
Answer from the image only; do not run any tools."""


def fixes(fixer, judge, limit, jobs, cases="taught"):
    """The readings of a case file the judge failed, corrected by fixer (a Codex judge's command) from the crop and
    the judge's critique: cases state/judges/fixed-<fixer>.jsonl (fixed-<fixer>-<cases> for others than taught),
    ids <that name>/<key>, canonical LaTeX (a text line's as text with its maths in $...$)."""
    name = f"fixed-{fixer}" + ("" if cases == "taught" else f"-{cases}")
    rows = [json.loads(line) for line in (OUT / f"{cases}.jsonl").read_text().splitlines()]
    failed = [(c, a) for c in rows if (p := OUT / judge / (c["id"].replace("/", "__") + ".json")).exists()
              and (a := json.loads(p.read_text()))["verdict"] == "wrong"][:limit or None]
    with cf.ThreadPoolExecutor(jobs) as ex:
        got = list(ex.map(lambda ca: fix(fixer, *ca), failed))
    out = [{**c, "id": f"{name}/{c['id'].split('/', 1)[1]}", "latex": latex, "teacher_latex": c["latex"]}
           for (c, _), latex in zip(failed, got) if latex]
    (OUT / f"{name}.jsonl").write_text("".join(json.dumps(c) + "\n" for c in out))
    print(f"{name}: {len(out)} of {len(failed)} failed readings corrected to LaTeX the grammar can say")


def fix(fixer, case, verdict):
    """fixer's canonical correction of one reading (cached in state/judges/<fixer>-fix/), or None."""
    sys.path.insert(0, str(ROOT))
    from equations.papers import canonical
    from linedata.inline import as_latex
    line = case.get("kind") == "line"
    path = OUT / f"{fixer}-fix" / (case["id"].replace("/", "__") + ".json")
    if path.exists():
        return json.loads(path.read_text())["latex"]
    critique = verdict["answer"].split("\ncodex\n")[-1].strip()[-2500:]      # the judge's reply, not its header
    prompt = (FIX_LINE if line else FIX).format(latex=case["latex"], critique=critique)
    case = {**case, "image": str(ROOT / case["image"])}                  # a path in the project, or absolute
    cmd = [a.replace("{image}", case["image"]) for a in JUDGES[fixer]]
    r = subprocess.run(cmd, input=prompt, capture_output=True, text=True, timeout=900)
    text = ANSI.sub("", r.stdout + r.stderr)
    blocks = re.findall(r"```latex\s*\n(.*?)```", text, re.S)
    if not blocks:
        return None                                  # refused or rate-limited: not cached, asked again later
    raw = blocks[-1].strip()
    latex = (" ".join(raw.split()) if as_latex(raw) else None) if line else canonical(raw, 3, 200)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"latex": latex, "raw": raw, "answer": text[-4000:]}))
    return latex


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
    t = sub.add_parser("taught")
    t.add_argument("--root", default="state/equations/taught-v1")
    t.add_argument("--limit", type=int, default=0)
    t.add_argument("--name", default="taught", help="the case set's name: state/judges/NAME.jsonl and NAME/")
    pa = sub.add_parser("passed")
    pa.add_argument("--judge", required=True, choices=list(JUDGES))
    pa.add_argument("--cases", default="taught", help="taught or fixed-<fixer>")
    f = sub.add_parser("fix", help="correct the readings a judge failed")
    f.add_argument("--fixer", required=True, choices=[j for j, c in JUDGES.items() if isinstance(c, list)])
    f.add_argument("--judge", required=True, choices=list(JUDGES))
    f.add_argument("--limit", type=int, default=0)
    f.add_argument("--jobs", type=int, default=2)
    f.add_argument("--cases", default="taught", help="the case set whose failed readings to correct")
    k = sub.add_parser("keep")
    k.add_argument("--judge", required=True, choices=list(JUDGES))
    k.add_argument("--root", default="state/equations/taught-v1")
    k.add_argument("--out", default="state/equations/taught-terra-v1")
    k.add_argument("--fixed", nargs="*", default=[], help="fixers' case files, e.g. fixed-gpt-6.2-sol-high")
    k.add_argument("--cases", default="taught", help="the case set whose passed list to keep")
    r = sub.add_parser("run")
    r.add_argument("--judge", required=True, choices=list(JUDGES))
    r.add_argument("--jobs", type=int, default=4)
    r.add_argument("--limit", type=int, default=0)
    r.add_argument("--cases", default="cases", help="cases (the owner-judged ones) or taught")
    sub.add_parser("score")
    a = p.parse_args(argv)
    if a.command == "taught":
        taught(a.root, a.limit, a.name)
    elif a.command == "keep":
        keep(a.judge, a.root, a.out, a.fixed, a.cases)
    elif a.command == "passed":
        passed(a.judge, a.cases)
    elif a.command == "fix":
        fixes(a.fixer, a.judge, a.limit, a.jobs, a.cases)
    elif a.command == "cases":
        cases()
    elif a.command == "run":
        run(a.judge, a.jobs, a.limit, a.cases)
    else:
        score()


if __name__ == "__main__":
    main(sys.argv[1:])
