#!/usr/bin/env python3
"""A larger test of the equation reader on scanned equations, each reading judged right or wrong by a big model.

The scanned test sets (eqbench/sets/) are small (35-52 equations each) and scored by edit distance to one true
LaTeX, which counts an equivalent reading (another but equal way to write the same maths) as errors. This test
adds the held-out scanned crops of the teacher's sets (documents, or the textbooks' pages, never trained on) and
asks a judge (scripts/judge-readings.py's, DeepSeek by default) whether each reading is exactly the maths in the
crop, so the score is the share read right, with a 95% interval.

  scripts/judged-bench.py build                    the crops and their em, to state/jbench/ (host or container)
  scripts/dev.sh run /opt/doclayout-yolo/bin/python scripts/judged-bench.py read --model NAME=CHECKPOINT [--cpu]
                                                   a model's readings, to state/jbench/readings/NAME.jsonl
  scripts/judged-bench.py judge NAME ... [--judge J] [--jobs N]
                                                   the judge on each reading (on the host; cached per reading)
  scripts/judged-bench.py score NAME ... [--judge J]
                                                   each model's share right per stratum, and for two models the
                                                   equations only one of them reads right
"""
import argparse
import hashlib
import importlib.util
import json
import math
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
OUT = ROOT / "state/jbench"
JUDGE = "zen-deepseek-v4.1-flash"
SHARDS = {"pjm": "state/equations/taught-pjm2-v1",        # the teacher's readings before any judge, so the crops
          "books": "state/equations/taught-books-v1",     # aren't only those a judge passed; their held-out split
          "corpus": "state/equations/taught-v3"}          # (equations/taught.py split_of) was never trained on
DPI = 300


def build():
    """state/jbench/items.jsonl: one line per crop (id, stratum, image path from the repository, em in pixels),
    the crops beside it; paths are relative so the container's reads and the host's judge share them."""
    items = shard_items() + test_set_items()
    (OUT / "items.jsonl").write_text("".join(json.dumps(i) + "\n" for i in items))
    print(f"{len(items)} crops:", dict(Counter(i["stratum"] for i in items)))


def shard_items():
    from common.shards import samples, shards
    from eqreader.data import em_pixels
    out = []
    for stratum, root in SHARDS.items():
        crops = OUT / "crops" / stratum
        crops.mkdir(parents=True, exist_ok=True)
        for tar in shards(ROOT / root, "val"):
            for key, png, meta in samples(tar):
                (crops / f"{key}.png").write_bytes(png)
                out.append({"id": f"{stratum}/{key}", "stratum": stratum, "image": str((crops / f"{key}.png").relative_to(ROOT)),
                            "em": em_pixels(meta)})
    return out


def test_set_items():
    """The owner's scanned test sets, their crops cut once by eqreader.bench into state/eqbench/."""
    from eqreader import bench
    out = []
    for path in sorted((ROOT / "eqbench/sets").glob("*.jsonl")):
        entries, _ = bench.crops(path)
        for e in entries:
            out.append({"id": f"{path.stem}/{e['id']}", "stratum": path.stem,
                        "image": f"state/eqbench/{path.stem}/crops/{e['id']}.png",
                        "em": e.get("points", bench.POINTS) * DPI / 72})
    return out


def items():
    return [json.loads(line) for line in (OUT / "items.jsonl").read_text().splitlines()]


def read(name, checkpoint, cpu):
    """A model's reading of every crop, to state/jbench/readings/NAME.jsonl; needs torch."""
    import torch
    from PIL import Image
    from eqreader import train
    from eqreader.data import EM, prepare
    from eqreader.model import EquationReader
    from eqreader.vocab import Vocab
    ckpt = torch.load(checkpoint, map_location="cpu", weights_only=False)
    model = EquationReader(**ckpt["model_config"])
    model.load_state_dict(ckpt["model"])
    device = torch.device("cpu" if cpu or not torch.cuda.is_available() else "cuda")
    reader = train.reader(model.to(device).eval(), Vocab(ckpt["tokens"]), device, ckpt["config"]["budget"])
    todo = items()
    got = reader([prepare(Image.open(ROOT / i["image"]), EM / i["em"], 4) for i in todo])
    path = OUT / "readings" / f"{name}.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps({"id": i["id"], "latex": g}) + "\n" for i, g in zip(todo, got)))
    print(f"{len(todo)} readings to {path}")


def readings(name):
    return {r["id"]: r["latex"] for r in map(json.loads, (OUT / "readings" / f"{name}.jsonl").open())}


def case(item, latex):
    """A judge case for one reading: identical readings of a crop (by any model) are one case, judged once."""
    digest = hashlib.sha1(latex.encode()).hexdigest()[:12]
    return {"id": f"jbench/{item['id']}/{digest}", "image": str(ROOT / item["image"]), "latex": latex}


def judges():
    spec = importlib.util.spec_from_file_location("judge_readings", ROOT / "scripts/judge-readings.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def judge(names, judge_name, jobs):
    import concurrent.futures as cf
    jr, by_id = judges(), {i["id"]: i for i in items()}
    cases = {c["id"]: c for n in names for k, latex in readings(n).items() for c in [case(by_id[k], latex)]}
    with cf.ThreadPoolExecutor(jobs) as ex:
        for done, ans in enumerate(ex.map(lambda c: jr.ask(judge_name, c), cases.values()), 1):
            if done % 50 == 0 or done == len(cases):
                print(f"{done}/{len(cases)} judged", flush=True)
    missing = sum(verdict(judge_name, c) is None for c in cases.values())
    print(f"{missing} readings without a verdict (rerun to retry them)" if missing else "all judged")


def verdict(judge_name, c):
    """'right', 'wrong' or None (not judged yet, or the judge gave no verdict)."""
    path = ROOT / "state/judges" / judge_name / (c["id"].replace("/", "__") + ".json")
    return json.loads(path.read_text())["verdict"] if path.exists() else None


def wilson(k, n, z=1.96):
    """The 95% Wilson interval of k right of n, as (low, high) shares."""
    if not n:
        return 0.0, 0.0
    p, d = k / n, 1 + z * z / n
    mid, half = (p + z * z / (2 * n)) / d, z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return mid - half, mid + half


def calls(names, judge_name):
    """{model: {item id: True/False/None}}."""
    by_id = {i["id"]: i for i in items()}
    return {n: {k: {"right": True, "wrong": False}.get(verdict(judge_name, case(by_id[k], latex)))
                for k, latex in readings(n).items()} for n in names}


def score(names, judge_name):
    got, strata = calls(names, judge_name), {i["id"]: i["stratum"] for i in items()}
    groups = sorted(set(strata.values()), key=lambda s: (s not in SHARDS, s))
    print(f"{'stratum':26}" + "".join(f"{n:>24}" for n in names))
    for g in groups + ["all"]:
        ids = [k for k, s in strata.items() if g in ("all", s)]
        print(f"{g:26}" + "".join(f"{cell(got[n], ids):>24}" for n in names))
    if len(names) == 2:
        paired(got, names, strata, groups)


def cell(calls_of, ids):
    known = [calls_of[k] for k in ids if calls_of.get(k) is not None]
    k, n = sum(known), len(known)
    lo, hi = wilson(k, n)
    return f"{100 * k / max(1, n):5.1f}% ({100 * lo:.0f}-{100 * hi:.0f}) n={n}"


def paired(got, names, strata, groups):
    """Per stratum, the equations only one of two models reads right (what decides between them)."""
    a, b = names
    print(f"\nonly one right: {a} / {b}")
    for g in groups + ["all"]:
        ids = [k for k, s in strata.items() if g in ("all", s) and None not in (got[a].get(k), got[b].get(k))]
        only_a = sum(got[a][k] and not got[b][k] for k in ids)
        only_b = sum(got[b][k] and not got[a][k] for k in ids)
        print(f"{g:26}{only_a:>6} / {only_b}")


def main(argv):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = p.add_subparsers(dest="command", required=True)
    sub.add_parser("build")
    r = sub.add_parser("read")
    r.add_argument("--model", required=True, help="NAME=CHECKPOINT")
    r.add_argument("--cpu", action="store_true")
    for cmd in ("judge", "score"):
        s = sub.add_parser(cmd)
        s.add_argument("names", nargs="+", help="models already read (state/jbench/readings/NAME.jsonl)")
        s.add_argument("--judge", default=JUDGE)
        if cmd == "judge":
            s.add_argument("--jobs", type=int, default=8)
    a = p.parse_args(argv)
    if a.command == "build":
        build()
    elif a.command == "read":
        read(*a.model.split("=", 1), a.cpu)
    elif a.command == "judge":
        judge(a.names, a.judge, a.jobs)
    else:
        score(a.names, a.judge)


if __name__ == "__main__":
    main(sys.argv[1:])
