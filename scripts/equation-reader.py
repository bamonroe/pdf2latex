#!/usr/bin/env python3
"""Train and score the lean equation reader (see docs/architecture.md#equation-reader).

usage: DEV_GPU=1 scripts/dev.sh run /opt/doclayout-yolo/bin/python scripts/equation-reader.py COMMAND ...
  train [--out DIR] [--steps N] [--until TIME] [--workers N] [--gpu-mib MIB] [--budget PIXELS] ...
                    train from random initialization (or --init FILE, another run's checkpoint, its weights
                    carried over token by token), or resume OUT/last.pt; stops at N steps or TIME
                    (ISO 8601 with its UTC offset); --mix grammar, real, lines or pages (data.MIXES)
  score [--model FILE] [--count N] [--cpu]
                    token error and exact reads on the validation equations of each set the model trained on
                    and each test set
  read [--model FILE] [--cpu] IMAGE...
                    the LaTeX of equation images cut from 300 dpi pages of 10 point text
  read [--model FILE] [--cpu] --manifest FILE
                    the same for a JSON-lines list of {"image": PATH, "points": SIZE} (each image's body text
                    size), printed as JSON lines {"image", "latex"} (the typesetter's call, typeset/readings.py)

OUT defaults to state/models/eqreader/run1. --mix is grammar (the random grammar's equations only) or real
(those and the real arXiv equations, the real twice as often); a resumed run keeps its own.
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from eqreader import train as trainer  # noqa: E402

OUT = "state/models/eqreader/run1"


def when(text):
    from datetime import datetime
    t = datetime.fromisoformat(text)
    if t.tzinfo is None:
        raise argparse.ArgumentTypeError("give the UTC offset, e.g. 2026-11-20T08:00-05:00")
    return t.timestamp()


def load(path, cpu):
    import torch
    from eqreader.model import EquationReader
    from eqreader.vocab import Vocab
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    model = EquationReader(**ckpt["model_config"])
    model.load_state_dict(ckpt["model"])
    device = torch.device("cpu" if cpu or not torch.cuda.is_available() else "cuda")
    return model.to(device).eval(), Vocab(ckpt["tokens"]), device, ckpt


def main(argv):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = p.add_subparsers(dest="command", required=True)
    t = sub.add_parser("train")
    t.add_argument("--out", default=OUT)
    t.add_argument("--until", type=when)
    for k, v in trainer.DEFAULTS.items():
        t.add_argument("--" + k.replace("_", "-"), type=type(v),   # size unset: the --init model's, else default
                       default=None if k in trainer.SHAPE else v)
    s = sub.add_parser("score")
    s.add_argument("--model", default=OUT + "/best.pt")
    s.add_argument("--count", type=int, default=500)
    s.add_argument("--mix", help="validate on this mix's sets (default: the one the model trained on)")
    s.add_argument("--cpu", action="store_true")
    r = sub.add_parser("read")
    r.add_argument("--model", default=OUT + "/best.pt")
    r.add_argument("--cpu", action="store_true")
    r.add_argument("--manifest", help="JSON lines of {image, points}")
    r.add_argument("images", nargs="*")
    a = p.parse_args(argv)
    if a.command == "train":
        cfg = {k: getattr(a, k) for k in trainer.DEFAULTS}
        trainer.train(a.out, cfg, until=a.until, say=lambda m: print(m, flush=True))
        return
    model, vocab, device, ckpt = load(a.model, a.cpu)
    if a.command == "score":
        mix = trainer.data.MIXES[a.mix or ckpt["config"].get("mix", "real")]   # default: the sets it trained on
        val = trainer.sample({name: root for name, (root, _) in mix.items()}, vocab, a.count)
        tests = {q.stem: trainer.bench.arrays(*trainer.bench.crops(q)) for q in trainer.SETS}
        scores, sets = trainer.evaluate(model, vocab, val, tests, device, ckpt["config"]["budget"])
        print(json.dumps({"step": ckpt["state"]["step"], "val": scores, "sets": sets}, indent=1))
    else:
        from PIL import Image
        from eqreader.bench import POINTS
        from eqreader.data import EM, prepare
        todo = [json.loads(line) for line in open(a.manifest) if line.strip()] if a.manifest else \
            [{"image": f, "points": POINTS} for f in a.images]
        images = [prepare(Image.open(t["image"]), EM / (t["points"] * 300 / 72), 4) for t in todo]
        for t, latex in zip(todo, trainer.reader(model, vocab, device, ckpt["config"]["budget"])(images)):
            print(json.dumps({"image": t["image"], "latex": latex}) if a.manifest else f"{t['image']}\t{latex}")


if __name__ == "__main__":
    main(sys.argv[1:])
