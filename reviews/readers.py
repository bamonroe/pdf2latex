"""A review set of equation reader models side by side on a scanned test set (eqbench/sets/): each equation's
crop as the reader is given it, the true LaTeX drawn, and each model's reading drawn, with every LaTeX shown
so the owner can say which model is right and correct the true label where it is wrong. Equations the
models disagree on, or get wrong, come first.
"""
from pathlib import Path

from eqbench.crops import load
from eqbench.score import loose
from equations.render import render
from common.metrics import distance
from reviews import sets

QUESTION = "Which models read the crop exactly? (correct the true LaTeX if it is wrong)"
CHOICES = ("all right", "newest right", "oldest right", "none right", "unsure")
TAGS = ("dropped line", "missing bar or accent", "wrong script", "wrong symbol", "words read as maths",
        "bold lost", "extra or missing term", "wrong structure", "true label wrong", "crop wrong")


def errors(ref, got):
    """Token edits from ref to got, as eqbench scores them."""
    return distance(loose(ref), loose(got))


def ordered(entries, readings):
    """entries, those any model misreads first, most edits first. readings is {model: {id: LaTeX}}."""
    def worst(e):
        return max(errors(e["latex"], r[e["id"]]) for r in readings.values())
    return sorted(entries, key=lambda e: -worst(e))


def drawn(texts, out, names):
    """Draw each LaTeX to out/<name>.png; returns the names that compiled."""
    done = []
    for text, name, img in zip(texts, names, render(texts, "cm", 12, 200)):
        if img is not None:
            img.save(out / f"{name}.png")
            done.append(name)
    return set(done)


def build(name, set_path, readings, crops, out_root=sets.SETS, only=None):
    """Write review set name: set_path's entries (or just those whose ids are in only), their crops ({id: image})
    and readings ({model: {id: LaTeX}}, oldest model first); returns its directory."""
    out = sets.directory(name, out_root)
    out.mkdir(parents=True, exist_ok=True)
    entries = ordered([e for e in load(set_path) if not only or e["id"] in only], readings)
    texts, names = [], []
    for n, e in enumerate(entries, 1):
        crops[e["id"]].save(out / f"{n}-crop.png")
        texts += [e["latex"]] + [r[e["id"]] for r in readings.values()]
        names += [f"{n}-true"] + [f"{n}-{m}" for m in range(len(readings))]
    ok = drawn(texts, out, names)
    items = [one(n, e, readings, ok) for n, e in enumerate(entries, 1)]
    title = f"Models on {Path(set_path).stem}: " + " vs ".join(readings)
    return sets.write(name, title, QUESTION, CHOICES, TAGS, items, out_root)


def one(n, e, readings, ok):
    """The review item for entry e, the nth."""
    images = [(f"{n}-crop.png", "the crop the models read")]
    images += [(f"{n}-true.png", "true LaTeX, drawn")] if f"{n}-true" in ok else []
    texts, scores = [("true LaTeX", e["latex"], True)], []
    for m, (model, got) in enumerate(readings.items()):
        k = errors(e["latex"], got[e["id"]])
        scores.append(f"{model}: {k} edits")
        caption = f"{model} ({k} edits)" + ("" if f"{n}-{m}" in ok else ", does not compile")
        if f"{n}-{m}" in ok:
            images.append((f"{n}-{m}.png", caption))
        texts.append((caption, got[e["id"]], False))
    return sets.item(n, f"{e['id']}, page {e.get('page', '?')}", "; ".join(scores), images, texts)


def read(set_path, models, cpu=False):
    """({model: {id: LaTeX}}, {id: crop image}) for a test set read by each model ({name: checkpoint path},
    in order), as the reader is scored (eqreader.bench); needs torch."""
    import torch
    from eqreader import bench, train
    from eqreader.model import EquationReader
    from eqreader.vocab import Vocab
    entries, crops = bench.crops(set_path)
    items = bench.arrays(entries, crops)
    device = torch.device("cpu" if cpu or not torch.cuda.is_available() else "cuda")
    readings = {}
    for name, path in models.items():
        ckpt = torch.load(path, map_location="cpu", weights_only=False)
        model = EquationReader(**ckpt["model_config"])
        model.load_state_dict(ckpt["model"])
        model = model.to(device).eval()
        readings[name] = bench.read(train.reader(model, Vocab(ckpt["tokens"]), device, ckpt["config"]["budget"]), items)
    return readings, crops
