"""Training the equation reader from random initialization on the synthetic equation sets (eqreader.data).

Worker processes read the four renderers' shards in turn, damage and scale each equation and form
batches; the main process trains with AdamW (a step every accumulate batches), a short warm-up and a cosine decay, cross-entropy with label
smoothing, in bfloat16 where there is a GPU. Every eval_every steps it reads a fixed validation sample from
each renderer and the test sets (greedy decoding), logs to OUT/log.jsonl and saves OUT/last.pt (and
OUT/best.pt when the validation token error is the lowest yet). A run resumes from OUT/last.pt.

On the GPU queue a chunk is a resumable job: SIGTERM ends it after the step in hand with last.pt saved, and it
also saves every save_minutes, touching OUT/.gq-save so the queue keeps the save; GQ_PROGRESS lines give its pace."""
import itertools
import json
import math
import os
import signal
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, IterableDataset, get_worker_info

from eqreader import bench, data, vocab as vocabs
from eqreader.model import EquationReader
from eqreader.vocab import PAD
from common.metrics import distance

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
DEFAULTS = {"budget": 500000, "accumulate": 4, "lr": 5e-4, "warmup": 2000, "steps": 150000, "eval_every": 5000,
            "eval_count": 250, "workers": 8, "gpu_mib": 1024, "smoothing": 0.1, "seed": 0, "mix": "real",
            "token_budget": 6000, "init": "", "dim": 256, "enc_layers": 4, "dec_layers": 4, "heads": 8,
            "save_every": 1000, "deep_init": 0, "stop_at": 0,
            "save_minutes": 20}
SHAPE = ("dim", "enc_layers", "dec_layers", "heads")     # the model's size, for a new model only
SETS = sorted(Path(__file__).resolve().parents[1].glob("eqbench/sets/*.jsonl"))


class Stream(IterableDataset):
    """Endless collated batches; each worker reads its own share of every root's shards."""
    def __init__(self, roots, vocab, budget, start=0, weights=None, tokens=None):
        self.roots, self.vocab, self.budget, self.start, self.weights = roots, vocab, budget, start, weights
        self.tokens = tokens

    def __iter__(self):
        info = get_worker_info()
        i, n = (info.id, info.num_workers) if info else (0, 1)
        rng = np.random.default_rng([self.start, i])
        items = data.mixed(self.roots, "train", self.vocab, self.start, (i, n), self.weights)
        for batch in data.batches(items, self.budget, rng=rng, tokens=self.tokens):
            images, *rest = data.collate(batch)
            yield ((images * 255 + 0.5).astype(np.uint8), *rest)   # a quarter of the shared memory between
                                                                   # processes (a container's /dev/shm is small)


def sample(roots, vocab, n):
    """A fixed validation sample: {renderer: [(key, uint8 image, ids, latex)]}, n from each, spread over shards."""
    out = {}
    for name, root in roots.items():
        shards = data.shards(root, "val")
        per = n // len(shards) + 1
        got = []
        for k in range(len(shards)):
            got += itertools.islice(data.examples(root, "val", vocab, 0, (k, len(shards)), jitter=False), per)
        out[name] = [(key, (x * 255).astype(np.uint8), ids, t) for key, x, ids, t in got[:n]]
    return out


def reader(model, vocab, device, budget):
    """A function from [image array] to [LaTeX], batching by size."""
    def read(images):
        items = [(i, x, [], "") for i, x in enumerate(images)]
        got = {}
        for batch in data.batches(items, budget, pool=len(items) + 1):
            x, sizes, _, _, keys = data.collate(batch)
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                ids = model.greedy(torch.as_tensor(x).to(device), sizes, data.MAX_TOKENS + 2)
            got.update({k: vocabs.one_line(vocab.decode(i)) for k, i in zip(keys, ids)})
        return [got[i] for i in range(len(images))]
    return read


@torch.no_grad()
def evaluate(model, vocab, val, tests, device, budget):
    """{renderer: {ter, exact}} on the validation sample and {set: {ter, exact}} on the test sets."""
    model.eval()
    read = reader(model, vocab, device, budget)
    out = {}
    for name, items in val.items():
        got = read([x.astype(np.float32) / 255 for _, x, _, _ in items])
        refs = [vocabs.tokenize(t) for _, _, _, t in items]
        errors = sum(distance(r, vocabs.tokenize(g)) for r, g in zip(refs, got))
        out[name] = {"ter": round(errors / max(1, sum(map(len, refs))), 4),
                     "exact": round(sum(r == vocabs.tokenize(g) for r, g in zip(refs, got)) / len(items), 4)}
    sets = {name: bench.score(items, bench.read(read, items)) for name, items in tests.items()}
    model.train()
    return out, sets


def schedule(step, cfg):
    if step < cfg["warmup"]:
        return (step + 1) / cfg["warmup"]
    return 0.5 * (1 + math.cos(math.pi * min(1.0, (step - cfg["warmup"]) / max(1, cfg["steps"] - cfg["warmup"]))))


def setup(out, roots, cfg):
    """(model, checkpoint or None, vocab) from OUT/last.pt, or new ones with a vocabulary counted from train."""
    out.mkdir(parents=True, exist_ok=True)
    if (out / "last.pt").exists():
        ckpt = torch.load(out / "last.pt", map_location="cpu", weights_only=False)
        model = EquationReader(**ckpt["model_config"])
        model.load_state_dict(ckpt["model"])
        return model, ckpt, vocabs.Vocab(ckpt["tokens"])
    vocab = vocabs.Vocab.from_counts(vocabs.count(roots.values()))
    torch.manual_seed(cfg["seed"])
    model = EquationReader(len(vocab), **shape(cfg))
    if cfg.get("deep_init"):
        scale_residuals(model)
    if cfg.get("init"):
        warm_start(model, vocab, cfg["init"])
    return model, None, vocab


def shape(cfg):
    """The new model's size: what the options give, and what they leave unset (None) from the warm start's
    checkpoint, so a run carried on from another keeps its size (run16 first came out small, 2026-12-06),
    or from DEFAULTS for a model from nothing."""
    base = DEFAULTS
    if cfg.get("init") and any(cfg.get(k) is None for k in SHAPE):
        base = torch.load(cfg["init"], map_location="cpu", weights_only=False)["model_config"]
    return {k: cfg[k] if cfg.get(k) is not None else base[k] for k in SHAPE}


def scale_residuals(model):
    """A new deep reader's layers start quieter (GPT-2's scheme): every projection that writes into the residual
    stream (attention outputs and the feed-forward's second layer) is shrunk by 1 / sqrt(2 * its stack's depth),
    so the stack starts close to the identity rather than adding up dozens of full-size updates."""
    with torch.no_grad():
        for stack in (model.encoder.layers, model.decoder.layers):
            scale = (2 * len(stack)) ** -0.5
            for layer in stack:
                for name, weight in layer.named_parameters():
                    if name.endswith(("out_proj.weight", "linear2.weight")):
                        weight.mul_(scale)


def warm_start(model, vocab, path):
    """Start from another run's weights (our own reader, not a pretrained model): every weight is copied,
    and the token embedding (tied to the output layer) row by row for the tokens both vocabularies have;
    new tokens keep their fresh rows, as do positions past the old run's longest. From a different-sized model only
    the tensors whose shapes match carry over (the convolutional front end, which every size shares)."""
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    old = {t: i for i, t in enumerate(ckpt["tokens"])}
    state = model.state_dict()
    skipped = []
    for name, weight in ckpt["model"].items():
        if name not in state or weight.shape[1:] != state[name].shape[1:] or (
                weight.dim() == 1 and name != "out.bias" and weight.shape != state[name].shape):
            skipped.append(name)                # a different-sized model: only the matching parts carry over
        elif name in ("embed.weight", "out.weight", "out.bias"):
            for i, t in enumerate(vocab.tokens):
                if t in old:
                    state[name][i] = weight[old[t]]
        elif name == "place.weight":        # positions: the old run's first ones, any further ones fresh
            n = min(len(weight), len(state[name]))
            state[name][:n] = weight[:n]
        elif weight.shape == state[name].shape:
            state[name] = weight
        else:
            skipped.append(name)
    model.load_state_dict(state)
    if skipped:
        print(f"warm start: {len(skipped)} of {len(ckpt['model'])} tensors left fresh (shapes differ)", flush=True)


STOP = {"asked": False}    # set by SIGTERM (the queue moving or stopping the job): stop after the step in hand


def ask_stop(signum, frame):
    STOP["asked"] = True


def ignore_stop(worker):
    """Data workers leave SIGTERM to the main process, which saves and then ends them."""
    signal.signal(signal.SIGTERM, signal.SIG_IGN)


def save(path, model, opt, vocab, cfg, state):
    tmp = path.with_suffix(".tmp")
    torch.save({"model": model.state_dict(), "model_config": model.config, "optimizer": opt.state_dict(),
                "tokens": vocab.tokens, "config": cfg, "state": state}, tmp)
    os.replace(tmp, path)


def prepare_device(cfg):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        total = torch.cuda.get_device_properties(0).total_memory
        torch.cuda.set_per_process_memory_fraction(cfg["gpu_mib"] * 2**20 / total)
    return device


def log_row(log, state, losses, seen, t0, opt, scores, sets, device):
    mean = sum(s["ter"] for s in scores.values()) / len(scores)
    row = {"step": state["step"], "loss": round(sum(losses) / len(losses), 4), "lr": opt.param_groups[0]["lr"],
           "equations_per_s": round(seen / (time.time() - t0)), "ter": round(mean, 4), "val": scores, "sets": sets,
           "skipped": state.get("skipped", 0),
           "gpu_mib": round(torch.cuda.max_memory_allocated() / 2**20) if device.type == "cuda" else None,
           "time": time.strftime("%Y-%m-%dT%H:%M:%S%z")}
    log.write(json.dumps(row) + "\n")
    log.flush()
    return row, mean


def describe(row):
    val = " ".join(f"{k} {v['ter']}/{v['exact']}" for k, v in row["val"].items())
    sets = " ".join(f"{k} {v['ter']}/{v['exact']}" for k, v in row["sets"].items())
    return (f"step {row['step']}: loss {row['loss']}, ter {row['ter']:.4f} ({val}; ter/exact) sets {sets}, "
            f"{row['equations_per_s']} eq/s, {row['gpu_mib']} MiB, {row['skipped']} batches skipped")


def step(model, opt, loss_fn, group, device, cfg, state):
    """One optimizer step over a group of batches: (mean loss, equations seen)."""
    for g in opt.param_groups:
        g["lr"] = cfg["lr"] * schedule(state["step"], cfg)
    opt.zero_grad(set_to_none=True)
    total, seen = 0.0, 0
    for images, sizes, tokens, _, _ in group:
        try:
            tokens = torch.as_tensor(tokens).to(device)
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                x = torch.as_tensor(images).to(device)
                logits = model(x.float() / 255 if x.dtype == torch.uint8 else x, sizes, tokens[:, :-1])
            loss = loss_fn(logits.float().reshape(-1, logits.shape[-1]), tokens[:, 1:].reshape(-1)) / len(group)
            loss.backward()
        except torch.OutOfMemoryError:                  # a batch too big for the GPU cap: skip it, carry on
            logits = loss = None
            torch.cuda.empty_cache()
            state["skipped"] = state.get("skipped", 0) + 1
            continue
        total += loss.item()
        seen += len(sizes)
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    opt.step()
    state["step"] += 1
    return total, seen


def train(out, cfg, until=None, say=print):
    """Train until cfg['steps'] (or cfg['stop_at'], the end of one resumable chunk; last.pt is saved every
    cfg['save_every'] steps) or the time until (a timestamp) on the mix cfg['mix'] names (data.MIXES; a
    run from before mixes had the grammar's); returns the last state."""
    out = Path(out)
    ckpt_cfg = torch.load(out / "last.pt", map_location="cpu", weights_only=False)["config"] \
        if (out / "last.pt").exists() else None
    if ckpt_cfg is not None:
        cfg = {**cfg, "mix": ckpt_cfg.get("mix", "grammar")}
    mix = data.MIXES[cfg["mix"]]
    roots = {name: root for name, (root, _) in mix.items()}
    model, ckpt, vocab = setup(out, roots, cfg)
    cfg = {**cfg, **(ckpt["config"] if ckpt else {}), "mix": cfg["mix"],
           **{k: cfg[k] for k in ("steps", "workers", "gpu_mib", "budget", "token_budget", "save_every", "stop_at",
                                  "eval_every", "eval_count")}}
    device = prepare_device(cfg)
    model.to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=0.01)
    state = {"step": 0, "best": None, "resumes": 0}
    if ckpt:
        opt.load_state_dict(ckpt["optimizer"])
        state = {**ckpt["state"], "resumes": ckpt["state"]["resumes"] + 1}
    say(f"{sum(p.numel() for p in model.parameters()):,} parameters, {len(vocab)} tokens, step {state['step']}, {device}")
    val = sample(roots, vocab, cfg["eval_count"]) if cfg["eval_every"] else None
    tests = {p.stem: bench.arrays(*bench.crops(p)) for p in SETS} if cfg["eval_every"] else None
    stream = Stream(list(roots.values()), vocab, cfg["budget"], start=1000 * state["resumes"],
                    weights=[w for _, w in mix.values()], tokens=cfg["token_budget"])
    loader = DataLoader(stream, batch_size=None, num_workers=cfg["workers"], prefetch_factor=4, persistent_workers=True,
                        timeout=600, worker_init_fn=ignore_stop)   # a worker that died fails the job, not hangs it
    loss_fn = torch.nn.CrossEntropyLoss(ignore_index=PAD, label_smoothing=cfg["smoothing"])
    log, t0, seen, losses = open(out / "log.jsonl", "a"), time.time(), 0, []
    batches = iter(loader)
    end = min(cfg["steps"], cfg["stop_at"] or cfg["steps"])   # stop_at: where this chunk ends; steps: the schedule's
    first, saved = state["step"] // cfg["save_every"] * cfg["save_every"], time.time()
    signal.signal(signal.SIGTERM, ask_stop)
    while state["step"] < end and not (until and time.time() >= until) and not STOP["asked"]:
        loss, n = step(model, opt, loss_fn, [next(batches) for _ in range(cfg["accumulate"])], device, cfg, state)
        losses.append(loss)
        seen += n
        if cfg["eval_every"] and state["step"] % cfg["eval_every"] == 0:   # 0: never (the queue scores apart)
            scores, sets = evaluate(model, vocab, val, tests, device, cfg["budget"])
            row, mean = log_row(log, state, losses, seen, t0, opt, scores, sets, device)
            say(describe(row))
            losses.clear()
            if state["best"] is None or mean < state["best"]:
                state["best"] = mean
                save(out / "best.pt", model, opt, vocab, cfg, state)
            save(out / "last.pt", model, opt, vocab, cfg, state)
        elif state["step"] % cfg["save_every"] == 0:
            say(f"step {state['step']}: loss {sum(losses[-cfg['save_every']:]) / min(len(losses), cfg['save_every']):.4f}, "
                f"{seen / (time.time() - t0):.0f} eq/s")
            save(out / "last.pt", model, opt, vocab, cfg, state)
        elif time.time() - saved > 60 * cfg["save_minutes"]:
            save(out / "last.pt", model, opt, vocab, cfg, state)
        else:
            if state["step"] % 100 == 0:
                print(f"GQ_PROGRESS {state['step'] - first}/{end - first}", flush=True)
            continue
        saved = time.time()
        (out / ".gq-save").touch()          # the queue writes this save to the volume now
    save(out / "last.pt", model, opt, vocab, cfg, state)
    if STOP["asked"]:
        say(f"stopped at step {state['step']} to move; saved")
    return state
