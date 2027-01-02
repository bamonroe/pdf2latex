"""Training the line recognizer from random initialization on the line dataset's plain-text lines.

Worker processes read the training shards, damage and scale each crop and form batches; the main process
trains with AdamW, a short warm-up and a cosine decay, in bfloat16 where there is a GPU. Every eval_every
steps it scores a fixed validation sample at each damage profile, logs to OUT/log.jsonl and saves
OUT/last.pt (and OUT/best.pt when the mean error is the lowest yet). A run resumes from OUT/last.pt: the
weights, optimizer and step carry on, and the data restarts with fresh damage seeds and shard order. A new run
may start from another's weights (init). On SIGTERM it saves and stops, as the queue asks of a job it moves.
"""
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

from lineocr import charset as charsets
from lineocr import data
from common.metrics import Rates
from lineocr.model import LineOCR

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")  # batch widths vary; less waste
DEFAULTS = {"budget": 20000, "lr": 1e-3, "warmup": 2000, "steps": 600000, "eval_every": 5000,
            "eval_lines": 1500, "workers": 10, "gpu_mib": 1024, "seed": 0,
            "dim": 256, "layers": 4}           # the transformer's width and depth (a new run only; variants side by side)


class Stream(IterableDataset):
    """Endless collated batches; each worker reads its own share of the shards, a new epoch number (new
    damage) each pass. start offsets the epochs, so a resumed run does not repeat the damage it saw."""
    def __init__(self, root, charset, budget, start=0):
        self.root, self.charset, self.budget, self.start = root, charset, budget, start

    def __iter__(self):
        info = get_worker_info()
        i, n = (info.id, info.num_workers) if info else (0, 1)
        for epoch in itertools.count(self.start):
            rng = np.random.default_rng([epoch, i])
            items = data.lines(self.root, "train", self.charset, epoch, (i, n), shuffle=True)
            for batch in data.batches(items, self.budget, rng=rng):
                yield data.collate(batch)


def sample(root, charset, n, split="val"):
    """A fixed sample: n lines spread over the split's shards, at each damage profile."""
    shards = data.shards(root, split)
    step = max(1, len(shards) // 15)
    out = {}
    for name, _ in data.PROFILES:
        got = []
        for k in range(0, len(shards), step):
            got += itertools.islice(data.lines(root, split, charset, 0, (k, len(shards)), damage=name), n // 15 + 1)
        out[name] = [(key, (x * 255).astype(np.uint8), ids, text) for key, x, ids, text in got[:n]]
    return out


@torch.no_grad()
def evaluate(model, charset, lines, device, budget):
    model.eval()
    rates = Rates()
    items = [(k, x.astype(np.float32) / 255, ids, t) for k, x, ids, t in lines]
    for batch in data.batches(items, budget, pool=len(items)):
        images, widths, _, _, texts, _ = data.collate(batch)
        logp, frames = model(torch.as_tensor(images).to(device), widths)
        for row, f, ref in zip(logp.argmax(-1).cpu().tolist(), frames.tolist(), texts):
            rates.add(ref, charset.decode(row[:f]))
    model.train()
    return rates.summary()


def _let_go(_):
    """A data worker stops on SIGTERM as processes do, not by the trainer's own handler it was forked with."""
    signal.signal(signal.SIGTERM, signal.SIG_DFL)


def schedule(step, cfg):
    if step < cfg["warmup"]:
        return (step + 1) / cfg["warmup"]
    return 0.5 * (1 + math.cos(math.pi * min(1.0, (step - cfg["warmup"]) / max(1, cfg["steps"] - cfg["warmup"]))))


def adopt(model, charset, ckpt):
    """Give model the weights of a checkpoint with another character set: in the last layer each character they share
    keeps its row, and one the checkpoint lacks starts afresh."""
    chars, mine = ckpt["chars"], model.state_dict()
    rows = [(charsets.BLANK, charsets.BLANK)] + [(charset.index[c], chars.index(c) + 1) for c in charset.chars if c in chars]
    for name, value in ckpt["model"].items():
        if name.startswith("out."):
            for to, at in rows:
                mine[name][to] = value[at]
        else:
            mine[name].copy_(value)
    model.load_state_dict(mine)


def setup(out, root, cfg, init=None):
    """(model, checkpoint or None, charset) from OUT/last.pt, or new ones with a charset counted from train, the
    weights from the checkpoint file init if given."""
    out.mkdir(parents=True, exist_ok=True)
    if (out / "last.pt").exists():
        ckpt = torch.load(out / "last.pt", map_location="cpu", weights_only=False)
        charset = charsets.Charset(ckpt["chars"])
        model = LineOCR(**ckpt["model_config"])
        model.load_state_dict(ckpt["model"])
        return model, ckpt, charset
    charset = charsets.Charset.from_counts(charsets.count(root))
    torch.manual_seed(cfg["seed"])
    start = torch.load(init, map_location="cpu", weights_only=False) if init else None
    shape = {k: start["model_config"][k] for k in ("dim", "layers")} if init else {k: cfg[k] for k in ("dim", "layers")}
    model = LineOCR(len(charset), **shape)
    if init:
        adopt(model, charset, start)
    return model, None, charset


def save(path, model, opt, charset, cfg, state):
    """Write the checkpoint beside path and rename it into place, so a reader never sees half a file."""
    tmp = path.with_suffix(".tmp")
    torch.save({"model": model.state_dict(), "model_config": model.config, "optimizer": opt.state_dict(),
                "chars": charset.chars, "config": cfg, "state": state}, tmp)
    os.replace(tmp, path)


def train(root, out, cfg, until=None, say=print, init=None, stop_at=None):
    """Train until cfg['steps'] (the schedule's length), the step stop_at or the time until (a timestamp); returns
    the last state."""
    out = Path(out)
    model, ckpt, charset = setup(out, root, cfg, init)
    end, asked = min(cfg["steps"], stop_at or cfg["steps"]), []
    signal.signal(signal.SIGTERM, lambda *_: asked.append(True))
    cfg = {**cfg, **(ckpt["config"] if ckpt else {}), **{k: cfg[k] for k in ("steps", "workers", "gpu_mib")}}
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.cuda.set_per_process_memory_fraction(cfg["gpu_mib"] * 2**20 / torch.cuda.get_device_properties(0).total_memory)
    model.to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=0.01)
    state = {"step": 0, "best": None, "resumes": 0}
    if ckpt:
        opt.load_state_dict(ckpt["optimizer"])
        state = {**ckpt["state"], "resumes": ckpt["state"]["resumes"] + 1}
    say(f"{sum(p.numel() for p in model.parameters()):,} parameters, {len(charset)} classes, step {state['step']}, {device}")
    val = sample(root, charset, cfg["eval_lines"])
    stream = Stream(root, charset, cfg["budget"], start=1000 * state["resumes"])
    loader = DataLoader(stream, batch_size=None, num_workers=cfg["workers"], prefetch_factor=4, persistent_workers=True,
                        worker_init_fn=_let_go)
    ctc = torch.nn.CTCLoss(blank=charsets.BLANK, zero_infinity=True)
    log, t0, seen, losses = open(out / "log.jsonl", "a"), time.time(), 0, []
    for images, widths, targets, lengths, _, _ in loader:
        if state["step"] >= end or asked or (until and time.time() >= until):
            break
        for g in opt.param_groups:
            g["lr"] = cfg["lr"] * schedule(state["step"], cfg)
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            logp, frames = model(torch.as_tensor(images).to(device), widths)
        loss = ctc(logp.float().transpose(0, 1), torch.tensor(targets), frames.cpu(), torch.tensor(lengths))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        state["step"] += 1
        seen += len(widths)
        losses.append(loss.item())
        if state["step"] % 500 == 0:
            say(f"GQ_PROGRESS {state['step']}/{end} loss={sum(losses[-500:]) / len(losses[-500:]):.4f}")
        if state["step"] % cfg["eval_every"] == 0:
            scores = {name: evaluate(model, charset, lines, device, cfg["budget"]) for name, lines in val.items()}
            mean = sum(s["cer"] for s in scores.values()) / len(scores)
            row = {"step": state["step"], "loss": round(sum(losses) / len(losses), 4), "lr": opt.param_groups[0]["lr"],
                   "lines_per_s": round(seen / (time.time() - t0)), "cer": round(mean, 4), "val": scores,
                   "gpu_mib": round(torch.cuda.max_memory_allocated() / 2**20) if device.type == "cuda" else None,
                   "time": time.strftime("%Y-%m-%dT%H:%M:%S%z")}
            log.write(json.dumps(row) + "\n")
            log.flush()
            say(f"step {row['step']}: loss {row['loss']}, cer {mean:.4f} "
                + " ".join(f"{k} {v['cer']}" for k, v in scores.items()) + f", {row['lines_per_s']} lines/s")
            losses.clear()
            if state["best"] is None or mean < state["best"]:
                state["best"] = mean
                save(out / "best.pt", model, opt, charset, cfg, state)
            save(out / "last.pt", model, opt, charset, cfg, state)
            (out / ".gq-save").touch()
    save(out / "last.pt", model, opt, charset, cfg, state)
    return state
