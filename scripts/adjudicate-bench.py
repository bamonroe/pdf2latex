#!/usr/bin/env python3
"""Measure whether the vision model's answers improve fused region labels on the benchmark scans.

usage: python3 scripts/adjudicate-bench.py SCAN_DIR...     (on the host: it talks to Ollama)

Draws one crop per fused region in the development container, asks the local Ollama labeller what each
outlined box holds (answers are cached next to the crops), then scores label policies against the hand
labels in the container. Run scripts/layout-baseline.py with --tools fusion first. See
docs/architecture.md#layout-benchmark and layoutbench/adjudicate.py.
"""
import base64
import json
import subprocess
import sys
import time
from pathlib import Path
from urllib.request import ProxyHandler, Request, build_opener

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from layoutbench.adjudicate import PROMPT, SCHEMA  # noqa: E402

MODEL = "default:labeller"
ENDPOINT = "http://127.0.0.1:11434/api/chat"


def container(*args):
    subprocess.run([str(ROOT / "scripts/dev.sh"), "run", *args], check=True)


def ask(crop):
    position = json.loads(crop.with_suffix(".json").read_text())
    body = {"model": MODEL, "stream": False, "think": False, "format": SCHEMA,
            "options": {"temperature": 0, "num_predict": 64},
            "messages": [{"role": "user", "content": PROMPT.format(**position),
                          "images": [base64.b64encode(crop.read_bytes()).decode()]}]}
    request = Request(ENDPOINT, json.dumps(body).encode(), {"Content-Type": "application/json"})
    with build_opener(ProxyHandler({})).open(request, timeout=600) as response:
        return json.loads(response.read())["message"]["content"]


def main():
    dirs = [Path(d).resolve() for d in sys.argv[1:]]
    if not dirs:
        sys.exit(__doc__)
    inside = [f"/workspace/{d.relative_to(ROOT)}" for d in dirs]
    container("python3", "-m", "layoutbench.adjudicate", "crops", *inside)
    for crop in sorted(c for d in dirs for c in (d / "adjudicate").glob("page-*-r*.png")):
        out = crop.with_suffix(".answer.json")
        if not out.exists():
            t = time.monotonic()
            out.write_text(ask(crop))
            print(f"{crop.parent.parent.name} {crop.stem} {time.monotonic() - t:.0f}s {out.read_text().strip()}",
                  file=sys.stderr, flush=True)
    container("python3", "-m", "layoutbench.adjudicate", "score", *inside)


if __name__ == "__main__":
    main()
