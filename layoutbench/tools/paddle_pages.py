"""PaddleOCR page pipelines for the layout benchmark: PP-StructureV3 and PaddleOCR-VL, run in /opt/paddle.

One worker process (paddle_worker.py) loads a pipeline once and runs every page that has no cached result,
writing DIR/<tool>/page-NNN.json in scripts/layout-baseline.py's format, plus DIR/<tool>/md/ (Markdown).
Granularities: region (the layout detector), block (the parsed blocks) and line (PP-OCRv5 lines, structure
only). PaddleOCR-VL reads text through a vLLM server started for the run. _regions, the parsed blocks with their labels, is what the label report scores.
"""
import json
import subprocess
from pathlib import Path

from layoutbench.tools import vllm_server

PYTHON = "/opt/paddle/bin/python"
WORKER = Path(__file__).with_name("paddle_worker.py")
TOOLS = {"paddle-structure": "structure", "paddle-vl": "vl"}


def boxes(rec):
    out = {"region": [r["box"] for r in rec["regions"]], "block": [b["box"] for b in rec["blocks"]],
           "_regions": [{"label": b["label"], "conf": None, "box": b["box"]} for b in rec["blocks"]],
           "_content": [b["content"] for b in rec["blocks"]]}
    if "lines" in rec:
        out["line"] = [l["box"] for l in rec["lines"]]
    return out


def prepare(tool, images, device="gpu"):
    """Run the tool's pipeline on every image without a cached result; paddle-vl reads text through a
    vLLM server (layoutbench/tools/vllm_server.py)."""
    todo = [Path(i) for i in images if not (Path(i).parent / tool / f"{Path(i).stem}.json").exists()]
    if not todo:
        return
    if TOOLS[tool] == "vl":
        with vllm_server.serving() as url:
            run_dirs(tool, todo, device, ["--server", url] if url else [])
    else:
        run_dirs(tool, todo, device, [])


def run_dirs(tool, todo, device, extra):
    """One worker per scan directory over its uncached images, with extra worker arguments."""
    by_dir = {}
    for image in todo:
        by_dir.setdefault(image.parent, []).append(image)
    for folder, group in by_dir.items():
        out = folder / tool
        (out / "md").mkdir(parents=True, exist_ok=True)
        cmd = [PYTHON, "-I", str(WORKER), "--pipeline", TOOLS[tool], "--device", device, "--markdown", str(out / "md"),
               *extra, *map(str, group)]
        run = subprocess.run(cmd, capture_output=True, text=True, check=True)
        for line in run.stdout.splitlines():
            if not line.startswith('{"image"'):
                continue
            rec = json.loads(line)
            if "error" in rec:
                raise RuntimeError(f"{tool} {rec['image']}: {rec['error']}")
            (out / f"{Path(rec['image']).stem}.json").write_text(
                json.dumps({"seconds": rec.get("seconds", 0), "boxes": boxes(rec)}))
