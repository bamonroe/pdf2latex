"""The layout tools corpus.layout can run over the library, and how each turns a chunk of pages into regions.

A tool's prepare(path, pages, workdir) runs in a pool process and returns ({page: item}, error). With a
worker command the items are rendered images that one long-lived worker process detects (the GPU model);
without one they are already records, {"regions": [...]} or {"error": ...}.
"""
import re
import shutil
import subprocess
import tempfile
from dataclasses import dataclass
from functools import partial
from pathlib import Path

from corpus.db import ROOT

SCANNED = ("scan", "scan-ocr")
DOCLAYOUT_DPI = 150   # boxes match 300 dpi renders within 1 unit; the detector resizes to 1024 px anyway
TESSERACT_DPI = 300   # Tesseract wants ~300 dpi text, and the speck size was tuned at 300 dpi
SPECK = 30            # largest dark cluster, in pixels, removed before Tesseract
TEXT_KINDS = ("digital", "digital-over-image")
PADDLE_DPI = 300      # as the layout benchmark's pages, on which PaddleOCR-VL was scored


@dataclass
class Tool:
    name: str
    prepare: object                  # picklable callable (path, pages, workdir) -> ({page: item}, error)
    config: dict
    kinds: tuple = None              # page kinds to run on; None for every page
    worker: list = None              # command of a stdin-fed detector process, if items are images
    version: str = None
    chunk: int = 8


def render(path, pages, workdir, dpi):
    """({page: PGM path}, error), each chunk in its own directory under workdir."""
    out = Path(tempfile.mkdtemp(dir=workdir))
    images, errors = {}, []
    for page in pages:
        prefix = out / f"p{page}"
        r = subprocess.run(["pdftoppm", "-q", "-f", str(page), "-l", str(page), "-r", str(dpi), "-gray",
                            "-singlefile", str(ROOT / path), str(prefix)], capture_output=True, timeout=300)
        image = prefix.with_suffix(".pgm")
        if r.returncode == 0 and image.exists():
            images[page] = str(image)
        else:
            errors.append(f"page {page}: pdftoppm exit {r.returncode} {r.stderr.decode(errors='replace')[:200]}")
    return images, "; ".join(errors) or None


def tesseract_pages(path, pages, workdir, dpi=TESSERACT_DPI, speck=SPECK):
    """Tesseract block, paragraph and line boxes on each page after specks are removed."""
    from layoutbench.tools import despeckle, tesseract
    images, error = render(path, pages, workdir, dpi)
    records = {}
    try:
        for page, image in images.items():
            try:
                cleaned = despeckle.clean(image, Path(image).with_name(f"clean{page}.pgm"), speck)
                boxes = tesseract.run(cleaned)
                records[page] = {"regions": [{"label": level, "conf": None, "box": box}
                                             for level, found in boxes.items() for box in found]}
            except Exception as e:
                records[page] = {"error": f"{type(e).__name__}: {e}"[:300]}
    finally:
        if images:
            shutil.rmtree(Path(next(iter(images.values()))).parent, ignore_errors=True)
    return records, error


PAGE = re.compile(r'<page width="([\d.]+)" height="([\d.]+)">(.*?)</page>', re.S)
LINE = re.compile(r'<line xMin="([\d.]+)" yMin="([\d.]+)" xMax="([\d.]+)" yMax="([\d.]+)"')
BLOCK = re.compile(r'<block xMin="([\d.]+)" yMin="([\d.]+)" xMax="([\d.]+)" yMax="([\d.]+)"')


def pdftotext_pages(path, pages, workdir):
    """Exact block and line boxes from the text layer, one pdftotext call per run of pages."""
    first, last = min(pages), max(pages)
    r = subprocess.run(["pdftotext", "-q", "-bbox-layout", "-f", str(first), "-l", str(last), str(ROOT / path), "-"],
                       capture_output=True, timeout=600, text=True, errors="replace")
    if r.returncode != 0:
        return {}, f"pdftotext exit {r.returncode}"
    turned = rotations(path, first, last)
    records = {}
    for page, (w, h, body) in zip(range(first, last + 1), PAGE.findall(r.stdout)):
        w, h = float(w), float(h)
        if turned.get(page, 0) % 180:  # pdftotext reports the unrotated size but rotated coordinates
            w, h = h, w
        scale = lambda m: [float(m[0]) / w * 1000, float(m[1]) / h * 1000,  # noqa: E731
                           float(m[2]) / w * 1000, float(m[3]) / h * 1000]
        records[page] = {"regions": [{"label": "block", "conf": None, "box": scale(m)} for m in BLOCK.findall(body)]
                         + [{"label": "line", "conf": None, "box": scale(m)} for m in LINE.findall(body)]}
    return {p: rec for p, rec in records.items() if p in pages}, None


def rotations(path, first, last):
    """{page: /Rotate} from pdfinfo."""
    r = subprocess.run(["pdfinfo", "-f", str(first), "-l", str(last), str(ROOT / path)], capture_output=True,
                       timeout=120, text=True, errors="replace")
    return {int(p): int(rot) for p, rot in re.findall(r"^Page\s+(\d+) rot:\s+(\d+)", r.stdout, re.M)}


def version(cmd):
    r = subprocess.run(cmd, capture_output=True, text=True)
    return (r.stdout or r.stderr).strip().splitlines()[0]


def doclayout_yolo(device="cuda", conf=0.2):
    from layoutbench.tools import doclayout
    return Tool("doclayout-yolo", partial(render, dpi=DOCLAYOUT_DPI),
                {"dpi": DOCLAYOUT_DPI, "gray": True, "conf": conf, "imgsz": 1024, "device": device,
                 "weights": "juliozhao/DocLayout-YOLO-DocStructBench@8c3299a30b8ff29a1503c4431b035b93220f7b11"},
                worker=[doclayout.PYTHON, str(doclayout.WORKER), "--device", device, "--conf", str(conf),
                        "--threads", "4", "-"])


def tesseract():
    return Tool("tesseract", tesseract_pages,
                {"dpi": TESSERACT_DPI, "gray": True, "despeckle": SPECK, "psm": 3, "lang": "eng"},
                kinds=SCANNED, version=version(["tesseract", "--version"]), chunk=2)


def pdftotext():
    return Tool("pdftotext", pdftotext_pages, {"bbox": "layout"}, kinds=TEXT_KINDS,
                version=version(["pdftotext", "-v"]), chunk=32)


def paddle_vl(server=None):
    """PaddleOCR-VL as a teacher on scanned pages: parsed blocks with text, LaTeX and HTML, in reading order.
    server is a PaddleX vLLM server's URL; None reads text in-process, about nine times slower."""
    from layoutbench.tools import paddle_pages, vllm_server
    served = ["--server", server] if server else []
    return Tool("paddle-vl", partial(render, dpi=PADDLE_DPI),
                {"dpi": PADDLE_DPI, "gray": True, "pipeline": "PaddleOCR-VL", "models": "docker/paddle-models.txt",
                 "vllm": vllm_server.CONFIG if server else None},
                kinds=SCANNED, chunk=4,
                worker=[paddle_pages.PYTHON, "-I", str(paddle_pages.WORKER), "--pipeline", "vl", "--device", "gpu",
                        *served, "-"])


TOOLS = {"doclayout-yolo": doclayout_yolo, "tesseract": tesseract, "pdftotext": pdftotext, "paddle-vl": paddle_vl}
