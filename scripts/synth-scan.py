#!/usr/bin/env python3
"""Render born-digital pages and degrade them into synthetic scans with matching ground truth.

usage: scripts/dev.sh run python3 scripts/synth-scan.py PDF --pages 6,8 --profile heavy --out DIR [--dpi 300]

Writes DIR/page-NNN.png and DIR/page-NNN.truth.json (pdftotext lines moved with the page tilt).
"""
import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from PIL import Image  # noqa: E402

from layoutbench.degrade import PROFILES, degrade, rotate_box  # noqa: E402
from layoutbench.truth import page_lines  # noqa: E402


def render(pdf, page, dpi):
    with tempfile.TemporaryDirectory() as tmp:
        stem = Path(tmp) / "page"
        subprocess.run(["pdftoppm", "-f", str(page), "-l", str(page), "-r", str(dpi), "-gray", "-singlefile",
                        "-png", str(pdf), str(stem)], check=True)
        return Image.open(f"{stem}.png").copy()


def make(pdf, page, profile_name, dpi, out):
    profile = PROFILES[profile_name]
    img = degrade(render(pdf, page, dpi), profile, seed=page)
    _, _, lines = page_lines(pdf, page)
    w, h = img.size
    truth = [{"box": rotate_box(l.box, w, h, profile.tilt), "block": l.block} for l in lines]
    img.save(out / f"page-{page:03d}.png")
    meta = {"pdf": str(pdf), "page": page, "dpi": dpi, "profile": profile_name, "size": [w, h], "lines": truth}
    (out / f"page-{page:03d}.truth.json").write_text(json.dumps(meta, indent=1))


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("pdf")
    ap.add_argument("--pages", required=True, help="comma-separated page numbers")
    ap.add_argument("--profile", choices=sorted(PROFILES), default="heavy")
    ap.add_argument("--dpi", type=int, default=300)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for page in map(int, args.pages.split(",")):
        make(args.pdf, page, args.profile, args.dpi, out)
        print(f"{out}/page-{page:03d}.png", flush=True)


if __name__ == "__main__":
    main()
