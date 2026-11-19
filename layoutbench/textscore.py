"""Score each tool's page text against the born-digital PDF's own text (pdftotext), per degradation profile.

usage: scripts/dev.sh run python3 -m layoutbench.textscore SCAN_DIR...

Three numbers per tool, averaged over pages: words (share of the PDF's words recovered, in order), extra
(share of the tool's words not matched; text read from inside figures counts here) and chars (share of the
PDF's letters and digits recovered, in order, ignoring spaces, so dropped spaces cost words but not chars).
Tesseract reads the despeckled page (run scripts/layout-baseline.py with despeckle30+tesseract first); the
PaddleOCR tools' text is their cached block content. HTML tags and LaTeX commands are not counted as words.
"""
import difflib
import json
import re
import subprocess
import sys
from pathlib import Path

PADDLE = ("paddle-structure", "paddle-vl")


def words(s):
    s = re.sub(r"<[^>]*>|\\[A-Za-z]+", " ", s)  # HTML table tags and LaTeX commands are markup, not words
    return re.findall(r"[A-Za-z]+|\d+", s)


def truth(meta):
    return subprocess.run(["pdftotext", "-f", str(meta["page"]), "-l", str(meta["page"]), "-layout", meta["pdf"], "-"],
                          capture_output=True, text=True).stdout


def tesseract(image):
    clean = image.parent / "despeckle30" / f"{image.stem}.pgm"
    return subprocess.run(["tesseract", str(clean), "-", "--psm", "3"], capture_output=True, text=True).stdout


def paddle(image, tool):
    f = image.parent / tool / f"{image.stem}.json"
    return "\n".join(json.loads(f.read_text())["boxes"]["_content"]) if f.exists() else None


def matched(r, g):
    return sum(b.size for b in difflib.SequenceMatcher(None, r, g, autojunk=False).get_matching_blocks())


def score(ref, got):
    """(share of reference words recovered in order, share of output words not in the reference,
    share of reference letters and digits recovered in order, ignoring spaces)."""
    r, g = words(ref), words(got)
    m = matched(r, g)
    rc, gc = "".join(r), "".join(g)
    return m / max(len(r), 1), 1 - m / max(len(g), 1), matched(rc, gc) / max(len(rc), 1)


def main(dirs):
    for d in map(Path, dirs):
        tot = {}
        for image in sorted(d.glob("page-*.png")):
            ref = truth(json.loads(image.with_suffix(".truth.json").read_text()))
            for name, text in (("tesseract", tesseract(image)), *((t, paddle(image, t)) for t in PADDLE)):
                if text is not None:
                    tot.setdefault(name, []).append(score(ref, text))
        for name, rows in tot.items():
            mean = [sum(col) / len(rows) for col in zip(*rows)]
            print(f"{d.name:6s} {name:17s} words {mean[0]:.1%} extra {mean[1]:.1%} chars {mean[2]:.1%} "
                  f"({len(rows)} pages)")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    main(sys.argv[1:])
