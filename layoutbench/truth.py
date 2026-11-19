"""Ground-truth text lines of a born-digital page, from pdftotext -bbox-layout."""
import re
import subprocess
from dataclasses import dataclass


@dataclass
class Line:
    box: list      # [x0, y0, x1, y1] normalised to 0-1000, origin top-left
    block: int     # pdftotext block index on the page


def page_lines(pdf, page):
    """(width_pt, height_pt, lines) for one page."""
    out = subprocess.run(["pdftotext", "-q", "-bbox-layout", "-f", str(page), "-l", str(page), str(pdf), "-"],
                         capture_output=True, check=True, text=True).stdout
    m = re.search(r'<page width="([\d.]+)" height="([\d.]+)"', out)
    w, h = float(m.group(1)), float(m.group(2))
    lines = []
    for k, blk in enumerate(out.split("<block ")[1:]):
        for a, b, c, d in re.findall(r'<line xMin="([\d.]+)" yMin="([\d.]+)" xMax="([\d.]+)" yMax="([\d.]+)"', blk):
            lines.append(Line([float(a) / w * 1000, float(b) / h * 1000, float(c) / w * 1000, float(d) / h * 1000], k))
    return w, h, lines
