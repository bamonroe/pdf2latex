"""Render a page and cut its lines out as greyscale PNGs, with a margin so the recognizer sees whole glyphs."""
import io
import subprocess
from pathlib import Path

from PIL import Image

DPI = 300
PAD_Y, PAD_X = 0.25, 0.5     # margins as a share of the line's height


def render(pdf, page, out, dpi=DPI):
    """The page as a greyscale PIL image at dpi (written to out first)."""
    prefix = Path(out) / f"p{page}"
    subprocess.run(["pdftoppm", "-q", "-f", str(page), "-l", str(page), "-r", str(dpi), "-gray", "-singlefile",
                    str(pdf), str(prefix)], check=True, capture_output=True, timeout=300)
    image = prefix.with_suffix(".pgm")
    img = Image.open(image)
    img.load()
    image.unlink()
    return img


def pixel_box(box, size, page_pt):
    """A line's box in points, widened by the margins, as whole pixels inside the image."""
    w, h = size
    sx, sy = w / page_pt[0], h / page_pt[1]
    x0, y0, x1, y1 = box
    pad = (y1 - y0)
    return (max(0, int((x0 - pad * PAD_X) * sx)), max(0, int((y0 - pad * PAD_Y) * sy)),
            min(w, int((x1 + pad * PAD_X) * sx + 1)), min(h, int((y1 + pad * PAD_Y) * sy + 1)))


def png(img, box):
    buf = io.BytesIO()
    img.crop(box).save(buf, "PNG")
    return buf.getvalue()
