r"""The page's graphics, taken from the original rather than redrawn: its drawings and its figures.

- **Drawings:** everything on the page but its text (rules, table lines, boxes, vector drawings, images),
  written by Ghostscript with its text filtered out, set under the typeset text at full page size.
- **Figures:** each region the layout detector calls a figure, cut from the original with its text into a
  PDF of its own (figure-NNN-K.pdf) and set at its place. The text layer's lines inside it are not typeset
  again (typeset.build.split).
- **Masks:** a white box over each figure and each display formula set from a reading, so the drawings'
  copy of the figure, or the original's fraction bars, do not show under or beside them.

All boxes are in points with a top-left origin; \put works from the bottom left.
"""
import subprocess
from pathlib import Path

# ModifiesPageSize: no crop box kept from the original. LuaTeX places a graphic by its crop box, and the text
# layer is in the media box's coordinates, so a page cropped smaller (or a figure cut from it) would be shifted.
GS = ["gs", "-q", "-dNOPAUSE", "-dBATCH", "-dSAFER", "-sDEVICE=pdfwrite", "-dModifiesPageSize"]


def run_gs(args):
    subprocess.run(GS + args, capture_output=True, timeout=300)


def drawings(pdf, page, out):
    """Write the page without its text to out (a .pdf path); returns out, or None when Ghostscript made nothing."""
    out = Path(out)
    out.unlink(missing_ok=True)
    run_gs([f"-sOutputFile={out}", "-dFILTERTEXT", f"-dFirstPage={page}", f"-dLastPage={page}", str(pdf)])
    return out if out.exists() and out.stat().st_size else None


def figure(pdf, page, box, page_height, out):
    """Cut box (points, top-left origin) from the page, text and all, into out (a .pdf path the box's size);
    returns out, or None."""
    x0, y0, x1, y1 = box
    out = Path(out)
    out.unlink(missing_ok=True)
    run_gs([f"-sOutputFile={out}", f"-dDEVICEWIDTHPOINTS={x1 - x0:.2f}", f"-dDEVICEHEIGHTPOINTS={y1 - y0:.2f}",
            "-dFIXEDMEDIA", f"-dFirstPage={page}", f"-dLastPage={page}",
            "-c", f"<</PageOffset [{-x0:.2f} {-(page_height - y1):.2f}]>> setpagedevice",
            "-f", str(pdf)])
    return out if out.exists() and out.stat().st_size else None


def put_graphic(name, box, page_height):
    r"""A \put setting the graphic file name with its bottom left at box's."""
    return rf"\put({box[0]:.2f},{page_height - box[3]:.2f}){{\includegraphics{{{name}}}}}"


def put_mask(box, page_height):
    r"""A \put of a white box over box."""
    x0, y0, x1, y1 = box
    return rf"\put({x0:.2f},{page_height - y1:.2f}){{\textcolor{{white}}{{\rule{{{x1 - x0:.2f}bp}}{{{y1 - y0:.2f}bp}}}}}}"


def layer(page, drawn, figures, masks):
    r"""The \puts that go under the text: the drawings (a file name, or None) at full page size, white masks over
    masks (boxes), then the figures ([(file name, box)])."""
    out = [put_graphic(drawn, (0, 0, page.width, page.height), page.height)] if drawn else []
    out += [put_mask(b, page.height) for b in masks]
    return out + [put_graphic(name, box, page.height) for name, box in figures]
