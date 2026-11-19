"""Drawing equations with LibreOffice Math, driven headless through UNO, for the look of Word, OpenOffice and
LibreOffice equations. Each process runs one LibreOffice with its own profile, started on first use. A
formula is set in StarMath (equations/starmath.py), its fonts and size set on the document, and exported as
a PDF of the formula alone (no title, source text or frame), which pdftoppm rasterises. A formula LibreOffice
cannot parse draws an inverted question mark; it is dropped.

Needs the system Python (python3-uno) and libreoffice-math-nogui, both in the development image."""
import atexit
import os
import shutil
import subprocess
import tempfile
import time
from pathlib import Path

from PIL import Image, ImageOps

from equations.render import trim

FONTS = {                       # the font for variables, numbers, functions and text; symbols are OpenSymbol
    "liberation": "Liberation Serif",       # LibreOffice's default (Times metrics)
    "caladea": "Caladea",                   # Cambria metrics, as Word's equations
    "dejavu": "DejaVu Serif",
    "stix": "STIXGeneral",
    "century": "C059",                      # Century Schoolbook, as many older journals
    "charter": "Bitstream Charter",
}
SIZES = (10, 11, 12)
PARSE_ERROR = "¿"
FIND_DPI = 24                   # resolution of the render that finds the formula on its page
RESTART = 2000                  # formulas between restarts, so one LibreOffice does not grow without end
_session = None


def prop(name, value):
    import uno  # noqa: F401  (registers the com.sun.star modules)
    from com.sun.star.beans import PropertyValue
    p = PropertyValue()
    p.Name, p.Value = name, value
    return p


class Office:
    """One headless LibreOffice and a Math document to draw formulas in."""

    def __init__(self):
        import uno
        self.uno = uno
        self.dir = Path(tempfile.mkdtemp(prefix="office-"))
        pipe = f"eq{os.getpid()}"
        self.proc = subprocess.Popen(
            ["soffice", f"-env:UserInstallation=file://{self.dir}/profile", "--headless", "--invisible",
             "--norestore", "--nologo", f"--accept=pipe,name={pipe};urp;"],
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        local = uno.getComponentContext()
        resolver = local.ServiceManager.createInstanceWithContext("com.sun.star.bridge.UnoUrlResolver", local)
        remote = None
        for _ in range(300):
            try:
                remote = resolver.resolve(f"uno:pipe,name={pipe};urp;StarOffice.ComponentContext")
                break
            except Exception:
                time.sleep(0.1)
        if remote is None:
            self.close()
            raise RuntimeError("LibreOffice did not start")
        self.desktop = remote.ServiceManager.createInstanceWithContext("com.sun.star.frame.Desktop", remote)
        self.doc = self.desktop.loadComponentFromURL("private:factory/smath", "_blank", 0, (prop("Hidden", True),))
        options = (("TitleRow", False), ("FormulaText", False), ("Border", False), ("PrintFormat", 0))
        self.export = (prop("FilterName", "math_pdf_Export"),
                       prop("FilterData", uno.Any("[]com.sun.star.beans.PropertyValue",
                                                  tuple(prop(k, v) for k, v in options))))
        self.drawn = 0

    def style(self, font, size):
        for kind in ("Variables", "Functions", "Numbers", "Text"):
            self.doc.setPropertyValue(f"FontName{kind}", FONTS[font])
        self.doc.setPropertyValue("FontVariablesIsItalic", True)
        self.doc.setPropertyValue("BaseFontHeight", size)

    def pdf(self, source):
        """The path of a PDF of one formula, or None if LibreOffice cannot parse it."""
        self.doc.Formula = source
        out = self.dir / "formula.pdf"
        self.uno.invoke(self.doc, "storeToURL", (out.as_uri(), self.export))
        self.drawn += 1
        text = subprocess.run(["pdftotext", str(out), "-"], capture_output=True, text=True, timeout=60).stdout
        return None if PARSE_ERROR in text or not text.strip() else out

    def close(self):
        try:
            self.doc.close(True)
            self.desktop.terminate()
        except Exception:
            pass
        try:
            self.proc.wait(timeout=20)
        except Exception:
            self.proc.kill()
        shutil.rmtree(self.dir, ignore_errors=True)


def session():
    """This process's LibreOffice, restarted every RESTART formulas."""
    global _session
    if _session is not None and _session.drawn >= RESTART:
        _session.close()
        _session = None
    if _session is None:
        _session = Office()
    return _session


@atexit.register
def close():
    """Stop this process's LibreOffice, if it runs."""
    global _session
    if _session is not None:
        _session.close()
        _session = None


def raster(pdf, dpi):
    """The formula's ink at dpi: found on a coarse render of the page, then only that region drawn finely
    (drawing the whole A4 page finely takes fifty times longer than exporting it)."""
    coarse = pdftoppm(pdf, FIND_DPI)
    box = ImageOps.invert(coarse).getbbox()
    if not box:
        return None
    k = dpi / FIND_DPI
    x0, y0 = max(0, int((box[0] - 2) * k)), max(0, int((box[1] - 2) * k))
    x1, y1 = int((box[2] + 2) * k), int((box[3] + 2) * k)
    return trim(pdftoppm(pdf, dpi, (x0, y0, x1 - x0, y1 - y0)))


def pdftoppm(pdf, dpi, region=None):
    prefix = pdf.with_name("formula")
    crop = ["-x", str(region[0]), "-y", str(region[1]), "-W", str(region[2]), "-H", str(region[3])] if region else []
    subprocess.run(["pdftoppm", "-r", str(dpi), "-gray", "-png", "-singlefile", *crop, str(pdf), str(prefix)],
                   check=True, timeout=120)
    return Image.open(prefix.with_suffix(".png")).convert("L")


def render(sources, font="liberation", size=12, dpi=300):
    """[image or None] for each StarMath formula: None where LibreOffice cannot parse it."""
    office = session()
    office.style(font, size)
    out = []
    for source in sources:
        pdf = office.pdf(source)
        out.append(raster(pdf, dpi) if pdf else None)
    return out
