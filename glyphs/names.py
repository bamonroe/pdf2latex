"""Glyph name to Unicode: Adobe's glyph list and TeX's (both shipped with TeX Live), names of the form
uniXXXX and uXXXX[XX], and the size variants TeX's extension fonts give their delimiters and operators
(summationdisplay, parenleftbigg, bracelefttp), which are the base symbol."""
import re
import subprocess
from functools import lru_cache

VARIANT = re.compile(r"(display|text|bigg|Bigg|big|Big|tp|bt|mid|ex|bar|1|alt)$")
EXTRA = {"minus": "−", "asteriskmath": "∗", "circlecopyrt": "○", "negationslash": "̸",
         "approxequal": "≈", "similar": "∼", "element": "∈", "equivalence": "≡",
         "radical": "√", "summation": "∑", "integral": "∫", "product": "∏",
         "contintegral": "∮", "coproduct": "∐", "union": "∪", "intersection": "∩",
         "unionsq": "⊔", "logicaland": "∧", "logicalor": "∨", "angbracketleft": "⟨",
         "angbracketright": "⟩", "slashbig": "/", "backslashbig": "\\", "hatwide": "̂",
         "tildewide": "̃", "circledot": "⊙", "circleplus": "⊕", "circlemultiply": "⊗",
         "Delta1": "Δ", "Phi1": "Φ", "Gamma1": "Γ", "Theta1": "Θ", "Lambda1": "Λ",
         "Xi1": "Ξ", "Pi1": "Π", "Sigma1": "Σ", "Upsilon1": "ϒ", "Psi1": "Ψ",
         "Omega1": "Ω", 
         "openbullet": "◦", "lessequal": "≤", "greaterequal": "≥"}


TEX_FONT = re.compile(r"^(CM|LM|EU|MSAM|MSBM|RSFS|TeX-|BL|cm|lm|eu|ms|rsfs)")


@lru_cache(maxsize=2)
def table(tex=False):
    """Glyph name to text. TeX's list and Adobe's disagree on some names (phi is ϕ to TeX, φ to Adobe), so
    TeX fonts read TeX's first and other fonts Adobe's."""
    out = {}
    lists = ("texglyphlist.txt", "glyphlist.txt") if tex else ("glyphlist.txt", "texglyphlist.txt")
    for name in lists:
        path = subprocess.run(["kpsewhich", name], capture_output=True, text=True).stdout.strip()
        if not path:
            continue
        for line in open(path, encoding="utf-8", errors="replace"):
            if line.startswith("#") or ";" not in line:
                continue
            glyph, codes = line.strip().split(";", 1)
            try:
                out.setdefault(glyph, "".join(chr(int(c, 16)) for c in codes.split(",")[0].split()))
            except ValueError:
                continue
    out.update(EXTRA)
    return out


def tex_font(font_name):
    return bool(TEX_FONT.search((font_name or "").split("+", 1)[-1]))


def unicode(name, tex=False):
    """The text for a glyph name (read as TeX names it when tex), or None when it cannot be told."""
    if not name or name == ".notdef":
        return None
    t = table(tex)
    if name in EXTRA:
        return EXTRA[name]
    if name in t:
        return t[name]
    m = re.fullmatch(r"uni([0-9A-Fa-f]{4})+", name) or re.fullmatch(r"u([0-9A-Fa-f]{4,6})", name)
    if m:
        hexes = re.findall(r"[0-9A-Fa-f]{4,6}", name[3:] if name.startswith("uni") else name[1:])
        return "".join(chr(int(h, 16)) for h in hexes)
    base = VARIANT.sub("", name)
    if base != name:
        return unicode(base, tex)
    if "." in name:
        return unicode(name.split(".")[0], tex)
    return None
