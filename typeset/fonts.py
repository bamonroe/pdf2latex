"""Which LaTeX font sets a PDF font, decided from its name alone: its family, mapped to a font installed in
the image with the same metrics where there is one (the URW twins of Times, Helvetica, Courier, Palatino
and Century Schoolbook; Latin Modern for TeX's Computer Modern), and whether it is bold or italic.
Maths fonts take the surrounding text's family; their letters are Unicode maths characters, set from the
Latin Modern Math fallback. A page's maths ($...$, read displays) is set like its own maths fonts' family, or failing those its
commonest text family's (MATHS: txfonts for Times, pxfonts for Palatino), Computer Modern otherwise.
"""
import re

from linedata.mathfonts import MATH_FONT

FAMILIES = {                     # key: (pattern on the font name, installed font)
    "lm-mono": (r"CMTT|LMMono|SFTT|CMU ?Typewriter", "Latin Modern Mono"),
    "courier": (r"Courier|Mono|Consol|Menlo", "Nimbus Mono PS"),
    "lm-sans": (r"CMSS|LMSans|SFSS|CMU ?Sans", "Latin Modern Sans"),
    "helvetica": (r"Helvetica|Arial|Sans|Myriad|Frutiger|Univers|Gill|Verdana|Calibri|Futura|Optima|Avenir|"
                  r"Segoe|Tahoma|Lucida ?Sans|Interstate|Syntax", "Nimbus Sans"),
    "lm-roman": (r"CMR\d|CMBX|CMTI|CMSL|CMCSC|CMB\d|CMU ?Serif|LMRoman|SFRM|SFBX|SFTI|SFSL|SFCC|"
                 r"^(dc|ec|tc)(r|rm|bx|ti|it|sl|cc|sc|b)\d", "Latin Modern Roman"),   # DC/EC: T1 Computer Modern
    "palatino": (r"Palatino|Palladio|P052|Pagella|Book ?Antiqua", "P052"),
    "century": (r"Century|Schlbk|C059|Schoolbook", "C059"),
    "times": (r"", "Nimbus Roman"),     # everything else: the commonest journal face
}
BOLD = re.compile(r"Bold|Bd\b|Black|Heavy|Semibold|SemiBold|Demi|(?i:CMBX|CMB\d|SFBX|^(dc|ec)(bx|b)\d)|"
                  r"\.B$|\.BI$|-B$|-BI$")
ITALIC = re.compile(r"Italic|Ital|Oblique|It$|-It|It\d|Slant|Kursiv|(?i:CMTI|CMSL|SFTI|SFSL|^(dc|ec)(ti|it|sl)\d)|"
                    r"\.I$|\.BI$|-I$|-BI$")


def bare(name):
    """The name without a subset prefix (ABCDEF+Times-Roman)."""
    return name.split("+", 1)[-1]


def math(name):
    return bool(MATH_FONT.search(bare(name)))


def family(name):
    """The family key for a font name, None for maths fonts."""
    if math(name):
        return None
    n = bare(name)
    return next(k for k, (pattern, _) in FAMILIES.items() if not pattern or re.search(pattern, n, re.I))


MATHS = {"times": "txfonts", "palatino": "pxfonts"}     # maths fonts like the text's; others keep Computer Modern
MATHS_LOOKS = (("lm-roman", re.compile(r"CMMI|CMSY|CMEX|CMBSY|LMMath", re.I)),           # the paper's own maths fonts
               ("times", re.compile(r"txmi|txsy|txex|rtxmi|rtxsy|ntx|MTMI|MTSY|MTEX|^Symbol|STIX", re.I)),
               ("palatino", re.compile(r"pxmi|pxsy|zplm|pplmi", re.I)))


def maths_family(fonts_used, text_family):
    """The family whose maths a page's maths should look like: that of most letters in maths fonts that say
    (Computer Modern's CMMI, Times-like txfonts, MathTime and Symbol, Palatino-like pxfonts), else the
    page's text family's. fonts_used: [(font name, letters)]. A Times paper may set its maths in Computer
    Modern (pdfTeX with times.sty), so the text family alone would misjudge it."""
    looks = []
    for name, n in fonts_used:
        key = next((k for k, pat in MATHS_LOOKS if pat.search(bare(name))), None)
        if key and math(name):
            looks.append((key, n))
    return commonest(looks) if looks else text_family


def maths_package(family):
    r"""The \usepackage line that sets the maths like the family's (maths_family): Times-like maths for a Times
    paper, "" for Computer Modern. Loaded before fontspec, whose \setmainfont then sets the text."""
    return rf"\usepackage{{{MATHS[family]}}}" if family in MATHS else ""


def page_fonts(pg):
    """[(font name, letters)] of a page's words (none for a page without a text layer)."""
    return [(w.font.name, len(w.text)) for b in getattr(pg, "blocks", ()) for line in b.lines for w in line.words
            if w.font is not None]


def commonest(families):
    """The family of most letters: families is [(family, letters)]."""
    count = {}
    for f, n in families:
        count[f] = count.get(f, 0) + n
    return max(count, key=count.get, default="times")


MATH_ITALIC = re.compile(r"Italic|CMMI|LMMathItalic|txmi|pxmi|rtxmi|MTMI|Euclid.*Italic", re.I)


def style(name):
    """(bold, italic) for a font name. A maths italic font is italic: the text layer often gives its letters
    as plain ASCII (r, not U+1D45F), which would otherwise come out upright."""
    n = bare(name)
    if math(name):
        return False, bool(MATH_ITALIC.search(n))
    return bool(BOLD.search(n)), bool(ITALIC.search(n))
