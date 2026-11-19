"""Letters in maths alphabet fonts as the alphabets' own Unicode letters.

A letter set in a Fraktur font (EUFM, EUFB) is 𝔉, not F; in a blackboard font (MSBM), ℝ; a capital in
TeX's symbol font (CMSY, CMBSY) or RSFS is script, ℳ. PDFs' Unicode maps often give such letters as the
plain letter, losing the distinction; a letter in one of these fonts is never a plain letter, so it is
mapped whatever the map says.
"""
import re
import unicodedata

FONTS = ((r"EUF[MB]|eufm|eufb|Fraktur", "FRAKTUR"), (r"MSBM|msbm|DoubleStruck|BBold|bbold|dsrom", "DOUBLE-STRUCK"),
         (r"RSFS|rsfs|CMBSY|CMSY|cmsy|cmbsy", "SCRIPT"))
UPPER_ONLY = {"SCRIPT": r"CMSY|cmsy|CMBSY|cmbsy", "DOUBLE-STRUCK": r"MSBM|msbm"}   # their lower case is other symbols


def alphabet(font_name):
    """The maths alphabet a font sets its letters in, or None."""
    bare = (font_name or "").split("+", 1)[-1]
    return next((name for pattern, name in FONTS if re.search(pattern, bare)), None)


def letter(c, style, upper_only=False):
    """c as a letter of the style's alphabet (Unicode's maths letter, or its older letterlike symbol)."""
    if not ("A" <= c <= "Z" or (not upper_only and "a" <= c <= "z")):
        return c
    case = "CAPITAL" if c.isupper() else "SMALL"
    for name in (f"MATHEMATICAL {style} {case} {c.upper()}", f"{style} {case} {c.upper()}",
                 f"BLACK-LETTER {case} {c.upper()}" if style == "FRAKTUR" else ""):
        try:
            return unicodedata.lookup(name) if name else c
        except KeyError:
            continue
    return c


def convert(text, font_name):
    style = alphabet(font_name)
    if not style:
        return text
    upper_only = bool(re.search(UPPER_ONLY.get(style, "$^"), (font_name or "").split("+", 1)[-1]))
    return "".join(letter(c, style, upper_only) for c in text)
