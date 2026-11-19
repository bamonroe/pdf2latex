"""Replacing the characters a page's text layer left without Unicode with what their glyphs are.

A character is unnamed when it is a control character (the raw code: poppler found no Unicode for the
glyph's name), private use (U+F000 + code, from symbolic fonts), or U+FFFD. Its glyph is found by the font
of its word and its code: the glyph name the PDF gives (glyphs.pdffonts), else the font's fixed encoding
(glyphs.encodings); the name gives the Unicode (glyphs.names). Elsevier's mis-mapped maths font letters
(ð Þ þ ¼ for ( ) + =) are a separate case, left to linedata's unmapped flag.
"""
import unicodedata

from glyphs import encodings, names


def unnamed(c):
    return c == "�" or unicodedata.category(c) in ("Cc", "Co")


def code(c):
    o = ord(c)
    return o - 0xF000 if 0xF000 <= o <= 0xF0FF else o


def lookup(font_names, font_name):
    """The {code: glyph name} map for a font as pdftohtml names it (it may drop or keep the subset prefix)."""
    if font_name and font_name in font_names and isinstance(font_names[font_name], dict):
        return font_names[font_name]
    bare = (font_name or "").split("+", 1)[-1]
    return next((v for k, v in font_names.items() if k and k.split("+", 1)[-1] == bare), {})


def mapped(font_names, font_name):
    """Whether the font has its own ToUnicode map."""
    bare = font_name.split("+", 1)[-1]
    return any(k.split("+", 1)[-1] == bare for k in font_names.get("", ()))


def char(c, font_name, font_names):
    """What an unnamed character is in the given font, or None if it cannot be told."""
    n = code(c)
    if 0 <= n < 256:
        name = lookup(font_names, font_name).get(n)
        got = names.unicode(name, names.tex_font(font_name)) if name else None
        if got:
            return got
        table = encodings.fixed(font_name)
        if table and n in table:
            return table[n]
        if 0xF020 <= ord(c) <= 0xF0FF and not table:   # a symbolic-flagged text font: the code is the letter
            return bytes([n]).decode("cp1252", errors="ignore") or None   # in the Windows/TeX 8r layout
    return None


def text(s, font_name, font_names):
    """s with its unnamed characters named where they can be; (new text, named, still unnamed)."""
    out, fixed, left = [], 0, 0
    for c in s:
        if unnamed(c):
            got = char(c, font_name, font_names) if font_name else None
            if got:
                out.append(got)
                fixed += 1
                continue
            left += 1
        out.append(c)
    return "".join(out), fixed, left


def misread(c, font_name, font_names):
    """What c really is when poppler wrote a maths font's glyph as its bare code: c's code names a glyph in
    the font (by the PDF's names or its fixed encoding) that is something else, as TeX's symbol font's
    double bar at the code of "k". None when c is right, or the font is not a maths font."""
    from typeset.fonts import math
    if ord(c) >= 256 or not math(font_name) or mapped(font_names, font_name):
        return None
    glyphs = lookup(font_names, font_name)
    tex = names.tex_font(font_name)
    table = {code: names.unicode(n, tex) for code, n in glyphs.items()} if glyphs else encodings.fixed(font_name) or {}
    if c in table.values():          # a character the font has: poppler named it rightly
        return None
    got = table.get(ord(c))
    return got if got and got != c else None
