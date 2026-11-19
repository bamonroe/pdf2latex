"""Each font's code-to-glyph-name map on a PDF page, from what the PDF says: the font's /Differences, or
failing that the encoding in its embedded Type 1 program's clear-text part (TeX's fonts carry one)."""
import logging
import re

import pypdf

logging.getLogger("pypdf").setLevel(logging.ERROR)     # damaged xref tables are common and harmless here

DUP = re.compile(rb"dup (\d+) ?/([^\s/]+) put")


def differences(enc):
    out, code = {}, 0
    for item in enc.get("/Differences", []):
        if isinstance(item, int):
            code = item
        else:
            out[code] = str(item).lstrip("/")
            code += 1
    return out


def program(font):
    """Code to glyph name from an embedded Type 1 font's clear-text /Encoding, if it has one."""
    desc = font.get("/FontDescriptor")
    desc = desc.get_object() if desc is not None else None
    stream = desc.get("/FontFile") if desc else None
    if stream is None:
        return {}
    stream = stream.get_object()
    data = stream.get_data()[:int(stream.get("/Length1", 0)) or None]
    return {int(c): n.decode("latin-1") for c, n in DUP.findall(data)}


def glyph_names(font):
    """{code: glyph name} for one font object."""
    enc = font.get("/Encoding")
    enc = enc.get_object() if hasattr(enc, "get_object") else enc
    names = program(font)
    if isinstance(enc, dict):
        names.update(differences(enc))
    return names


def text_ops(pdf, page):
    """[(base font name, x, y from the top, text)] for each piece of text the page draws (x and y where the
    drawing starts, in points; the text as pypdf decodes it, unnamed codes as they are), from the
    PDF's own drawing commands: the only place a glyph's font survives when poppler drops the glyph."""
    reader = pypdf.PdfReader(str(pdf))
    pg = reader.pages[page - 1]
    box = pg.cropbox
    top, left = float(box.top), float(box.left)
    out = []

    def visit(text, cm, tm, font, size):
        if font is None or not text:
            return
        x = tm[4] * cm[0] + tm[5] * cm[2] + cm[4]
        y = tm[4] * cm[1] + tm[5] * cm[3] + cm[5]
        out.append((str(font.get("/BaseFont", "")).lstrip("/"), x - left, top - y, text))

    try:
        pg.extract_text(visitor_text=visit)
    except Exception:
        return []
    return out


UNICODE_MAPPED = ""      # key of the set of fonts with their own ToUnicode map


def page_fonts(pdf, page):
    """{base font name (subset prefix and all): {code: glyph name}} for a page's fonts, including those its
    form XObjects use; under UNICODE_MAPPED, the set of those with a ToUnicode map (poppler's text for them
    is the PDF's own, not a guess)."""
    reader = pypdf.PdfReader(str(pdf))
    out = {}

    def walk(resources, depth=0):
        if resources is None or depth > 3:
            return
        resources = resources.get_object()
        for ref in (resources.get("/Font") or {}).values():
            font = ref.get_object()
            name = str(font.get("/BaseFont", "")).lstrip("/")
            if name and name not in out:
                try:
                    out[name] = glyph_names(font)
                except Exception:
                    out[name] = {}
                if "/ToUnicode" in font:
                    unicode_mapped.add(name)
        for ref in (resources.get("/XObject") or {}).values():
            x = ref.get_object()
            if x.get("/Subtype") == "/Form":
                walk(x.get("/Resources"), depth + 1)

    unicode_mapped = set()
    walk(reader.pages[page - 1].get("/Resources"))
    out[UNICODE_MAPPED] = unicode_mapped
    return out
