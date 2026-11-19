"""Metadata a PDF carries about itself: its info dictionary, its XMP packet, and any DOI on its first pages."""
import re
import subprocess

from pypdf import PdfReader

INFO_KEYS = ("Title", "Author", "Subject", "Keywords", "Creator", "Producer", "CreationDate", "ModDate")
DOI = re.compile(r"\b(10\.\d{4,9}/[^\s\"'<>]+[^\s\"'<>.,;:)\]])", re.IGNORECASE)


def info(reader):
    meta = reader.metadata or {}
    out = {}
    for key in INFO_KEYS:
        value = meta.get(f"/{key}")
        if value not in (None, ""):
            out[key.lower()] = str(value).strip()
    return {k: v for k, v in out.items() if v}


def xmp(reader):
    try:
        x = reader.xmp_metadata
    except Exception:
        return {}
    if x is None:
        return {}
    out = {}
    for key, attr in (("title", "dc_title"), ("creator", "dc_creator"), ("identifier", "dc_identifier"),
                      ("description", "dc_description")):
        try:
            value = getattr(x, attr)
        except Exception:
            continue
        if isinstance(value, dict):
            value = value.get("x-default") or next(iter(value.values()), None)
        if isinstance(value, list):
            value = "; ".join(map(str, value))
        if value:
            out[key] = str(value).strip()
    doi = find_doi(" ".join(out.values()))
    if doi:
        out["doi"] = doi
    return out


def find_doi(text):
    m = DOI.search(text or "")
    return m.group(1).rstrip(".") if m else None


def text_doi(pdf, pages=2):
    """DOI printed on the first pages, if any (born-digital or OCR'd text)."""
    text = subprocess.run(["pdftotext", "-q", "-l", str(pages), str(pdf), "-"], capture_output=True,
                          timeout=120, check=False).stdout.decode("utf-8", "replace")
    return find_doi(text)


def read(pdf):
    """(page count, encrypted, {source: {key: value}}) for one PDF."""
    reader = PdfReader(pdf)
    encrypted = bool(reader.is_encrypted)
    if encrypted:
        reader.decrypt("")
    sources = {"pdfinfo": info(reader), "xmp": xmp(reader)}
    doi = text_doi(pdf)
    if doi:
        sources["text"] = {"doi": doi}
    return len(reader.pages), encrypted, {s: kv for s, kv in sources.items() if kv}
