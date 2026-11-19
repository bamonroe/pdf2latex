"""Rules that turn per-page PDF signals into a page kind (scripts/page-kind.py)."""
import importlib.util
from pathlib import Path

spec = importlib.util.spec_from_file_location("page_kind", Path(__file__).parents[1] / "scripts/page-kind.py")
pk = importlib.util.module_from_spec(spec)
spec.loader.exec_module(pk)


def test_page_without_full_page_image_is_digital_or_empty():
    assert pk.kind(0.0, 300, None) == "digital"
    assert pk.kind(0.3, 300, None) == "digital"  # a raster figure on a born-digital page
    assert pk.kind(0.0, 0, None) == "no-text"


def test_full_page_image_is_a_scan_unless_its_text_is_visible():
    assert pk.kind(0.95, 0, None) == "scan"
    assert pk.kind(0.95, 400, 0.02) == "scan-ocr"  # hidden OCR layer
    assert pk.kind(0.95, 400, None) == "scan-ocr"  # render comparison unavailable
    assert pk.kind(0.95, 400, 0.95) == "digital-over-image"


def pages(*kinds):
    return {"pages": [{"kind": k} for k in kinds]}


def test_document_kind_allows_one_digital_cover_page():
    assert pk.doc_kind(pages("digital", "digital")) == "digital"
    assert pk.doc_kind(pages("digital", "scan-ocr", "scan-ocr", "scan")) == "scanned"
    assert pk.doc_kind(pages("digital", "scan-ocr", "digital", "digital")) == "mixed"
    assert pk.doc_kind({"error": "x"}) == "error"
