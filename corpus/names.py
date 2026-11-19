"""Read year, authors and title from the library's file names: "[WP - ]YEAR - Authors = Title[ (note)].pdf"."""
import re

PATTERN = re.compile(r"^(?:(?P<prefix>WP) - )?(?P<year>1[5-9]\d\d|20\d\d) - (?P<authors>.+?) = (?P<title>.+)$")
NOTE = re.compile(r"\s*\((?P<note>[^()]*(?:conflicted copy|Case Conflict|copy)[^()]*|\d+)\)$", re.IGNORECASE)


def parse(filename):
    """{year, authors, title, note} for a matching name; {} for anything else."""
    stem = re.sub(r"\.pdf$", "", filename, flags=re.IGNORECASE).strip()
    notes = []
    while (m := NOTE.search(stem)):
        notes.insert(0, m.group("note"))
        stem = stem[:m.start()].rstrip()
    m = PATTERN.match(stem)
    if not m:
        return {}
    if m.group("prefix"):
        notes.insert(0, m.group("prefix"))
    return {"year": int(m.group("year")), "authors": m.group("authors").strip(),
            "title": m.group("title").strip(), "note": "; ".join(notes) or None}


def split_authors(authors):
    """'Cox, Smith & Walker' -> ['Cox', 'Smith', 'Walker']; 'et al' is kept as written."""
    return [a.strip() for a in re.split(r",\s*|\s+&\s+|\s+and\s+", authors or "") if a.strip()]
