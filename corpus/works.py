"""Group documents that are versions of one paper (working paper, published version, other scans) into works.

Evidence, strongest first:
  doi    the same DOI in two documents' XMP metadata
  title  the same normalised file-name title, when the titles are long or the authors share a surname
  text   the same DOI printed on the first pages, and for an untitled document only when just two carry it
  title-similar / part
         a shared author surname and nearly the same title, or one title extending the other (appendices,
         excerpts, annotated copies)
A DOI joins two titled documents only if their titles are similar, and joins an untitled one only if
the titled documents carrying it all agree: articles of one 2014 special issue all carry the issue's
DOI, and an issue cover page can carry a neighbour's.
Metadata titles are not used: many are tool names ("ACDSee print job", "Microsoft Word - ...").
Every document belongs to exactly one work; a work's id is its lowest document id, so ids stay put as
long as that document stays.
"""
import re
import unicodedata
from collections import defaultdict
from itertools import combinations

LONG_TITLE = 30     # characters of normalised title that are distinctive on their own
SIMILAR = 0.6       # word-set Jaccard for titles that confirm a DOI
NEAR = 0.85         # word-set Jaccard for titles of the same authors that match without a DOI
MIN_PART = 20       # characters of a title that another title must extend to count as a part of it
COMPANION = {"appendix", "appendices", "supplement", "supplementary", "online", "table", "tables", "chapter",
             "page", "pages", "gwh", "notes", "slides"}  # words naming a part, not a follow-up paper
DROP = re.compile(r"\b(annotated|draft|preprint|working paper|wp)\b")


def norm_title(title):
    if not title:
        return None
    t = unicodedata.normalize("NFKD", title).encode("ascii", "ignore").decode().lower()
    t = DROP.sub(" ", t)
    t = " ".join(re.sub(r"[^a-z0-9]+", " ", t).split())
    return t or None


def surnames(authors):
    from corpus.names import split_authors
    out = set()
    for a in split_authors(authors):
        a = unicodedata.normalize("NFKD", a).encode("ascii", "ignore").decode().lower()
        words = [w for w in re.findall(r"[a-z]+", a) if w not in ("et", "al")]
        if words:
            out.add(words[-1])
    return out


def similar(a, b):
    return jaccard(a, b) >= SIMILAR


class Groups:
    """Union-find over document ids, remembering the first reason each document joined its group."""

    def __init__(self, ids):
        self.parent = {i: i for i in ids}
        self.reason = {}

    def find(self, i):
        while self.parent[i] != i:
            self.parent[i] = self.parent[self.parent[i]]
            i = self.parent[i]
        return i

    def join(self, a, b, reason):
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            lo, hi = sorted((ra, rb))
            self.parent[hi] = lo
            self.reason.setdefault(a, reason)
            self.reason.setdefault(b, reason)


def documents(con):
    """{id: {title, authors, xmp_doi, text_doi}} with titles and authors from file names only."""
    docs = {r["id"]: {"title": None, "authors": set(), "xmp_doi": None, "text_doi": None}
            for r in con.execute("SELECT id FROM documents")}
    for r in con.execute("SELECT document_id, name_title, name_authors FROM files WHERE missing = 0 ORDER BY path"):
        d = docs[r["document_id"]]
        d["title"] = d["title"] or norm_title(r["name_title"])
        d["authors"] |= surnames(r["name_authors"])
    for r in con.execute("SELECT document_id, source, value FROM metadata WHERE key = 'doi'"):
        docs[r["document_id"]][f"{'xmp' if r['source'] == 'xmp' else 'text'}_doi"] = r["value"].lower()
    return docs


def link(docs):
    """Groups joined by the rules in the module docstring."""
    g = Groups(docs)
    by = defaultdict(list)
    for i, d in docs.items():
        if d["xmp_doi"]:
            by["doi", d["xmp_doi"]].append(i)
        if d["title"]:
            by["title", d["title"]].append(i)
        if d["text_doi"]:
            by["text", d["text_doi"]].append(i)
    for (kind, _), ids in sorted(by.items()):
        titles = [docs[i]["title"] for i in ids if docs[i]["title"]]
        ambiguous = any(not similar(x, y) for x, y in combinations(titles, 2))  # e.g. an issue-wide DOI
        for a, b in combinations(ids, 2):
            da, db_ = docs[a], docs[b]
            titled = da["title"] and db_["title"]
            if kind == "title":
                if len(da["title"]) >= LONG_TITLE or da["authors"] & db_["authors"]:
                    g.join(a, b, "title")
            elif titled and similar(da["title"], db_["title"]):
                g.join(a, b, "doi" if kind == "doi" else "text-doi")
            elif not titled and not ambiguous and (kind == "doi" or len(ids) == 2):
                g.join(a, b, "doi" if kind == "doi" else "text-doi")
    fuzzy(docs, g)
    return g


def fuzzy(docs, g):
    """Join documents sharing an author surname whose titles nearly match ("title-similar") or where one
    title extends the other with a word from COMPANION ("part": appendices, excerpts such as "- CRRA TABLE")."""
    by_author = defaultdict(set)
    for i, d in docs.items():
        if d["title"]:
            for name in d["authors"]:
                by_author[name].add(i)
    for ids in by_author.values():
        for a, b in combinations(sorted(ids), 2):
            ta, tb = spelling(docs[a]["title"]), spelling(docs[b]["title"])
            short, long_ = sorted((ta, tb), key=len)
            if len(short) >= MIN_PART and long_.startswith(short + " ") and COMPANION & set(long_.split()):
                g.join(a, b, "part")
            elif jaccard(ta, tb) >= NEAR:
                g.join(a, b, "title-similar")


def spelling(title):
    """Fold British -our/-ise spellings and drop articles, so 'Behaviour' matches 'Behavior'."""
    words = [re.sub(r"is(e|ed|ing|ation)$", r"iz\1", w).replace("our", "or") for w in title.split()]
    return " ".join(w for w in words if w not in ("a", "an", "the"))


def jaccard(a, b):
    a, b = set(a.split()), set(b.split())
    return len(a & b) / len(a | b) if a and b else 0.0


def build(con):
    """Rebuild works and work_members from the current documents; returns (works, documents in shared works)."""
    docs = documents(con)
    g = link(docs)
    members = defaultdict(list)
    for i in docs:
        members[g.find(i)].append(i)
    summary = {r["id"]: r for r in con.execute("SELECT * FROM document_summary")}
    with con:
        con.execute("DELETE FROM work_members")
        con.execute("DELETE FROM works")
        for wid, ids in sorted(members.items()):
            con.execute("INSERT INTO works (id, title, authors, year, doi, documents) VALUES (?, ?, ?, ?, ?, ?)",
                        (wid, *headline([summary[i] for i in ids]), len(ids)))
            con.executemany("INSERT INTO work_members (document_id, work_id, reason) VALUES (?, ?, ?)",
                            [(i, wid, g.reason.get(i) if len(ids) > 1 else None) for i in ids])
    return len(members), sum(len(ids) for ids in members.values() if len(ids) > 1)


def headline(rows):
    """(title, authors, year, doi) for a work: the latest version's title, the longest author list,
    the earliest year (when the paper first appeared) and any XMP-or-text DOI."""
    dated = sorted(rows, key=lambda r: (r["year"] or 0, r["id"]))
    title = next((r["title"] for r in reversed(dated) if r["title"]), None)
    authors = max((r["authors"] for r in rows if r["authors"]), key=len, default=None)
    year = min((r["year"] for r in rows if r["year"]), default=None)
    doi = next((r["doi"] for r in reversed(dated) if r["doi"]), None)
    return title, authors, year, doi
