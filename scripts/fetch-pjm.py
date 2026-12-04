#!/usr/bin/env python3
"""Fetch a sample of scanned Pacific Journal of Mathematics papers (1951-1996) into data/pjm/.

MSP serves the journal's back issues free; its robots.txt only lists sitemaps and it has no
terms forbidding downloads. Papers to 1996 are 600-dpi scans of the printed pages (from 1997
the PDFs are born-digital). The fetch is slow on purpose: one request every --delay seconds.
Non-commercial use only; the PDFs are never redistributed (see CLAUDE.md, Licensing).

    python3 scripts/fetch-pjm.py --per-year 4          # a pilot, 4 papers a year = 184
    python3 scripts/fetch-pjm.py --per-year 20 --seed 1
"""
import argparse
import random
import re
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SITEMAP = "https://msp.org/pjm/sitemap.xml"
AGENT = "pdf2latex-research/0.1 (non-commercial; slow polite fetch)"
ARTICLE = re.compile(r"https://msp\.org/pjm/(\d{4})/(\d+)-(\d+)/(p\d+)\.xhtml")


def get(url):
    req = urllib.request.Request(url, headers={"User-Agent": AGENT})
    with urllib.request.urlopen(req, timeout=120) as r:
        return r.read()


def articles(sitemap, first, last):
    """{year: [(volume, number, paper)]} for the scanned years."""
    out = {}
    for m in ARTICLE.finditer(sitemap):
        year, vol, num, paper = int(m[1]), m[2], m[3], m[4]
        if first <= year <= last:
            out.setdefault(year, []).append((vol, num, paper))
    return out


def pdf_url(year, vol, num, paper):
    return f"https://msp.org/pjm/{year}/{vol}-{num}/pjm-v{vol}-n{num}-{paper}-p.pdf"


def sample(found, per_year, seed):
    rng = random.Random(seed)
    for year in sorted(found):
        papers = sorted(found[year])
        for vol, num, paper in rng.sample(papers, min(per_year, len(papers))):
            yield year, vol, num, paper


def fetch(picks, out, delay):
    got = 0
    for year, vol, num, paper in picks:
        path = out / str(year) / f"pjm-v{vol}-n{num}-{paper}.pdf"
        if path.exists():
            continue
        try:
            data = get(pdf_url(year, vol, num, paper))
        except OSError as e:
            print(f"skip {path.name}: {e}", flush=True)
            time.sleep(delay)
            continue
        if data[:5] == b"%PDF-":
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data)
            got += 1
            print(f"{year} {path.name} {len(data) // 1024} KB", flush=True)
        time.sleep(delay)
    return got


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--per-year", type=int, default=4)
    ap.add_argument("--first", type=int, default=1951)
    ap.add_argument("--last", type=int, default=1996)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--delay", type=float, default=6.0, help="seconds between requests")
    ap.add_argument("--out", type=Path, default=ROOT / "data" / "pjm")
    a = ap.parse_args()
    found = articles(get(SITEMAP).decode(), a.first, a.last)
    picks = list(sample(found, a.per_year, a.seed))
    print(f"{sum(map(len, found.values()))} scanned papers listed; fetching {len(picks)}", flush=True)
    print(f"fetched {fetch(picks, a.out, a.delay)} new PDFs into {a.out}")


if __name__ == "__main__":
    sys.exit(main())
