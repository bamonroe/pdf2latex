r"""The held-out test of scanned lines with inline maths: its lines, and readers compared on them line by line.

The lines are cut from held papers (linedata.held) by scripts/inline-lines.py. A maths line's target is the
teacher's reading where the judge passed it, or else a fixer's correction the judge passed, so that lines the
teacher misread, the hard ones, stay in the test.

Two readers are compared on the same lines, and the difference's 95% interval comes from resampling papers, not
lines: lines of one paper share its type and notation, so they are not separate evidence.
"""
import random
import re

from common.metrics import distance
from eqreader.vocab import tokenize
from linedata.inline import as_latex

DRAWS = 2000
DRESS = re.compile(r"[\s{}]|\\(?:(?:text|mathrm|quad|qquad)(?![A-Za-z])|[,;:])")


def items(rows, passed, fixed, points):
    """The test's lines from the cut ones: [{id, document, crop, points, latex, maths, fixed}]. passed holds the ids
    the judge passed, fixed {id: corrected reading} those it passed corrected; points gives a crop's font size."""
    out = []
    for r in rows:
        mended = r["maths"] and r["id"] not in passed
        reading = fixed.get(r["id"]) if mended else r["target"]
        latex = as_latex(reading) if reading else None
        if latex:
            out.append({"id": r["id"], "document": int(r["id"].split("-")[0]), "crop": r["crop"],
                        "points": points(r["crop"]), "latex": latex, "maths": r["maths"], "fixed": mended})
    return out


def maths(tokens):
    """The tokens outside \\text { ... }: a line's maths and the punctuation set with it."""
    out, inside = [], False
    for k, t in enumerate(tokens):
        if t == "\\text":
            inside = True
        elif inside:
            inside = t != "}"
        else:
            out.append(t)
    return out


def characters(latex):
    """A reading's characters, whichever of them are maths and whatever the spacing."""
    return DRESS.sub("", latex)


def marks(item, reading):
    """One line's counts under a reading: whole line exact, its maths exact, its characters right whichever are
    maths (the teacher leaves many a lone x as text, so a reader is not wrong to set it), token errors and tokens."""
    ref, got = tokenize(item["latex"]), tokenize(reading)
    return {"exact": ref == got, "maths": maths(ref) == maths(got),
            "same": characters(item["latex"]) == characters(reading), "errors": distance(ref, got), "tokens": len(ref)}


def summary(got):
    n = max(len(got), 1)
    return {"lines": len(got), "exact": sum(m["exact"] for m in got) / n, "maths": sum(m["maths"] for m in got) / n,
            "same": sum(m["same"] for m in got) / n,
            "ter": sum(m["errors"] for m in got) / max(sum(m["tokens"] for m in got), 1)}


def interval(items, a, b, key, draws=DRAWS, seed=0):
    """The 95% interval of b's summary[key] less a's, papers resampled."""
    papers = {}
    for i, x, y in zip(items, a, b):
        papers.setdefault(i["document"], []).append((x, y))
    names, rng, out = sorted(papers), random.Random(seed), []
    for _ in range(draws):
        pairs = [p for d in rng.choices(names, k=len(names)) for p in papers[d]]
        out.append(summary([y for _, y in pairs])[key] - summary([x for x, _ in pairs])[key])
    out.sort()
    return out[int(0.025 * draws)], out[int(0.975 * draws) - 1]
