"""Scoring an equation reader on a test set. The test sets' labels are written as a person writes LaTeX, not
in the reader's canonical spelling, so both are compared as loose tokens: commands and characters, with
braces, spaces, sizing commands and alignment marks (&: where a label lines up several lines is a choice
the image does not settle) left out and a few spellings of one symbol made one. The score is the
token edit distance over the label's length, and the share of equations read exactly (as loose tokens)."""
import re

from lineocr.metrics import distance

TOKEN = re.compile(r"\\(?:begin|end)\{[a-zA-Z*]+\}|\\[a-zA-Z]+|\\.|[^\s{}]")      # an environment is one token
DROPPED = {"\\left", "\\right", "\\big", "\\Big", "\\bigg", "\\Bigg", "\\bigl", "\\bigr", "\\Bigl", "\\Bigr",
           "\\displaystyle", "\\textstyle", "\\limits", "\\nolimits", "\\,", "\\;", "\\:", "\\!", "\\ ",
           "\\quad", "\\qquad", "&"}
SAME = {"\\le": "\\leq", "\\ge": "\\geq", "\\leqslant": "\\leq", "\\geqslant": "\\geq", "\\ne": "\\neq",
        "\\to": "\\rightarrow", "\\mid": "|", "\\vert": "|", "\\lbrace": "\\{", "\\rbrace": "\\}",
        "\\dots": "\\ldots", "\\dotsc": "\\ldots", "\\lvert": "|", "\\rvert": "|", "\\operatorname": "\\mathrm"}


def loose(latex):
    """A LaTeX string's tokens for comparison."""
    return [SAME.get(t, t) for t in TOKEN.findall(latex) if t not in DROPPED]


class Score:
    def __init__(self):
        self.tokens = self.errors = self.count = self.exact = 0

    def add(self, ref, got):
        a, b = loose(ref), loose(got)
        self.tokens += len(a)
        self.errors += distance(a, b)
        self.count += 1
        self.exact += a == b

    def summary(self):
        return {"equations": self.count, "ter": round(self.errors / max(self.tokens, 1), 4),
                "exact": round(self.exact / max(self.count, 1), 4)}
