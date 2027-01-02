"""Slips of the line recognizer put right in a scanned document's text, where the text itself shows what was meant.

- Brackets: a few born-digital papers it learned from draw "(" and ")" in a font poppler gives as "Ž" and ".", so
  it reads some of a scan's so: "Ž Isaac and Walker, 1988 . , and" is "(Isaac and Walker, 1988), and".
  In the same papers an italic v is "¨".
- Words cut at a line's end whose hyphen it missed: "pre dicted", when the document has "predicted" elsewhere and
  never "dicted" on its own.
- Section numbers: a heading's "V." between "III." and "V." is "IV.".
"""
import re
from collections import Counter

NUMBER = re.compile(r"\((\d+)\s*(?:\.|\s\))\s*(?=,)")                              # a volume's issue: 82(5 ., and 81(5 ),
PAIR = re.compile(r"(?<![\\$\w{-])([A-Za-z]{2,}) (?=([a-z]{2,})(?![\w}]))")         # two words, the second kept
WORD = re.compile(r"(?<![\\\w])[A-Za-z]+")
ROMAN = ["", "I", "II", "III", "IV", "V", "VI", "VII", "VIII", "IX", "X", "XI", "XII"]
HEADED = re.compile(r"([IVX]+)(?=\.\s)")


def brackets(text):
    """text with its misread brackets put right. A full stop closes a bracket only where the bracket was opened by
    a Ž or stands apart from the word before it ("1988 . ,"), and no ")" comes before the next "("."""
    text = NUMBER.sub(r"(\1)", text)
    out, at = "", 0
    for m in re.finditer(r"Ž(?![a-z])\s*|\(\s*", text):
        if m.start() < at:
            continue
        out += text[at:m.start()] + "("
        at = m.end()
        rest = re.match(r"[^()Ž]*", text[at:]).group(0)
        if text[at + len(rest):at + len(rest) + 1] == ")":
            continue
        stop = re.search(r"(?<=[\da-z])\s+\.|(?<=\d)\.(?=\s|,|$)|(?<=\d[a-z])\.(?=\s|,|$)" if m.group(0)[0] == "Ž"
                         else r"(?<=\d)\s+\.|(?<=\d[a-z])\s+\.", rest)
        if stop:
            out += rest[:stop.start()] + ")"
            at += stop.end()
            at += len(re.match(r"\s*(?=[,.;:])", text[at:]).group(0)) if re.match(r"\s*[,.;:]", text[at:]) else 0
    return (out + text[at:]).replace("¨", "v")


def rejoined(bodies):
    """bodies (the document's texts) with words cut in two made whole, where the document tells."""
    pairs = Counter((m.group(1).lower(), m.group(2)) for b in bodies for m in PAIR.finditer(b))
    seen = Counter(w.lower() for b in bodies for w in WORD.findall(b))
    def whole(m):
        first, last = m.group(1).lower(), m.group(2)
        return m.group(1) if seen[first + last] and seen[last] == pairs[first, last] else m.group(0)
    return [PAIR.sub(whole, b) for b in bodies]


def numbered(headings):
    """headings with a Roman section number that breaks the count, its neighbours agreeing on what it is, put
    right."""
    at = [(i, ROMAN.index(m.group(1))) for i, h in enumerate(headings)
          if (m := HEADED.match(h)) and m.group(1) in ROMAN]
    out, values = list(headings), [n for _, n in at]
    for k in range(1, len(at) - 1):
        if values[k + 1] == values[k - 1] + 2 and values[k] != values[k - 1] + 1:
            values[k] = values[k - 1] + 1
            out[at[k][0]] = HEADED.sub(ROMAN[values[k]], out[at[k][0]], count=1)
    return out


def mend(items):
    """Put a scanned document's Items (reflow.Item) right, in place."""
    texts = [t for t in items if t.kind in ("para", "heading")]
    for t, body in zip(texts, rejoined([brackets(t.body) for t in texts])):
        t.body = body
    heads = [t for t in texts if t.kind == "heading"]
    for t, body in zip(heads, numbered([t.body for t in heads])):
        t.body = body
