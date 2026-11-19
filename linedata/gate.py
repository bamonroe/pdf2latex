"""Whether a page's text layer says what the page shows. Tesseract reads the clean render, and most of the
text layer's letter trigrams must appear in its reading. Counting trigrams ignores reading order, which
Tesseract and the text layer often disagree on (columns, tables, running heads) on sound pages. Pages
whose text was mapped to the wrong characters, hidden, or drawn over score near zero and are dropped
whole. The check is per page, not per line, so lines Tesseract misreads stay in: the model has to learn
more than Tesseract knows."""
import re
import subprocess
from collections import Counter
from io import BytesIO

MIN_RECALL = 0.8   # sound born-digital pages score 0.87 and up, tables and dense maths the lowest


def trigrams(text):
    s = "".join(re.findall(r"[a-z0-9]", text.lower()))
    return Counter(s[i:i + 3] for i in range(len(s) - 2))


def recall(ref, got):
    """Share of ref's letter-and-digit trigrams (with multiplicity) found in got."""
    r, g = trigrams(ref), trigrams(got)
    return sum((r & g).values()) / max(sum(r.values()), 1)


TIMEOUT = 300      # seconds; a page Tesseract cannot read in this long fails the check


def tesseract(img, timeout=TIMEOUT):
    """Tesseract's text for a PIL image; empty when it takes longer than timeout, so the page fails."""
    buf = BytesIO()
    img.save(buf, "PNG")
    try:
        r = subprocess.run(["tesseract", "-", "-", "--psm", "3"], input=buf.getvalue(), capture_output=True,
                           timeout=timeout)
    except subprocess.TimeoutExpired:
        return ""
    return r.stdout.decode(errors="replace")


def check(lines, img):
    """The recall over the plain-text lines kept so far (Tesseract cannot read maths, so maths lines would
    fail sound pages). 1.0 when there are none: a page of maths alone passes on its fonts' Unicode mapping."""
    ref = "\n".join(line.text for line in lines if not line.drop and not line.math)
    return recall(ref, tesseract(img)) if trigrams(ref) else 1.0
