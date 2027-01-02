r"""A reflowed document's LaTeX scored against a reference's LaTeX, text and maths apart.

The words score (layoutbench.textscore against the scan's own OCR layer) cannot score maths: the OCR layer
garbles it ('m 5 500'), so a correct $m = 500$ loses. Here both sides are LaTeX: the reference is the teacher's
reading of the pages (PaddleOCR-VL's blocks in its reading order, running heads, page numbers and margin text
left out as reflow leaves them out), and each side is split into text words and maths tokens. Maths is made
canonical where the grammar can say it (equations.papers.inline) and then normalised (NOISE: braces, \left and
\right, font and spacing commands go), so two ways of writing the same formula score alike.

score() gives, for text words, maths tokens and both in order, the share of the reference's recovered in order,
and the share of ours that is not in the reference (extra).
"""
import json
import re
from difflib import SequenceMatcher

from equations.papers import inline as canonical

KEPT = ("doc_title", "abstract", "paragraph_title", "text", "display_formula", "reference_content",
        "figure_title", "footnote", "algorithm")
QUERY = """SELECT r.page, r.label, r.extra FROM regions r JOIN runs u ON u.id = r.run_id
           WHERE u.stage = 'layout:paddle-vl' AND r.document_id = ? ORDER BY r.page, r.id"""
MATHS = re.compile(r"\$\$(.+?)\$\$|\\\[(.+?)\\\]|\\\((.+?)\\\)|\$(.+?)\$"
                   r"|\\begin\{(equation|align|gather|multline|eqnarray)\*?\}(.+?)\\end\{\5\*?\}", re.S)
TOKEN = re.compile(r"\\[A-Za-z]+|\\.|[A-Za-z]|\d|[^\s{}]")
NOISE = {r"\left", r"\right", r"\bigl", r"\bigr", r"\Bigl", r"\Bigr", r"\biggl", r"\biggr", r"\Biggl", r"\Biggr",
         r"\big", r"\Big", r"\bigg", r"\Bigg", r"\mathrm", r"\operatorname", r"\mathbf", r"\boldsymbol", r"\bm",
         r"\mathit", r"\mathsf", r"\text", r"\textrm", r"\rm", r"\bf", r"\it", r"\displaystyle", r"\textstyle",
         r"\,", r"\;", r"\:", r"\!", r"\quad", r"\qquad", r"\ ", "~", r"\nonumber", r"\notag", "&", r"\\"}
TAG = re.compile(r"\\(tag|label)\*?\s*\{[^{}]*\}")
UNREAD = re.compile(r"\\unread\{[^{}]*\}\{[^{}]*\}")      # a formula set as a picture (typeset.rescue)
FLOATS = re.compile(r"\\begin\{(figure|table)\*?\}.*?\\end\{\1\*?\}", re.S)
COMMAND = re.compile(r"\\[A-Za-z]+\*?(\[[^\]]*\])?")
RAISED = re.compile(r"\\textsuperscript\{([^{}$]*)\}|\\fn(?:text)?\{([^{}$]*)\}(?=\{)")     # a footnote's mark
WORD = re.compile(r"[A-Za-z]+|\d+")

PRICE = re.compile(r"(?<![\\$])\$(?=\d[\d,]*(?:\.\d+)?(?:[,;:)]|\.?(?:\s|$)))(?!\d+\s*\$)")    # the teacher's "$0.50", a sum of money


def reference(con, doc, pages):
    """The teacher's reading of the pages as one LaTeX text, its kept blocks in its reading order."""
    out = []
    for page, label, extra in con.execute(QUERY, (doc,)):
        if page in pages and label in KEPT:
            text = json.loads(extra or "{}").get("content") or ""
            text = text if label == "display_formula" else PRICE.sub(r"\\$", text)
            out.append(f"$${text.strip().strip('$')}$$" if label == "display_formula" else text)
    return "\n\n".join(out)


def body(tex):
    """A LaTeX document's body: between \\begin{document} and \\end{document}, floats (cuts of the original)
    left out."""
    start, end = tex.find(r"\begin{document}"), tex.rfind(r"\end{document}")
    tex = tex[start + len(r"\begin{document}") if start >= 0 else 0: end if end >= 0 else len(tex)]
    return UNREAD.sub(" ", FLOATS.sub(" ", tex))


def maths_tokens(source):
    """A formula's normalised tokens: canonical where the grammar can say it, braces, sizes, fonts and spacing
    left out."""
    source = TAG.sub(" ", source)
    source = canonical(source) or source
    return [t for t in TOKEN.findall(source) if t not in NOISE]


def text_words(text):
    """Text's words, lower case, LaTeX commands left out (their arguments' words kept)."""
    return [w.lower() for w in WORD.findall(COMMAND.sub(" ", text.replace(r"\%", " ").replace(r"\&", " ")))]


def tokens(tex):
    """[(is maths, token)] of a LaTeX text, in order (an escaped \\$ is a dollar sign, not a delimiter).
    A raised mark is maths, as the teacher writes one ("$^{8}$")."""
    tex = RAISED.sub(lambda m: f"$^{{{m.group(1) or m.group(2) or ''}}}$", tex.replace(r"\$", " "))
    out, at = [], 0
    for m in MATHS.finditer(tex):
        out += [(False, w) for w in text_words(tex[at:m.start()])]
        source = next(g for g in (m.group(1), m.group(2), m.group(3), m.group(4), m.group(6)) if g is not None)
        out += [(True, t) for t in maths_tokens(source)]
        at = m.end()
    return out + [(False, w) for w in text_words(tex[at:])]


def matched(a, b):
    return sum(x.size for x in SequenceMatcher(None, a, b, autojunk=False).get_matching_blocks())


def recall(ref, got):
    """(share of ref recovered in order, share of got not in ref)."""
    m = matched(ref, got)
    return round(m / max(len(ref), 1), 3), round(1 - m / max(len(got), 1), 3)


def score(ref_tex, our_tex):
    """{"text", "maths", "all": (recall, extra), "tokens": (reference's text words, its maths tokens)}."""
    ref, got = tokens(ref_tex), tokens(our_tex)
    part = lambda seq, maths: [t for is_maths, t in seq if is_maths == maths]
    return {"text": recall(part(ref, False), part(got, False)),
            "maths": recall(part(ref, True), part(got, True)),
            "all": recall([t for _, t in ref], [t for _, t in got]),
            "tokens": (len(part(ref, False)), len(part(ref, True)))}
