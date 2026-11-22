"""A paper's LaTeX (RedPajama's arXiv text) as what a page of it shows: headings, prose and display equations,
in order, each in a form our own page template sets without the paper's packages or macros.

Prose keeps its words and the inline maths the equation tree can say (as canonical LaTeX); citations,
references, labels, footnotes and floats are left out, other commands give way to their arguments. A display
is its canonical LaTeX whole, however many lines it has (several lines as one aligned environment), or is
left out when the tree cannot say every line; nothing caps its length but MAX_TOKENS, which only keeps
out the rare display longer than any crop is worth reading.
"""
import re

from equations import arxiv
from equations.latex import latex, tokens
from equations.parse import Unsupported, parse

MAX_TOKENS = 1500
DROPPED = re.compile(r"\\(?:cite[a-z]*|ref|eqref|label|footnote|thanks|url|href|bibitem|vspace|hspace)\*?"
                     r"(?:\[[^\]]*\])?\{[^{}]*\}")
FLOATS = re.compile(r"\\begin\{(figure|table|tabular|thebibliography|algorithm|verbatim|lstlisting|tikzpicture)"
                    r"(\*?)\}.*?\\end\{\1\2\}", re.S)
HEADING = re.compile(r"\\(section|subsection|subsubsection|paragraph)\*?\{([^{}]*)\}")
INLINE = re.compile(r"(?<!\\)\$([^$]{1,200}?)(?<!\\)\$|\\\((.{1,200}?)\\\)", re.S)
COMMAND = re.compile(r"\\[a-zA-Z]+\*?(?:\[[^\]]*\])?")
SPECIAL = re.compile(r"[#%&_^~{}\\$<>|]")


def display(env, body):
    """A display's canonical LaTeX (several lines as one aligned environment), or None."""
    cells = arxiv.rows(body, env)
    if not cells:
        return None
    return canonical(arxiv.whole(cells) if len(cells) > 1 else " ".join(c for c in cells[0] if c))


def canonical(source, least=arxiv.MIN_TOKENS, most=MAX_TOKENS):
    """The canonical LaTeX of a display's source, or None when the tree cannot say it or its length is out
    of bounds."""
    try:
        tree = arxiv.trimmed(parse(source))
        n = len(tokens(tree))
    except (Unsupported, ValueError, KeyError, IndexError, RecursionError):
        return None
    return latex(tree) if least <= n <= most else None


def inline(source):
    """Inline maths as canonical LaTeX, or None when the tree cannot say it."""
    return canonical(source, 1, 200)


def prose(text):
    """A stretch of a paper between displays as plain text with inline maths in $...$ (canonical): headings
    become ("heading", title) items, the rest ("text", paragraph) items, paragraphs split at blank lines."""
    text = FLOATS.sub(" ", arxiv.COMMENT.sub("", text))
    text = DROPPED.sub("", text)
    out, at = [], 0
    for m in HEADING.finditer(text):
        out += paragraphs(text[at:m.start()])
        title = plain(m.group(2))
        if title:
            out.append(("heading", title))
        at = m.end()
    return out + paragraphs(text[at:])


def paragraphs(text):
    return [("text", p) for p in (words(chunk) for chunk in re.split(r"\n\s*\n", text)) if len(p) >= 20]


def words(text):
    """A paragraph's text with its inline maths kept where the tree can say it (left out where not)."""
    out, at = [], 0
    for m in INLINE.finditer(text):
        out.append(plain(text[at:m.start()]))
        canon = inline(m.group(1) if m.group(1) is not None else m.group(2))
        if canon:
            out.append(f"${canon}$")
        at = m.end()
    out.append(plain(text[at:]))
    return re.sub(r"\s+([.,;:)])", r"\1", re.sub(r"\s+", " ", " ".join(out))).strip()


def plain(text):
    """Text with LaTeX commands dropped (their braced arguments kept) and TeX's special characters removed."""
    text = re.sub(r"\\(?:begin|end)\{[^{}]*\}(?:\[[^\]]*\])?", " ", text.replace("~", " ").replace("\\\\", " "))
    text = COMMAND.sub(" ", text)
    return re.sub(r"\s+", " ", SPECIAL.sub("", text)).strip()


def content(text):
    """A paper as [("heading" | "text", str) | ("display", canonical LaTeX)], in order."""
    out, at = [], 0
    for m in arxiv.DISPLAY.finditer(text):
        out += prose(text[at:m.start()])
        env, body = (m.group(1), m.group(3)) if m.group(3) is not None else ("", m.group(4) or m.group(5) or "")
        canon = display(env, body)
        if canon:
            out.append(("display", canon))
        at = m.end()
    return out + prose(text[at:])
