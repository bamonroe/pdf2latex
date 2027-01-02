r"""A page as a LuaLaTeX document: the page's own size with no margins, and each paragraph a box whose
first baseline sits where the original's did, typeset by \fitpara.

\fitpara sets the paragraph at the original's size, width and line spacing and counts its lines
(\prevgraf). With more lines than the original, it narrows the letters a percent at a time (down to 85%),
then shrinks the font a percent at a time (FIT_TRIES steps in all). With fewer, it widens the letters a
percent at a time (up to 115%) until one more step would add a line. Letter width, not size, is fitted
first, so the lines keep the original's height and stay on its baselines (the line spacing is never
changed); a substitute font wider or narrower than the original is what it mostly corrects. Each call
logs "FIT <id> <steps> <lines> <target> <width per mille> <size>", which typeset.build reads back.
"""
import dataclasses
import unicodedata

from typeset import fonts, inline, mathcommands

FIT_TRIES = 60
SCALE = (0.6, 1.6)          # how far a read display may be scaled to the original's width (\eqdisplay)
STEP, SQUEEZE = 10, 150      # letter width steps and limit either way, in thousandths
SPECIAL = {"\\": r"\textbackslash{}", "{": r"\{", "}": r"\}", "$": r"\$", "&": r"\&", "#": r"\#", "%": r"\%",
           "_": r"\_", "^": r"\^{}", "~": r"\textasciitilde{}"}

PREAMBLE = r"""\RequirePackage{fix-cm}
\documentclass{article}
\usepackage[paperwidth=%(w).3fbp,paperheight=%(h).3fbp,margin=0pt]{geometry}
\usepackage{amsmath,amssymb,upgreek}
%(maths)s
\usepackage{luatex85}
\input glyphtounicode
\pdfgentounicode=1
\usepackage{fontspec}
\usepackage{xcolor,graphicx}
\usepackage{eso-pic}
\directlua{luaotfload.add_fallback("fallback", {"Latin Modern Math:mode=node;"})}
\setmainfont{Nimbus Roman}[RawFeature={fallback=fallback}]
%(families)s
\pagestyle{empty}
\setlength\parindent{0pt}
\setlength\parskip{0pt}
\tolerance=3000 \hbadness=10000 \hfuzz=0.5pt
\newsavebox\fitbox
\newsavebox\eqbox
\newcommand\eqdisplay[2]{%% width (bp) of the original's ink, display: scaled to it, centred on the point
  \sbox\eqbox{#2}%%
  \makebox(0,0){\scalebox{\fpeval{max(%(least)s, min(%(most)s, #1 / (\wd\eqbox * 72 / 72.27)))}}{\usebox\eqbox}}}
\newdimen\fitsize
\newcount\fittries
\newcount\fitextend
\newif\iffitgrowing
\newcommand\fitpara[7]{%% id, width, target lines, size, skip, shape, text
  \fitsize=#4\relax \fittries=0 \fitextend=1000 \fitgrowingfalse
  \def\fitwidth{#2}\def\fittarget{#3}\def\fitskip{#5}\def\fitshape{#6}\def\fittext{#7}%%
  \fitattempt
  \typeout{FIT #1 \the\fittries\space\fitlines\space #3 \the\fitextend\space\the\fitsize}%%
  \usebox\fitbox}
\def\fitset{%%
  \sbox\fitbox{\parbox[t]{\fitwidth}{\fontsize{\fitsize}{\fitskip}\selectfont
    \addfontfeature{FakeStretch=\fpeval{\the\fitextend/1000}}\fitshape\fittext\par
    \xdef\fitlines{\the\prevgraf}}}}
\def\fitattempt{%%
  \fitset
  \let\fitnext\relax
  \ifnum\fitlines>\fittarget\relax
    \iffitgrowing                                   %% one step too wide: step back and stop
      \advance\fitextend by -%(step)d\relax \fitset
    \else\ifnum\fittries<%(tries)d\relax
      \advance\fittries by 1\relax
      \ifnum\fitextend>%(narrowest)d\relax \advance\fitextend by -%(step)d\relax
      \else \fitsize=0.99\fitsize \fi
      \let\fitnext\fitattempt
    \fi\fi
  \else\ifnum\fitlines<\fittarget\relax
    \ifnum\fittries=0 \ifnum\fitextend<%(widest)d\relax  %% short of lines and never squeezed: stretch
      \fitgrowingtrue \advance\fitextend by %(step)d\relax
      \let\fitnext\fitattempt
    \fi\fi
  \fi\fi
  \fitnext}
\begin{document}
"""


def escape(text):
    """Text safe for LaTeX: its special characters escaped, control and private-use characters (glyphs a
    font left without a Unicode value) dropped."""
    return "".join(SPECIAL.get(c, c) for c in text if unicodedata.category(c) not in ("Cc", "Cs", "Co"))


def text_and_maths(r):
    r"""A run's text with its maths characters as native commands in maths mode (typeset.mathcommands):
    ≤ as $\leq$, italic α as $\alpha$, 𝔉 as $\mathfrak{F}$; bold maths in \boldsymbol."""
    out = ""
    for is_maths, part in mathcommands.maths(r.text, r.italic):
        if not is_maths:
            out += escape(part)
            continue
        if r.bold:
            part = rf"\boldsymbol{{{part}}}"
        out += f"${chr(92) + 'displaystyle ' if r.display else ''}{part}$"
    return out


def run(r):
    t = text_and_maths(r)
    if r.bold:
        t = rf"\textbf{{{t}}}"
    if r.italic:
        t = rf"\textit{{{t}}}"
    if r.sup:
        t = rf"\textsuperscript{{{t}}}"
    if r.sub:
        t = rf"\textsubscript{{{t}}}"
    if r.color != "#000000":
        t = rf"\textcolor[HTML]{{{r.color[1:].upper()}}}{{{t}}}"
    return t


def text(p):
    """The paragraph's text: its runs, with the stretches of maths in its prose each one $...$ (typeset.inline)."""
    out = ""
    for maths, ws in inline.stretches(inline.mark(inline.words(p.runs))):
        gap = " " if out and ws[0].space else ""
        if maths == "latex":
            if ws[0].run.picture:                   # its punctuation is in the picture
                out += gap + ws[0].run.picture
                continue
            f, tail = inline.given(ws[0])
            out += gap + f + escape(tail)
            continue
        if maths:
            f, tail = inline.formula(ws)
            out += gap + f + escape(tail)
            continue
        for r in regrouped(ws):
            out += (" " if out and r.space else "") + run(r)
    return out


def regrouped(ws):
    """Text words back into runs: consecutive words of one run together, as a copy holding just them."""
    out = []
    for w in ws:
        if out and out[-1][0] is w.run:
            out[-1][1].append(w)
        else:
            out.append((w.run, [w]))
    return [dataclasses.replace(r, text=" ".join(w.text for w in group), space=group[0].space) for r, group in out]


def shape(p):
    """The paragraph's shape settings; each ends in \\relax, or TeX reads on into the text ("10000" then
    "175" is one number)."""
    s = ""
    if p.ragged:
        s += r"\raggedright"
    if p.lines == 1:
        s += r"\raggedright\hyphenpenalty=10000\relax"
    if p.hang:
        s += rf"\hangindent={p.hang:.2f}bp\hangafter=1\relax"
    if p.runs_on:
        s += r"\parfillskip=0pt\relax"
    if p.indent:
        s += rf"\hspace*{{{p.indent:.2f}bp}}"
    return s


def family_command(key):
    return r"\ff" + key.replace("-", "")


def put(i, p, page_height):
    r"""One paragraph's \put, in the page's shipout picture (origin bottom left, unit 1bp)."""
    width = p.width + (p.size * 0.6 if p.lines == 1 else 0.5)      # room for a substitute font's wider line
    fam = "" if p.family == "times" else family_command(p.family)
    return (rf"\put({p.x:.2f},{page_height - p.baseline:.2f}){{{fam}\fitpara{{{i}}}{{{width:.2f}bp}}{{{p.lines}}}"
            rf"{{{p.size:.2f}bp}}{{{p.skip:.2f}bp}}{{{shape(p)}}}{{{text(p)}}}}}")


def place(piece, page_height):
    r"""One formula piece's \put: its text at its own baseline and size, not fitted."""
    fam = "" if piece.family == "times" else family_command(piece.family)
    return (rf"\put({piece.x:.2f},{page_height - piece.baseline:.2f}){{\makebox[0pt][l]{{{fam}"
            rf"\fontsize{{{piece.size:.2f}bp}}{{{piece.size:.2f}bp}}\selectfont {run(piece.run)}}}}}")


def document(page, paras, pieces=(), displays=(), under=()):
    r"""LaTeX for one page: its paragraphs (in reading order), its formulas' pieces and displays (each a
    finished \put, typeset.readings.display), over its graphics (under, finished \puts: typeset.graphics.layer)."""
    used = sorted({p.family for p in [*paras, *pieces]} - {"times"})
    families = "\n".join(rf"\newfontfamily{family_command(k)}{{{fonts.FAMILIES[k][1]}}}[RawFeature={{fallback=fallback}}]"
                         for k in used)
    body = "\n".join(list(under) + [put(i, p, page.height) for i, p in enumerate(paras)] + [place(q, page.height) for q in pieces]
                     + list(displays))
    main = fonts.commonest((p.family, sum(len(r.text) for r in p.runs)) for p in paras)
    maths = fonts.maths_family(fonts.page_fonts(page), main)
    return (PREAMBLE % {"w": page.width, "h": page.height, "families": families, "tries": FIT_TRIES,
                          "maths": fonts.maths_package(maths),
                          "step": STEP, "narrowest": 1000 - SQUEEZE, "widest": 1000 + SQUEEZE,
                          "least": SCALE[0], "most": SCALE[1]}
            + "\\AddToShipoutPictureFG*{\\setlength\\unitlength{1bp}%\n" + body + "}\n\\null\n\\end{document}\n")
