"""Drawing equations in the look of hot-metal journals (Monotype maths, before about 1980), as Hastings (1970)
in Biometrika: pdfLaTeX with an old journal text face for letters and digits (mathastext), sums and
products text-sized with their limits stacked over and under, integrals full size, scripts larger than TeX's,
and slanted inequalities. The answer stays the canonical LaTeX: only the preamble changes how it draws."""
from equations import render as latex_render

# Monotype habits, as TeX redefinitions; written \sum etc. keep their canonical spelling
HABITS = r"""
\DeclareMathSizes{10}{10}{8}{6}
\DeclareMathSizes{10.95}{10.95}{8.5}{6.5}
\DeclareMathSizes{12}{12}{9}{7}
\makeatletter
\def\hm@small#1#2{\expandafter\let\csname hm@\string#1\endcsname#1%
  \expandafter\def\expandafter#1\expandafter{\expandafter\mathop\expandafter{\expandafter\textstyle
  \csname hm@\string#1\endcsname}#2}}
\hm@small\sum\limits \hm@small\prod\limits \hm@small\bigcup\limits \hm@small\bigcap\limits
\hm@small\bigoplus\limits \hm@small\bigotimes\limits
\makeatother
\let\leq\leqslant \let\le\leqslant \let\geq\geqslant \let\ge\geqslant
"""
FACES = {
    "century": r"\usepackage[T1]{fontenc}\usepackage{newcent}\usepackage[italic]{mathastext}",   # Century Schoolbook
    "bookman": r"\usepackage[T1]{fontenc}\usepackage{bookman}\usepackage[italic]{mathastext}",
    "utopia": r"\usepackage[T1]{fontenc}\renewcommand{\rmdefault}{put}\usepackage[italic]{mathastext}",
    "modern": "",                                       # Computer Modern descends from Monotype Modern 8A
    "times": r"\usepackage{mathptmx}",                  # Monotype Times New Roman
    "upright": r"\usepackage[T1]{fontenc}\usepackage{mathptmx}\usepackage{mathastext}",   # letters set roman,
}                                                       # as some journals' phototypesetting did (Cox et al. 1982)
STYLES = {name: face + HABITS for name, face in FACES.items()}
SIZES = latex_render.SIZES


def render(equations, style="century", size=10, dpi=300):
    """[image or None] for each LaTeX equation in a hot-metal look: None where it does not compile."""
    return latex_render.render(equations, style, size, dpi, STYLES)
