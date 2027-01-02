r"""Tables as LaTeX tabulars, for the reflowing mode (typeset.reflow): from the teacher's HTML when it read the
table (typeset.teacher), else from the text layer's words in the layout detector's table region, with the
original's horizontal rules found on the drawn page.

From the text layer:
- **Rows:** the words grouped by their middles, within ROW of the size apart.
- **Cells:** a row's words joined while the gap between them is under GAP of the size; a wider gap starts a cell.
- **Columns:** the stretches of the width covered by the cells of the rows with the most cells (at least the
  commonest count of the rows with two or more), so a header spanning two columns does not join them. A cell
  over several columns is a \multicolumn; rows of one cell each below the last rule (a table's notes) are set
  under the tabular as text.
- **Rules:** pixel rows of the drawn page (a grey image, eqbench.crops.page_image) more than RULE of the
  table's width dark, in runs no taller than THIN points; each goes between the rows around it, as booktabs'
  \toprule, \midrule or \bottomrule.
A region with fewer than two rows or two columns is no table to set; it stays a cut of the original, as does one
whose letters are much in maths fonts (MATHS: built-up fractions and stacked scripts do not come back as words)
or whose rows are often a single cell (LONE).
"""
import statistics
from html.parser import HTMLParser

from typeset import fonts, latex
from typeset.paragraphs import Run, style_of

ROW = 0.45          # words whose middles are this share of the size apart are on one row
GAP = 0.9           # a gap this share of the size or wider starts a cell
RULE = 0.6          # a pixel row this share of the table's width dark is a rule
THIN = 2.5          # points: a rule is no taller
SCRIPT = 0.85       # a word smaller than this share of the table's size, and raised, is a superscript
DARK = 128
MATHS = 0.35        # a table with more than this share of its letters in maths fonts is left a cut
LONE = 0.4          # as is one with more than this share of its rows a single cell (its layout not a grid)


def words_in(pg, box, pad=2.0):
    """The page's words whose middles are inside box (points)."""
    x0, y0, x1, y1 = box[0] - pad, box[1] - pad, box[2] + pad, box[3] + pad
    return [w for b in pg.blocks for line in b.lines for w in line.words
            if x0 <= (w.box[0] + w.box[2]) / 2 <= x1 and y0 <= (w.box[1] + w.box[3]) / 2 <= y1]


def rows_of(words, size):
    """The words in rows, top to bottom, each left to right."""
    rows = []
    for w in sorted(words, key=lambda w: (w.box[1] + w.box[3]) / 2):
        mid = (w.box[1] + w.box[3]) / 2
        if rows and abs(mid - rows[-1][0]) <= ROW * size:
            rows[-1][1].append(w)
        else:
            rows.append((mid, [w]))
    return [sorted(ws, key=lambda w: w.box[0]) for _, ws in rows]


def cells_of(row, size):
    """A row's cells: [(x0, x1, [words])]."""
    cells = []
    for w in row:
        if cells and w.box[0] - cells[-1][1] < GAP * size:
            x0, _, ws = cells[-1]
            cells[-1] = (x0, max(cells[-1][1], w.box[2]), ws + [w])
        else:
            cells.append((w.box[0], w.box[2], [w]))
    return cells


def columns_of(rows):
    """The columns [(x0, x1)]: the stretches the cells of the fullest rows cover."""
    counts = [len(r) for r in rows if len(r) > 1]
    if not counts:
        return []
    least = statistics.mode(counts)
    spans = sorted((c[0], c[1]) for r in rows if len(r) >= least for c in r)
    out = []
    for x0, x1 in spans:
        if out and x0 <= out[-1][1]:
            out[-1] = (out[-1][0], max(out[-1][1], x1))
        else:
            out.append((x0, x1))
    return out


def spanned(cell, cols):
    """The first and last column a cell covers (the nearest, if it falls between them)."""
    over = [k for k, (a, b) in enumerate(cols) if min(b, cell[1]) - max(a, cell[0]) > 0]
    if not over:
        mid = (cell[0] + cell[1]) / 2
        k = min(range(len(cols)), key=lambda k: abs((cols[k][0] + cols[k][1]) / 2 - mid))
        return k, k
    return over[0], over[-1]


def raised(w, size, base):
    """Whether a word is a superscript (a note mark, a significance star): smaller than the table's size and
    ending above its row's baseline (base, the bottom of its full-size words)."""
    return w.font is not None and w.font.size < SCRIPT * size and w.box[3] < base - 0.15 * size


def cell_text(ws, size, base):
    """A cell's LaTeX; superscripts are joined to the word before them."""
    out = ""
    for w in ws:
        (bold, italic), color = style_of(w.font)
        sup = raised(w, size, base)
        out += (" " if out and not sup else "") + latex.run(Run(w.text, bold, italic, color, sup=sup))
    return out


def rules_at(img, box, scale):
    """The y (points) of the horizontal rules in box, on the page image img (scale pixels per point)."""
    x0, y0, x1, y1 = (int(round(v * scale)) for v in box)
    x0, x1 = max(x0, 0), min(x1, img.size[0])
    y0, y1 = max(y0 - int(3 * scale), 0), min(y1 + int(3 * scale), img.size[1])
    if x1 - x0 < 10 or y1 <= y0:
        return []
    px = img.convert("L").crop((x0, y0, x1, y1)).load()
    dark = [sum(px[x, y] < DARK for x in range(x1 - x0)) > RULE * (x1 - x0) for y in range(y1 - y0)]
    out, start = [], None
    for y, d in enumerate(dark + [False]):
        if d and start is None:
            start = y
        elif not d and start is not None:
            if (y - start) / scale <= THIN:
                out.append((y0 + (start + y) / 2) / scale)
            start = None
    return out


def grid(rows, size):
    """(columns, [[(first column, last column, LaTeX)]]) for the rows, or None when it is no table."""
    celled = [cells_of(r, size) for r in rows]
    cols = columns_of(celled)
    if len(cols) < 2 or len(rows) < 2 or sum(len(c) == 1 for c in celled) > LONE * len(rows):
        return None
    out = []
    for words, cells in zip(rows, celled):
        row = []
        full = [w.box[3] for w in words if w.font is None or w.font.size >= SCRIPT * size] or [w.box[3] for w in words]
        base = statistics.median(full)
        for c in cells:
            a, b = spanned(c, cols)
            text = cell_text(c[2], size, base)
            if row and a <= row[-1][1]:                          # in the column the last cell is in: one cell
                row[-1] = (row[-1][0], max(b, row[-1][1]), row[-1][2] + " " + text)
            else:
                row.append((a, b, text))
        out.append(row)
    return cols, out


def tabular_rows(n, rows):
    """Each row as LaTeX, its cells placed in their columns, spans as \\multicolumn."""
    out = []
    for row in rows:
        parts, at = [], 0
        for a, b, text in row:
            parts += [""] * (a - at)
            parts.append(text if a == b else rf"\multicolumn{{{b - a + 1}}}{{c}}{{{text}}}")
            at = b + 1
        parts += [""] * (n - at)
        out.append(" & ".join(parts) + r" \\")
    return out


def from_words(pg, box, img):
    """The table in box (points) as LaTeX from the page's words (pg) and the page image img, or None."""
    words = words_in(pg, box)
    letters = sum(len(w.text) for w in words)
    if not words or sum(len(w.text) for w in words if w.font and fonts.math(w.font.name)) > MATHS * letters:
        return None
    size = statistics.median(w.font.size if w.font else w.box[3] - w.box[1] for w in words)
    rows = rows_of(words, size)
    made = grid(rows, size)
    if made is None:
        return None
    cols, cells = made
    n = len(cols)
    mids = [statistics.mean((w.box[1] + w.box[3]) / 2 for w in r) for r in rows]
    rules = {}
    for y in rules_at(img, box, img.size[0] / pg.width):
        i = sum(m < y for m in mids)
        rules[i] = r"\toprule" if i == 0 else r"\bottomrule" if i == len(rows) else r"\midrule"
    last = max(rules, default=len(rows))
    notes = [i for i, r in enumerate(cells) if i >= last and len(r) == 1]
    if last and len(notes) == len(rows) - last:
        rules[last] = r"\bottomrule"
    else:
        notes = []
    body = []
    for i, line in enumerate(tabular_rows(n, cells)):
        body += [rules[i]] if i in rules else []
        body += [] if i in notes else [line]
    body += [rules[len(rows)]] if len(rows) in rules else []
    tex = "\\begin{tabular}{l" + "c" * (n - 1) + "}\n" + "\n".join(body) + "\n\\end{tabular}"
    return tex + "".join(rf"\par{{\footnotesize {cells[i][0][2]}}}" for i in notes)


class _Html(HTMLParser):
    """The teacher's <table>: rows of (text, colspan, rowspan)."""
    def __init__(self):
        super().__init__()
        self.rows, self.cell = [], None

    def handle_starttag(self, tag, attrs):
        if tag == "tr":
            self.rows.append([])
        elif tag in ("td", "th"):
            self.cell = ["", *(int(dict(attrs).get(k) or 1) for k in ("colspan", "rowspan"))]

    def handle_endtag(self, tag):
        if tag in ("td", "th") and self.cell is not None:
            self.rows[-1:] = self.rows[-1:] or [[]]
            self.rows[-1].append((self.cell[0].strip(), *self.cell[1:]))
            self.cell = None

    def handle_data(self, data):
        if self.cell is not None:
            self.cell[0] += data


def teacher_cell(text):
    """A teacher's cell: its $...$ maths kept, the text around it escaped."""
    parts = text.split("$")
    return "".join(latex.escape(p) if k % 2 == 0 else f"${p.strip()}$" for k, p in enumerate(parts)) \
        if len(parts) % 2 == 1 else latex.escape(text)


def filled(rows):
    """Rows of (text, colspan, rowspan) as rows of (text, colspan), each place a cell above reaches down into an
    empty cell: without it the row's own cells would slide left under the wrong headings."""
    out, reach = [], {}                     # reach: {column: rows still to cover}
    for r in rows:
        row, col, cells = [], 0, list(r)
        while cells or any(n and c >= col for c, n in reach.items()):
            if reach.get(col):
                row.append(("", 1))
                reach[col] -= 1
                col += 1
            elif cells:
                text, span, down = cells.pop(0)
                row.append((text, span))
                reach.update({c: down - 1 for c in range(col, col + span)})
                col += span
            else:
                row.append(("", 1))
                col += 1
        out.append(row)
    return out


def from_html(html):
    """The teacher's HTML table as a booktabs tabular, or None when it is no table. Its heading is the first row and
    those the first row's cells reach down into."""
    parser = _Html()
    parser.feed(html)
    rows = [r for r in parser.rows if r]
    head = max((down for _, _, down in rows[0]), default=1) if rows else 1
    head = head if head < len(rows) else 1
    rows = filled(rows)
    n = max((sum(span for _, span in r) for r in rows), default=0)
    if n < 2 or len(rows) < 2:
        return None
    lines = []
    for r in rows:
        parts = [teacher_cell(t) if span == 1 else rf"\multicolumn{{{span}}}{{c}}{{{teacher_cell(t)}}}" for t, span in r]
        parts += [""] * (n - sum(span for _, span in r))
        lines.append(" & ".join(parts) + r" \\")
    return ("\\begin{tabular}{l" + "c" * (n - 1) + "}\n\\toprule\n" + "\n".join(lines[:head]) + "\n\\midrule\n"
            + "\n".join(lines[head:]) + "\n\\bottomrule\n\\end{tabular}")
