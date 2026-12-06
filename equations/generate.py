"""Random display equations, as trees, from a small weighted grammar of the shapes papers use: a left side,
a relation and a right side built from terms, fractions, sums and integrals, functions, fences and scripts;
now and then a chain of relations, a condition after a quad, cases, a matrix or several lines. Depth bounds the nesting.
Each equation is drawn from its own seeded random generator, so an id always gives the same equation."""
import random

from equations import pools
from equations.latex import tokens
from equations.tree import (Accent, BigOp, Binom, Brace, Cases, Fenced, Frac, Func, Lines, Matrix, Root, Row,
                            Scripts, Space, Style, Sym, Text, row)

MAX_TOKENS = 160          # longer ones are drawn again: a display, not a page
MIN_TOKENS = 3
DEPTH = 3


class Draw:
    """Weighted choices from one seeded generator."""

    def __init__(self, seed, full=False):
        self.rng = random.Random(seed)
        self.bound = []       # indices and variables bound by the sums and integrals around this point
        self.full = full      # the full grammar: the whole symbol table and the rarer constructs, now and then

    def pool(self, name):
        """A pool of equations.pools, its FULL_ version in the full grammar."""
        return getattr(pools, "FULL_" + name) if self.full and hasattr(pools, "FULL_" + name) else getattr(pools, name)

    def pick(self, pool):
        items, weights = zip(*pool)
        return self.rng.choices(items, weights)[0]

    def chance(self, p):
        return self.rng.random() < p

    def count(self, lo, hi):
        return self.rng.randint(lo, hi)


def letter(d):
    """A variable's letter: Latin mostly, Greek often; capital Greek upright as papers set it."""
    if d.bound and d.chance(0.15):
        return Sym(d.bound[-1])
    if d.chance(0.7):
        return Sym(d.pick(pools.LATIN))
    c = d.pick(pools.GREEK)
    return Sym(c, upright=c.isupper() and d.chance(0.85) or d.full and c.islower() and d.chance(0.08))


def index(d):
    """A subscript: i, ij, i+1, t-1, 0, k, (n) ..."""
    r = d.rng.random()
    if d.bound and r < 0.5:
        return Sym(d.rng.choice(d.bound))
    if r < 0.5:
        return Sym(d.pick(pools.INDICES))
    if r < 0.65:
        return Sym(d.pick(pools.DIGITS))
    if r < 0.8:
        return row(Sym(d.pick(pools.INDICES)), Sym(d.pick(pools.INDICES)))
    if r < 0.93:
        return row(Sym(d.pick(pools.INDICES)), Sym(d.pick((("+", 1), ("-", 1)))), Sym("1"))
    return row(Sym(d.pick(pools.INDICES)), Sym(","), Sym(d.pick(pools.INDICES)))


def power(d):
    """A superscript: 2, -1, T, *, a prime, (k), n ..."""
    pool = [("2", 8), ("-1", 3), ("T", 3), ("∗", 2), ("′", 3), ("(k)", 1), ("n", 2), ("k", 1), ("3", 1),
            ("1/2", 1)]
    p = d.pick(pool)
    if p == "(k)":
        return Fenced("(", ")", Sym(d.pick(pools.INDICES)))
    if p == "1/2":
        return Frac(Sym("1"), Sym("2"))
    return row(*(Sym(c) for c in p))


def variable(d):
    base = letter(d)
    if d.chance(0.12):
        base = Accent(d.pick(pools.ACCENTS), base)
    elif d.full and d.chance(0.03):           # a wide accent over two letters, or a bar under one
        base = Accent(d.pick((("hat", 2), ("tilde", 2), ("bar", 3), ("vec", 1))), row(letter(d), letter(d))) \
            if d.chance(0.7) else Accent("underline", base)
    if d.chance(0.04):
        base = Style(d.pick([("bold", 4), ("blackboard", 1), ("calligraphic", 2)]), Sym(d.pick(pools.LATIN).upper()))
    elif d.full and d.chance(0.03):
        kind = d.pick(pools.FULL_STYLES)
        body = Sym(d.pick(pools.GREEK)) if kind == "bold" and d.chance(0.4) else Sym(d.pick(pools.LATIN))
        base = Style(kind, Sym(body.char.upper()) if kind in ("blackboard", "calligraphic") else body)
    sub = index(d) if d.chance(0.45) else None
    sup = power(d) if d.chance(0.2) else None
    return Scripts(base, sub, sup) if sub or sup else base


def number(d):
    if d.chance(0.8):
        return Sym(d.pick(pools.DIGITS))
    whole = d.pick(pools.DIGITS).replace("0", "1") + "".join(d.pick(pools.DIGITS) for _ in range(d.count(0, 2)))
    if d.chance(0.5):
        whole += "." + "".join(d.pick(pools.DIGITS) for _ in range(d.count(1, 2)))
    return row(*(Sym(c) for c in whole))


def call(d, depth):
    """f(x), f(x, y), log x, exp(...), max_{i} ..."""
    if d.chance(0.55):
        args = [expression(d, depth - 1) for _ in range(d.count(1, 2) if d.chance(0.3) else 1)]
        inner = row(*sum(([a, Sym(",")] for a in args), [])[:-1])
        return row(Sym(d.pick([(c, 1) for c in "fgFGhpqKLu"] + [("P", 2)])), Fenced("(", ")", inner))
    if d.chance(0.25):
        name = d.pick(pools.LIMIT_FUNCTIONS)
        lower = row(Sym(d.pick(pools.INDICES)), Sym("→"), Sym("∞")) if name == "lim" else Sym(d.pick(pools.INDICES))
        return row(Func(name, lower), term(d, depth - 1))
    arg = Fenced("(", ")", expression(d, depth - 1)) if d.chance(0.5) else variable(d)
    return row(Func(d.pick(d.pool("FUNCTIONS"))), arg)


def big_op(d, depth):
    """∑_{i=1}^{n} ..., ∫_a^b ... dx, ∏_i ..."""
    op = d.pick(d.pool("BIG_OPS"))
    i = Sym(d.pick(pools.INDICES))
    if op in "∫∬∮":
        lower, upper = (Sym(d.pick(pools.LATIN)), Sym(d.pick(pools.LATIN))) if d.chance(0.5) else (None, None)
        if lower is not None and d.chance(0.4):
            lower, upper = row(Sym("-"), Sym("∞")), Sym("∞")
        x = d.pick(pools.LATIN)
        body = bound(d, x, lambda: term(d, depth - 1))
        return row(BigOp(op, lower, upper), body, Space("thin"), Sym("d", upright=d.chance(0.4)), Sym(x))
    if d.chance(0.65):
        lower, upper = row(i, Sym("="), Sym(d.pick((("1", 4), ("0", 2))))), Sym(d.pick(pools.UPPER_LIMITS))
    else:
        lower, upper = (i, None) if d.chance(0.6) else (row(i, Sym("∈"), letter(d)), None)
    return row(BigOp(op, lower, upper), bound(d, i.char, lambda: term(d, depth - 1)))


def bound(d, name, make):
    """make()'s node, drawn while name is bound (so the body of a sum over i mentions x_i)."""
    d.bound.append(name)
    try:
        return make()
    finally:
        d.bound.pop()


def fenced(d, depth):
    left, right = d.pick(d.pool("FENCES"))
    body = expression(d, depth - 1)
    out = Fenced(left, right, body, stretch=d.chance(0.5))
    return Scripts(out, None, power(d)) if d.chance(0.25) else out


FACTORS = [("variable", 30), ("number", 8), ("fenced", 10), ("call", 10), ("frac", 10), ("big_op", 7),
           ("root", 3), ("ordinary", 2)]
FULL_FACTORS = FACTORS + [("dots", 2), ("binom", 1), ("factorial", 1), ("slash", 1), ("set", 1), ("brace", 0.5)]


def dots(d):
    """x_1 + ⋯ + x_n, a_1, …, a_k: a run elided with dots."""
    x, i = Sym(d.pick(pools.LATIN)), d.pick(pools.UPPER_LIMITS)
    op = Sym(d.pick((("+", 4), (",", 3), ("⋅", 1), ("×", 1))))
    dot = Sym("…" if op.char == "," else d.pick(pools.DOTS))
    return row(Scripts(x, Sym("1")), op, dot, op, Scripts(x, Sym(i)))


def full_factor(d, kind, depth):
    """The full grammar's extra factors."""
    if kind == "dots":
        return dots(d)
    if kind == "binom":
        return Binom(Sym(d.pick(pools.UPPER_LIMITS)), Sym(d.pick(pools.INDICES)))
    if kind == "factorial":
        return row(Sym(d.pick(pools.INDICES)), Sym("!"))
    if kind == "slash":
        return row(variable(d), Sym("/"), variable(d))
    if kind == "set":
        x = letter(d)
        return Fenced("{", "}", row(x, Sym(d.pick(((":", 2), ("∣", 1)))), x, relation(d), number(d)))
    return Brace(expression(d, depth - 1), Sym(d.pick(pools.INDICES)), under=d.chance(0.7))


def factor(d, depth):
    kind = d.pick(FULL_FACTORS if d.full else FACTORS) if depth > 0 else d.pick([("variable", 4), ("number", 1)])
    if kind in ("dots", "binom", "factorial", "slash", "set", "brace"):
        return full_factor(d, kind, depth)
    if kind == "variable":
        return variable(d)
    if kind == "number":
        return number(d)
    if kind == "fenced":
        return fenced(d, depth)
    if kind == "call":
        return call(d, depth)
    if kind == "frac":
        return Frac(expression(d, depth - 1), expression(d, depth - 1))
    if kind == "big_op":
        return big_op(d, depth)
    if kind == "root":
        return Root(expression(d, depth - 1), Sym(d.pick((("3", 2), ("n", 1)))) if d.chance(0.15) else None)
    return Sym(d.pick(d.pool("ORDINARY")))


def term(d, depth):
    """Factors side by side (implied product), now and then with a visible product sign."""
    parts = [factor(d, depth) for _ in range(d.pick(((1, 5), (2, 4), (3, 2))))]
    parts = parts[:1] + [p for p in parts[1:] if not is_number(p)]       # a number leads, as a coefficient
    if len(parts) > 1 and d.chance(0.1):
        parts.insert(1, Sym(d.pick((("⋅", 2), ("×", 1)))))
    return row(*parts)


def is_number(node):
    first = node.items[0] if isinstance(node, Row) else node
    return isinstance(first, Sym) and first.char.isdigit()


def expression(d, depth):
    """Terms joined by binary operators, sometimes with a leading minus."""
    out = [Sym("-")] if d.chance(0.08) else []
    for i in range(d.pick(((1, 5), (2, 4), (3, 2), (4, 1)))):
        if i:
            out.append(Sym(d.pick(d.pool("BINOPS"))))
        out.append(term(d, depth))
    return row(*out)


def relation(d):
    if d.chance(0.06 if d.full else 0.02):
        return Sym(d.rng.choice(pools.rare_relations()))
    return Sym(d.pick(pools.RELATIONS))


def condition(d):
    """What follows a quad: a range of an index, a membership, or words."""
    i = Sym(d.pick(pools.INDICES))
    r = d.rng.random()
    if r < 0.4:
        return row(i, Sym("="), Sym("1"), Sym(","), Sym("…"), Sym(","), Sym(d.pick(pools.UPPER_LIMITS)))
    if r < 0.7:
        return row(Text(d.pick(pools.WORDS)), Space("thin"), i, Sym(d.pick((("∈", 3), (">", 1), ("≥", 1)))),
                   letter(d))
    return row(i, Sym(d.pick((("∈", 3), ("≠", 1), ("<", 1)))), letter(d))


def cases(d, depth):
    rows = []
    for k in range(d.count(2, 3)):
        last = k > 0 and d.chance(0.5)
        cond = Text("otherwise") if last else row(Text(d.pick((("if", 4), ("for", 1)))), Space("thin"),
                                                  variable(d), relation(d), term(d, depth - 1))
        rows.append((expression(d, depth - 1), cond))
        if last:
            break
    return row(variable(d), Sym("="), Fenced("{", "", Cases(tuple(rows))))


def matrix(d):
    n, m = d.count(2, 3), d.count(2, 3)
    cells = tuple(tuple(Sym(d.pick(pools.MATRIX_DOTS)) if d.full and d.chance(0.08) else
                        term(d, 0) if d.chance(0.6) else number(d) for _ in range(m)) for _ in range(n))
    left = Style("bold", Sym(d.pick(pools.LATIN).upper())) if d.chance(0.6) else letter(d)
    return row(left, Sym("="), Matrix(cells, d.pick((("(", 3), ("[", 2), ("|", 1), ("", 1)))))


def lines(d, depth):
    """A display of two to four lines: a derivation (each line "= ..." under the first's relation), a long
    right side carried on ("+ ..." after a quad), a system of equations, or centred lines."""
    kind = d.pick((("derivation", 4), ("carried", 2), ("system", 3), ("centred", 1)))
    n = d.count(2, 3) if kind != "system" else d.count(2, 4)
    if kind in ("system", "centred"):
        rows = [(term(d, depth - 1), row(relation(d), expression(d, depth - 1))) for _ in range(n)]
        return Lines(tuple((row(*r),) if kind == "centred" else r for r in rows))
    rel = relation(d)
    rows = [(term(d, depth - 1), row(rel, expression(d, depth - 1)))]
    for _ in range(n - 1):
        more = row(Space("quad"), Sym(d.pick(d.pool("BINOPS"))), expression(d, depth - 2))
        rows.append((Row(()), row(Sym("="), expression(d, depth - 2)) if kind == "derivation" else more))
    return Lines(tuple(rows))


SHAPES = [("relation", 55), ("chain", 10), ("condition", 12), ("cases", 6), ("matrix", 6), ("expression", 6),
          ("function", 5), ("lines", 8)]


def equation_tree(d, depth=DEPTH):
    shape = d.pick(SHAPES)
    if shape == "cases":
        return cases(d, depth)
    if shape == "matrix":
        return matrix(d)
    if shape == "lines":
        return lines(d, depth)
    if shape == "expression":
        return expression(d, depth)
    lhs = call(d, 1) if shape == "function" else term(d, max(1, depth - 2))
    out = [lhs, relation(d), expression(d, depth)]
    if shape == "chain":
        out += [Sym("="), expression(d, depth - 1)]
    if shape == "condition":
        out += [Sym(","), Space("quad"), condition(d)]
    return row(*out)


def equation(seed, full=False):
    """The equation tree for a seed, drawn again (from the same generator) until its length is in bounds; full,
    from the full grammar (the whole symbol table and the rarer constructs in a long tail)."""
    d = Draw(seed, full)
    while True:
        tree = equation_tree(d)
        if MIN_TOKENS <= len(tokens(tree)) <= MAX_TOKENS:
            return tree
