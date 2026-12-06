"""The symbols equations are drawn from, weighted roughly as they occur in statistics, probability and
applied-maths papers (common letters and relations often, the rest of the symbol table now and then)."""
import string

from typeset.mathcommands import TABLE


def weighted(common, weight, rest=""):
    """[(item, weight)]: the common items at the given weight, the rest at 1."""
    return [(c, weight) for c in common] + [(c, 1) for c in rest if c not in common]


LATIN = weighted("xyznijkptfgXYNPqsabcmuvwT", 6, string.ascii_letters)
GREEK = weighted("αβθλμπσφεγδρτω", 4, "ηκνξψχζιϵϑϕϖϱ") + [("ΓΔΘΛΞΠΣΦΨΩ"[i], 1) for i in range(10)]
INDICES = weighted("ijkntm", 5, "lrsqpNKTJ")
UPPER_LIMITS = weighted("nNTKm∞", 3, "kpMJI")
DIGITS = weighted("12", 6, "0123456789")
RELATIONS = weighted("=", 40, "") + weighted("≤≥<>≈≠∼∝≡∈→", 3, "⊂⊆∉⇒⇔↦≃≅≪≫≺≻≼≽⊥∣⊢⊨")
BINOPS = weighted("+-", 12, "") + weighted("±×⋅∘", 2, "∪∩⊗⊕∧∨∖")
ORDINARY = weighted("∞∂", 4, "∇∅ℓℏ∀∃¬")
BIG_OPS = weighted("∑", 8, "") + weighted("∏∫", 4, "∬∮⋃⋂⨁⨂")
FUNCTIONS = weighted(("log", "exp"), 6, ()) + weighted(("sin", "cos", "ln", "det", "Pr", "tan", "arg", "tanh"), 1)
LIMIT_FUNCTIONS = weighted(("max", "min", "lim", "sup"), 3, ("inf", "liminf", "limsup"))
ACCENTS = weighted(("hat", "bar"), 4, ("tilde", "dot", "ddot", "vec"))
FENCES = [(("(", ")"), 10), (("[", "]"), 3), (("{", "}"), 1), (("|", "|"), 2), (("‖", "‖"), 1), (("⟨", "⟩"), 1)]
WORDS = weighted(("if", "otherwise", "for all"), 3, ("and", "where", "for", "else", "a.s.", "as", "with"))


def rare_relations():
    """Every relation in the symbol table, for the occasional exotic one."""
    out = []
    for line in TABLE.read_text().splitlines():
        if line and not line.startswith("#") and line.endswith("\tmathrel"):
            out.append(chr(int(line.split("\t")[0], 16)))
    return out


def table_class(kind):
    """Every symbol of one maths class (mathord, mathbin, mathop, mathrel ...) in the symbol table."""
    out = []
    for line in TABLE.read_text().splitlines():
        if line and not line.startswith("#") and line.endswith("\t" + kind):
            out.append(chr(int(line.split("\t")[0], 16)))
    return out


def rare(pool, everything, weight):
    """pool with every symbol of everything it lacks added at a small weight (the full grammar's long tail)."""
    have = {c for c, _ in pool}
    return pool + [(c, weight) for c in everything if c not in have]


# The full grammar (`equations.py build --full`): the common pools above, with the rest of the symbol table in a
# long tail at small weights, so every symbol the reader can be asked for is drawn, in every look, now and then.
FULL_BINOPS = rare(BINOPS, table_class("mathbin"), 0.15)
FULL_ORDINARY = rare(ORDINARY, [c for c in table_class("mathord") if c not in "′‵√"] + list("†‡⋆"), 0.2)
FULL_BIG_OPS = rare(BIG_OPS, table_class("mathop"), 0.2)
FULL_FUNCTIONS = FUNCTIONS + [(f, 0.5) for f in (
    "sinh", "cosh", "coth", "cot", "sec", "csc", "arcsin", "arccos", "arctan", "ker", "dim", "deg", "gcd", "hom",
    "lg")]
FULL_FENCES = FENCES + [(("⌊", "⌋"), 1), (("⌈", "⌉"), 1)]
FULL_STYLES = [("bold", 4), ("blackboard", 1), ("calligraphic", 2), ("roman", 1), ("fraktur", 1), ("sans", 1),
               ("mono", 0.5)]
DOTS = [("⋯", 3), ("…", 2)]
MATRIX_DOTS = [("⋯", 2), ("⋮", 2), ("⋱", 1)]
