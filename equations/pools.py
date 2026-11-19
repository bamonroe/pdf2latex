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
