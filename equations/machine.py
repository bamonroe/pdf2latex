"""The typist: one equation's machine and habits. Characters on the keyboard are typed in fixed-pitch cells;
others are overstruck from keys (≠ as = and /), typed from a symbol element if the typist has one, or lettered
by hand. Pen work (tall fences, big operators, radicals) is left whole cells wide, as a typist leaves blank
cells to draw in. The platen rolls in half lines, so scripts and fraction parts sit on half-line steps."""
import math
import unicodedata

from PIL import ImageFilter

from equations import hand
from equations.ink import Box, affine, font, glyph_mask, has, ribbon, strokes

KEYS = {chr(c) for c in range(33, 127)}
SYMBOL_FONTS = ("DejaVu Sans", "STIXGeneral")    # a symbol element's sans face first
LETTERING_FONTS = ("STIXGeneral", "DejaVu Sans")  # hand lettering follows a thin serif
# a character made by striking keys in one cell: (key, cells right, rise in ems)
OVERSTRIKES = {
    "≠": [("=", 0, 0), ("/", 0, 0)], "≤": [("<", 0, 0.1), ("_", 0, 0)], "≥": [(">", 0, 0.1), ("_", 0, 0)],
    "±": [("+", 0, 0.1), ("_", 0, 0)], "×": [("x", 0, 0)], "⋅": [(".", 0, 0.25)], "∗": [("*", 0, 0)],
    "′": [("'", 0, 0)], "∼": [("~", 0, 0)], "≈": [("~", 0, 0.12), ("~", 0, -0.12)],
    "≡": [("=", 0, 0), ("-", 0, 0.2)], "∣": [("|", 0, 0)], "∖": [("\\", 0, 0)], "−": [("-", 0, 0)],
    "…": [(".", 0, 0), (".", 1, 0), (".", 2, 0)], "⋯": [(".", 0, 0.25), (".", 1, 0.25), (".", 2, 0.25)],
    "→": [("-", 0, 0), (">", 0.5, 0)], "⟨": [("<", 0, 0)], "⟩": [(">", 0, 0)], "‖": [("|", -0.15, 0), ("|", 0.15, 0)],
    "∘": [("o", 0, 0.2)], "ℓ": [("l", 0, 0)],
}


def script_letter(c):
    """The script (calligraphic) form of a Latin capital."""
    for name in (f"MATHEMATICAL SCRIPT CAPITAL {c}", f"SCRIPT CAPITAL {c}"):
        try:
            return unicodedata.lookup(name)
        except KeyError:
            pass
    return c


class Typist:
    def __init__(self, family, cpi, dpi, rng):
        self.rng, self.family = rng, family
        self.pitch, self.line = dpi / cpi, dpi / 6
        self.half = self.line / 2
        self.em = self.pitch / (font(family, 100).getlength("M") / 100)
        self.font = font(family, self.em)
        self.ball = rng.random() < 0.5                  # a symbol element for Greek and operators
        self.overstrike = rng.random() < 0.8
        self.ink, self.grain = rng.uniform(0.6, 1.0), rng.uniform(0.1, 0.5)
        self.spread = rng.uniform(0.03, 0.25)           # strike-to-strike unevenness
        self.heavy = rng.random() < 0.25                # a fresh or clogged ribbon: thick, filled letters
        self.pen = max(1.0, self.em * rng.uniform(0.05, 0.09))
        self.pen_ink = rng.uniform(0.75, 1.0)
        self.slant = rng.uniform(-0.2, 0.2)
        self.bar = rng.choice(("underscore", "hyphen", "rule"))
        self.spaced = rng.random() < 0.6               # spaces round + and -
        self.no_one = rng.random() < 0.3               # an old machine with no 1 key: lower-case l for it
        self.bold = self.double = self.depth = 0

    def cells(self, w):
        return math.ceil(w / self.pitch - 1e-6) * self.pitch

    def q(self, v):
        """v rounded up to whole half lines (how far the platen rolls)."""
        return math.ceil(v / self.half - 1e-6) * self.half

    def strike(self, ch, family=None, size=None):
        """One key struck: (x, y, mask) items centred in a cell at the origin."""
        f = font(family or self.family, size or self.em)
        pad = int(self.em * 0.3)
        mask, baseline = glyph_mask(f, ch, pad)
        ink = min(1.0, max(0.3, self.ink * (1 + self.rng.gauss(0, self.spread))))
        mask = ribbon(mask, self.rng, ink, self.grain)
        if self.heavy:
            mask = mask.filter(ImageFilter.MaxFilter(3))
        x = (self.pitch - f.getlength(ch)) / 2 - pad + self.rng.gauss(0, 0.03 * self.pitch)
        y = -baseline + self.rng.gauss(0, 0.02 * self.em)
        items = [(x, y, mask)]
        for k in range(self.bold + self.double):
            items.append((x + (0.07 if self.bold else 0.16) * self.pitch * (k + 1), y, mask))
        return items

    def typed(self, ch, family=None, size=None):
        return Box(self.pitch, 0.72 * self.em, 0.22 * self.em, self.strike(ch, family, size))

    def composite(self, parts):
        box = Box(self.pitch * (1 + max(int(dx) for _, dx, _ in parts)), 0.72 * self.em, 0.22 * self.em)
        for key, dx, rise in parts:
            box.items += [(x + dx * self.pitch, y - rise * self.em, m) for x, y, m in self.strike(key)]
        return box

    def symbol_family(self, ch):
        return next((f for f in SYMBOL_FONTS if has(f, ch)), None)

    def from_element(self, ch):
        """ch typed from a symbol element, shrunk to fit its cell."""
        family = self.symbol_family(ch)
        size = min(self.em, self.em * 0.95 * self.pitch / max(1, font(family, self.em).getlength(ch)))
        return self.typed(ch, family, size)

    def key(self, ch):
        """A symbol as this typist makes it."""
        if ch == "1" and self.no_one:
            return self.typed("l")
        if ch in KEYS:
            return self.typed(ch)
        if ch in OVERSTRIKES and self.overstrike:
            return self.composite(OVERSTRIKES[ch])
        if self.symbol_family(ch) is None:      # no font here draws it: leave the equation out, never a wrong "?"
            raise ValueError(f"no typewriter glyph for {ch!r}")
        if self.ball and self.symbol_family(ch) == SYMBOL_FONTS[0]:
            return self.from_element(ch)
        return self.lettered(ch)

    def lettered(self, ch, scale=1.0):
        """ch lettered by hand: a font's glyph slanted, turned, thickened and centred in whole cells."""
        family = next((f for f in LETTERING_FONTS if has(f, ch)), LETTERING_FONTS[0])
        f = font(family, self.em * scale * self.rng.uniform(0.9, 1.15))
        pad = int(self.em)
        mask, baseline = glyph_mask(f, ch, pad)
        mask = affine(mask, (pad, baseline), self.rng.gauss(0, 3), self.slant, 1.0)
        mask = mask.point(lambda v: int(min(255, 1.3 * v) * self.pen_ink))
        box = mask.getbbox()
        if not box:
            return self.typed("?")
        mask = mask.crop(box)
        w = self.cells(mask.width + 0.15 * self.em)
        return Box(w, baseline - box[1], box[3] - baseline, [((w - mask.width) / 2, box[1] - baseline, mask)])

    def drawn(self, paths, width):
        """Pen strokes centred in the whole cells that hold width."""
        box = strokes(paths, self.pen, self.pen_ink, self.rng)
        w = self.cells(max(width, box.w) + 0.2 * self.em)
        shift = (w - width) / 2
        return Box(w, box.up, box.down, box.moved(shift, 0))

    def at_height(self, ch, m):
        """The rise that centres a typed ch's ink at height m above the baseline."""
        _, top, _, bottom = self.font.getbbox(ch, anchor="ls")
        return m + (top + bottom) / 2

    def fraction_bar(self, width, m):
        if self.bar == "rule":
            box = strokes(hand.rule(width, -m), self.pen, self.pen_ink, self.rng, smooth=False)
            return Box(width, box.up, box.down, box.items)
        ch = "_" if self.bar == "underscore" else "-"
        rise = self.at_height(ch, m)
        out = Box(width, 0, 0)
        for k in range(round(width / self.pitch)):
            out.items += [(x + k * self.pitch, y - rise, mask) for x, y, mask in self.strike(ch)]
        return out
