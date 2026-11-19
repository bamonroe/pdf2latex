"""Shapes a typist drew in by pen: tall fences, integral and summation signs, radicals, braces, rules and
wide accents. Each returns pen paths (lists of (x, y), y down from the baseline) spanning top..bottom with
its left edge at x = 0; equations/ink.py strokes and smooths them."""
import math


def paren(top, bottom, left=True):
    h = bottom - top
    w = min(0.28 * h, 0.1 * h + 6)
    pts = [(w * (1 - math.sin(math.pi * t)) if left else w * math.sin(math.pi * t), top + h * t)
           for t in (i / 16 for i in range(17))]
    return [pts], w


def bracket(top, bottom, left=True):
    w = min(0.2 * (bottom - top), 10)
    pts = [(w, top), (0, top), (0, bottom), (w, bottom)] if left else [(0, top), (w, top), (w, bottom), (0, bottom)]
    return [pts], w


def brace(top, bottom, left=True):
    h, mid = bottom - top, (top + bottom) / 2
    w = min(0.22 * h, 12)
    near, far = (0, w) if left else (w, 0)
    half = (near + far) / 2
    upper = [(far, top), (half, top + 0.05 * h), (half, mid - 0.08 * h), (near, mid)]
    lower = [(near, mid), (half, mid + 0.08 * h), (half, bottom - 0.05 * h), (far, bottom)]
    return [upper, lower], w                    # two strokes, so the point at the middle stays sharp


def bar(top, bottom, double=False):
    gap = 0.12 * (bottom - top) if double else 0
    lines = [[(0, top), (0, bottom)]] + ([[(gap, top), (gap, bottom)]] if double else [])
    return lines, gap


def angle(top, bottom, left=True):
    w = 0.3 * (bottom - top)
    mid = (top + bottom) / 2
    return [[(w, top), (0, mid), (w, bottom)] if left else [(0, top), (w, mid), (0, bottom)]], w


def fence(ch, top, bottom, left):
    """A pen-drawn fence for ch spanning top..bottom: (paths, width), or None for no fence."""
    if ch in "()":
        return paren(top, bottom, left)
    if ch in "[]":
        return bracket(top, bottom, left)
    if ch in "{}":
        return brace(top, bottom, left)
    if ch in "|‖":
        return bar(top, bottom, ch == "‖")
    if ch in "⟨⟩":
        return angle(top, bottom, left)
    return None


def integral(top, bottom, count=1, loop=False):
    h = bottom - top
    w = 0.32 * h
    one = [(0.95 * w, top + 0.08 * h), (0.8 * w, top), (0.6 * w, top + 0.06 * h), (0.5 * w, top + 0.5 * h),
           (0.4 * w, bottom - 0.06 * h), (0.2 * w, bottom), (0.05 * w, bottom - 0.08 * h)]
    step = 0.45 * w
    paths = [[(x + k * step, y) for x, y in one] for k in range(count)]
    if loop:
        r, cx, cy = 0.22 * w, 0.5 * w + (count - 1) * step / 2, top + 0.5 * h
        paths.append([(cx + r * math.cos(a / 12 * 2 * math.pi), cy + r * math.sin(a / 12 * 2 * math.pi))
                      for a in range(13)])
    return paths, w + (count - 1) * step


def sigma(top, bottom):
    h = bottom - top
    w = 0.75 * h
    return [[(w, top + 0.1 * h), (w, top), (0, top), (0.55 * w, top + 0.5 * h), (0, bottom), (w, bottom),
             (w, bottom - 0.1 * h)]], w


def product(top, bottom):
    h = bottom - top
    w = 0.8 * h
    return [[(0, top), (w, top)], [(0.15 * w, top), (0.15 * w, bottom)], [(0.85 * w, top), (0.85 * w, bottom)]], w


def cup(top, bottom, down=False):
    h = bottom - top
    w = 0.7 * h
    pts = [(0, top), (0, top + 0.6 * h), (0.15 * w, bottom), (0.5 * w, bottom + 0.02 * h), (0.85 * w, bottom),
           (w, top + 0.6 * h), (w, top)]
    if down:
        pts = [(x, top + bottom - y) for x, y in pts]
    return [pts], w


def circled(top, bottom, cross=False):
    h = bottom - top
    r, cx, cy = 0.45 * h, 0.45 * h, top + 0.5 * h
    ring = [(cx + r * math.cos(a / 16 * 2 * math.pi), cy + r * math.sin(a / 16 * 2 * math.pi)) for a in range(17)]
    if cross:
        d = r * 0.7
        marks = [[(cx - d, cy - d), (cx + d, cy + d)], [(cx - d, cy + d), (cx + d, cy - d)]]
    else:
        marks = [[(cx - r, cy), (cx + r, cy)], [(cx, cy - r), (cx, cy + r)]]
    return [ring] + marks, 2 * r


def big_op(op, top, bottom):
    """A pen-drawn large operator: (paths, width)."""
    if op in "∫∬∮":
        return integral(top, bottom, 2 if op == "∬" else 1, op == "∮")
    if op == "∏":
        return product(top, bottom)
    if op in "⋃⋂":
        return cup(top, bottom, op == "⋂")
    if op in "⨁⨂":
        return circled(top, bottom, op == "⨂")
    return sigma(top, bottom)


def radical(top, bottom, width):
    """A root sign whose tick spans top..bottom and whose overbar runs width past it."""
    h = bottom - top
    tick = 0.45 * h
    return [[(0, bottom - 0.35 * h), (0.15 * tick, bottom - 0.42 * h), (0.45 * tick, bottom), (tick, top),
             (tick + width, top)]], tick


def rule(width, y):
    return [[(0, y), (width, y)]]


def wide_accent(kind, width, y, size):
    """An accent drawn over width with its foot at y and height size."""
    if kind == "hat":
        return [[(0, y), (width / 2, y - size), (width, y)]]
    if kind == "tilde":
        return [[(width * i / 12, y - size / 2 - size / 2 * math.sin(i / 12 * 2 * math.pi)) for i in range(13)]]
    if kind == "vec":
        head = min(size, width / 3)
        return [[(0, y - size / 2), (width, y - size / 2)],
                [(width - head, y - size / 2 - head / 2), (width, y - size / 2), (width - head, y - size / 2 + head / 2)]]
    return rule(width, y - size / 3)
