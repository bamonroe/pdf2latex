"""Score layout boxes against ground-truth lines.

Each box is compared with the union of the lines whose centres fall inside it. A line is missed when its
centre is in no box; a box is empty when it holds no line centre (specks, rules, or a figure without text).
"""
import statistics
from dataclasses import dataclass


def centre_in(line_box, box):
    cx, cy = (line_box[0] + line_box[2]) / 2, (line_box[1] + line_box[3]) / 2
    return box[0] <= cx <= box[2] and box[1] <= cy <= box[3]


@dataclass
class Score:
    rms: dict          # edge -> RMS error in 0-1000 units
    missed: int
    lines: int
    boxes: int
    empty: int

    def __str__(self):
        e = " ".join(f"{k} {v:5.1f}" for k, v in self.rms.items())
        return f"{e} | missed {self.missed:3d}/{self.lines:<3d} | boxes {self.boxes:3d} empty {self.empty:3d}"


def score(boxes, lines):
    errors = {"x0": [], "y0": [], "x1": [], "y1": []}
    empty = 0
    for box in boxes:
        inside = [l.box for l in lines if centre_in(l.box, box)]
        if not inside:
            empty += 1
            continue
        union = [min(b[0] for b in inside), min(b[1] for b in inside), max(b[2] for b in inside), max(b[3] for b in inside)]
        for i, k in enumerate(errors):
            errors[k].append(box[i] - union[i])
    missed = sum(not any(centre_in(l.box, b) for b in boxes) for l in lines)
    rms = {k: statistics.fmean(e * e for e in v) ** .5 if v else float("nan") for k, v in errors.items()}
    return Score(rms, missed, len(lines), len(boxes), empty)


def total(scores):
    """Pool several pages: sums of counts, line-weighted mean of the per-page RMS."""
    n = sum(s.lines for s in scores) or 1
    rms = {k: sum(s.rms[k] * s.lines for s in scores if s.rms[k] == s.rms[k]) / n for k in scores[0].rms}
    return Score(rms, sum(s.missed for s in scores), sum(s.lines for s in scores),
                 sum(s.boxes for s in scores), sum(s.empty for s in scores))
