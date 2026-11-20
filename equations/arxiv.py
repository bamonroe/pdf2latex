"""Real display equations from papers' LaTeX (RedPajama-Data-1T's arXiv subset: one JSON object a paper, its
LaTeX body in "text", the arXiv id in "meta"), as display lines the equation tree can say.

A display is an equation, align, gather, multline, eqnarray or displaymath environment (starred or not),
\\[...\\] or $$...$$. Several lines (\\\\ at the top level, also inside aligned, split and gathered) are split
into separate lines and the alignment marks (&) dropped, since the reader reads a line at a time. Each line
is kept when equations/parse.py reads it and its canonical LaTeX is MIN_TOKENS to MAX_TOKENS tokens."""
import hashlib
import json
import re
from collections import Counter

from equations.latex import latex, tokens
from equations.parse import Unsupported, parse

ENVIRONMENTS = "equation|align|alignat|gather|multline|eqnarray|displaymath|flalign"
DISPLAY = re.compile(r"\\begin\{(" + ENVIRONMENTS + r")(\*?)\}(?:\{\d+\})?(.*?)\\end\{\1\2\}|\\\[(.*?)\\\]|"
                     r"\$\$(.*?)\$\$", re.S)
INNER = re.compile(r"\\(begin|end)\{(aligned|split|gathered|alignedat)\}(\{\d+\})?")
COMMENT = re.compile(r"(?<!\\)%.*")
MIN_TOKENS, MAX_TOKENS = 3, 200


def displays(text):
    """The bodies of a paper's display maths."""
    for m in DISPLAY.finditer(text):
        yield m.group(3) if m.group(3) is not None else (m.group(4) if m.group(4) is not None else m.group(5))


def lines(body):
    """A display's lines: split at top-level \\\\ (not inside braces or a matrix), alignment marks dropped."""
    body = INNER.sub(" ", COMMENT.sub("", body))
    out, cur, depth, env, i = [], [], 0, 0, 0
    while i < len(body):
        if body.startswith("\\begin{", i):
            env += 1
        elif body.startswith("\\end{", i):
            env -= 1
        c = body[i]
        if c == "\\" and i + 1 < len(body):
            pair = body[i:i + 2]
            if pair == "\\\\" and depth == 0 and env == 0:
                out.append("".join(cur))
                cur = []
                i += 2
                if i < len(body) and body[i] == "[":                 # \\[2pt]
                    i = body.find("]", i) + 1 or len(body)
                continue
            cur.append(pair)
            i += 2
            continue
        depth += {"{": 1, "}": -1}.get(c, 0)
        cur.append(" " if c == "&" and depth == 0 and env == 0 else c)
        i += 1
    out.append("".join(cur))
    return [line.strip() for line in out if line.strip()]


def read(line):
    """(canonical LaTeX, None) for a line the tree can say, else (None, the reason)."""
    try:
        tree = parse(line)
        n = len(tokens(tree))
        if not MIN_TOKENS <= n <= MAX_TOKENS:
            return None, "length"
        return latex(tree), None
    except Unsupported as e:
        return None, str(e).split(" ")[0] + (" " + str(e).split(" ")[1] if str(e).startswith("command") else "")
    except (ValueError, KeyError, IndexError, RecursionError) as e:
        return None, type(e).__name__


def split(paper_id, val_share=0.02):
    """A paper's split, from its id, so a paper's equations stay together."""
    h = int.from_bytes(hashlib.sha256(paper_id.encode()).digest()[:4], "little")
    return "val" if h % 10000 < val_share * 10000 else "train"


def extract(path, out, reasons=None):
    """Write each usable line of a RedPajama shard to out as {"source", "latex", "paper", "split"}, each
    canonical LaTeX once; returns (papers, lines, kept)."""
    seen, papers, total, kept = set(), 0, 0, 0
    reasons = reasons if reasons is not None else Counter()
    with open(path) as f:
        for raw in f:
            doc = json.loads(raw)
            paper = doc.get("meta", {}).get("arxiv_id", "")
            papers += 1
            for body in displays(doc["text"]):
                for line in lines(body):
                    total += 1
                    canon, why = read(line)
                    if canon is None:
                        reasons[why] += 1
                    elif canon not in seen:
                        seen.add(canon)
                        kept += 1
                        out.write(json.dumps({"source": line, "latex": canon, "paper": paper,
                                              "split": split(paper)}, ensure_ascii=False) + "\n")
    return papers, total, kept


def collect(paths, out, say=print):
    """Extract every shard into <out>/train.jsonl and <out>/val.jsonl (each canonical line once across all
    shards, in an order shuffled by a hash of the line so neighbouring lines come from different papers) and
    <out>/summary.json with the counts and why lines were left out."""
    import io
    from pathlib import Path
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    rows, seen, reasons, stats = {"train": [], "val": []}, set(), Counter(), Counter()
    for path in paths:
        buf = io.StringIO()
        papers, total, kept = extract(path, buf, reasons)
        stats.update(papers=papers, lines=total)
        for line in buf.getvalue().splitlines():
            row = json.loads(line)
            if row["latex"] not in seen:
                seen.add(row["latex"])
                rows[row["split"]].append(row)
        say(json.dumps({"shard": str(path), "papers": papers, "lines": total, "kept": kept}))
    for split, items in rows.items():
        items.sort(key=lambda r: hashlib.sha256(r["latex"].encode()).digest())
        with open(out / f"{split}.jsonl", "w") as f:
            for r in items:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        stats[split] = len(items)
    summary = {**stats, "left_out": dict(reasons.most_common(60))}
    (out / "summary.json").write_text(json.dumps(summary, indent=1, ensure_ascii=False))
    return summary
