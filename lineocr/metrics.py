"""Character and word error rates: edit distance over the reference's length."""


def distance(a, b):
    prev = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        cur = [i]
        for j, y in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (x != y)))
        prev = cur
    return prev[-1]


class Rates:
    def __init__(self):
        self.chars = self.char_errors = self.words = self.word_errors = self.lines = self.exact = 0

    def add(self, ref, got):
        self.chars += len(ref)
        self.char_errors += distance(ref, got)
        self.words += len(ref.split())
        self.word_errors += distance(ref.split(), got.split())
        self.lines += 1
        self.exact += ref == got

    def summary(self):
        return {"lines": self.lines, "cer": round(self.char_errors / max(self.chars, 1), 4),
                "wer": round(self.word_errors / max(self.words, 1), 4), "exact": round(self.exact / max(self.lines, 1), 4)}
