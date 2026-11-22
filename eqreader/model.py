"""The equation reader: a convolutional encoder over the whole equation image (one feature vector per 8 by 8
pixels), a transformer over those positions with 2-D sinusoidal positions, and a transformer decoder that
writes the canonical LaTeX tokens one at a time. About 15 million parameters, 60 MB in float32."""
import math

import torch
from torch import nn

from eqreader.data import STRIDE
from eqreader.vocab import BOS, EOS, PAD


def block(cin, cout, pool=None, stride=1):
    layers = [nn.Conv2d(cin, cout, 3, stride, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True)]
    return nn.Sequential(*layers, nn.MaxPool2d(pool)) if pool else nn.Sequential(*layers)


def sinusoids(n, dim, device):
    pos = torch.arange(n, device=device, dtype=torch.float32)[:, None]
    freq = torch.exp(torch.arange(0, dim, 2, device=device, dtype=torch.float32) * (-math.log(10000.0) / dim))
    out = torch.zeros(n, dim, device=device)
    out[:, 0::2], out[:, 1::2] = torch.sin(pos * freq), torch.cos(pos * freq)
    return out


def positions(h, w, dim, device):
    """(h * w, dim): half the channels say the row, half the column."""
    rows = sinusoids(h, dim // 2, device)[:, None].expand(h, w, dim // 2)
    cols = sinusoids(w, dim // 2, device)[None].expand(h, w, dim // 2)
    return torch.cat([rows, cols], -1).reshape(h * w, dim)


class EquationReader(nn.Module):
    def __init__(self, classes, dim=256, enc_layers=4, dec_layers=4, heads=8, max_len=640):
        super().__init__()
        self.config = {"classes": classes, "dim": dim, "enc_layers": enc_layers, "dec_layers": dec_layers,
                       "heads": heads, "max_len": max_len}
        self.conv = nn.Sequential(
            block(1, 32, None, 2), block(32, 64, 2),               # / 4
            block(64, 128), block(128, 128, 2),                    # / 8
            block(128, 256), block(256, 256),
        )
        assert STRIDE == 8
        self.project = nn.Linear(256, dim)
        layer = nn.TransformerEncoderLayer(dim, heads, 4 * dim, dropout=0.1, batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(layer, enc_layers, enable_nested_tensor=False)
        self.enc_norm = nn.LayerNorm(dim)
        self.embed = nn.Embedding(classes, dim, padding_idx=PAD)
        self.place = nn.Embedding(max_len, dim)
        layer = nn.TransformerDecoderLayer(dim, heads, 4 * dim, dropout=0.1, batch_first=True, norm_first=True)
        self.decoder = nn.TransformerDecoder(layer, dec_layers)
        self.dec_norm = nn.LayerNorm(dim)
        self.out = nn.Linear(dim, classes)
        self.out.weight = self.embed.weight                         # tied
        nn.init.normal_(self.embed.weight, std=dim ** -0.5)        # logits start near zero
        nn.init.normal_(self.place.weight, std=dim ** -0.5)

    def encode(self, images, sizes):
        """images (n, 1, H, W) -> memory (n, h * w, dim) and its padding mask (n, h * w), True where padded."""
        x = self.conv(images)
        n, c, h, w = x.shape
        x = self.project(x.flatten(2).transpose(1, 2)) + positions(h, w, self.config["dim"], x.device)
        rows = torch.as_tensor([-(-s[0] // STRIDE) for s in sizes], device=x.device)
        cols = torch.as_tensor([-(-s[1] // STRIDE) for s in sizes], device=x.device)
        r = torch.arange(h, device=x.device)[None, :, None] >= rows[:, None, None]
        q = torch.arange(w, device=x.device)[None, None, :] >= cols[:, None, None]
        pad = (r | q).reshape(n, h * w)
        return self.enc_norm(self.encoder(x, src_key_padding_mask=pad)), pad

    def decode(self, memory, pad, tokens):
        """Logits (n, L, classes) for the token after each of tokens (n, L)."""
        length = tokens.shape[1]
        y = self.embed(tokens) + self.place(torch.arange(length, device=tokens.device))
        causal = torch.triu(torch.ones(length, length, dtype=torch.bool, device=tokens.device), 1)
        y = self.decoder(y, memory, tgt_mask=causal, tgt_key_padding_mask=tokens == PAD,
                         memory_key_padding_mask=pad, tgt_is_causal=True)
        return self.out(self.dec_norm(y))

    def forward(self, images, sizes, tokens):
        memory, pad = self.encode(images, sizes)
        return self.decode(memory, pad, tokens)

    @torch.no_grad()
    def greedy(self, images, sizes, max_len=None):
        """The most likely token ids for each image, a token at a time, without <s> or </s>."""
        max_len = min(max_len or self.config["max_len"], self.config["max_len"]) - 1
        memory, pad = self.encode(images, sizes)
        seq = torch.full((images.shape[0], 1), BOS, dtype=torch.long, device=images.device)
        done = torch.zeros(images.shape[0], dtype=torch.bool, device=images.device)
        cut = {}
        for _ in range(max_len):
            nxt = self.decode(memory, pad, seq)[:, -1].argmax(-1)
            nxt = nxt.masked_fill(done, PAD)
            seq = torch.cat([seq, nxt[:, None]], 1)
            done |= nxt == EOS
            for i, row in enumerate(seq.tolist()):
                if not done[i] and (n := looping(row)) is not None:
                    cut[i], done[i] = n, True
            if done.all():
                break
        rows = [row[:cut[i]] if i in cut else row for i, row in enumerate(seq.tolist())]
        return [[t for t in row[1:] if t not in (PAD, EOS)] for row in rows]


def looping(row, longest=24):
    """Where to cut a reading caught in a loop (a pattern of p tokens repeated, ending the row, 3 times when
    p >= 4, 6 when shorter), keeping one copy of the pattern; None when it is not looping."""
    for p in range(1, longest + 1):
        times = 3 if p >= 4 else 6
        if len(row) - 1 < p * times:
            continue
        tail = row[-p:]
        if all(row[-k * p - p:len(row) - k * p] == tail for k in range(1, times)):
            return len(row) - (times - 1) * p
    return None
