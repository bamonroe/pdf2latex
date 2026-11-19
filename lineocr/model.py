"""The line recognizer: a small convolutional encoder over the line image, a transformer over its columns,
and a CTC output per column (four image columns each).

The convolutions take the HEIGHT-pixel line to one feature vector per four pixels of width; the
transformer lets each column see the whole line (a depthwise convolution gives it position, so it is not
tied to a maximum length); a linear layer scores each character and CTC's blank. About 6 million
parameters, 25 MB in float32.
"""
import torch
from torch import nn

from lineocr.data import HEIGHT, STRIDE


def block(cin, cout, pool, stride=1):
    layers = [nn.Conv2d(cin, cout, 3, stride, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True)]
    return nn.Sequential(*layers, nn.MaxPool2d(pool)) if pool else nn.Sequential(*layers)


class LineOCR(nn.Module):
    def __init__(self, classes, dim=256, layers=4, heads=4):
        super().__init__()
        self.config = {"classes": classes, "dim": dim, "layers": layers, "heads": heads}
        self.conv = nn.Sequential(
            block(1, 32, None, 2), block(32, 64, 2),               # 40 -> 10 tall, width / 4 (strided: no
                                                                    # full-size activations to keep)
            block(64, 128, None), block(128, 128, (2, 1)),         # 5 tall
            block(128, 256, None), block(256, 256, (5, 1)),        # 1 tall
        )
        assert HEIGHT // 8 == 5
        self.project = nn.Linear(256, dim)
        self.position = nn.Conv1d(dim, dim, 7, padding=3, groups=dim)
        layer = nn.TransformerEncoderLayer(dim, heads, 4 * dim, dropout=0.1, batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(dim)
        self.out = nn.Linear(dim, classes)

    def forward(self, images, widths):
        """images (n, 1, HEIGHT, w) -> log-probabilities (n, w // STRIDE, classes) and frame counts (n)."""
        x = self.conv(images).squeeze(2).transpose(1, 2)           # n, t, 256
        x = self.project(x)
        x = x + self.position(x.transpose(1, 2)).transpose(1, 2)
        frames = torch.as_tensor([w // STRIDE for w in widths], device=x.device).clamp(max=x.shape[1])
        pad = torch.arange(x.shape[1], device=x.device)[None] >= frames[:, None]
        x = self.encoder(x, src_key_padding_mask=pad)
        return self.out(self.norm(x)).log_softmax(-1), frames
