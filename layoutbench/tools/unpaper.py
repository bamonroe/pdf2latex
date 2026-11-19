"""Clean a scanned page with unpaper without moving its content (no deskew, re-centring or re-alignment),
so boxes found on the cleaned image stay in the original coordinates."""
import subprocess
from pathlib import Path


def clean(image, out, noise=4):
    """Write a cleaned copy of image to out (.pgm); noise is the largest speck, in pixels, to remove."""
    out = Path(out)
    subprocess.run(["unpaper", "--overwrite", "--layout", "none", "--no-deskew", "--no-mask-center",
                    "--no-border-align", "--noisefilter-intensity", str(noise), str(image), str(out)],
                   capture_output=True, check=True)
    return out
