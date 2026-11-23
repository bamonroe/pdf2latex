"""Reading the datasets' tars (<root>/<split>/<name>.tar, WebDataset layout): lines, equations and page crops."""
import json
import tarfile
from pathlib import Path


def shards(root, split):
    """The split's tar paths, in a fixed order."""
    return sorted((Path(root) / split).glob("*.tar"), key=lambda p: int(p.stem))


def samples(path, images=True):
    """(key, png bytes or None, meta) for each line in one tar, in the tar's order."""
    png = {}
    with tarfile.open(path) as tar:
        for member in tar:
            key, ext = member.name.rsplit(".", 1)
            if ext == "png":
                png[key] = tar.extractfile(member).read() if images else None
            elif ext == "json":
                yield key, png.pop(key, None), json.loads(tar.extractfile(member).read())
