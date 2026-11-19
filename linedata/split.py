"""Train, validation and test splits by work, so every version of a paper lands in the same one."""
import hashlib

SHARES = (("test", 5), ("val", 5), ("train", 90))   # percent


def split(work_id):
    """The split for a work, fixed by a hash of its id."""
    n = int(hashlib.sha256(f"work-{work_id}".encode()).hexdigest(), 16) % 100
    for name, share in SHARES:
        if n < share:
            return name
        n -= share
    raise AssertionError("shares must sum to 100")
