"""Verify the SHA-256 manifest using only the Python standard library."""

import hashlib
import re
import sys
from pathlib import Path


def verify(root):
    root = root.resolve(strict=True)
    manifest = root / "SHA256SUMS"
    if manifest.is_symlink():
        raise ValueError(f"Unexpected symlink at {manifest}")
    checked = set()
    for line in manifest.read_text(encoding="utf-8").splitlines():
        expected, key = line.split("  ", 1)
        if not re.fullmatch(r"[a-f0-9]{64}", expected):
            raise ValueError(f"Malformed hash for {key}")
        target = root / key
        if key in checked or target.resolve(strict=True) != target or root not in target.parents:
            raise ValueError(f"Invalid manifest path {key}")
        if target.relative_to(root).as_posix() != key:
            raise ValueError(f"Noncanonical manifest path {key}")
        hasher = hashlib.sha256()
        with target.open("rb") as f:
            for part in iter(lambda: f.read(1 << 20), b""):
                hasher.update(part)
        if hasher.hexdigest() != expected:
            raise ValueError(f"Content changed at {key}")
        checked.add(key)
    if not checked:
        raise ValueError("Empty manifest")
    return len(checked)


if __name__ == "__main__":
    if len(sys.argv) > 2:
        raise SystemExit("Usage: python -I VERIFY.py [directory]")
    directory = Path(sys.argv[1]) if len(sys.argv) == 2 else Path(__file__).parent
    print(f"Verified {verify(directory)} listed files")
