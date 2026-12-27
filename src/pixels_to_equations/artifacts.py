"""Integrity checks shared by extraction, notebooks and frozen evaluation."""

import hashlib
from pathlib import Path


def sha256(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def verify(path, expected):
    if sha256(path) != expected:
        raise ValueError(f"Checksum mismatch for {path}")


def same_dataset(left, right):
    """Output location and rendering parallelism do not change samples."""

    def identity(meta):
        config = {k: v for k, v in meta["config"].items() if k not in ("workers", "output")}
        return {**meta, "config": config}

    return identity(left) == identity(right)
