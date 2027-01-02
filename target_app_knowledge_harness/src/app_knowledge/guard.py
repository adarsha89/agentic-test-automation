"""Proof that a run left target_app exactly as it found it."""

import os
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

# .venv is large. .data changes whenever somebody uses the running shop.
SKIP = {".venv", ".data"}


class TargetAppModified(RuntimeError):
    pass


def snapshot(root: Path) -> dict[str, tuple[int, int]]:
    """Relative path -> (size, mtime_ns) of every entry, directories included."""
    seen: dict[str, tuple[int, int]] = {}
    for folder, dirs, files in os.walk(root):
        dirs[:] = [d for d in dirs if d not in SKIP]
        for name in [*dirs, *files]:
            path = Path(folder, name)
            stat = path.lstat()
            seen[str(path.relative_to(root))] = (stat.st_size, stat.st_mtime_ns)
    return seen


@contextmanager
def target_unchanged(root: Path) -> Iterator[None]:
    before = snapshot(root)
    try:
        yield
    finally:
        after = snapshot(root)
        changed = sorted(p for p in before.keys() | after.keys() if before.get(p) != after.get(p))
        if changed:
            raise TargetAppModified(f"target_app changed during the run: {changed}")
