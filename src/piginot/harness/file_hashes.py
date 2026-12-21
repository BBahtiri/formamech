"""SHA-256 of the project files a capability call read and wrote.

The ledger used to record artifacts as paths only, so a file overwritten later
broke the link between a result and the bytes it came from. Each run now records
the hash of what it read (before the call) and what it wrote (after it), so the
lineage view can tell which version of a file a run, a receipt or a sign-off
refers to, and whether the file on disk is still that version.

A directory (a surrogate bundle, a result folder) is hashed as a tree: the
SHA-256 of the sorted list of its files with their own hashes.
"""

from __future__ import annotations

import hashlib
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any, Final

from piginot.contracts.canonical import canonical_json_bytes

#: Files larger than this are listed with their size but not hashed.
MAX_HASHED_FILE_BYTES: Final = 1 << 30
#: Directories with more files than this are listed but not hashed.
MAX_TREE_FILES: Final = 2000
#: Bytes hashed per call at most; later files are listed but not hashed.
MAX_HASHED_BYTES_PER_CALL: Final = 2 << 30


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


class HashBudget:
    """Bytes still allowed to be hashed in one pass."""

    def __init__(self, limit: int) -> None:
        self.left = limit

    def take(self, size: int) -> bool:
        if size > self.left:
            return False
        self.left -= size
        return True


def _hash_tree(root: Path, budget: HashBudget) -> tuple[str | None, int, str | None]:
    files = sorted(p for p in root.rglob("*") if p.is_file())
    if len(files) > MAX_TREE_FILES:
        return None, 0, f"more than {MAX_TREE_FILES} files"
    rows: list[list[str]] = []
    total = 0
    for f in files:
        size = f.stat().st_size
        total += size
        if size > MAX_HASHED_FILE_BYTES or not budget.take(size):
            return None, total, f"{f.relative_to(root).as_posix()} is too large to hash"
        rows.append([f.relative_to(root).as_posix(), sha256_file(f)])
    return hashlib.sha256(canonical_json_bytes(rows)).hexdigest(), total, None


def hash_project_path(
    root: Path, rel: str, *, kind: str | None = None, budget: HashBudget | None = None
) -> dict[str, Any] | None:
    """``{path, sha256, bytes[, tree, kind, not_hashed]}`` or None when absent.

    ``sha256`` is None (with ``not_hashed`` saying why) when the file is too
    large or the path is not inside the project; it is never a guess.
    """
    budget = budget or HashBudget(MAX_HASHED_BYTES_PER_CALL)
    root_r = root.resolve()
    target = (root_r / rel).resolve()
    row: dict[str, Any] = {"path": rel}
    if kind is not None:
        row["kind"] = kind
    try:
        target.relative_to(root_r)
    except ValueError:
        return {**row, "sha256": None, "bytes": 0, "not_hashed": "outside the project"}
    if target.is_file():
        size = target.stat().st_size
        row["bytes"] = size
        if size > MAX_HASHED_FILE_BYTES or not budget.take(size):
            return {**row, "sha256": None, "not_hashed": "too large to hash"}
        row["sha256"] = sha256_file(target)
        return row
    if target.is_dir():
        sha, size, why = _hash_tree(target, budget)
        row.update({"sha256": sha, "bytes": size, "tree": True})
        if why is not None:
            row["not_hashed"] = why
        return row
    return None


def hash_project_paths(
    root: Path, items: Iterable[tuple[str, str | None]]
) -> list[dict[str, Any]]:
    """Hash each ``(path, kind)`` that exists, once per path, in the given order."""
    budget = HashBudget(MAX_HASHED_BYTES_PER_CALL)
    seen: set[str] = set()
    out: list[dict[str, Any]] = []
    for rel, kind in items:
        if rel in seen:
            continue
        seen.add(rel)
        try:
            row = hash_project_path(root, rel, kind=kind, budget=budget)
        except OSError as exc:
            # Recorded, never dropped: the run happened, its file could not be read.
            row = {"path": rel, "sha256": None, "bytes": 0, "not_hashed": str(exc)}
        if row is not None and kind is not None:
            row.setdefault("kind", kind)
        if row is not None:
            out.append(row)
    return out


def changed_rows(
    before: Mapping[str, str | None], after: Iterable[dict[str, Any]]
) -> list[dict[str, Any]]:
    """Rows whose hash differs from ``before`` (new files included)."""
    return [
        r
        for r in after
        if r.get("sha256") is None or before.get(str(r["path"])) != r.get("sha256")
    ]


__all__ = (
    "HashBudget",
    "MAX_HASHED_BYTES_PER_CALL",
    "MAX_HASHED_FILE_BYTES",
    "MAX_TREE_FILES",
    "changed_rows",
    "hash_project_path",
    "hash_project_paths",
    "sha256_file",
)
