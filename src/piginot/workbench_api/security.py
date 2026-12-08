"""Path confinement, session token and request guards for the Workbench API."""

from __future__ import annotations

import hmac
import secrets
from pathlib import Path

MAX_UPLOAD_BYTES = 200 * 1024 * 1024


class PathEscapeError(ValueError):
    """Raised when a client-supplied path leaves the project root."""


def new_session_token() -> str:
    """Return a fresh URL-safe random session token."""
    return secrets.token_urlsafe(32)


def token_matches(expected: str | None, supplied: str | None) -> bool:
    """Constant-time token comparison; an unset expected token disables auth."""
    if expected is None:
        return True
    if not supplied:
        return False
    return hmac.compare_digest(expected.encode(), supplied.encode())


def resolve_inside(root: Path, relative: str) -> Path:
    """Resolve ``relative`` under ``root`` and refuse anything that escapes it."""
    if "\x00" in relative:
        raise PathEscapeError("path contains a NUL byte")
    root_resolved = root.resolve()
    candidate = (root_resolved / relative).resolve()
    if candidate != root_resolved and root_resolved not in candidate.parents:
        raise PathEscapeError(f"path escapes the project root: {relative!r}")
    return candidate
