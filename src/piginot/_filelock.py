"""A cross-process exclusive lock on a file, for Linux, macOS and Windows.

One project can be driven by several clients at once: the Workbench, its
background jobs, an agent over MCP and the CLI. They share one hash-chained
session ledger, and two processes appending to it at the same time would fork
the chain. :func:`exclusive_lock` serialises them on a lock file next to the
ledger. The compiler uses the same primitive for its run lock.
"""

from __future__ import annotations

import sys
import time
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import IO, Final

_POLL_S: Final = 0.1


class LockTimeoutError(RuntimeError):
    """Raised when another process keeps the lock longer than the caller waits."""


def try_lock(handle: IO[bytes]) -> bool:
    """Take an exclusive lock on the first byte of ``handle`` without waiting."""
    handle.seek(0)
    try:
        if sys.platform == "win32":
            import msvcrt

            msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl

            fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        return False
    return True


def unlock(handle: IO[bytes]) -> None:
    """Release a lock taken with :func:`try_lock`."""
    handle.seek(0)
    if sys.platform == "win32":
        import msvcrt

        msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
    else:
        import fcntl

        fcntl.flock(handle.fileno(), fcntl.LOCK_UN)


def open_lock_file(path: Path) -> IO[bytes]:
    """Open (and create) a lock file holding one byte, which is what gets locked."""
    if path.is_symlink():
        raise OSError(f"lock file {path} cannot be a symlink")
    handle = path.open("a+b")
    if handle.tell() == 0:
        handle.write(b"\0")
        handle.flush()
    return handle


@contextmanager
def exclusive_lock(path: Path, *, timeout_s: float) -> Iterator[None]:
    """Hold an exclusive lock on ``path``, waiting up to ``timeout_s`` for it.

    Raises :class:`LockTimeoutError` when another process still holds it then.
    ``timeout_s=0`` tries once.
    """
    with open_lock_file(path) as handle:
        deadline = time.monotonic() + max(0.0, timeout_s)
        while not try_lock(handle):
            if time.monotonic() >= deadline:
                raise LockTimeoutError(
                    f"another process held {path.name} for more than {timeout_s:.0f} s"
                )
            time.sleep(_POLL_S)
        try:
            yield
        finally:
            unlock(handle)
