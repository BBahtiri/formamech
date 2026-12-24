"""Job records that one process replaces while another one reads them.

On Windows ``os.replace`` fails while a reader has the target open, and a reader
that arrives during the replace is refused. Both are over within milliseconds,
so both sides wait briefly instead of failing the job or the page that shows it.
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Any, Final

_REPLACE_ATTEMPTS: Final = 50
_READ_ATTEMPTS: Final = 20
#: A record that is half there is soon whole; one that is damaged stays damaged.
_PARSE_ATTEMPTS: Final = 5


def replace_file(source: Path, target: Path) -> None:
    """``os.replace`` that waits for a reader to let go of the target."""
    for attempt in range(_REPLACE_ATTEMPTS):
        try:
            os.replace(source, target)
            return
        except PermissionError:
            if os.name != "nt" or attempt == _REPLACE_ATTEMPTS - 1:
                raise
            time.sleep(0.02 * (attempt + 1) if attempt < 10 else 0.2)


def read_json(path: Path) -> Any:
    """Read JSON, retrying briefly while a concurrent replace holds the file."""
    for attempt in range(_READ_ATTEMPTS):
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except (PermissionError, json.JSONDecodeError) as exc:
            refused = isinstance(exc, PermissionError)
            if attempt >= (_READ_ATTEMPTS if refused else _PARSE_ATTEMPTS) - 1:
                raise
            time.sleep(0.02 * (attempt + 1))
    raise AssertionError("unreachable")


__all__ = ["read_json", "replace_file"]
