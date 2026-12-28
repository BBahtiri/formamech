"""Tell a parametric CAD bundle from a fixed-geometry one without loading its stack.

Kept free of FEM, mesh and training imports: every ``predict`` asks this first, also
on an installation that only has the ``[runtime]`` extra.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Final

PARAMETRIC_BUNDLE_SCHEMA: Final = "formamech.parametric-bundle-v1"


def is_parametric_bundle_dir(path: Path) -> bool:
    """Return True if ``path/bundle.json`` carries ``PARAMETRIC_BUNDLE_SCHEMA``."""
    manifest_path = Path(path) / "bundle.json"
    if not manifest_path.is_file():
        return False
    try:
        doc = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return False
    return isinstance(doc, dict) and doc.get("schema") == PARAMETRIC_BUNDLE_SCHEMA
