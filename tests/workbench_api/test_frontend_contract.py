"""The React app's endpoint list must match the server's OpenAPI document."""

from __future__ import annotations

import re
from pathlib import Path

import pytest

pytest.importorskip("fastapi")

from piginot.workbench_api.app import create_app  # noqa: E402

ENDPOINTS_TS = (
    Path(__file__).resolve().parents[2]
    / "frontend"
    / "workbench"
    / "src"
    / "api"
    / "endpoints.ts"
)


def test_every_frontend_endpoint_exists_in_openapi(tmp_path: Path) -> None:
    app = create_app(tmp_path / "ws", token=None, start_jobs=False)
    server_paths = set(app.openapi()["paths"])
    used = re.findall(r'"(/api/v1/[^"]+)"', ENDPOINTS_TS.read_text(encoding="utf-8"))
    assert used, "no endpoints found in endpoints.ts"
    # OpenAPI spells the file path parameter "{path}" like the client does.
    missing = [p for p in used if p not in server_paths]
    assert not missing, (
        f"frontend calls endpoints the server does not define: {missing}"
    )
