"""Material page to Deliver page to solver: the UMAT export through the Workbench API."""

from __future__ import annotations

import shutil
from pathlib import Path

import pytest

pytest.importorskip("fastapi")
pytest.importorskip("httpx")

import torch  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

from piginot.materials.neural_polyconvex import (  # noqa: E402
    PolyconvexNeuralConfig,
    PolyconvexNeuralMaterial,
    save_neural_material,
)
from piginot.workbench_api.app import API_PREFIX, create_app  # noqa: E402
from piginot.workbench_api.pages import page_for  # noqa: E402

TOKEN = "t0ken"
AUTH = {"Authorization": f"Bearer {TOKEN}"}


def test_the_capability_belongs_to_the_deliver_page() -> None:
    assert page_for("export.umat") == "deliver"


def test_a_material_from_the_project_becomes_a_checked_umat(tmp_path: Path) -> None:
    ws = tmp_path / "ws"
    app = create_app(ws, token=TOKEN, allowed_hosts=("testserver",), start_jobs=False)
    client = TestClient(app)
    mat = PolyconvexNeuralMaterial(
        PolyconvexNeuralConfig(hidden_dims=(6, 5), seed=4, initial_icnn_scale=0.3)
    )
    with torch.no_grad():
        for p in mat.parameters():
            p.add_(0.05)
    save_neural_material(mat, ws / "materials" / "identified.safetensors")

    resp = client.post(
        f"{API_PREFIX}/capabilities/export.umat/invoke",
        headers=AUTH,
        json={
            "arguments": {
                "material_path": "materials/identified.safetensors",
                "name": "rubber",
            }
        },
    )
    assert resp.status_code == 200, resp.text
    env = resp.json()
    assert env["ok"] is True, env
    result = env["result"]
    assert result["files"][0] == "exports/umat/umat_rubber.f90"
    assert (ws / "exports" / "umat" / "umat_rubber.f90").is_file()
    expected = "verified" if shutil.which("gfortran") else "not_run"
    assert result["parity"]["status"] == expected
    assert env["receipt_sha256"] == result["source_sha256"]
