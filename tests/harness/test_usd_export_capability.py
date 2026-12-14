"""``export.usd_3d``: the harness capability behind the Deliver page's USD export."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

from piginot.harness import FormaMechAgentHarness, HarnessBudget
from piginot.ui.workbench_3d.state_3d import Workbench3DWorkspace

_NODES = [[0.0, 0.0, 0.0], [10.0, 0.0, 0.0], [0.0, 10.0, 0.0], [0.0, 0.0, 10.0]]


def _study(root: Path, *, with_results: bool, unit: str = "mm") -> None:
    """A one-tet 3D study, written the way the Geometry and Analysis pages store it."""
    ws = Workbench3DWorkspace(root / "study_3d")
    ws.mesh_path.parent.mkdir(parents=True, exist_ok=True)
    ws.mesh_path.write_text(
        json.dumps(
            {
                "nodes": _NODES,
                "cells": [[0, 1, 2, 3]],
                "cell_type": "tet4",
                "surface_triangles": [[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]],
                "semantic_face_tags": {},
                "unit": unit,
            }
        ),
        encoding="utf-8",
    )
    if with_results:
        ws.results_dir.mkdir(parents=True, exist_ok=True)
        np.savez(
            ws.results_dir / "latest_fem_3d.npz",
            nodal_displacement=np.array(
                [[0, 0, 0], [0.5, 0, 0], [0, 0.2, 0], [0, 0, -0.3]]
            ),
            nodal_von_mises_mpa=np.array([1.0, 4.0, 2.0, 3.0]),
        )


def _harness(tmp_path: Path) -> FormaMechAgentHarness:
    ws = tmp_path / "ws"
    ws.mkdir()
    return FormaMechAgentHarness(ws, budget=HarnessBudget(max_fem_solves=2))


def test_the_capability_writes_a_usd_layer_that_carries_its_provenance(
    tmp_path: Path,
) -> None:
    harness = _harness(tmp_path)
    _study(tmp_path / "ws", with_results=True)
    env = harness.invoke(
        "export.usd_3d",
        {"workspace_dir": "study_3d", "output_path": "exports/part.usda"},
    )
    assert env.ok is True, env.error_code
    assert env.result is not None
    out = tmp_path / "ws" / "exports" / "part.usda"
    raw = out.read_bytes()
    assert env.result["file_sha256"] == hashlib.sha256(raw).hexdigest()
    assert env.receipt_sha256 == env.result["file_sha256"]
    assert env.result["output_path"] == "exports/part.usda"
    assert env.result["results_included"] is True
    assert "exports/part.usda" in env.artifact_paths
    assert harness.fem_solves_used == 0

    pytest.importorskip("pxr.Usd")
    from pxr import Usd, UsdGeom

    stage = Usd.Stage.Open(str(out))
    assert UsdGeom.GetStageMetersPerUnit(stage) == pytest.approx(0.001)
    meta = stage.GetRootLayer().customLayerData
    npz = tmp_path / "ws" / "study_3d" / "results_3d" / "latest_fem_3d.npz"
    assert meta["resultsSha256"] == hashlib.sha256(npz.read_bytes()).hexdigest()
    assert meta["exportedBy"] == "export.usd_3d"
    assert "Not an experimental validation" in meta["scope"]
    assert "meshSha256" in meta
    # Relative paths only: the layer must not leak where the project lives on disk.
    assert str(tmp_path) not in raw.decode("ascii")


def test_a_study_without_results_still_exports_its_mesh(tmp_path: Path) -> None:
    harness = _harness(tmp_path)
    _study(tmp_path / "ws", with_results=False)
    env = harness.invoke("export.usd_3d", {"output_path": "exports/mesh.usda"})
    assert env.ok is True, env.error_code
    assert env.result is not None
    assert env.result["results_included"] is False
    assert env.result["frame_count"] == 1


def test_a_length_unit_in_metres_is_written_as_such(tmp_path: Path) -> None:
    harness = _harness(tmp_path)
    _study(tmp_path / "ws", with_results=False, unit="m")
    env = harness.invoke("export.usd_3d", {"output_path": "exports/m.usda"})
    assert env.ok is True, env.error_code
    assert env.result is not None
    assert env.result["meters_per_unit"] == 1.0


@pytest.mark.parametrize(
    ("args", "code"),
    [
        ({"output_path": "../escape.usda"}, "SANDBOX_VIOLATION"),
        ({"output_path": "exports/part.usdc"}, "INVALID_ARGUMENTS"),
        (
            {"output_path": "exports/p.usda", "displacement_scale": 0.0},
            "INVALID_ARGUMENTS",
        ),
    ],
)
def test_bad_requests_are_refused_with_a_recovery_hint(
    tmp_path: Path, args: dict[str, object], code: str
) -> None:
    harness = _harness(tmp_path)
    _study(tmp_path / "ws", with_results=True)
    env = harness.invoke("export.usd_3d", args)
    assert env.ok is False
    assert env.error_code == code
    assert env.recovery_hint


def test_a_missing_study_is_a_not_found_refusal(tmp_path: Path) -> None:
    env = _harness(tmp_path).invoke("export.usd_3d", {"output_path": "exports/a.usda"})
    assert env.ok is False
    assert env.error_code == "RESOURCE_NOT_FOUND"
