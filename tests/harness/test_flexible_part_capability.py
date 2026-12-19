"""The part as a reduced flexible body: reduce it, export it beside the robot, refuse stale ones."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from piginot.geometry.mesh3d import make_brick_tet10_mesh
from piginot.harness import FormaMechAgentHarness
from piginot.ui.workbench_3d.state_3d import Workbench3DWorkspace
from piginot.workbench_api.pages import page_for
from tests.harness.test_robot_export_capabilities import _ok, _project

NAME = "robotics.reduce_flexible_part"


def _err(env: Any) -> tuple[str, str]:
    assert not env.ok
    doc = env.document()
    return str(doc["error_code"]), str(doc.get("error_message", ""))


def test_lives_on_the_robotics_page(tmp_path: Path) -> None:
    assert page_for(NAME) == "robotics"
    spec = _ok(
        FormaMechAgentHarness(tmp_path).invoke("discover.describe", {"name": NAME})
    )
    assert spec["cost_class"] == "SOLVER_ORACLE"


def test_reduces_the_part_from_its_brief_and_matches_its_stiffness(
    tmp_path: Path,
) -> None:
    h = _project(tmp_path)
    flex = _ok(h.invoke(NAME, {}))
    assert flex["verdict"] == "REDUCED"
    assert flex["mount_faces"] == ["x_min"] and flex["tool_faces"] == ["x_max"]
    assert flex["files"] == ["robots/part_flexible.json"]
    # TPU 1200 kg/m^3, 60 x 12 x 8 mm.
    assert flex["mass_kg"] == pytest.approx(1200.0 * 60 * 12 * 8 * 1e-9, rel=1e-9)
    assert flex["rigid_body_mass_error_rel"] < 1e-9
    assert flex["size"] == 12 + flex["n_modes"]
    assert "stiffness" not in flex  # the matrices stay in the file
    assert all(m["relative_error"] <= 0.01 for m in flex["clamped_modes"])
    assert flex["clamped_modes"][-1]["frequency_hz"] <= 1000.0
    assert len(flex["lumped_frequencies_hz"]) == 6
    assert flex["claim_level"] == "numerical"
    saved = json.loads((tmp_path / "robots/part_flexible.json").read_text())
    assert saved["receipt_sha256"] == flex["receipt_sha256"]
    # The statics are those of the 6x6 interface stiffness (N/mm, N, N mm/rad there).
    stiff = _ok(h.invoke("robotics.part_interface_stiffness", {}))
    k_mm = np.asarray(stiff["stiffness_6x6"])
    scale = np.ones((6, 6))
    scale[:3, :3] = 1e3  # N/mm to N/m
    scale[3:, 3:] = 1e-3  # N mm/rad to N m/rad; the N/rad blocks stay
    k_si = k_mm * scale
    np.testing.assert_allclose(
        np.asarray(saved["interface_stiffness_si"]),
        k_si,
        rtol=1e-6,
        atol=1e-6 * np.abs(k_si).max(),
    )


def test_export_writes_the_body_beside_the_robot_files(tmp_path: Path) -> None:
    h = _project(tmp_path)
    flex = _ok(h.invoke(NAME, {}))
    _ok(h.invoke("robotics.import_robot", {"builtin": "demo_arm_6dof"}))
    _ok(h.invoke("robotics.mount_part_on_robot", {}))
    exported = _ok(h.invoke("export.robot_model", {"flexible": True}))
    summary = exported["flexible_part"]
    assert summary["part_link"] == "formamech_part"
    assert summary["mount_link"] not in ("", "formamech_part")
    assert summary["n_modes"] == flex["n_modes"]
    assert summary["flexible_body_sha256"] == flex["receipt_sha256"]
    out = tmp_path / exported["output_dir"]
    stem = exported["robot"]
    k = np.loadtxt(out / f"{stem}.flexible_part.stiffness.csv", delimiter=",")
    m = np.loadtxt(out / f"{stem}.flexible_part.mass.csv", delimiter=",")
    assert k.shape == m.shape == (12 + flex["n_modes"],) * 2
    np.testing.assert_allclose(k, k.T, atol=0)
    script = (out / f"{stem}.flexible_part.m").read_text()
    assert "Reduced Order Flexible Solid" in script and "readmatrix" in script
    assert f"{stem}.flexible_part.stiffness.csv" in script
    paths = {f["path"] for f in exported["files"]}
    assert f"{stem}.flexible_part.json" in paths
    assert "no flexible bodies" in summary["note"]
    # The rigid export of the same robot is unchanged by the option's existence.
    plain = _ok(h.invoke("export.robot_model", {"output_dir": "exports/plain"}))
    assert "flexible_part" not in plain


def test_part_only_export_carries_the_body(tmp_path: Path) -> None:
    h = _project(tmp_path)
    _ok(h.invoke(NAME, {}))
    exported = _ok(
        h.invoke(
            "export.robot_model",
            {"part_only": True, "flexible": True, "formats": ["mjcf"]},
        )
    )
    assert exported["flexible_part"]["mount_link"] == "mount"


def test_refusals_say_what_to_run(tmp_path: Path) -> None:
    h = _project(tmp_path)
    _ok(h.invoke("robotics.import_robot", {"builtin": "demo_arm_6dof"}))
    code, msg = _err(h.invoke("export.robot_model", {"flexible": True}))
    assert code == "INVALID_ARGUMENTS" and "mount" in msg
    _ok(h.invoke("robotics.mount_part_on_robot", {}))
    code, msg = _err(h.invoke("export.robot_model", {"flexible": True}))
    assert code == "RESOURCE_NOT_FOUND" and NAME in msg
    _ok(h.invoke(NAME, {}))
    # A new mesh of the part makes the saved body stale.
    ws = Workbench3DWorkspace(tmp_path / "study_3d")
    ws.import_canonical_mesh(
        make_brick_tet10_mesh(60.0, 12.0, 8.0, 12, 2, 2), source="finger"
    )
    code, msg = _err(
        h.invoke(
            "export.robot_model",
            {"part_only": True, "flexible": True, "density_kg_m3": 1200.0},
        )
    )
    assert code == "INVALID_ARGUMENTS" and "another mesh" in msg


def test_escalates_when_the_modes_are_not_enough(tmp_path: Path) -> None:
    h = _project(tmp_path)
    flex = _ok(h.invoke(NAME, {"cutoff_hz": 5000.0, "max_modes": 4}))
    assert flex["verdict"] == "ESCALATED"
    assert flex["full_model_frequencies_hz"]
    assert any("max_modes" in n for n in flex["notes"])
    code, msg = _err(
        h.invoke("export.robot_model", {"part_only": True, "flexible": True})
    )
    assert code == "INVALID_ARGUMENTS" and "ESCALATED" in msg


def test_needs_faces_and_material(tmp_path: Path) -> None:
    h = _project(tmp_path, brief=False)
    code, msg = _err(h.invoke(NAME, {"density_kg_m3": 1200.0}))
    assert code == "INVALID_ARGUMENTS" and "design brief" in msg
