"""The bushing workflow through the agent harness: geometry, calibration, export."""

from __future__ import annotations

import json
from pathlib import Path

from piginot.harness import FormaMechAgentHarness, HarnessBudget
from piginot.ui.workbench_3d.state_3d import Workbench3DWorkspace


def test_bushing_workflow_end_to_end(tmp_path: Path) -> None:
    h = FormaMechAgentHarness(tmp_path, budget=HarnessBudget(max_fem_solves=16))
    geo = h.invoke(
        "cad.generate_bushing_3d",
        {
            "workspace_dir": "study_3d",
            "n_radial": 2,
            "n_circumferential": 16,
            "n_axial": 4,
        },
    )
    assert geo.ok, geo.error_message
    ws = Workbench3DWorkspace(tmp_path / "study_3d")
    assert ws.load_mesh() is not None
    state = ws.load_state()
    assert state is not None
    kinds = {a["face_tag"]: a["kind"] for a in state["assignments"]}
    assert kinds["outer_sleeve"] == "fixed" and kinds["inner_sleeve"] == "dirichlet"
    assert "validate.calibrate_bushing_twin" in geo.allowed_next_actions

    cal = h.invoke(
        "validate.calibrate_bushing_twin", {"bushing": "bush1", "specimen": "DYN1"}
    )
    assert cal.ok, cal.error_message
    res = cal.result
    assert res["claim"]["level"] == "calibrated-and-held-out"
    assert res["data"]["n_held_out"] == 63
    assert res["held_out"]["hybrid"]["stiffness_error_max_rel"] < 0.05
    assert "fields" not in res["geometry"]
    assert (tmp_path / res["geometry"]["fields_npz"]).is_file()
    assert (
        json.loads((tmp_path / res["twin_path"]).read_text())["schema"]
        == "formamech.bushing-flagship-v1"
    )
    assert cal.receipt_sha256

    exp = h.invoke("export.bushing_material", {"verify": False, "name": "bush1"})
    assert exp.ok, exp.error_message
    assert (tmp_path / exp.result["files"]["abaqus"]).is_file()


def test_direction_must_exist(tmp_path: Path) -> None:
    h = FormaMechAgentHarness(tmp_path)
    env = h.invoke(
        "validate.calibrate_bushing_twin",
        {
            "bushing": "bush3",
            "specimen": "DYN1_X",
            "direction": "radial",
            "with_geometry": False,
        },
    )
    assert not env.ok
    assert "direction" in (env.error_message or "")


def test_calibration_never_replaces_another_part(tmp_path: Path) -> None:
    from piginot.geometry.bushing import BushingGeometry, make_bushing_mesh

    ws = Workbench3DWorkspace(tmp_path / "study_3d")
    # Any part that was not built by cad.generate_bushing_3d (here: a mesh imported directly).
    other = make_bushing_mesh(
        BushingGeometry(), n_radial=1, n_circumferential=8, n_axial=1
    )
    ws.import_canonical_mesh(other, source="someone else's part")
    before = ws.mesh_path.read_bytes()
    h = FormaMechAgentHarness(tmp_path)
    env = h.invoke("validate.calibrate_bushing_twin", {"workspace_dir": "study_3d"})
    assert not env.ok
    assert env.error_code == "INVALID_ARGUMENTS"
    assert "not a bushing" in (env.error_message or "")
    assert ws.mesh_path.read_bytes() == before
    ok = h.invoke(
        "validate.calibrate_bushing_twin",
        {"workspace_dir": "study_3d", "with_geometry": False},
    )
    assert ok.ok and ok.result["geometry"] is None


def test_calibration_from_your_own_csv(tmp_path: Path) -> None:
    from tests.elastomer.test_bushing_flagship import _points

    rows = ["amplitude_mm,frequency_hz,dynamic_stiffness_n_per_mm,loss_angle_deg"]
    rows += [
        f"{p.amplitude_nominal_mm},{p.frequency_hz},{p.dynamic_stiffness_n_per_mm},{p.loss_angle_deg}"
        for p in _points()
    ]
    (tmp_path / "my_tests.csv").write_text("\n".join(rows), encoding="utf-8")
    h = FormaMechAgentHarness(tmp_path)
    env = h.invoke(
        "validate.calibrate_bushing_twin",
        {"csv_path": "my_tests.csv", "with_geometry": False},
    )
    assert env.ok, env.error_message
    assert env.result["data"]["source"] == "your tests"
    assert env.result["held_out"]["hybrid"]["stiffness_error_max_rel"] < 0.05


def test_specimen_split_holds_out_the_rest_of_the_batch(tmp_path: Path) -> None:
    h = FormaMechAgentHarness(tmp_path)
    env = h.invoke(
        "validate.calibrate_bushing_twin",
        {
            "bushing": "bush1",
            "specimen": "DYN2",
            "split": "specimen",
            "with_geometry": False,
        },
    )
    assert env.ok, env.error_message
    split = env.result["split"]
    assert split["calibration_specimen"] == "DYN2"
    assert split["held_out_specimens"] == ["DYN1", "DYN3"]
    assert env.result["data"]["n_calibration"] == 168
    assert env.result["data"]["n_held_out"] == 336
    # Two nominally identical bushings differ by more than the 5 % target.
    assert env.result["held_out"]["hybrid"]["stiffness_error_max_rel"] > 0.05
    # One specimen cannot bound the spread between specimens: no conformal bound.
    assert env.result["conformal"]["available"] is False
    assert "more than one calibration specimen" in env.result["conformal"]["reason"]


def test_specimen_split_from_your_own_csv(tmp_path: Path) -> None:
    from piginot.datasets import paderborn_bushings as pb

    doc = pb.load_bundled_characteristics()
    rows = [
        "amplitude_mm,frequency_hz,dynamic_stiffness_n_per_mm,loss_angle_deg,specimen"
    ]
    rows += [
        f"{p.amplitude_nominal_mm},{p.frequency_hz},{p.dynamic_stiffness_n_per_mm},"
        f"{p.loss_angle_deg},{p.specimen}"
        for p in pb.characteristic_points(doc, "bush1", ["DYN1", "DYN3"])
    ]
    (tmp_path / "batch.csv").write_text("\n".join(rows), encoding="utf-8")
    h = FormaMechAgentHarness(tmp_path)
    env = h.invoke(
        "validate.calibrate_bushing_twin",
        {
            "csv_path": "batch.csv",
            "specimen": "DYN3",
            "split": "specimen",
            "with_geometry": False,
        },
    )
    assert env.ok, env.error_message
    assert env.result["split"]["calibration_specimen"] == "DYN3"
    assert env.result["split"]["held_out_specimens"] == ["DYN1"]
    missing = h.invoke(
        "validate.calibrate_bushing_twin",
        {
            "csv_path": "batch.csv",
            "specimen": "DYN2",
            "split": "specimen",
            "with_geometry": False,
        },
    )
    assert not missing.ok
    assert missing.error_code == "INVALID_ARGUMENTS"
    assert "not 'DYN2'" in (missing.error_message or "")
