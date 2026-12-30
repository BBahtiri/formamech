"""Tests for integrating permanent failure regression replay into certify.check_revision_3d."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from piginot.certify import revision_check as rc
from piginot.certify.failure_regression import (
    FAILURE_REGRESSION_FILENAME,
    REGRESSION_REPLAY_FILENAME,
    FaceForceEntry,
    FailureRegressionCase,
    FailureRegressionSuite,
    load_failure_regression_suite,
    save_failure_regression_suite,
    verify_regression_replay_report,
)
from piginot.harness import FormaMechAgentHarness, HarnessBudget
from piginot.ui.workbench_3d.state_3d import Workbench3DWorkspace

CHECK = "certify.check_revision_3d"


def _ok(
    h: FormaMechAgentHarness, name: str, arguments: dict[str, Any]
) -> dict[str, Any]:
    env = h.invoke(name, arguments)
    assert env.ok, f"{name}: {env.error_message}"
    return dict(env.result or {})


def _make_box_step(
    path: Path, *, lx: float = 20.0, ly: float = 8.0, lz: float = 8.0
) -> Path:
    from piginot.cad.importing_3d import generate_3d_box_step

    return generate_3d_box_step(path, lx=lx, ly=ly, lz=lz)


def _setup_cantilever(
    root: Path,
    *,
    lx: float = 20.0,
    ly: float = 8.0,
    lz: float = 8.0,
    force_n: tuple[float, float, float] = (0.0, 0.0, -50.0),
    allowable_mpa: float = 250.0,
    safety_factor_target: float = 1.5,
) -> tuple[FormaMechAgentHarness, Workbench3DWorkspace, str, str, str]:
    """Create a STEP cantilever part workspace and return (harness, ws, clamp, load, top)."""
    h = FormaMechAgentHarness(
        root,
        budget=HarnessBudget(
            max_fem_solves=80, max_dofs=200_000, max_training_epochs=10
        ),
    )
    _make_box_step(root / "part_v1.step", lx=lx, ly=ly, lz=lz)
    _ok(
        h,
        "cad.import_3d",
        {
            "step_path": "part_v1.step",
            "workspace_dir": "part",
            "mesh_size_mm": 7.0,
            "element_type": "tet4",
        },
    )
    ws = Workbench3DWorkspace(root / "part")
    preview = ws.load_preview()
    assert preview is not None
    groups = preview["face_groups"]
    clamp_tag = min(groups, key=lambda g: float(g["centroid_mm"][0]))["face_tag"]
    load_tag = max(groups, key=lambda g: float(g["centroid_mm"][0]))["face_tag"]
    top_tag = max(groups, key=lambda g: float(g["centroid_mm"][2]))["face_tag"]
    _ok(
        h,
        "cad.set_design_brief_3d",
        {
            "workspace_dir": "part",
            "faces": [
                {"face_tag": str(clamp_tag), "role": "clamped"},
                {"face_tag": str(load_tag), "role": "loaded", "force_n": list(force_n)},
            ],
            "material": {
                "name": "test-steel",
                "youngs_modulus_mpa": 210_000.0,
                "poisson_ratio": 0.3,
                "density_g_per_cm3": 7.85,
                "allowable_von_mises_mpa": allowable_mpa,
            },
            "safety_factor_target": safety_factor_target,
        },
    )
    return h, ws, str(clamp_tag), str(load_tag), str(top_tag)


def _brief_sha(ws: Workbench3DWorkspace) -> str:
    doc = json.loads((ws.root / "design_brief_3d.json").read_text(encoding="utf-8"))
    return str(doc["brief_sha256"])


def _row_by_id(result: dict[str, Any], row_id: str) -> dict[str, Any]:
    for row in result["rows"]:
        if row["id"] == row_id:
            return dict(row)
    raise AssertionError(
        f"row {row_id!r} not found in {[r['id'] for r in result['rows']]}"
    )


def _make_case(
    ws: Workbench3DWorkspace,
    *,
    case_id: str,
    face_tag: str,
    force_n: tuple[float, float, float],
    label: str = "Lateral overload",
) -> FailureRegressionCase:
    mesh = ws.load_mesh()
    assert mesh is not None
    return FailureRegressionCase(
        case_id=case_id,
        label=label,
        face_forces=(FaceForceEntry(face=face_tag, force_n=force_n),),
        discovered_on_geometry_id=mesh.mesh_id,
        discovered_on_brief_sha256=_brief_sha(ws),
        trigger_qoi="safety_factor",
        discovered_value=0.9,
        limit_value=1.5,
    )


def _write_suite(
    ws: Workbench3DWorkspace, cases: list[FailureRegressionCase]
) -> FailureRegressionSuite:
    mesh = ws.load_mesh()
    assert mesh is not None
    suite = FailureRegressionSuite(
        geometry_id=mesh.mesh_id,
        cases=tuple(cases),
        last_brief_sha256=_brief_sha(ws),
    )
    save_failure_regression_suite(ws.root / FAILURE_REGRESSION_FILENAME, suite)
    return suite


def _synthetic_suite() -> FailureRegressionSuite:
    case = FailureRegressionCase(
        case_id="worst-case-1",
        label="Bending peak",
        face_forces=(FaceForceEntry(face="face-0002", force_n=(0.0, 0.0, -500.0)),),
        discovered_on_geometry_id="geom-a",
        discovered_on_brief_sha256="brief-a",
        trigger_qoi="safety_factor",
        discovered_value=0.8,
        limit_value=1.5,
    )
    return FailureRegressionSuite(
        geometry_id="geom-a",
        cases=(case,),
        last_brief_sha256="brief-a",
    )


def test_regression_load_cases_row_all_states() -> None:
    suite = _synthetic_suite()

    # 1. None
    assert (
        rc.regression_load_cases_row(None, None, unchanged=False, blocked=False) is None
    )

    # 2. suite_edited
    edited = rc.regression_load_cases_row(
        suite, None, unchanged=False, blocked=False, suite_edited=True
    )
    assert edited is not None
    assert edited["id"] == "regression-load-cases"
    assert edited["label"] == "Saved failure load cases"
    assert edited["decision"] == rc.REVIEW
    assert edited["before"] == "edited"
    assert edited["after"] == "not replayed"
    assert edited["limit"] == "all saved failure cases pass"
    assert "receipt" in edited["why"]
    assert edited["next_capabilities"] == ["certify.hunt_worst_load_3d"]
    assert edited["qoi"] is None and edited["change_percent"] is None

    # 3. blocked
    blocked = rc.regression_load_cases_row(suite, None, unchanged=False, blocked=True)
    assert blocked is not None
    assert blocked["decision"] == rc.SOLVE_AGAIN
    assert blocked["before"] == "1 saved case"
    assert blocked["after"] == "not replayed"
    assert blocked["next_capabilities"] == ["cad.set_design_brief_3d"]

    # 4. unmapped_reason
    unmapped = rc.regression_load_cases_row(
        suite,
        None,
        unchanged=False,
        blocked=False,
        unmapped_reason="face-0005 vanished",
    )
    assert unmapped is not None
    assert unmapped["decision"] == rc.REVIEW
    assert unmapped["after"] == "face not found"
    assert "face-0005 vanished" in unmapped["why"]
    assert unmapped["next_capabilities"] == ["certify.hunt_worst_load_3d"]

    # 5. PASS (changed and unchanged wording)
    passed_new = rc.regression_load_cases_row(
        suite, {"status": "PASS", "outcomes": []}, unchanged=False, blocked=False
    )
    assert passed_new is not None
    assert passed_new["decision"] == rc.PASS
    assert passed_new["after"] == "1/1 pass"
    assert "new shape" in passed_new["why"]
    assert passed_new["next_capabilities"] == []

    passed_same = rc.regression_load_cases_row(
        suite, {"status": "PASS", "outcomes": []}, unchanged=True, blocked=False
    )
    assert passed_same is not None
    assert passed_same["decision"] == rc.PASS
    assert "same shape" in passed_same["why"]

    # 6. FAIL
    failed = rc.regression_load_cases_row(
        suite,
        {
            "status": "FAIL",
            "outcomes": [
                {
                    "case_id": "worst-case-1",
                    "status": "FAIL",
                    "safety_factor": 0.72,
                    "max_displacement_mm": 0.85,
                }
            ],
        },
        unchanged=False,
        blocked=False,
    )
    assert failed is not None
    assert failed["decision"] == rc.FAIL
    assert failed["after"] == "1/1 fail"
    assert "worst-case-1" in failed["why"]
    assert "0.72" in failed["why"]
    assert failed["next_capabilities"] == [
        "design.reshape_part_3d",
        "design.round_corners_3d",
        "certify.replay_regression_loads_3d",
    ]

    # 7. UNPROVEN
    unproven = rc.regression_load_cases_row(
        suite, {"status": "UNPROVEN", "outcomes": []}, unchanged=False, blocked=False
    )
    assert unproven is not None
    assert unproven["decision"] == rc.SOLVE_AGAIN
    assert unproven["after"] == "unproven"
    assert unproven["next_capabilities"] == ["certify.replay_regression_loads_3d"]

    # 8. REFUSED
    refused = rc.regression_load_cases_row(
        suite, {"status": "REFUSED", "outcomes": []}, unchanged=False, blocked=False
    )
    assert refused is not None
    assert refused["decision"] == rc.REVIEW
    assert refused["after"] == "refused"
    assert refused["next_capabilities"] == ["certify.replay_regression_loads_3d"]


def test_check_revision_carries_and_replays_saved_failure_cases(tmp_path: Path) -> None:
    pytest.importorskip("gmsh")
    # Baseline cantilever: 20 x 8 x 6 mm (nominal load small so brief passes,
    # saved lateral overload calibrated so it fails on lz<=6 and passes on lz=8.0).
    h, ws, _clamp_tag, load_tag, _top_tag = _setup_cantilever(
        tmp_path,
        lx=20.0,
        ly=8.0,
        lz=6.0,
        force_n=(0.0, 0.0, -50.0),
        allowable_mpa=250.0,
        safety_factor_target=1.5,
    )
    # Saved lateral overload calibrated against exact FEM on lx=20, ly=8:
    # - lz=6.0 -> SF ~ 1.13 (< 1.5, FAIL)
    # - lz=4.8 -> SF ~ 0.81 (< 1.5, FAIL)
    # - lz=8.0 -> SF ~ 1.92 (> 1.5, PASS)
    # while keeping clamp (x=0) and tip (x=20) faces within same_place tolerance.
    _write_suite(
        ws,
        [
            _make_case(
                ws,
                case_id="lateral-overload",
                face_tag=load_tag,
                force_n=(0.0, 0.0, -700.0),
                label="Saved heavy vertical tip load",
            )
        ],
    )

    _make_box_step(tmp_path / "part_v2_thicker.step", lx=20.0, ly=8.0, lz=8.0)
    _make_box_step(tmp_path / "part_v2_thinner.step", lx=20.0, ly=8.0, lz=4.8)
    (tmp_path / "part_v1_same.step").write_bytes(
        (tmp_path / "part_v1.step").read_bytes()
    )

    thicker = _ok(
        h,
        CHECK,
        {
            "workspace_dir": "part",
            "step_path": "part_v2_thicker.step",
            "revision_dir": "rev_thicker",
        },
    )
    thicker_suite_path = tmp_path / "rev_thicker" / FAILURE_REGRESSION_FILENAME
    thicker_replay_path = tmp_path / "rev_thicker" / REGRESSION_REPLAY_FILENAME
    assert thicker_suite_path.is_file()
    assert thicker_replay_path.is_file()
    carried = load_failure_regression_suite(thicker_suite_path)
    assert carried is not None
    assert carried.geometry_id == thicker["after"]["geometry_id"]
    replay_doc = json.loads(thicker_replay_path.read_text(encoding="utf-8"))
    ok_replay, errs = verify_regression_replay_report(replay_doc)
    assert ok_replay, errs
    assert replay_doc["suite_sha256"] == carried.suite_sha256
    reg_row = _row_by_id(thicker, "regression-load-cases")
    assert reg_row["decision"] == rc.PASS, reg_row
    assert any(
        e["name"] == "Saved failure load cases" for e in thicker["earlier_results"]
    )

    thinner = _ok(
        h,
        CHECK,
        {
            "workspace_dir": "part",
            "step_path": "part_v2_thinner.step",
            "revision_dir": "rev_thinner",
        },
    )
    thin_reg_row = _row_by_id(thinner, "regression-load-cases")
    assert thin_reg_row["decision"] == rc.FAIL, thin_reg_row
    assert thinner["decision"] == rc.FAIL

    # Unchanged STEP run twice: second run reuses cached regression_replay.json with 0 solves.
    same_first = _ok(
        h, CHECK, {"workspace_dir": "part", "step_path": "part_v1_same.step"}
    )
    assert (ws.root / REGRESSION_REPLAY_FILENAME).is_file()
    assert _row_by_id(same_first, "regression-load-cases")["decision"] == rc.FAIL
    same_second = _ok(
        h, CHECK, {"workspace_dir": "part", "step_path": "part_v1_same.step"}
    )
    assert same_second["solves"] == 0
    assert _row_by_id(same_second, "regression-load-cases")["decision"] == rc.FAIL


def test_check_revision_by_person_remaps_and_vanished_regression_face_degrades_row_only(
    tmp_path: Path,
) -> None:
    pytest.importorskip("gmsh")
    h, ws, clamp_tag, load_tag, top_tag = _setup_cantilever(
        tmp_path,
        lx=20.0,
        ly=8.0,
        lz=6.0,
        force_n=(0.0, 0.0, -50.0),
        allowable_mpa=250.0,
        safety_factor_target=1.5,
    )
    _make_box_step(tmp_path / "part_v2_thicker.step", lx=20.0, ly=8.0, lz=8.0)

    # Case A: by_person=True (explicit faces => moved_faces == {}).
    # Saved regression case sits on load_tag (x=20), which still lies at x=20 on lz=8.
    _write_suite(
        ws,
        [
            _make_case(
                ws,
                case_id="tip-overload",
                face_tag=load_tag,
                force_n=(0.0, 0.0, -700.0),
            )
        ],
    )
    by_person = _ok(
        h,
        CHECK,
        {
            "workspace_dir": "part",
            "step_path": "part_v2_thicker.step",
            "revision_dir": "rev_person",
            "faces": [
                {"face_tag": clamp_tag, "role": "clamped"},
                {
                    "face_tag": load_tag,
                    "role": "loaded",
                    "force_n": [0.0, 0.0, -50.0],
                },
            ],
        },
    )
    assert by_person["load_case"]["carried"] is False
    assert by_person["load_case"]["faces"] == {}
    row_a = _row_by_id(by_person, "regression-load-cases")
    assert row_a["decision"] in (rc.PASS, rc.FAIL), row_a
    assert row_a["decision"] == rc.PASS, row_a

    # Case B: vanished custom regression face (top face at z=6 moves to z=8 while
    # nominal clamp at x=0 and load at x=20 stay at the same place).
    _write_suite(
        ws,
        [
            _make_case(
                ws,
                case_id="top-side-push",
                face_tag=top_tag,
                force_n=(0.0, 0.0, -800.0),
                label="Side face load that vanishes on revision",
            )
        ],
    )
    vanished = _ok(
        h,
        CHECK,
        {
            "workspace_dir": "part",
            "step_path": "part_v2_thicker.step",
            "revision_dir": "rev_vanished",
        },
    )
    assert vanished["decision"] != rc.BLOCKED
    assert vanished["blocked_reason"] is None
    assert _row_by_id(vanished, "part-check")["decision"] == rc.PASS
    row_b = _row_by_id(vanished, "regression-load-cases")
    assert row_b["decision"] == rc.REVIEW
    assert row_b["after"] == "face not found"

    # Case C: tampered failure_regression_cases.json on old workspace.
    suite_path = ws.root / FAILURE_REGRESSION_FILENAME
    raw = json.loads(suite_path.read_text(encoding="utf-8"))
    raw["cases"][0]["label"] = "Tampered label"
    suite_path.write_text(json.dumps(raw), encoding="utf-8")

    tampered = _ok(
        h,
        CHECK,
        {
            "workspace_dir": "part",
            "step_path": "part_v2_thicker.step",
            "revision_dir": "rev_tampered",
        },
    )
    assert tampered["decision"] != rc.BLOCKED
    assert tampered["blocked_reason"] is None
    assert _row_by_id(tampered, "part-check")["decision"] == rc.PASS
    row_c = _row_by_id(tampered, "regression-load-cases")
    assert row_c["decision"] == rc.REVIEW
    assert row_c["before"] == "edited"
    assert "receipt" in row_c["why"]


def test_check_revision_ahead_includes_saved_regression_solves(tmp_path: Path) -> None:
    pytest.importorskip("gmsh")
    h, ws, _clamp_tag, load_tag, _top_tag = _setup_cantilever(tmp_path)
    _make_box_step(tmp_path / "part_v2.step", lx=20.0, ly=8.0, lz=10.0)

    before_dry = h.invoke(
        CHECK,
        {"workspace_dir": "part", "step_path": "part_v2.step"},
        dry_run=True,
    )
    assert before_dry.ok and before_dry.result is not None
    base_solves = int(before_dry.result["estimated_fem_solves"])

    _write_suite(
        ws,
        [
            _make_case(
                ws, case_id="case-1", face_tag=load_tag, force_n=(0.0, 0.0, -400.0)
            ),
            _make_case(
                ws, case_id="case-2", face_tag=load_tag, force_n=(0.0, -300.0, -200.0)
            ),
        ],
    )
    after_dry = h.invoke(
        CHECK,
        {"workspace_dir": "part", "step_path": "part_v2.step"},
        dry_run=True,
    )
    assert after_dry.ok and after_dry.result is not None
    assert int(after_dry.result["estimated_fem_solves"]) == base_solves + 2


def test_check_revision_preserves_extra_cases_and_refuses_tampered_target_suite(
    tmp_path: Path,
) -> None:
    pytest.importorskip("gmsh")
    h, ws, _clamp_tag, load_tag, _top_tag = _setup_cantilever(
        tmp_path,
        lx=20.0,
        ly=8.0,
        lz=6.0,
        force_n=(0.0, 0.0, -50.0),
        allowable_mpa=250.0,
        safety_factor_target=1.5,
    )
    _write_suite(
        ws,
        [
            _make_case(
                ws,
                case_id="carried-case",
                face_tag=load_tag,
                force_n=(0.0, 0.0, -300.0),
                label="Carried from v1",
            )
        ],
    )
    _make_box_step(tmp_path / "part_v2.step", lx=20.0, ly=8.0, lz=8.0)

    first = _ok(
        h,
        CHECK,
        {
            "workspace_dir": "part",
            "step_path": "part_v2.step",
            "revision_dir": "rev_reuse",
        },
    )
    rev_ws = Workbench3DWorkspace(tmp_path / "rev_reuse")
    rev_suite_path = rev_ws.root / FAILURE_REGRESSION_FILENAME
    rev_suite = load_failure_regression_suite(rev_suite_path)
    assert rev_suite is not None
    assert len(rev_suite.cases) == 1
    carried_id = rev_suite.cases[0].case_id

    extra_case = FailureRegressionCase(
        case_id="rev2-extra",
        label="Extra case hunted on rev2",
        face_forces=(FaceForceEntry(face=load_tag, force_n=(0.0, -150.0, -200.0)),),
        discovered_on_geometry_id=first["after"]["geometry_id"],
        discovered_on_brief_sha256=_brief_sha(rev_ws),
        trigger_qoi="safety_factor",
        discovered_value=1.1,
        limit_value=1.5,
    )
    rev_suite_with_extra = rev_suite.with_merged_cases(
        (extra_case,), brief_sha256=_brief_sha(rev_ws)
    )
    save_failure_regression_suite(rev_suite_path, rev_suite_with_extra)

    rerun = _ok(
        h,
        CHECK,
        {
            "workspace_dir": "part",
            "step_path": "part_v2.step",
            "revision_dir": "rev_reuse",
        },
    )
    after_suite = load_failure_regression_suite(rev_suite_path)
    assert after_suite is not None
    ids = {c.case_id for c in after_suite.cases}
    assert {carried_id, "rev2-extra"} <= ids
    assert len(after_suite.cases) == 2
    replay_doc = json.loads(
        (rev_ws.root / REGRESSION_REPLAY_FILENAME).read_text(encoding="utf-8")
    )
    ok_replay, errs = verify_regression_replay_report(replay_doc)
    assert ok_replay, errs
    assert len(replay_doc["outcomes"]) == 2
    assert replay_doc["suite_sha256"] == after_suite.suite_sha256
    assert _row_by_id(rerun, "regression-load-cases")["decision"] in (rc.PASS, rc.FAIL)

    # Tampered suite in reused revision_dir must NOT be overwritten; row degrades to REVIEW.
    tampered_doc = json.loads(rev_suite_path.read_text(encoding="utf-8"))
    tampered_doc["cases"][0]["label"] = "Tampered on rev2"
    tampered_bytes = json.dumps(tampered_doc, indent=2).encode("utf-8")
    rev_suite_path.write_bytes(tampered_bytes)

    degraded = _ok(
        h,
        CHECK,
        {
            "workspace_dir": "part",
            "step_path": "part_v2.step",
            "revision_dir": "rev_reuse",
        },
    )
    assert rev_suite_path.read_bytes() == tampered_bytes
    row = _row_by_id(degraded, "regression-load-cases")
    assert row["decision"] == rc.REVIEW
    assert "cannot be merged" in row["why"]
