"""End-to-end harness tests for certify.hunt_worst_load_3d and certify.replay_regression_loads_3d."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from piginot.cad.importing_3d import generate_3d_box_step
from piginot.certify.failure_regression import (
    FAILURE_REGRESSION_FILENAME,
    MAX_REGRESSION_CASES,
    REGRESSION_REPLAY_FILENAME,
    FaceForceEntry,
    FailureRegressionCase,
    FailureRegressionSuite,
    load_failure_regression_suite,
    save_failure_regression_suite,
    verify_regression_replay_report,
)
from piginot.certify.load_envelope import (
    LOAD_ENVELOPE_FILENAME,
    VertexVerification,
    _build_edit_hints,
    verify_load_envelope_report,
)
from piginot.certify.part_check import PartRequirement
from piginot.harness import FormaMechAgentHarness, HarnessBudget
from piginot.harness.registry import validate_json_schema_args
from piginot.ui.workbench_3d.state_3d import Workbench3DWorkspace

HUNT = "certify.hunt_worst_load_3d"
REPLAY = "certify.replay_regression_loads_3d"


def _ok(
    h: FormaMechAgentHarness, name: str, arguments: dict[str, Any]
) -> dict[str, Any]:
    env = h.invoke(name, arguments)
    assert env.ok, f"{name}: {env.error_message}"
    assert env.result is not None
    return dict(env.result)


def _setup_cantilever(
    root: Path,
    *,
    lx: float = 20.0,
    ly: float = 8.0,
    lz: float = 8.0,
    force_n: tuple[float, float, float] = (0.0, 0.0, -500.0),
    allowable_mpa: float = 10.0,
    safety_factor_target: float = 1.5,
    workspace_dir: str = "study_3d",
) -> tuple[FormaMechAgentHarness, Workbench3DWorkspace, str, str]:
    h = FormaMechAgentHarness(
        root,
        budget=HarnessBudget(
            max_fem_solves=80, max_dofs=200_000, max_training_epochs=10
        ),
    )
    step = root / "part_v1.step"
    generate_3d_box_step(step, lx=lx, ly=ly, lz=lz)
    _ok(
        h,
        "cad.import_3d",
        {
            "step_path": "part_v1.step",
            "workspace_dir": workspace_dir,
            "mesh_size_mm": 7.0,
            "element_type": "tet4",
        },
    )
    ws = Workbench3DWorkspace(root / workspace_dir)
    preview = ws.load_preview()
    assert preview is not None
    groups = preview["face_groups"]
    clamp_tag = str(min(groups, key=lambda g: float(g["centroid_mm"][0]))["face_tag"])
    load_tag = str(max(groups, key=lambda g: float(g["centroid_mm"][0]))["face_tag"])
    _ok(
        h,
        "cad.set_design_brief_3d",
        {
            "workspace_dir": workspace_dir,
            "faces": [
                {"face_tag": clamp_tag, "role": "clamped"},
                {"face_tag": load_tag, "role": "loaded", "force_n": list(force_n)},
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
    return h, ws, clamp_tag, load_tag


def _set_material_allowable(
    h: FormaMechAgentHarness,
    *,
    workspace_dir: str,
    clamp_tag: str,
    load_tag: str,
    force_n: tuple[float, float, float],
    allowable_mpa: float,
    safety_factor_target: float = 1.5,
) -> None:
    _ok(
        h,
        "cad.set_design_brief_3d",
        {
            "workspace_dir": workspace_dir,
            "faces": [
                {"face_tag": clamp_tag, "role": "clamped"},
                {"face_tag": load_tag, "role": "loaded", "force_n": list(force_n)},
            ],
            "material": {
                "name": "upgraded-alloy",
                "youngs_modulus_mpa": 210_000.0,
                "poisson_ratio": 0.3,
                "density_g_per_cm3": 7.85,
                "allowable_von_mises_mpa": allowable_mpa,
            },
            "safety_factor_target": safety_factor_target,
        },
    )


def test_discovery_dry_run_and_check_plan_for_load_envelope_capabilities(
    tmp_path: Path,
) -> None:
    h = FormaMechAgentHarness(
        tmp_path, budget=HarnessBudget(max_fem_solves=20, max_dofs=200_000)
    )
    caps = _ok(h, "discover.capabilities", {"domain": "governance"})
    names = {item["name"] for item in caps["capabilities"]}
    assert HUNT in names
    assert REPLAY in names

    hunt_desc = _ok(h, "discover.describe", {"name": HUNT})
    replay_desc = _ok(h, "discover.describe", {"name": REPLAY})
    for desc in (hunt_desc, replay_desc):
        assert desc["cost_class"] == "SOLVER_ORACLE"
        assert isinstance(desc["input_schema"], dict)
        assert desc["input_schema"].get("additionalProperties") is False
        assert desc.get("epistemic_scope")
        assert "experimental" in str(desc["epistemic_scope"]).lower()

    dry_env = h.invoke(
        HUNT,
        {"max_verified_vertices": 2, "peak_check": "never"},
        dry_run=True,
    )
    assert dry_env.ok and dry_env.dry_run
    assert dry_env.result is not None
    # 1 linear + 2 * 1 nonlinear + 4 sensitivity allowance = 7
    assert dry_env.result["estimated_fem_solves"] == 7

    plan_env = h.invoke(
        "discover.check_plan",
        {
            "steps": [
                {
                    "capability": "cad.generate_sample_3d",
                    "arguments": {
                        "template": "box",
                        "mesh_size_mm": 7.0,
                        "element_type": "tet4",
                    },
                },
                {
                    "capability": "cad.set_design_brief_3d",
                    "arguments": {
                        "faces": [
                            {"face_tag": "face_1", "role": "clamped"},
                            {
                                "face_tag": "face_2",
                                "role": "loaded",
                                "force_n": [0.0, 0.0, -100.0],
                            },
                        ],
                        "material": {"preset": "steel-s355"},
                    },
                },
                {
                    "capability": HUNT,
                    "arguments": {"max_verified_vertices": 2, "peak_check": "never"},
                },
                {
                    "capability": REPLAY,
                    "arguments": {"peak_check": "never"},
                },
            ]
        },
    )
    assert plan_env.ok, plan_env.error_message
    assert plan_env.result is not None
    assert plan_env.result["verdict"] == "READY"
    assert plan_env.result["budget_ok"] is True
    steps = plan_env.result["steps"]
    assert len(steps) == 4
    # hunt_worst_load_3d: 1 + 2 * 1 + 4 sensitivity allowance = 7 (peak_check="never")
    assert steps[2]["estimated_fem_solves"] == 7
    # replay_regression_loads_3d with no saved suite yet: 1 * 1 = 1
    assert steps[3]["estimated_fem_solves"] == 1
    assert plan_env.result["fem_solves_planned"] == 8


def test_end_to_end_hunt_material_upgrade_and_replay_with_ledger_verification(
    tmp_path: Path,
) -> None:
    force = (0.0, 0.0, -500.0)
    h, ws, clamp_tag, load_tag = _setup_cantilever(
        tmp_path, force_n=force, allowable_mpa=10.0, safety_factor_target=1.5
    )

    hunt_env = h.invoke(
        HUNT,
        {
            "workspace_dir": "study_3d",
            "peak_check": "never",
            "save_failures_as_regression": True,
            "max_verified_vertices": 2,
            "envelope_rays": 24,
        },
    )
    assert hunt_env.ok, hunt_env.error_message
    assert hunt_env.result is not None
    hunt_res = hunt_env.result
    assert hunt_res["status"] == "FAILURE_FOUND"
    assert hunt_res["report_path"] == f"study_3d/{LOAD_ENVELOPE_FILENAME}"
    assert (
        hunt_res["regression_suite_path"] == f"study_3d/{FAILURE_REGRESSION_FILENAME}"
    )
    assert hunt_res["regression_cases_saved"] >= 1
    assert hunt_res["regression_suite_case_count"] == hunt_res["regression_cases_saved"]
    assert "certify.replay_regression_loads_3d" in hunt_env.allowed_next_actions
    assert "design.round_corners_3d" in hunt_env.allowed_next_actions

    env_path = ws.root / LOAD_ENVELOPE_FILENAME
    suite_path = ws.root / FAILURE_REGRESSION_FILENAME
    assert env_path.is_file()
    assert suite_path.is_file()

    env_doc = json.loads(env_path.read_text(encoding="utf-8"))
    ok_env, errs_env = verify_load_envelope_report(env_doc)
    assert ok_env, errs_env
    assert hunt_env.receipt_sha256 == env_doc["receipt_sha256"]

    suite = load_failure_regression_suite(suite_path)
    assert suite is not None
    assert len(suite.cases) == hunt_res["regression_suite_case_count"]

    # Upgrade material allowable stress so all saved failure cases now pass.
    _set_material_allowable(
        h,
        workspace_dir="study_3d",
        clamp_tag=clamp_tag,
        load_tag=load_tag,
        force_n=force,
        allowable_mpa=5_000.0,
        safety_factor_target=1.5,
    )

    replay_env = h.invoke(
        REPLAY,
        {"workspace_dir": "study_3d", "peak_check": "never"},
    )
    assert replay_env.ok, replay_env.error_message
    assert replay_env.result is not None
    replay_res = replay_env.result
    assert replay_res["status"] == "PASS"
    assert replay_res["brief_changed_since_discovery"] is True
    assert replay_res["report_path"] == f"study_3d/{REGRESSION_REPLAY_FILENAME}"
    assert "governance.verify_session_ledger" in replay_env.allowed_next_actions

    replay_path = ws.root / REGRESSION_REPLAY_FILENAME
    assert replay_path.is_file()
    replay_doc = json.loads(replay_path.read_text(encoding="utf-8"))
    ok_replay, errs_replay = verify_regression_replay_report(replay_doc)
    assert ok_replay, errs_replay
    assert replay_env.receipt_sha256 == replay_doc["receipt_sha256"]

    ledger_res = _ok(h, "governance.verify_session_ledger", {})
    assert ledger_res["verified"] is True


def test_re_hunt_refuses_tampered_suite_and_supports_replace_and_dedup(
    tmp_path: Path,
) -> None:
    h, ws, _clamp_tag, _load_tag = _setup_cantilever(
        tmp_path, force_n=(0.0, 0.0, -500.0), allowable_mpa=10.0
    )
    first = _ok(
        h,
        HUNT,
        {
            "workspace_dir": "study_3d",
            "peak_check": "never",
            "save_failures_as_regression": True,
            "max_verified_vertices": 2,
            "envelope_rays": 16,
        },
    )
    assert first["status"] == "FAILURE_FOUND"
    expected_count = first["regression_suite_case_count"]
    assert expected_count >= 1

    # Tamper the saved suite on disk and verify fail-closed refusal without overwriting.
    suite_path = ws.root / FAILURE_REGRESSION_FILENAME
    original_doc = json.loads(suite_path.read_text(encoding="utf-8"))
    tampered_doc = dict(original_doc)
    tampered_doc["geometry_id"] = "tampered-geometry-id"
    tampered_bytes = json.dumps(tampered_doc, indent=2).encode("utf-8")
    suite_path.write_bytes(tampered_bytes)

    refused_env = h.invoke(
        HUNT,
        {
            "workspace_dir": "study_3d",
            "peak_check": "never",
            "save_failures_as_regression": True,
            "replace_regression_suite": False,
            "max_verified_vertices": 2,
            "envelope_rays": 16,
        },
    )
    assert not refused_env.ok
    assert suite_path.read_bytes() == tampered_bytes

    # Explicit replace overwrites the tampered suite with a fresh signed suite.
    replaced = _ok(
        h,
        HUNT,
        {
            "workspace_dir": "study_3d",
            "peak_check": "never",
            "save_failures_as_regression": True,
            "replace_regression_suite": True,
            "max_verified_vertices": 2,
            "envelope_rays": 16,
        },
    )
    assert replaced["status"] == "FAILURE_FOUND"
    assert replaced["regression_suite_case_count"] == expected_count
    fresh_suite = load_failure_regression_suite(suite_path)
    assert fresh_suite is not None
    assert len(fresh_suite.cases) == expected_count

    # Identical hunt without replace merges cleanly and does not duplicate cases.
    dedup = _ok(
        h,
        HUNT,
        {
            "workspace_dir": "study_3d",
            "peak_check": "never",
            "save_failures_as_regression": True,
            "replace_regression_suite": False,
            "max_verified_vertices": 2,
            "envelope_rays": 16,
        },
    )
    assert dedup["status"] == "FAILURE_FOUND"
    assert dedup["regression_suite_case_count"] == expected_count
    after_dedup = load_failure_regression_suite(suite_path)
    assert after_dedup is not None
    assert len(after_dedup.cases) == expected_count


def test_in_place_cad_import_carries_suite_and_refuses_lost_face(
    tmp_path: Path,
) -> None:
    h, ws, _clamp_tag, _load_tag = _setup_cantilever(
        tmp_path,
        lx=20.0,
        ly=8.0,
        lz=8.0,
        force_n=(0.0, 0.0, -500.0),
        allowable_mpa=10.0,
    )
    hunt_res = _ok(
        h,
        HUNT,
        {
            "workspace_dir": "study_3d",
            "peak_check": "never",
            "save_failures_as_regression": True,
            "max_verified_vertices": 2,
            "envelope_rays": 16,
        },
    )
    assert hunt_res["status"] == "FAILURE_FOUND"

    # Re-import a compatible STEP (slightly taller, clamped & loaded x-faces stay put).
    compat_step = tmp_path / "part_compat.step"
    generate_3d_box_step(compat_step, lx=20.0, ly=8.0, lz=10.0)
    compat_env = h.invoke(
        "cad.import_3d",
        {
            "step_path": "part_compat.step",
            "workspace_dir": "study_3d",
            "mesh_size_mm": 7.0,
            "element_type": "tet4",
        },
    )
    assert compat_env.ok, compat_env.error_message
    assert compat_env.result is not None
    assert compat_env.result["brief"]["regression_suite"]["status"] == "carried"
    assert f"study_3d/{FAILURE_REGRESSION_FILENAME}" in compat_env.artifact_paths

    replay_ok = h.invoke(REPLAY, {"workspace_dir": "study_3d", "peak_check": "never"})
    assert replay_ok.ok, replay_ok.error_message
    assert replay_ok.result is not None
    assert replay_ok.result["status"] in ("FAIL", "PASS", "UNPROVEN")

    # Re-import an incompatible STEP where the loaded x=+20 face vanished (lx shrunk to 12).
    incompat_step = tmp_path / "part_incompat.step"
    generate_3d_box_step(incompat_step, lx=12.0, ly=8.0, lz=10.0)
    incompat_env = h.invoke(
        "cad.import_3d",
        {
            "step_path": "part_incompat.step",
            "workspace_dir": "study_3d",
            "mesh_size_mm": 7.0,
            "element_type": "tet4",
        },
    )
    assert incompat_env.ok, incompat_env.error_message
    assert incompat_env.result is not None
    assert incompat_env.result["brief"]["regression_suite"]["status"] == "lost"

    replay_refused = h.invoke(
        REPLAY, {"workspace_dir": "study_3d", "peak_check": "never"}
    )
    assert not replay_refused.ok
    assert ws.root.is_dir()


def test_candidate_edit_hints_match_registered_input_schemas(tmp_path: Path) -> None:
    h, _ws, _clamp_tag, _load_tag = _setup_cantilever(
        tmp_path, force_n=(0.0, 0.0, -500.0), allowable_mpa=10.0
    )
    req = PartRequirement(
        allowable_von_mises_mpa=10.0, safety_factor_target=1.5, corner_radius_mm=1.0
    )
    stress_vertex = VertexVerification(
        vertex_index=0,
        coefficients=(1.0, 0.3),
        role="worst_stress",
        converged=True,
        tier0_refused=False,
        verdict="FAIL",
        peak_von_mises_mpa=30.0,
        stress_for_sf_mpa=25.0,
        safety_factor=0.4,
        max_displacement_mm=0.2,
        violates_stress=True,
        violates_displacement=False,
        linear_stress_mpa=28.0,
        linear_vs_nonlinear_stress_ratio=1.12,
        linear_displacement_mm=0.2,
        linear_vs_nonlinear_disp_ratio=1.0,
        peak_status="OK",
        sharp_corners=({"faces": ["f1", "f2"], "radius_mm": 2.1},),
        part_check_receipt_sha256="c" * 64,
        reasons=(),
    )
    disp_vertex = VertexVerification(
        vertex_index=1,
        coefficients=(1.0, -0.3),
        role="worst_displacement",
        converged=True,
        tier0_refused=False,
        verdict="FAIL",
        peak_von_mises_mpa=2.0,
        stress_for_sf_mpa=2.0,
        safety_factor=5.0,
        max_displacement_mm=5.0,
        violates_stress=False,
        violates_displacement=True,
        linear_stress_mpa=2.0,
        linear_vs_nonlinear_stress_ratio=1.0,
        linear_displacement_mm=5.0,
        linear_vs_nonlinear_disp_ratio=1.0,
        peak_status="OK",
        sharp_corners=(),
        part_check_receipt_sha256="d" * 64,
        reasons=(),
    )
    synthetic_hints = [
        *_build_edit_hints(
            (stress_vertex,),
            {
                0: {
                    "face_sensitivities": [
                        {"face_tag": "top", "d_peak_vm_mpa_per_mm": -5.0}
                    ]
                }
            },
            req,
        ),
        *_build_edit_hints((disp_vertex,), {}, req),
    ]
    assert {hint.kind for hint in synthetic_hints} == {
        "round_corners",
        "move_face",
        "reshape_part",
    }
    for hint in synthetic_hints:
        doc = hint.document()
        spec, _ = h.registry.get(str(doc["capability"]))
        validate_json_schema_args(
            spec.name, spec.input_schema, doc["suggested_arguments"]
        )

    hunt_res = _ok(
        h,
        HUNT,
        {
            "workspace_dir": "study_3d",
            "peak_check": "never",
            "max_verified_vertices": 2,
            "envelope_rays": 16,
        },
    )
    assert hunt_res["status"] == "FAILURE_FOUND"
    assert hunt_res["candidate_edit_hints"]
    for doc in hunt_res["candidate_edit_hints"]:
        spec, _ = h.registry.get(str(doc["capability"]))
        validate_json_schema_args(
            spec.name, spec.input_schema, doc["suggested_arguments"]
        )


def test_pin_faces_refused_for_explicit_basis_hunt_and_replay(tmp_path: Path) -> None:
    force = (0.0, 0.0, -500.0)
    h, _ws, clamp_tag, load_tag = _setup_cantilever(
        tmp_path, force_n=force, allowable_mpa=10.0
    )
    # First hunt succeeds on non-pin brief and saves a regression case on load_tag.
    first = _ok(
        h,
        HUNT,
        {
            "workspace_dir": "study_3d",
            "peak_check": "never",
            "save_failures_as_regression": True,
            "max_verified_vertices": 1,
            "envelope_rays": 16,
        },
    )
    assert first["status"] == "FAILURE_FOUND"
    assert first["regression_cases_saved"] >= 1

    # Mark the loaded face as a unilateral pin load in the design brief.
    _ok(
        h,
        "cad.set_design_brief_3d",
        {
            "workspace_dir": "study_3d",
            "faces": [
                {"face_tag": clamp_tag, "role": "clamped"},
                {
                    "face_tag": load_tag,
                    "role": "loaded",
                    "force_n": [-500.0, 0.0, 0.0],
                    "pin": True,
                },
            ],
            "material": {
                "name": "test-steel",
                "youngs_modulus_mpa": 210_000.0,
                "poisson_ratio": 0.3,
                "density_g_per_cm3": 7.85,
                "allowable_von_mises_mpa": 10.0,
            },
            "safety_factor_target": 1.5,
        },
    )

    hunt_refused = h.invoke(
        HUNT,
        {
            "workspace_dir": "study_3d",
            "basis_loads": [
                {
                    "name": "axial",
                    "face_forces": [{"face": load_tag, "force_n": [100.0, 0.0, 0.0]}],
                },
                {
                    "name": "shear",
                    "face_forces": [{"face": load_tag, "force_n": [0.0, 0.0, -100.0]}],
                },
            ],
            "polygon_vertices": [[0.0, -1.0], [1.0, -1.0], [1.0, 1.0], [0.0, 1.0]],
            "peak_check": "never",
        },
    )
    assert not hunt_refused.ok
    assert "pin" in (hunt_refused.error_message or "").lower()

    replay_refused = h.invoke(
        REPLAY,
        {"workspace_dir": "study_3d", "peak_check": "never"},
    )
    assert not replay_refused.ok
    assert "pin" in (replay_refused.error_message or "").lower()


def test_hunt_max_regression_cases_overflow_leaves_load_envelope_untouched(
    tmp_path: Path,
) -> None:
    h, ws, _clamp_tag, load_tag = _setup_cantilever(
        tmp_path, force_n=(0.0, 0.0, -500.0), allowable_mpa=10.0
    )
    mesh = ws.load_mesh()
    assert mesh is not None
    brief_sha = str(
        json.loads((ws.root / "design_brief_3d.json").read_text(encoding="utf-8"))[
            "brief_sha256"
        ]
    )
    # Seed a full MAX_REGRESSION_CASES suite with distinct loads so hunting overflows.
    full_cases = tuple(
        FailureRegressionCase(
            case_id=f"seed-{i:02d}",
            label=f"Seed case {i}",
            face_forces=(
                FaceForceEntry(face=load_tag, force_n=(float(i + 1), 0.0, -10.0)),
            ),
            discovered_on_geometry_id=mesh.mesh_id,
            discovered_on_brief_sha256=brief_sha,
            trigger_qoi="safety_factor",
            discovered_value=0.5,
            limit_value=1.5,
        )
        for i in range(MAX_REGRESSION_CASES)
    )
    suite_path = ws.root / FAILURE_REGRESSION_FILENAME
    save_failure_regression_suite(
        suite_path,
        FailureRegressionSuite(
            geometry_id=mesh.mesh_id,
            cases=full_cases,
            last_brief_sha256=brief_sha,
        ),
    )
    suite_bytes = suite_path.read_bytes()

    env_path = ws.root / LOAD_ENVELOPE_FILENAME
    env_path.parent.mkdir(parents=True, exist_ok=True)
    sentinel = b'{"sentinel": true}\n'
    env_path.write_bytes(sentinel)

    overflow = h.invoke(
        HUNT,
        {
            "workspace_dir": "study_3d",
            "peak_check": "never",
            "save_failures_as_regression": True,
            "replace_regression_suite": False,
            "max_verified_vertices": 1,
            "envelope_rays": 16,
        },
    )
    assert not overflow.ok
    assert "MAX_REGRESSION_CASES" in (overflow.error_message or "")
    assert env_path.read_bytes() == sentinel
    assert suite_path.read_bytes() == suite_bytes
