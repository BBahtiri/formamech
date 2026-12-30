"""Permanent failure regression suite and in-place CAD remapping tests (Task 2)."""

from __future__ import annotations

import copy
import hashlib
import json
import math
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from piginot.certify.failure_regression import (
    FAILURE_REGRESSION_FILENAME,
    FAILURE_REGRESSION_REPLAY_SCHEMA,
    FAILURE_REGRESSION_SUITE_SCHEMA,
    MAX_REGRESSION_CASES,
    FaceForceEntry,
    FailureRegressionCase,
    FailureRegressionError,
    FailureRegressionSuite,
    face_forces_to_tractions,
    load_failure_regression_suite,
    replay_regression_suite,
    save_failure_regression_suite,
    verify_regression_replay_report,
)
from piginot.certify.part_check import PartRequirement, face_areas_mm2
from piginot.contracts.canonical import canonical_json_bytes
from piginot.fem.backend_3d import DirichletBC3D, FemRequest3D, FemResult3D
from piginot.geometry.mesh3d import make_brick_tet4_mesh, make_brick_tet10_mesh
from piginot.ui.workbench_3d import Workbench3DWorkspace
from piginot.ui.workbench_3d.brief_3d import (
    DesignBrief3D,
    FaceRole,
    MaterialBrief,
    apply_design_brief,
    import_with_brief,
)

_BRIEF_A = "a" * 64
_BRIEF_B = "b" * 64


def _clamp_x_min() -> tuple[DirichletBC3D, ...]:
    return (
        DirichletBC3D(
            name="clamp_x_min",
            face_tags=("x_min",),
            components=("x", "y", "z"),
            values_mm=(0.0, 0.0, 0.0),
        ),
    )


def _sf_case(
    *,
    case_id: str = "case-sf-1",
    label: str = "Peak bending downward",
    face: str = "x_max",
    force_n: tuple[float, float, float] = (0.0, 0.0, -400.0),
    geometry_id: str = "geom-1",
    brief_sha256: str = _BRIEF_A,
    discovered_value: float = 0.8,
    limit_value: float = 1.5,
    max_displacement_mm_limit: float | None = None,
    material_perturbation: dict[str, float] | None = None,
    support_perturbation: dict[str, Any] | None = None,
) -> FailureRegressionCase:
    return FailureRegressionCase(
        case_id=case_id,
        label=label,
        face_forces=(FaceForceEntry(face=face, force_n=force_n),),
        discovered_on_geometry_id=geometry_id,
        discovered_on_brief_sha256=brief_sha256,
        trigger_qoi="safety_factor",
        discovered_value=discovered_value,
        limit_value=limit_value,
        basis_names=("fx", "fz"),
        coefficients=(0.0, -400.0),
        source_envelope_receipt_sha256="c" * 64,
        max_displacement_mm_limit=max_displacement_mm_limit,
        material_perturbation=material_perturbation,
        support_perturbation=support_perturbation,
    )


def _nc_case(
    *,
    case_id: str = "case-nc-1",
    geometry_id: str = "geom-1",
    brief_sha256: str = _BRIEF_A,
) -> FailureRegressionCase:
    return FailureRegressionCase(
        case_id=case_id,
        label="Solver diverged under torsion",
        face_forces=(FaceForceEntry(face="x_max", force_n=(0.0, 500.0, -500.0)),),
        discovered_on_geometry_id=geometry_id,
        discovered_on_brief_sha256=brief_sha256,
        trigger_qoi="non_converged",
        discovered_value=None,
        limit_value=None,
    )


def test_suite_round_trip_and_tamper_detection(tmp_path: Path) -> None:
    path = tmp_path / FAILURE_REGRESSION_FILENAME
    assert load_failure_regression_suite(path) is None

    suite = FailureRegressionSuite(
        geometry_id="geom-1",
        cases=(_sf_case(), _nc_case()),
        last_brief_sha256=_BRIEF_A,
    )
    saved = save_failure_regression_suite(path, suite)
    assert saved == path
    assert path.is_file()

    raw = json.loads(path.read_text(encoding="utf-8"))
    assert raw["schema"] == FAILURE_REGRESSION_SUITE_SCHEMA
    assert raw["suite_sha256"] == suite.suite_sha256
    assert "suite_sha256" not in suite.document()
    assert suite.signed_document()["suite_sha256"] == suite.suite_sha256

    loaded = load_failure_regression_suite(path)
    assert loaded is not None
    assert loaded.suite_sha256 == suite.suite_sha256
    assert loaded == suite
    assert loaded.cases[1].trigger_qoi == "non_converged"
    assert loaded.cases[1].discovered_value is None
    assert loaded.cases[1].limit_value is None

    # Tamper a force value -> hash mismatch must raise FailureRegressionError.
    tampered = json.loads(path.read_text(encoding="utf-8"))
    tampered["cases"][0]["face_forces"][0]["force_n"][2] = -1.0
    path.write_text(json.dumps(tampered), encoding="utf-8")
    with pytest.raises(FailureRegressionError, match="suite_sha256"):
        load_failure_regression_suite(path)

    # Tamper by injecting an unexpected top-level key.
    injected = dict(raw)
    injected["extra"] = "bad"
    path.write_text(json.dumps(injected), encoding="utf-8")
    with pytest.raises(FailureRegressionError):
        load_failure_regression_suite(path)

    # Corrupt JSON.
    path.write_text("{not valid json", encoding="utf-8")
    with pytest.raises(FailureRegressionError):
        load_failure_regression_suite(path)

    # Strict validation checks.
    with pytest.raises(FailureRegressionError):
        _sf_case(case_id="Bad ID!")
    with pytest.raises(FailureRegressionError):
        _sf_case(force_n=(float("nan"), 0.0, 1.0))
    with pytest.raises(FailureRegressionError):
        _sf_case(force_n=(0.0, 0.0, 0.0))
    with pytest.raises(FailureRegressionError):
        FailureRegressionCase(
            case_id="bad-nc",
            label="Bad non-converged",
            face_forces=(FaceForceEntry("x_max", (1.0, 0.0, 0.0)),),
            discovered_on_geometry_id="geom-1",
            discovered_on_brief_sha256=_BRIEF_A,
            trigger_qoi="non_converged",
            discovered_value=1.0,
            limit_value=None,
        )
    with pytest.raises(FailureRegressionError):
        FailureRegressionCase(
            case_id="bad-sf",
            label="Missing discovered_value",
            face_forces=(FaceForceEntry("x_max", (1.0, 0.0, 0.0)),),
            discovered_on_geometry_id="geom-1",
            discovered_on_brief_sha256=_BRIEF_A,
            trigger_qoi="safety_factor",
            discovered_value=None,
            limit_value=1.5,
        )
    with pytest.raises(FailureRegressionError):
        FailureRegressionSuite(geometry_id="geom-1", cases=(_sf_case(), _sf_case()))


def test_suite_merge_deduplicates_and_enforces_max_cases() -> None:
    base = FailureRegressionSuite(
        geometry_id="geom-1",
        cases=(_sf_case(case_id="case-1", force_n=(0.0, 0.0, -400.0)),),
        last_brief_sha256=_BRIEF_A,
    )
    # Same load-vector + trigger signature (even with different id/label/brief) deduplicates.
    dup = _sf_case(
        case_id="case-dup",
        label="Rediscovered same load",
        force_n=(0.0, 0.0, -400.0),
        brief_sha256=_BRIEF_B,
        discovered_value=0.75,
    )
    # Distinct signature with colliding case_id is disambiguated cleanly.
    colliding = _sf_case(
        case_id="case-1",
        label="Different load same id",
        force_n=(0.0, 200.0, -400.0),
        brief_sha256=_BRIEF_B,
    )
    merged = base.with_merged_cases((dup, colliding), brief_sha256=_BRIEF_B)
    assert len(merged.cases) == 2
    assert merged.last_brief_sha256 == _BRIEF_B
    assert merged.cases[0].case_id == "case-1"
    assert merged.cases[1].case_id != "case-1"
    assert merged.cases[1].case_id.startswith("case-1-")
    assert merged.suite_sha256 != base.suite_sha256

    # Long colliding case_id stays within 48 chars.
    long_id = "c" * 48
    long_base = FailureRegressionSuite(
        geometry_id="geom-1",
        cases=(_sf_case(case_id=long_id, force_n=(1.0, 0.0, 0.0)),),
    )
    long_merged = long_base.with_merged_cases(
        (_sf_case(case_id=long_id, force_n=(2.0, 0.0, 0.0)),)
    )
    assert len(long_merged.cases[1].case_id) <= 48
    assert long_merged.cases[1].case_id != long_id

    # Enforces MAX_REGRESSION_CASES.
    filling = tuple(
        _sf_case(case_id=f"c-{i}", force_n=(float(i + 1), 0.0, 0.0))
        for i in range(MAX_REGRESSION_CASES)
    )
    full_suite = FailureRegressionSuite(geometry_id="geom-1", cases=filling)
    assert len(full_suite.cases) == MAX_REGRESSION_CASES
    with pytest.raises(FailureRegressionError, match=str(MAX_REGRESSION_CASES)):
        full_suite.with_merged_cases(
            (_sf_case(case_id="overflow", force_n=(999.0, 0.0, 0.0)),)
        )


def test_replay_refuses_geometry_mismatch_and_future_perturbation_slots() -> None:
    mesh = make_brick_tet10_mesh(24.0, 10.0, 8.0, nx=2, ny=1, nz=1)
    req = PartRequirement(allowable_von_mises_mpa=100.0, safety_factor_target=1.5)
    common: dict[str, Any] = {
        "mesh": mesh,
        "dirichlet_bcs": _clamp_x_min(),
        "youngs_modulus_mpa": 70_000.0,
        "poisson_ratio": 0.30,
        "density_g_per_cm3": 2.70,
        "requirement": req,
        "current_brief_sha256": _BRIEF_A,
        "peak_check": "never",
    }

    # 1. Geometry mismatch.
    wrong_geom = FailureRegressionSuite(
        geometry_id="not-this-mesh",
        cases=(_sf_case(geometry_id="not-this-mesh"),),
    )
    with pytest.raises(FailureRegressionError, match="geometry"):
        replay_regression_suite(wrong_geom, **common)

    # 2. Non-empty material_perturbation.
    mat_pert = FailureRegressionSuite(
        geometry_id=mesh.mesh_id,
        cases=(
            _sf_case(
                geometry_id=mesh.mesh_id,
                material_perturbation={"youngs_modulus_scale": 0.9},
            ),
        ),
    )
    with pytest.raises(FailureRegressionError, match="material_perturbation"):
        replay_regression_suite(mat_pert, **common)

    # 3. Non-empty support_perturbation.
    sup_pert = FailureRegressionSuite(
        geometry_id=mesh.mesh_id,
        cases=(
            _sf_case(
                geometry_id=mesh.mesh_id,
                support_perturbation={"face": "x_min", "release": ["y"]},
            ),
        ),
    )
    with pytest.raises(FailureRegressionError, match="support_perturbation"):
        replay_regression_suite(sup_pert, **common)

    # 4. Clamped face target.
    clamped_load = FailureRegressionSuite(
        geometry_id=mesh.mesh_id,
        cases=(_sf_case(geometry_id=mesh.mesh_id, face="x_min"),),
    )
    with pytest.raises(FailureRegressionError, match="clamped"):
        replay_regression_suite(clamped_load, **common)

    # 5. Unknown face tag.
    unknown_load = FailureRegressionSuite(
        geometry_id=mesh.mesh_id,
        cases=(_sf_case(geometry_id=mesh.mesh_id, face="missing-face"),),
    )
    with pytest.raises(FailureRegressionError, match="missing-face"):
        replay_regression_suite(unknown_load, **common)

    # Also verify face_forces_to_tractions directly.
    areas = face_areas_mm2(mesh)
    tractions = face_forces_to_tractions(
        (FaceForceEntry("x_max", (0.0, 0.0, -80.0)),), areas
    )
    assert len(tractions) == 1
    assert tractions[0].pin is False
    assert tractions[0].traction_mpa == pytest.approx((0.0, 0.0, -1.0))


def test_replay_allows_material_upgrade_and_verifies_fix() -> None:
    mesh = make_brick_tet10_mesh(24.0, 10.0, 8.0, nx=2, ny=1, nz=1)
    case = _sf_case(
        case_id="cantilever-tip",
        label="Tip downward load",
        face="x_max",
        force_n=(0.0, 0.0, -400.0),
        geometry_id=mesh.mesh_id,
        brief_sha256=_BRIEF_A,
        discovered_value=0.2,
        limit_value=1.5,
    )
    suite = FailureRegressionSuite(
        geometry_id=mesh.mesh_id,
        cases=(case,),
        last_brief_sha256=_BRIEF_A,
    )

    fail_report = replay_regression_suite(
        suite,
        mesh=mesh,
        dirichlet_bcs=_clamp_x_min(),
        youngs_modulus_mpa=70_000.0,
        poisson_ratio=0.30,
        density_g_per_cm3=2.70,
        requirement=PartRequirement(
            allowable_von_mises_mpa=5.0, safety_factor_target=1.5
        ),
        current_brief_sha256=_BRIEF_A,
        peak_check="never",
        load_steps=2,
    )
    assert fail_report.schema == FAILURE_REGRESSION_REPLAY_SCHEMA
    assert fail_report.status == "FAIL"
    assert fail_report.brief_changed_since_discovery is False
    assert fail_report.outcomes[0].violates_stress is True
    assert fail_report.outcomes[0].converged is True
    assert fail_report.outcomes[0].tier0_refused is False
    assert fail_report.fem_solves_executed >= 1
    assert fail_report.claim["numerical_only"] is True
    assert fail_report.claim["experimental_validation_tier"] == "UNVALIDATED"

    # Replay the exact same suite after a material upgrade (higher allowable stress + new brief hash).
    pass_report = replay_regression_suite(
        suite,
        mesh=mesh,
        dirichlet_bcs=_clamp_x_min(),
        youngs_modulus_mpa=70_000.0,
        poisson_ratio=0.30,
        density_g_per_cm3=2.70,
        requirement=PartRequirement(
            allowable_von_mises_mpa=1_000.0, safety_factor_target=1.5
        ),
        current_brief_sha256=_BRIEF_B,
        peak_check="never",
        load_steps=2,
    )
    assert pass_report.status == "PASS"
    assert pass_report.brief_changed_since_discovery is True
    assert pass_report.outcomes[0].status == "PASS"
    assert pass_report.outcomes[0].violates_stress is False
    assert pass_report.outcomes[0].violates_displacement is False
    assert pass_report.claim["numerical_only"] is True
    assert pass_report.claim["experimental_validation_tier"] == "UNVALIDATED"

    doc = pass_report.document()
    ok, errors = verify_regression_replay_report(doc)
    assert ok is True, errors
    assert errors == ()

    tampered = dict(doc)
    tampered["status"] = "FAIL"
    ok_bad, bad_errors = verify_regression_replay_report(tampered)
    assert ok_bad is False
    assert bad_errors

    tampered_claim = dict(doc)
    tampered_claim["claim"] = {
        **doc["claim"],
        "experimental_validation_tier": "VALIDATED",
    }
    ok_claim, claim_errors = verify_regression_replay_report(tampered_claim)
    assert ok_claim is False
    assert claim_errors

    # Displacement violation fails even when stress passes.
    disp_suite = FailureRegressionSuite(
        geometry_id=mesh.mesh_id,
        cases=(replace(case, max_displacement_mm_limit=1.0e-9),),
        last_brief_sha256=_BRIEF_A,
    )
    disp_report = replay_regression_suite(
        disp_suite,
        mesh=mesh,
        dirichlet_bcs=_clamp_x_min(),
        youngs_modulus_mpa=70_000.0,
        poisson_ratio=0.30,
        density_g_per_cm3=2.70,
        requirement=PartRequirement(
            allowable_von_mises_mpa=1_000.0, safety_factor_target=1.5
        ),
        current_brief_sha256=_BRIEF_B,
        peak_check="never",
        load_steps=2,
    )
    assert disp_report.status == "FAIL"
    assert disp_report.outcomes[0].violates_stress is False
    assert disp_report.outcomes[0].violates_displacement is True


def test_remap_faces_splits_forces_proportionally_by_area() -> None:
    before = make_brick_tet4_mesh(20.0, 10.0, 6.0, nx=4, ny=3, nz=2)
    triangles = np.asarray(before.nodes)[np.asarray(before.surface_triangles)]
    # Unequal split along x on z_max (x < 5.0 is 1/4 of area, x >= 5.0 is 3/4 of area).
    near = triangles.mean(axis=1)[:, 0] < 5.0
    tags = dict(before.semantic_face_tags)
    top = tags.pop("z_max")
    after = replace(
        before,
        semantic_face_tags={
            **tags,
            "top_near": tuple(i for i in top if near[i]),
            "top_far": tuple(i for i in top if not near[i]),
        },
    )
    assert after.mesh_id != before.mesh_id

    old_force = (120.0, -40.0, -240.0)
    suite = FailureRegressionSuite(
        geometry_id=before.mesh_id,
        cases=(
            _sf_case(
                case_id="top-load",
                face="z_max",
                force_n=old_force,
                geometry_id=before.mesh_id,
            ),
        ),
        last_brief_sha256=_BRIEF_A,
    )
    remapped = suite.remap_faces(before, after)
    assert remapped.geometry_id == after.mesh_id
    assert remapped.suite_sha256 != suite.suite_sha256
    entries = remapped.cases[0].face_forces
    assert [e.face for e in entries] == ["top_far", "top_near"]

    areas = face_areas_mm2(after)
    total_area = areas["top_near"] + areas["top_far"]
    for entry in entries:
        share = areas[entry.face] / total_area
        np.testing.assert_allclose(
            entry.force_n,
            tuple(v * share for v in old_force),
            rtol=1e-12,
            atol=1e-12,
        )
    summed = np.sum([e.force_n for e in entries], axis=0)
    np.testing.assert_allclose(summed, old_force, rtol=1e-12, atol=1e-12)

    # Merging two distinct entries back onto a single face via known_map sums their force vectors.
    merged_back = remapped.remap_faces(
        after,
        before,
        known_map={"top_near": ("z_max",), "top_far": ("z_max",)},
    )
    assert merged_back.geometry_id == before.mesh_id
    assert len(merged_back.cases[0].face_forces) == 1
    assert merged_back.cases[0].face_forces[0].face == "z_max"
    np.testing.assert_allclose(
        merged_back.cases[0].face_forces[0].force_n,
        old_force,
        rtol=1e-12,
        atol=1e-12,
    )

    # Missing face on incompatible mesh raises FailureRegressionError.
    longer = make_brick_tet4_mesh(30.0, 10.0, 6.0, nx=4, ny=3, nz=2)
    x_max_suite = FailureRegressionSuite(
        geometry_id=before.mesh_id,
        cases=(_sf_case(face="x_max", geometry_id=before.mesh_id),),
    )
    with pytest.raises(FailureRegressionError, match="x_max"):
        x_max_suite.remap_faces(before, longer)


def test_import_with_brief_carries_and_fails_closed_on_lost_regression_face(
    tmp_path: Path,
) -> None:
    pytest.importorskip("gmsh")
    from piginot.cad.importing_3d import generate_3d_box_step

    box_a = generate_3d_box_step(tmp_path / "box_a.step", lx=20.0, ly=8.0, lz=8.0)
    box_longer = generate_3d_box_step(
        tmp_path / "box_longer.step", lx=30.0, ly=8.0, lz=8.0
    )

    ws = Workbench3DWorkspace(tmp_path / "ws")
    ws.import_step_path(box_a, mesh_size_mm=8.0)
    before = ws.load_mesh()
    assert before is not None

    brief = DesignBrief3D(
        geometry_id=before.mesh_id,
        faces=(
            FaceRole("face-0001", "clamped"),
            FaceRole("face-0002", "loaded", force_n=(0.0, 0.0, -500.0)),
        ),
        material=MaterialBrief.from_document({"preset": "steel-s355"}),
        safety_factor_target=1.5,
    )
    brief_doc = apply_design_brief(ws, brief)

    suite_path = ws.root / FAILURE_REGRESSION_FILENAME
    suite = FailureRegressionSuite(
        geometry_id=before.mesh_id,
        cases=(
            _sf_case(
                case_id="end-load-fail",
                face="face-0002",
                force_n=(0.0, 0.0, -500.0),
                geometry_id=before.mesh_id,
                brief_sha256=brief_doc["brief_sha256"],
            ),
        ),
        last_brief_sha256=brief_doc["brief_sha256"],
    )
    save_failure_regression_suite(suite_path, suite)

    # Part A: Re-import same box with finer mesh -> carried in place.
    _, carried_info = import_with_brief(ws, box_a, mesh_size_mm=6.0)
    after = ws.load_mesh()
    assert after is not None
    assert after.mesh_id != before.mesh_id
    assert carried_info["status"] == "carried"
    assert carried_info["regression_suite"] == {"status": "carried", "case_count": 1}
    carried_suite = load_failure_regression_suite(suite_path)
    assert carried_suite is not None
    assert carried_suite.geometry_id == after.mesh_id
    assert len(carried_suite.cases) == 1

    # Part B1: Re-import incompatible longer box -> face-0002 vanished, suite lost & untouched.
    pre_loss_bytes = suite_path.read_bytes()
    _, lost_info = import_with_brief(ws, box_longer, mesh_size_mm=6.0)
    assert lost_info["regression_suite"]["status"] == "lost"
    assert "face-0002" in lost_info["regression_suite"]["reason"]
    assert suite_path.read_bytes() == pre_loss_bytes
    untouched = load_failure_regression_suite(suite_path)
    assert untouched is not None
    assert untouched.geometry_id == after.mesh_id

    # Part B2: Tampered suite before import -> does not crash, reports lost, leaves raw bytes untouched.
    tampered_bytes = b'{"schema":"bad","suite_sha256":"0"}\n'
    suite_path.write_bytes(tampered_bytes)
    _, tampered_info = import_with_brief(ws, box_longer, mesh_size_mm=6.0)
    assert tampered_info["regression_suite"]["status"] == "lost"
    assert suite_path.read_bytes() == tampered_bytes

    # Part B3: Valid schema/keys with non-ASCII suite_sha256 -> does not crash with TypeError.
    non_ascii_doc = suite.signed_document()
    non_ascii_doc["suite_sha256"] = "héllo"
    non_ascii_bytes = json.dumps(non_ascii_doc, ensure_ascii=False).encode("utf-8")
    suite_path.write_bytes(non_ascii_bytes)
    _, non_ascii_info = import_with_brief(ws, box_longer, mesh_size_mm=6.0)
    assert non_ascii_info["regression_suite"]["status"] == "lost"
    assert "suite_sha256" in non_ascii_info["regression_suite"]["reason"]
    assert suite_path.read_bytes() == non_ascii_bytes


def test_suite_rejects_nested_extra_and_deleted_keys(tmp_path: Path) -> None:
    suite = FailureRegressionSuite(
        geometry_id="geom-1",
        cases=(_sf_case(),),
        last_brief_sha256=_BRIEF_A,
    )
    path = tmp_path / FAILURE_REGRESSION_FILENAME
    path.parent.mkdir(parents=True, exist_ok=True)
    base = suite.signed_document()

    def _resign(doc: dict[str, Any]) -> dict[str, Any]:
        unsigned = {k: v for k, v in doc.items() if k != "suite_sha256"}
        digest = hashlib.sha256(canonical_json_bytes(unsigned)).hexdigest()
        return {**unsigned, "suite_sha256": digest}

    # Extra key in cases[0] (both original hash and re-signed hash must fail).
    extra_case = copy.deepcopy(base)
    extra_case["cases"][0]["injected"] = True
    for candidate in (extra_case, _resign(extra_case)):
        path.write_text(json.dumps(candidate), encoding="utf-8")
        with pytest.raises(FailureRegressionError):
            load_failure_regression_suite(path)

    # Extra key in cases[0].face_forces[0] (both original and re-signed must fail).
    extra_ff = copy.deepcopy(base)
    extra_ff["cases"][0]["face_forces"][0]["injected"] = 1
    for candidate in (extra_ff, _resign(extra_ff)):
        path.write_text(json.dumps(candidate), encoding="utf-8")
        with pytest.raises(FailureRegressionError):
            load_failure_regression_suite(path)

    # Deleted defaulted key in cases[0] (both original and re-signed must fail).
    for omitted_key in ("material_perturbation", "basis_names"):
        missing = copy.deepcopy(base)
        del missing["cases"][0][omitted_key]
        for candidate in (missing, _resign(missing)):
            path.write_text(json.dumps(candidate), encoding="utf-8")
            with pytest.raises(FailureRegressionError):
                load_failure_regression_suite(path)


def test_non_ascii_hash_fails_closed_without_type_error(tmp_path: Path) -> None:
    suite = FailureRegressionSuite(
        geometry_id="geom-1",
        cases=(_sf_case(),),
        last_brief_sha256=_BRIEF_A,
    )
    path = tmp_path / FAILURE_REGRESSION_FILENAME
    doc = suite.signed_document()
    doc["suite_sha256"] = "héllo"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(doc, ensure_ascii=False), encoding="utf-8")
    with pytest.raises(FailureRegressionError, match="suite_sha256"):
        load_failure_regression_suite(path)

    mesh = make_brick_tet10_mesh(24.0, 10.0, 8.0, nx=2, ny=1, nz=1)
    rep_suite = FailureRegressionSuite(
        geometry_id=mesh.mesh_id,
        cases=(_sf_case(geometry_id=mesh.mesh_id),),
        last_brief_sha256=_BRIEF_A,
    )
    report = replay_regression_suite(
        rep_suite,
        mesh=mesh,
        dirichlet_bcs=_clamp_x_min(),
        youngs_modulus_mpa=70_000.0,
        poisson_ratio=0.30,
        density_g_per_cm3=2.70,
        requirement=PartRequirement(
            allowable_von_mises_mpa=1_000.0, safety_factor_target=1.5
        ),
        current_brief_sha256=_BRIEF_A,
        peak_check="never",
        load_steps=2,
    )
    rep_doc = report.document()
    rep_doc["receipt_sha256"] = "héllo"
    ok, errors = verify_regression_replay_report(rep_doc)
    assert ok is False
    assert any("receipt_sha256" in err for err in errors)


def test_replay_post_solve_clamp_compliance_refusal_is_refused() -> None:
    mesh = make_brick_tet10_mesh(24.0, 10.0, 8.0, nx=2, ny=1, nz=1)
    suite = FailureRegressionSuite(
        geometry_id=mesh.mesh_id,
        cases=(_sf_case(geometry_id=mesh.mesh_id),),
        last_brief_sha256=_BRIEF_A,
    )

    class _MovingClampBackend:
        backend_name = "stub-moving-clamp"

        def solve(
            self,
            request: FemRequest3D,
            *,
            initial_displacement: Any = None,
            snap_proposer: Any = None,
            snap_config: Any = None,
        ) -> FemResult3D:
            n_nodes = len(request.mesh.nodes)
            disp = np.ones((n_nodes, 3), dtype=np.float64)
            vm = np.full(n_nodes, 1.0, dtype=np.float64)
            return FemResult3D(
                request_id=request.request_id,
                backend_name=self.backend_name,
                mesh_id=request.mesh.mesh_id,
                converged=True,
                nodal_displacement=disp,
                nodal_von_mises_mpa=vm,
                reactions_n={"clamp_x_min": (0.0, 0.0, 400.0)},
                total_strain_energy_n_mm=1.0,
                external_work_n_mm=1.0,
                min_det_f=1.0,
                max_displacement_mm=math.sqrt(3.0),
                peak_von_mises_mpa=1.0,
                final_residual_norm=0.0,
                total_newton_iterations=1,
                wall_time_s=0.0,
                reason="converged",
            )

    class _NonConvergedBackend:
        backend_name = "stub-non-converged"

        def solve(
            self,
            request: FemRequest3D,
            *,
            initial_displacement: Any = None,
            snap_proposer: Any = None,
            snap_config: Any = None,
        ) -> FemResult3D:
            n_nodes = len(request.mesh.nodes)
            disp = np.zeros((n_nodes, 3), dtype=np.float64)
            vm = np.zeros(n_nodes, dtype=np.float64)
            return FemResult3D(
                request_id=request.request_id,
                backend_name=self.backend_name,
                mesh_id=request.mesh.mesh_id,
                converged=False,
                nodal_displacement=disp,
                nodal_von_mises_mpa=vm,
                reactions_n={},
                total_strain_energy_n_mm=0.0,
                external_work_n_mm=0.0,
                min_det_f=1.0,
                max_displacement_mm=0.0,
                peak_von_mises_mpa=0.0,
                final_residual_norm=1.0,
                total_newton_iterations=1,
                wall_time_s=0.0,
                reason="line search failed",
            )

    common: dict[str, Any] = {
        "mesh": mesh,
        "dirichlet_bcs": _clamp_x_min(),
        "youngs_modulus_mpa": 70_000.0,
        "poisson_ratio": 0.30,
        "density_g_per_cm3": 2.70,
        "requirement": PartRequirement(
            allowable_von_mises_mpa=1_000.0, safety_factor_target=1.5
        ),
        "current_brief_sha256": _BRIEF_A,
        "peak_check": "never",
    }

    refused_report = replay_regression_suite(
        suite, backend=_MovingClampBackend(), **common
    )
    assert refused_report.status == "REFUSED"
    assert refused_report.outcomes[0].status == "REFUSED"
    assert refused_report.outcomes[0].verdict == "REFUSED"
    assert refused_report.outcomes[0].converged is True
    assert refused_report.outcomes[0].tier0_refused is False

    nc_report = replay_regression_suite(suite, backend=_NonConvergedBackend(), **common)
    assert nc_report.status == "UNPROVEN"
    assert nc_report.outcomes[0].status == "UNPROVEN"
    assert nc_report.outcomes[0].converged is False
