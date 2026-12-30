"""Tests for convex load-combination hunter and 2D operating envelope (Task 3)."""

from __future__ import annotations

import copy
import hashlib
import json
import math
from typing import Any

import numpy as np
import pytest

from piginot.certify.failure_regression import FaceForceEntry
from piginot.certify.load_envelope import (
    DEFAULT_ENVELOPE_RAYS,
    ENVELOPE_SCOPE,
    LOAD_ENVELOPE_FILENAME,
    LOAD_ENVELOPE_SCHEMA,
    MAX_BASIS_LOADS,
    MAX_POLYGON_VERTICES,
    CandidateEditHint,
    LoadBasisCase,
    LoadEnvelopeError,
    LoadPolygon,
    axial_lateral_basis_and_polygon,
    clip_convex_polygon_2d,
    hunt_worst_load_3d,
    polygon_area_2d,
    regression_cases_from_hunt,
    verify_load_envelope_report,
)
from piginot.certify.part_check import (
    PartRequirement,
    face_areas_mm2,
    face_outward_normals,
)
from piginot.contracts.canonical import canonical_json_bytes
from piginot.fem.backend_3d import DirichletBC3D, FemRequest3D, FemResult3D
from piginot.geometry.mesh3d import make_brick_tet4_mesh, make_brick_tet10_mesh
from piginot.ui.workbench_3d.brief_3d import DesignBrief3D, FaceRole, MaterialBrief

_BRIEF_SHA = "a" * 64
_LOAD_SHA = "b" * 64


def _clamp_x_min() -> tuple[DirichletBC3D, ...]:
    return (
        DirichletBC3D(
            name="clamp_x_min",
            face_tags=("x_min",),
            components=("x", "y", "z"),
            values_mm=(0.0, 0.0, 0.0),
        ),
    )


def _resign(doc: dict[str, Any]) -> dict[str, Any]:
    unsigned = {k: v for k, v in doc.items() if k != "receipt_sha256"}
    digest = hashlib.sha256(canonical_json_bytes(unsigned)).hexdigest()
    return {**unsigned, "receipt_sha256": digest}


def test_polygon_strict_convexity_and_ccw_normalization() -> None:
    assert LOAD_ENVELOPE_SCHEMA == "formamech.load-envelope-3d-v1"
    assert LOAD_ENVELOPE_FILENAME == "certification_3d/load_envelope.json"
    assert MAX_BASIS_LOADS == 6
    assert MAX_POLYGON_VERTICES == 64
    assert DEFAULT_ENVELOPE_RAYS == 72

    # CW square is normalized to CCW with positive signed area.
    cw_poly = LoadPolygon(
        basis_names=("axial", "lateral"),
        vertices=((0.0, 1.0), (1.0, 1.0), (1.0, 0.0), (0.0, 0.0)),
    )
    assert len(cw_poly.vertices) == 4
    v = cw_poly.vertices
    signed_area = 0.5 * sum(
        v[i][0] * v[(i + 1) % 4][1] - v[(i + 1) % 4][0] * v[i][1] for i in range(4)
    )
    assert signed_area == pytest.approx(1.0, abs=1e-12)
    # Polygon containing (0, 0) plus non-zero vertices is accepted.
    assert (0.0, 0.0) in cw_poly.vertices

    # Concave dart rejected.
    with pytest.raises(LoadEnvelopeError):
        LoadPolygon(
            basis_names=("axial", "lateral"),
            vertices=((0.0, 0.0), (2.0, 0.0), (0.6, 0.6), (0.0, 2.0)),
        )

    # Self-intersecting bowtie rejected.
    with pytest.raises(LoadEnvelopeError):
        LoadPolygon(
            basis_names=("axial", "lateral"),
            vertices=((0.0, 0.0), (2.0, 2.0), (2.0, 0.0), (0.0, 2.0)),
        )

    # Self-intersecting star pentagram (winding number 2, all positive cross products) rejected.
    pentagram = tuple(
        (math.cos(math.radians(k * 144.0)), math.sin(math.radians(k * 144.0)))
        for k in range(5)
    )
    with pytest.raises(LoadEnvelopeError):
        LoadPolygon(basis_names=("axial", "lateral"), vertices=pentagram)

    # Zero-only polygon rejected.
    with pytest.raises(LoadEnvelopeError):
        LoadPolygon(
            basis_names=("axial", "lateral"),
            vertices=((0.0, 0.0), (0.0, 0.0), (0.0, 0.0)),
        )

    # Duplicate vertices / zero-length edge rejected.
    with pytest.raises(LoadEnvelopeError):
        LoadPolygon(
            basis_names=("axial", "lateral"),
            vertices=((0.0, 0.0), (1.0, 0.0), (1.0, 0.0), (0.0, 1.0)),
        )

    # Collinear backtracking spike rejected.
    with pytest.raises(LoadEnvelopeError):
        LoadPolygon(
            basis_names=("axial", "lateral"),
            vertices=((0.0, 0.0), (2.0, 0.0), (1.0, 0.0), (1.0, 1.0)),
        )


def test_sutherland_hodgman_off_origin_and_empty_intersection() -> None:
    # Subject: unit square centered at origin [-1, 1] x [-1, 1], area = 4.0.
    subject = ((-1.0, -1.0), (1.0, -1.0), (1.0, 1.0), (-1.0, 1.0))

    # (a) (0, 0) on boundary of [0, 1.15] x [-0.3, 0.3] -> overlap [0, 1.0] x [-0.3, 0.3], area = 0.6.
    clip_boundary = ((0.0, -0.3), (1.15, -0.3), (1.15, 0.3), (0.0, 0.3))
    inter_a = clip_convex_polygon_2d(subject, clip_boundary)
    assert len(inter_a) == 4
    assert polygon_area_2d(inter_a) == pytest.approx(0.6, abs=1e-9)

    # (b) (0, 0) strictly outside [0.5, 1.2] x [-0.2, 0.2] -> overlap [0.5, 1.0] x [-0.2, 0.2], area = 0.2.
    clip_outside = ((0.5, -0.2), (1.2, -0.2), (1.2, 0.2), (0.5, 0.2))
    inter_b = clip_convex_polygon_2d(subject, clip_outside)
    assert len(inter_b) == 4
    assert polygon_area_2d(inter_b) == pytest.approx(0.2, abs=1e-9)

    # (c) Disjoint rectangles -> empty tuple and area 0.0.
    clip_disjoint = ((2.0, -0.5), (3.0, -0.5), (3.0, 0.5), (2.0, 0.5))
    inter_c = clip_convex_polygon_2d(subject, clip_disjoint)
    assert inter_c == ()
    assert polygon_area_2d(inter_c) == 0.0


def test_axial_lateral_basis_pressure_conversion_and_pin_refusal() -> None:
    mesh = make_brick_tet10_mesh(40.0, 10.0, 10.0, nx=2, ny=1, nz=1)
    areas = face_areas_mm2(mesh)
    normals = face_outward_normals(mesh)
    material = MaterialBrief.from_document({"preset": "steel-s355"})

    pressure_brief = DesignBrief3D(
        geometry_id=mesh.mesh_id,
        faces=(
            FaceRole("x_min", "clamped"),
            FaceRole("x_max", "loaded", pressure_mpa=2.0),
        ),
        material=material,
        safety_factor_target=1.5,
    )
    (axial, lateral), polygon = axial_lateral_basis_and_polygon(mesh, pressure_brief)
    assert axial.name == "axial"
    assert lateral.name == "lateral"
    assert polygon.basis_names == ("axial", "lateral")
    assert polygon.vertices == (
        (0.0, -0.3),
        (1.15, -0.3),
        (1.15, 0.3),
        (0.0, 0.3),
    )

    expected_axial = -2.0 * normals["x_max"] * areas["x_max"]
    np.testing.assert_allclose(
        axial.face_forces_n[0].force_n, expected_axial, rtol=1e-12, atol=1e-12
    )
    lat_force = np.asarray(lateral.face_forces_n[0].force_n, dtype=np.float64)
    # Orthogonal to axial and equal magnitude.
    assert float(np.dot(expected_axial, lat_force)) == pytest.approx(0.0, abs=1e-9)
    assert float(np.linalg.norm(lat_force)) == pytest.approx(
        float(np.linalg.norm(expected_axial)), rel=1e-12
    )

    # Pin-loaded face must be refused cleanly.
    pin_brief = DesignBrief3D(
        geometry_id=mesh.mesh_id,
        faces=(
            FaceRole("x_min", "clamped"),
            FaceRole("x_max", "loaded", force_n=(100.0, 0.0, 0.0), pin=True),
        ),
        material=material,
        safety_factor_target=1.5,
    )
    with pytest.raises(LoadEnvelopeError, match="pin"):
        axial_lateral_basis_and_polygon(mesh, pin_brief)


def test_hunt_worst_load_finds_lateral_failure_and_produces_operating_envelope() -> (
    None
):
    # Slender cantilever: pure axial tension (1000 N on 10x10 = 10 MPa nominal) stays low,
    # while combined axial + 30% lateral bending (300 N shear over L=60 mm) spikes bending stress.
    mesh = make_brick_tet10_mesh(60.0, 10.0, 10.0, nx=4, ny=1, nz=1)
    material = MaterialBrief(
        name="al-test",
        youngs_modulus_mpa=70_000.0,
        poisson_ratio=0.30,
        density_g_per_cm3=2.70,
        allowable_von_mises_mpa=60.0,
    )
    brief = DesignBrief3D(
        geometry_id=mesh.mesh_id,
        faces=(
            FaceRole("x_min", "clamped"),
            FaceRole("x_max", "loaded", force_n=(1_000.0, 0.0, 0.0)),
        ),
        material=material,
        safety_factor_target=1.5,
    )
    (axial, lateral), polygon = axial_lateral_basis_and_polygon(
        mesh,
        brief,
        axial_range=(0.0, 1.0),
        lateral_share=0.35,
    )
    req = PartRequirement(allowable_von_mises_mpa=60.0, safety_factor_target=1.5)
    report = hunt_worst_load_3d(
        mesh,
        dirichlet_bcs=_clamp_x_min(),
        basis_cases=(axial, lateral),
        polygon=polygon,
        youngs_modulus_mpa=70_000.0,
        poisson_ratio=0.30,
        density_g_per_cm3=2.70,
        requirement=req,
        brief_sha256=_BRIEF_SHA,
        load_case_sha256=_LOAD_SHA,
        max_verified_vertices=2,
        peak_check="never",
    )

    assert report.schema == LOAD_ENVELOPE_SCHEMA
    assert report.status == "FAILURE_FOUND"
    assert report.claim == {
        "numerical_only": True,
        "experimental_validation_tier": "UNVALIDATED",
        "scope": ENVELOPE_SCOPE,
    }
    assert report.linear_screen[0].coefficients == (0.0, -0.35)
    # Include a polygon with (0, 0) in a quick check below; here verify worst stress is bending corner.
    assert report.worst_linear_stress_vertex is not None
    worst_v = report.linear_screen[report.worst_linear_stress_vertex]
    assert abs(worst_v.coefficients[1]) == pytest.approx(0.35)
    assert worst_v.violates_stress is True
    assert worst_v.linear_status == "LINEAR_VIOLATED"

    # Operating envelope 2D checks.
    env = report.operating_envelope_2d
    assert env is not None
    assert env.basis_names == ("axial", "lateral")
    assert len(env.linear_safe_contour) >= DEFAULT_ENVELOPE_RAYS
    assert len(env.safe_region_polygon) >= 3
    assert 0.0 <= env.linear_safe_area_fraction <= 1.0
    assert len(env.verified_points) >= 1
    assert all(
        pt["verification_basis"] == "direct_nonlinear_fem" for pt in env.verified_points
    )

    # First-order move_face candidate hint produced from sensitivities="auto".
    move_hints = [h for h in report.candidate_edit_hints if h.kind == "move_face"]
    assert len(move_hints) >= 1
    assert move_hints[0].capability == "design.reshape_part_3d"
    assert move_hints[0].target
    assert move_hints[0].magnitude_mm is not None
    assert 0.1 <= move_hints[0].magnitude_mm <= 50.0
    assert move_hints[0].suggested_arguments == {
        "may_thin": False,
        "max_move_mm": move_hints[0].magnitude_mm,
    }

    # Regression cases extracted from failing verified vertices.
    reg_cases = regression_cases_from_hunt(report)
    assert len(reg_cases) >= 1
    assert all(c.trigger_qoi == "safety_factor" for c in reg_cases)
    assert all(
        c.source_envelope_receipt_sha256 == report.receipt_sha256 for c in reg_cases
    )
    assert all(c.discovered_on_geometry_id == mesh.mesh_id for c in reg_cases)

    # Receipt verification and tamper detection (including non-ASCII receipt and PROVEN_SAFE status).
    doc = report.document()
    ok, errors = verify_load_envelope_report(doc)
    assert ok is True, errors

    tampered = copy.deepcopy(doc)
    tampered["status"] = "NO_FAILURE_FOUND"
    ok_t, _ = verify_load_envelope_report(tampered)
    assert ok_t is False

    non_ascii = copy.deepcopy(doc)
    non_ascii["receipt_sha256"] = "héllo"
    ok_na, errors_na = verify_load_envelope_report(non_ascii)
    assert ok_na is False
    assert any("receipt_sha256" in err for err in errors_na)

    forged_safe = _resign({**copy.deepcopy(doc), "status": "PROVEN_SAFE"})
    ok_ps, _ = verify_load_envelope_report(forged_safe)
    assert ok_ps is False

    # Verify zero-vertex linear screening works directly on a polygon containing (0, 0).
    zero_poly = LoadPolygon(
        basis_names=("axial", "lateral"),
        vertices=((0.0, 0.0), (1.0, 0.0), (1.0, 0.35)),
    )
    zero_report = hunt_worst_load_3d(
        mesh,
        dirichlet_bcs=_clamp_x_min(),
        basis_cases=(axial, lateral),
        polygon=zero_poly,
        youngs_modulus_mpa=70_000.0,
        poisson_ratio=0.30,
        density_g_per_cm3=2.70,
        requirement=req,
        brief_sha256=_BRIEF_SHA,
        load_case_sha256=_LOAD_SHA,
        max_verified_vertices=1,
        peak_check="never",
    )
    z0 = next(v for v in zero_report.linear_screen if v.coefficients == (0.0, 0.0))
    assert z0.peak_von_mises_mpa == 0.0
    assert z0.peak_location_mm == (0.0, 0.0, 0.0)
    assert z0.safety_factor_linear is None
    assert z0.max_displacement_mm == 0.0
    assert z0.violates_stress is False
    assert z0.violates_displacement is False
    assert z0.linear_status == "LINEAR_SAFE"
    assert z0.safe_scale_factor is None


def test_hunt_no_failure_found_never_claims_proven_safe_and_skips_sensitivities() -> (
    None
):
    mesh = make_brick_tet10_mesh(24.0, 10.0, 8.0, nx=2, ny=1, nz=1)
    axial = LoadBasisCase(
        name="axial", face_forces_n=(FaceForceEntry("x_max", (100.0, 0.0, 0.0)),)
    )
    lateral = LoadBasisCase(
        name="lateral", face_forces_n=(FaceForceEntry("x_max", (0.0, 30.0, 0.0)),)
    )
    polygon = LoadPolygon(
        basis_names=("axial", "lateral"),
        vertices=((0.0, -1.0), (1.0, -1.0), (1.0, 1.0), (0.0, 1.0)),
    )
    charged = 0

    def charge(n: int) -> None:
        nonlocal charged
        charged += n

    report = hunt_worst_load_3d(
        mesh,
        dirichlet_bcs=_clamp_x_min(),
        basis_cases=(axial, lateral),
        polygon=polygon,
        youngs_modulus_mpa=70_000.0,
        poisson_ratio=0.30,
        density_g_per_cm3=2.70,
        requirement=PartRequirement(
            allowable_von_mises_mpa=1_000.0, safety_factor_target=1.5
        ),
        brief_sha256=_BRIEF_SHA,
        load_case_sha256=_LOAD_SHA,
        max_verified_vertices=2,
        peak_check="never",
        charge=charge,
    )

    assert report.status == "NO_FAILURE_FOUND"
    assert report.status not in ("PROVEN_SAFE", "CERTIFIED_ENVELOPE")
    serialized = json.dumps(report.document())
    assert "PROVEN_SAFE" not in serialized
    assert "CERTIFIED_ENVELOPE" not in serialized
    assert report.claim["numerical_only"] is True
    assert report.claim["experimental_validation_tier"] == "UNVALIDATED"
    assert regression_cases_from_hunt(report) == ()
    assert charged == 1 + len(report.verified_vertices)
    assert report.fem_solves_executed == 1 + len(report.verified_vertices)


def test_hunt_displacement_only_failure_non_converged_and_tier0_refusal() -> None:
    mesh = make_brick_tet10_mesh(40.0, 10.0, 8.0, nx=3, ny=1, nz=1)
    axial = LoadBasisCase(
        name="axial", face_forces_n=(FaceForceEntry("x_max", (200.0, 0.0, 0.0)),)
    )
    lateral = LoadBasisCase(
        name="lateral", face_forces_n=(FaceForceEntry("x_max", (0.0, 0.0, -200.0)),)
    )
    polygon = LoadPolygon(
        basis_names=("axial", "lateral"),
        vertices=((0.0, -1.0), (1.0, -1.0), (1.0, 1.0), (0.0, 1.0)),
    )

    # (1) Displacement-only failure: generous stress limit, tiny displacement limit.
    disp_report = hunt_worst_load_3d(
        mesh,
        dirichlet_bcs=_clamp_x_min(),
        basis_cases=(axial, lateral),
        polygon=polygon,
        youngs_modulus_mpa=70_000.0,
        poisson_ratio=0.30,
        density_g_per_cm3=2.70,
        requirement=PartRequirement(
            allowable_von_mises_mpa=10_000.0, safety_factor_target=1.5
        ),
        brief_sha256=_BRIEF_SHA,
        load_case_sha256=_LOAD_SHA,
        max_displacement_mm_limit=1.0e-5,
        max_verified_vertices=1,
        peak_check="never",
    )
    assert disp_report.status == "FAILURE_FOUND"
    assert disp_report.verified_vertices[0].violates_stress is False
    assert disp_report.verified_vertices[0].violates_displacement is True
    assert CandidateEditHint in tuple(type(h) for h in disp_report.candidate_edit_hints)
    reshape_hints = [
        h for h in disp_report.candidate_edit_hints if h.kind == "reshape_part"
    ]
    assert len(reshape_hints) == 1
    assert reshape_hints[0].magnitude_mm is None
    assert reshape_hints[0].capability == "design.reshape_part_3d"
    assert reshape_hints[0].suggested_arguments == {"may_thin": False}
    disp_cases = regression_cases_from_hunt(disp_report)
    assert len(disp_cases) == 1
    assert disp_cases[0].trigger_qoi == "max_displacement_mm"
    assert disp_cases[0].max_displacement_mm_limit == pytest.approx(1.0e-5)

    # (2) Stub non-converged nonlinear solver -> UNPROVEN + non_converged regression case.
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
            return FemResult3D(
                request_id=request.request_id,
                backend_name=self.backend_name,
                mesh_id=request.mesh.mesh_id,
                converged=False,
                nodal_displacement=np.zeros((n_nodes, 3), dtype=np.float64),
                nodal_von_mises_mpa=np.zeros(n_nodes, dtype=np.float64),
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

    nc_report = hunt_worst_load_3d(
        mesh,
        dirichlet_bcs=_clamp_x_min(),
        basis_cases=(axial, lateral),
        polygon=polygon,
        youngs_modulus_mpa=70_000.0,
        poisson_ratio=0.30,
        density_g_per_cm3=2.70,
        requirement=PartRequirement(
            allowable_von_mises_mpa=10_000.0, safety_factor_target=1.5
        ),
        brief_sha256=_BRIEF_SHA,
        load_case_sha256=_LOAD_SHA,
        max_verified_vertices=1,
        peak_check="never",
        backend=_NonConvergedBackend(),
    )
    assert nc_report.status == "UNPROVEN"
    assert nc_report.verified_vertices[0].converged is False
    assert nc_report.verified_vertices[0].tier0_refused is False
    nc_cases = regression_cases_from_hunt(nc_report)
    assert len(nc_cases) == 1
    assert nc_cases[0].trigger_qoi == "non_converged"
    assert nc_cases[0].discovered_value is None
    assert nc_cases[0].limit_value is None

    # (3) Tier 0 pre-solve refusal (TET4 with nu=0.49) -> REFUSED and no regression cases.
    tet4 = make_brick_tet4_mesh(24.0, 10.0, 8.0, nx=2, ny=1, nz=1)
    refused_report = hunt_worst_load_3d(
        tet4,
        dirichlet_bcs=_clamp_x_min(),
        basis_cases=(axial, lateral),
        polygon=polygon,
        youngs_modulus_mpa=100.0,
        poisson_ratio=0.49,
        density_g_per_cm3=1.20,
        requirement=PartRequirement(
            allowable_von_mises_mpa=100.0, safety_factor_target=1.5
        ),
        brief_sha256=_BRIEF_SHA,
        load_case_sha256=_LOAD_SHA,
        max_verified_vertices=2,
        peak_check="never",
    )
    assert refused_report.status == "REFUSED"
    assert all(v.tier0_refused is True for v in refused_report.verified_vertices)
    assert regression_cases_from_hunt(refused_report) == ()

    # (4) Post-solve clamp_compliance refusal must NOT count as passing and emits no regression case.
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
            return FemResult3D(
                request_id=request.request_id,
                backend_name=self.backend_name,
                mesh_id=request.mesh.mesh_id,
                converged=True,
                nodal_displacement=np.ones((n_nodes, 3), dtype=np.float64),
                nodal_von_mises_mpa=np.full(n_nodes, 1.0, dtype=np.float64),
                reactions_n={"clamp_x_min": (0.0, 0.0, 200.0)},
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

    clamp_report = hunt_worst_load_3d(
        mesh,
        dirichlet_bcs=_clamp_x_min(),
        basis_cases=(axial, lateral),
        polygon=polygon,
        youngs_modulus_mpa=70_000.0,
        poisson_ratio=0.30,
        density_g_per_cm3=2.70,
        requirement=PartRequirement(
            allowable_von_mises_mpa=10_000.0, safety_factor_target=1.5
        ),
        brief_sha256=_BRIEF_SHA,
        load_case_sha256=_LOAD_SHA,
        max_verified_vertices=1,
        peak_check="never",
        backend=_MovingClampBackend(),
    )
    assert clamp_report.status == "REFUSED"
    assert clamp_report.verified_vertices[0].verdict == "REFUSED"
    assert clamp_report.verified_vertices[0].converged is True
    assert regression_cases_from_hunt(clamp_report) == ()


def test_verify_load_envelope_rejects_malformed_operating_envelope_2d() -> None:
    mesh = make_brick_tet10_mesh(24.0, 10.0, 8.0, nx=2, ny=1, nz=1)
    axial = LoadBasisCase(
        name="axial", face_forces_n=(FaceForceEntry("x_max", (100.0, 0.0, 0.0)),)
    )
    lateral = LoadBasisCase(
        name="lateral", face_forces_n=(FaceForceEntry("x_max", (0.0, 30.0, 0.0)),)
    )
    polygon = LoadPolygon(
        basis_names=("axial", "lateral"),
        vertices=((0.0, -1.0), (1.0, -1.0), (1.0, 1.0), (0.0, 1.0)),
    )
    report = hunt_worst_load_3d(
        mesh,
        dirichlet_bcs=_clamp_x_min(),
        basis_cases=(axial, lateral),
        polygon=polygon,
        youngs_modulus_mpa=70_000.0,
        poisson_ratio=0.30,
        density_g_per_cm3=2.70,
        requirement=PartRequirement(
            allowable_von_mises_mpa=1_000.0, safety_factor_target=1.5
        ),
        brief_sha256=_BRIEF_SHA,
        load_case_sha256=_LOAD_SHA,
        max_verified_vertices=1,
        peak_check="never",
    )
    base_doc = report.document()
    ok, errors = verify_load_envelope_report(base_doc)
    assert ok is True, errors

    # Re-signed report omitting operating_envelope_2d.verified_points must fail closed.
    missing_vpts = copy.deepcopy(base_doc)
    del missing_vpts["operating_envelope_2d"]["verified_points"]
    ok_missing, errs_missing = verify_load_envelope_report(_resign(missing_vpts))
    assert ok_missing is False
    assert any("verified_points" in err for err in errs_missing)

    # Re-signed report with non-sequence verified_points must fail closed.
    bogus_vpts = copy.deepcopy(base_doc)
    bogus_vpts["operating_envelope_2d"]["verified_points"] = "bogus"
    ok_bogus, errs_bogus = verify_load_envelope_report(_resign(bogus_vpts))
    assert ok_bogus is False
    assert any("verified_points" in err for err in errs_bogus)

    # Re-signed report with non-mapping operating_envelope_2d must fail closed.
    non_map_env = copy.deepcopy(base_doc)
    non_map_env["operating_envelope_2d"] = "bogus"
    ok_nm, errs_nm = verify_load_envelope_report(_resign(non_map_env))
    assert ok_nm is False
    assert any("operating_envelope_2d" in err for err in errs_nm)

    # Re-signed report with wrong verification_basis must fail closed.
    bad_basis = copy.deepcopy(base_doc)
    bad_basis["operating_envelope_2d"]["verified_points"][0]["verification_basis"] = (
        "linear_screen"
    )
    ok_bb, errs_bb = verify_load_envelope_report(_resign(bad_basis))
    assert ok_bb is False
    assert any("verification_basis" in err for err in errs_bb)
