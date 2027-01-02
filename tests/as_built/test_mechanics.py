"""Tests for FormaMech v0.9 immersed stiffness FEM, Murakami criticality, and receipts."""

from __future__ import annotations

import copy
import hashlib
import json
import math
import subprocess
import sys
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from piginot.certify.failure_regression import (
    FaceForceEntry,
    FailureRegressionCase,
    FailureRegressionSuite,
)
from piginot.certify.load_envelope import (
    ENVELOPE_SCOPE,
    LOAD_ENVELOPE_SCHEMA,
    LoadBasisCase,
)
from piginot.certify.part_check import PART_CHECK_SCHEMA, part_check_receipt
from piginot.certify.requirement_contract import (
    Evidence,
    Requirement,
    RequirementContract,
    load_case_digest,
)
from piginot.contracts.canonical import canonical_json_bytes, strict_json_loads
from piginot.fem.backend_3d import DirichletBC3D, TractionBC3D
from piginot.geometry.mesh3d import CanonicalMesh3D, make_brick_tet4_mesh


def _sha256_canonical(doc: object) -> str:
    return hashlib.sha256(canonical_json_bytes(doc)).hexdigest()


def _write_binary_stl(path: Path, vertices: np.ndarray, triangles: np.ndarray) -> None:
    tri_corners = vertices[triangles].astype(np.float32)
    e1 = tri_corners[:, 1] - tri_corners[:, 0]
    e2 = tri_corners[:, 2] - tri_corners[:, 0]
    normals = np.cross(e1, e2)
    norms = np.linalg.norm(normals, axis=1, keepdims=True)
    normals = np.divide(normals, np.maximum(norms, 1.0e-12))

    header = b"FormaMech mechanics test STL".ljust(80, b"\x00")
    count = np.uint32(len(triangles)).tobytes()
    record = np.dtype([("normal", "<f4", 3), ("at", "<f4", (3, 3)), ("rest", "<u2")])
    records = np.zeros(len(triangles), dtype=record)
    records["normal"] = normals
    records["at"] = tri_corners
    path.write_bytes(header + count + records.tobytes())


def _brick_surface_points(
    lx: float, ly: float, lz: float, step: float = 2.0
) -> np.ndarray:
    xs = np.linspace(0.0, lx, max(2, int(round(lx / step)) + 1))
    ys = np.linspace(0.0, ly, max(2, int(round(ly / step)) + 1))
    zs = np.linspace(0.0, lz, max(2, int(round(lz / step)) + 1))
    faces: list[np.ndarray] = []
    yy, zz = np.meshgrid(ys, zs, indexing="ij")
    faces.append(np.column_stack((np.zeros(yy.size), yy.ravel(), zz.ravel())))
    faces.append(np.column_stack((np.full(yy.size, lx), yy.ravel(), zz.ravel())))
    xx, zz = np.meshgrid(xs, zs, indexing="ij")
    faces.append(np.column_stack((xx.ravel(), np.zeros(xx.size), zz.ravel())))
    faces.append(np.column_stack((xx.ravel(), np.full(xx.size, ly), zz.ravel())))
    xx, yy = np.meshgrid(xs, ys, indexing="ij")
    faces.append(np.column_stack((xx.ravel(), yy.ravel(), np.zeros(xx.size))))
    faces.append(np.column_stack((xx.ravel(), yy.ravel(), np.full(xx.size, lz))))
    return np.unique(np.vstack(faces), axis=0)


def _brick_ct_scan(
    tmp_path: Path,
    name: str,
    lx: float,
    ly: float,
    lz: float,
    voxel_size: tuple[float, float, float] = (1.0, 1.0, 1.0),
    pad_voxels: int = 2,
    *,
    binary: bool = False,
    overbuild_x_mm: float = 0.0,
    void_boxes: (
        list[tuple[tuple[float, float], tuple[float, float], tuple[float, float]]]
        | None
    ) = None,
    halo_boxes: (
        list[tuple[tuple[float, float], tuple[float, float], tuple[float, float]]]
        | None
    ) = None,
) -> Any:
    from piginot.as_built.metrology import load_inspection_scan

    dx, dy, dz = voxel_size
    origin = (-pad_voxels * dx, -pad_voxels * dy, -pad_voxels * dz)
    extra_pad = int(math.ceil(max(0.0, overbuild_x_mm) / dx))
    nx = int(round(lx / dx)) + 2 * pad_voxels + extra_pad
    ny = int(round(ly / dy)) + 2 * pad_voxels
    nz = int(round(lz / dz)) + 2 * pad_voxels
    xs = origin[0] + (np.arange(nx) + 0.5) * dx
    ys = origin[1] + (np.arange(ny) + 0.5) * dy
    zs = origin[2] + (np.arange(nz) + 0.5) * dz
    gx, gy, gz = np.meshgrid(xs, ys, zs, indexing="ij")
    solid = (
        (gx >= 0.0)
        & (gx <= lx + overbuild_x_mm)
        & (gy >= 0.0)
        & (gy <= ly)
        & (gz >= 0.0)
        & (gz <= lz)
    )
    for (x0, x1), (y0, y1), (z0, z1) in void_boxes or ():
        void = (
            (gx >= x0) & (gx <= x1) & (gy >= y0) & (gy <= y1) & (gz >= z0) & (gz <= z1)
        )
        solid = solid & (~void)
    path = tmp_path / f"{name}.npz"
    if binary:
        np.savez(
            path,
            volume=solid.astype(np.uint8),
            voxel_size_mm=np.array(voxel_size),
            origin_mm=np.array(origin),
        )
    else:
        vol = np.where(solid, 900.0, 100.0).astype(np.float64)
        for (x0, x1), (y0, y1), (z0, z1) in halo_boxes or ():
            halo = (
                (gx >= x0)
                & (gx <= x1)
                & (gy >= y0)
                & (gy <= y1)
                & (gz >= z0)
                & (gz <= z1)
                & solid
            )
            vol[halo] = 510.0
        np.savez(
            path,
            volume=vol,
            voxel_size_mm=np.array(voxel_size),
            origin_mm=np.array(origin),
            threshold=500.0,
        )
    return load_inspection_scan(path)


def _identity_registration(mesh: CanonicalMesh3D, scan: Any) -> Any:
    from piginot.as_built.metrology import FaceDeviationSummary, RegistrationResult

    return RegistrationResult(
        status="REGISTERED",
        modality=scan.modality,
        rotation_matrix=((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)),
        translation_mm=(0.0, 0.0, 0.0),
        rms_deviation_mm=0.0,
        mean_signed_deviation_mm=0.0,
        p95_abs_deviation_mm=0.0,
        max_abs_deviation_mm=0.0,
        max_underbuild_mm=0.0,
        max_overbuild_mm=0.0,
        surface_coverage_fraction=1.0,
        face_deviations={
            tag: FaceDeviationSummary(
                face_tag=tag,
                sample_count=10,
                mean_signed_mm=0.0,
                p95_abs_mm=0.0,
                max_underbuild_mm=0.0,
                max_overbuild_mm=0.0,
                coverage_fraction=1.0,
            )
            for tag in sorted(mesh.semantic_face_tags)
        },
        refusal_reasons=(),
        icp_iterations=1,
    )


def _make_brief_doc(
    mesh: CanonicalMesh3D,
    *,
    force_x_n: float = 1000.0,
    allowable_mpa: float = 250.0,
    safety_factor_target: float = 1.5,
    load_cycles: dict[str, Any] | None = None,
) -> dict[str, Any]:
    body: dict[str, Any] = {
        "schema": "formamech.design-brief-3d-v1",
        "geometry_id": mesh.mesh_id,
        "faces": [
            {
                "face_tag": "x_min",
                "role": "clamped",
                "force_n": None,
                "pressure_mpa": None,
            },
            {
                "face_tag": "x_max",
                "role": "loaded",
                "force_n": [force_x_n, 0.0, 0.0],
                "pressure_mpa": None,
            },
        ],
        "material": {
            "name": "test-al-6061",
            "youngs_modulus_mpa": 70_000.0,
            "poisson_ratio": 0.30,
            "density_g_per_cm3": 2.70,
            "allowable_von_mises_mpa": allowable_mpa,
        },
        "safety_factor_target": safety_factor_target,
    }
    if load_cycles is not None:
        body["load_cycles"] = load_cycles
    body["brief_sha256"] = _sha256_canonical(body)
    return body


def _make_part_check_doc(
    mesh: CanonicalMesh3D,
    brief_doc: dict[str, Any],
    *,
    nominal_sf: float = 3.0,
    nominal_disp_mm: float = 0.01,
    nominal_vm_mpa: float = 80.0,
) -> dict[str, Any]:
    doc: dict[str, Any] = {
        "schema": PART_CHECK_SCHEMA,
        "verdict": "PASS",
        "reasons": ["nominal safety factor meets target"],
        "warnings": [],
        "requirement": {
            "allowable_von_mises_mpa": float(
                brief_doc["material"]["allowable_von_mises_mpa"]
            ),
            "safety_factor_target": float(brief_doc["safety_factor_target"]),
            "overload_factor": 1.10,
            "direction_shift_deg": 10.0,
            "held_out_margin": 0.95,
            "near_miss_floor": 0.85,
            "corner_radius_mm": 0.5,
        },
        "material": dict(brief_doc["material"]),
        "part": {
            "mesh_id": mesh.mesh_id,
            "cell_type": mesh.cell_type.value,
            "n_nodes": len(mesh.nodes),
            "n_cells": len(mesh.cells),
            "dof_count": 3 * len(mesh.nodes),
            "volume_mm3": 1000.0,
            "mass_g": 2.70,
            "clamped_faces": ["x_min"],
            "loaded_faces": ["x_max"],
            "net_force_n": [1000.0, 0.0, 0.0],
        },
        "tier0": {"passed": True},
        "tier1_25": None,
        "scenarios": [
            {
                "name": "nominal",
                "load_factor": 1.0,
                "shift_deg": 0.0,
                "shift_axis": None,
                "converged": True,
                "reason": "converged",
                "peak_von_mises_mpa": nominal_vm_mpa,
                "quadrature_peak_von_mises_mpa": nominal_vm_mpa,
                "stress_for_sf_mpa": nominal_vm_mpa,
                "safety_factor": nominal_sf,
                "min_det_f": 0.99,
                "max_displacement_mm": nominal_disp_mm,
                "total_strain_energy_mj": 5.0,
                "result_hash": "a" * 64,
                "newton_iterations": 2,
            }
        ],
        "peak_stress": {"status": "HOLDS"},
        "sharp_corners": [],
        "hotspot": {"face_tag": "x_min"},
        "sensitivities": None,
        "claim": {
            "verification_tier": "DISCRETE_FEM_VERIFIED",
            "experimental_validation_tier": "UNVALIDATED",
            "scope": "numerical only",
        },
        "provenance": {"brief_sha256": brief_doc["brief_sha256"]},
        "fem_solves_executed": 1,
        "passport_sha256": "b" * 64,
        "receipt_excludes": [],
    }
    doc["receipt_sha256"] = part_check_receipt(doc)
    return doc


def _make_load_envelope_doc(
    mesh: CanonicalMesh3D,
    brief_doc: dict[str, Any],
    *,
    basis_face: str = "x_max",
    verified_sf: float = 3.0,
    verified_disp_mm: float = 0.01,
    disp_limit_mm: float | None = 0.5,
) -> dict[str, Any]:
    basis_a = LoadBasisCase(
        name="axial",
        face_forces_n=(FaceForceEntry(face=basis_face, force_n=(1000.0, 0.0, 0.0)),),
    )
    unsigned: dict[str, Any] = {
        "schema": LOAD_ENVELOPE_SCHEMA,
        "status": "NO_FAILURE_FOUND",
        "geometry_id": mesh.mesh_id,
        "brief_sha256": brief_doc["brief_sha256"],
        "load_case_sha256": load_case_digest(brief_doc),
        "basis_names": ["axial"],
        "basis_cases": [basis_a.document()],
        "polygon_vertices": [[0.5], [1.0]],
        "requirement_summary": {
            "allowable_von_mises_mpa": float(
                brief_doc["material"]["allowable_von_mises_mpa"]
            ),
            "safety_factor_target": float(brief_doc["safety_factor_target"]),
            "max_displacement_mm_limit": disp_limit_mm,
        },
        "linear_screen": [],
        "worst_linear_stress_vertex": 0,
        "worst_linear_displacement_vertex": 0,
        "verified_vertices": [
            {
                "vertex_index": 0,
                "coefficients": [1.0],
                "role": "worst_stress",
                "converged": True,
                "tier0_refused": False,
                "verdict": "PASS",
                "safety_factor": verified_sf,
                "max_displacement_mm": verified_disp_mm,
                "violates_stress": False,
                "violates_displacement": False,
            }
        ],
        "operating_envelope_2d": None,
        "candidate_edit_hints": [],
        "warnings": [],
        "fem_solves_executed": 1,
        "claim": {
            "numerical_only": True,
            "experimental_validation_tier": "UNVALIDATED",
            "scope": ENVELOPE_SCOPE,
        },
    }
    return {**unsigned, "receipt_sha256": _sha256_canonical(unsigned)}


def test_immersed_stiffness_matches_nominal_drops_with_voids_caps_overbuild_and_refuses_pin(
    tmp_path: Path,
) -> None:
    from piginot.as_built.mechanics import (
        AsBuiltError,
        HomogenizationConfig,
        evaluate_as_built_stiffness,
        map_as_built_element_scales,
    )
    from piginot.as_built.metrology import extract_internal_pores

    lx, ly, lz = 20.0, 10.0, 10.0
    mesh = make_brick_tet4_mesh(lx, ly, lz, 4, 2, 2)
    bcs = [DirichletBC3D("clamp", ("x_min",), ("x", "y", "z"), (0.0, 0.0, 0.0))]
    loads = [TractionBC3D("pull", ("x_max",), (10.0, 0.0, 0.0))]

    # 1. Exact nominal CT -> rho_e == 1, s_e == 1, stiffness_ratio == 1
    nom_scan = _brick_ct_scan(tmp_path, "nom", lx, ly, lz, (1.0, 1.0, 1.0))
    nom_reg = _identity_registration(mesh, nom_scan)
    nom_pores = extract_internal_pores(mesh, nom_scan, nom_reg)
    rho_nom, s_nom, basis_nom = map_as_built_element_scales(mesh, nom_scan, nom_reg)
    assert basis_nom == "ct_voxel_occupancy"
    np.testing.assert_allclose(rho_nom, 1.0, atol=1.0e-12)
    np.testing.assert_allclose(s_nom, 1.0, atol=1.0e-12)

    res_nom, sig_nom = evaluate_as_built_stiffness(
        mesh,
        nom_scan,
        nom_reg,
        nom_pores,
        youngs_modulus_mpa=70_000.0,
        poisson_ratio=0.30,
        density_g_per_cm3=2.70,
        dirichlet_bcs=bcs,
        load_cases=loads,
    )
    assert sig_nom.shape == (len(mesh.cells), 3, 3)
    assert res_nom.stiffness_ratio == pytest.approx(1.0, rel=1.0e-9)
    assert res_nom.stiffness_change_pct == pytest.approx(0.0, abs=1.0e-9)
    assert res_nom.stress_amplification_ratio == pytest.approx(1.0, rel=1.0e-9)
    assert res_nom.displacement_amplification_ratio == pytest.approx(1.0, rel=1.0e-9)
    assert res_nom.as_built_mass_g == pytest.approx(res_nom.nominal_mass_g, rel=1.0e-9)

    # 2. Overbuilt CT MUST cap rho_e <= 1.0 and s_e <= 1.0 across all laws
    over_scan = _brick_ct_scan(
        tmp_path, "over", lx, ly, lz, (1.0, 1.0, 1.0), overbuild_x_mm=3.0
    )
    over_reg = _identity_registration(mesh, over_scan)
    for law in ("mori_tanaka", "gibson_ashby", "linear_void"):
        cfg = HomogenizationConfig(law=law)
        rho_o, s_o, _ = map_as_built_element_scales(
            mesh, over_scan, over_reg, config=cfg
        )
        assert float(np.max(rho_o)) <= 1.0
        assert float(np.max(s_o)) <= 1.0

    # 3. Planted void drops stiffness, increases displacement & macro stress amplification,
    # and threshold halo yields a non-degenerate stiffness band.
    void_boxes = [((6.0, 14.0), (2.0, 8.0), (2.0, 8.0))]
    halo_boxes = [((5.0, 15.0), (1.0, 9.0), (1.0, 9.0))]
    void_scan = _brick_ct_scan(
        tmp_path,
        "void",
        lx,
        ly,
        lz,
        (1.0, 1.0, 1.0),
        void_boxes=void_boxes,
        halo_boxes=halo_boxes,
    )
    void_reg = _identity_registration(mesh, void_scan)
    void_pores = extract_internal_pores(
        mesh, void_scan, void_reg, threshold=500.0, threshold_delta=100.0
    )
    res_void, _ = evaluate_as_built_stiffness(
        mesh,
        void_scan,
        void_reg,
        void_pores,
        youngs_modulus_mpa=70_000.0,
        poisson_ratio=0.30,
        density_g_per_cm3=2.70,
        dirichlet_bcs=bcs,
        load_cases=loads,
        threshold=500.0,
        threshold_delta=100.0,
    )
    assert res_void.as_built_stiffness_n_per_mm < res_void.nominal_stiffness_n_per_mm
    assert res_void.stiffness_ratio < 0.90
    assert res_void.stiffness_change_pct < -10.0
    assert res_void.displacement_amplification_ratio > 1.05
    assert res_void.as_built_mass_g < res_void.nominal_mass_g
    k_lo, k_hi = res_void.threshold_stiffness_band_n_per_mm
    assert k_lo <= res_void.as_built_stiffness_n_per_mm <= k_hi
    assert k_hi > k_lo
    assert res_void.threshold_sensitivity_pct > 0.0

    # Law ordering: mori_tanaka (with c > 0) and gibson_ashby (p=2) are softer than linear_void
    _, s_mt, _ = map_as_built_element_scales(
        mesh, void_scan, void_reg, config=HomogenizationConfig(law="mori_tanaka")
    )
    _, s_ga, _ = map_as_built_element_scales(
        mesh,
        void_scan,
        void_reg,
        config=HomogenizationConfig(law="gibson_ashby", gibson_ashby_exponent=2.0),
    )
    _, s_lv, _ = map_as_built_element_scales(
        mesh, void_scan, void_reg, config=HomogenizationConfig(law="linear_void")
    )
    assert float(np.mean(s_mt)) < float(np.mean(s_lv))
    assert float(np.mean(s_ga)) < float(np.mean(s_lv))

    # 4. HomogenizationConfig validation
    with pytest.raises(AsBuiltError):
        HomogenizationConfig(law="invalid_law")  # type: ignore[arg-type]
    with pytest.raises(AsBuiltError):
        HomogenizationConfig(gibson_ashby_exponent=0.5)
    with pytest.raises(AsBuiltError):
        HomogenizationConfig(stiffness_floor=0.5)

    # 5. Closed STL mapping uses closed_surface_occupancy and caps overbuild <= 1.0
    from piginot.as_built.metrology import load_inspection_scan

    stl_path = tmp_path / "over_brick.stl"
    over_nodes = np.asarray(mesh.nodes, dtype=np.float64).copy()
    over_nodes[:, 0] *= 1.15
    _write_binary_stl(
        stl_path, over_nodes, np.asarray(mesh.surface_triangles, dtype=np.int64)
    )
    stl_scan = load_inspection_scan(stl_path)
    rho_stl, s_stl, basis_stl = map_as_built_element_scales(
        mesh, stl_scan, _identity_registration(mesh, stl_scan)
    )
    assert basis_stl == "closed_surface_occupancy"
    assert float(np.max(rho_stl)) <= 1.0
    assert float(np.max(s_stl)) <= 1.0

    # 6. Fail closed on pin load and cancelling loads
    with pytest.raises(AsBuiltError):
        evaluate_as_built_stiffness(
            mesh,
            nom_scan,
            nom_reg,
            nom_pores,
            youngs_modulus_mpa=70_000.0,
            poisson_ratio=0.30,
            density_g_per_cm3=2.70,
            dirichlet_bcs=bcs,
            load_cases=loads,
            has_pin_load=True,
        )
    cancelling = [
        TractionBC3D("p1", ("y_max",), (10.0, 0.0, 0.0)),
        TractionBC3D("p2", ("y_min",), (-10.0, 0.0, 0.0)),
    ]
    with pytest.raises(AsBuiltError):
        evaluate_as_built_stiffness(
            mesh,
            nom_scan,
            nom_reg,
            nom_pores,
            youngs_modulus_mpa=70_000.0,
            poisson_ratio=0.30,
            density_g_per_cm3=2.70,
            dirichlet_bcs=bcs,
            load_cases=cancelling,
        )


def test_surface_only_open_stl_or_point_cloud_reduces_boundary_element_stiffness(
    tmp_path: Path,
) -> None:
    from piginot.as_built.mechanics import (
        evaluate_as_built_stiffness,
        map_as_built_element_scales,
    )
    from piginot.as_built.metrology import extract_internal_pores, load_inspection_scan

    lx, ly, lz = 24.0, 12.0, 12.0
    mesh = make_brick_tet4_mesh(lx, ly, lz, 4, 3, 3)

    # 1. Point cloud with underbuild localized on z_max (shifted inward by 1.2 mm)
    # and overbuild on y_max (shifted outward by 0.8 mm).
    pts = _brick_surface_points(lx, ly, lz, step=2.0)
    on_top = np.isclose(pts[:, 2], lz)
    pts[on_top, 2] -= 1.2
    on_ymax = np.isclose(pts[:, 1], ly) & (~on_top)
    pts[on_ymax, 1] += 0.8
    csv_path = tmp_path / "underbuilt_pc.csv"
    csv_path.write_text(
        "\n".join(["x_mm,y_mm,z_mm"] + [f"{p[0]},{p[1]},{p[2]}" for p in pts]),
        encoding="utf-8",
    )
    pc_scan = load_inspection_scan(csv_path)
    pc_reg = _identity_registration(mesh, pc_scan)
    rho_pc, s_pc, basis_pc = map_as_built_element_scales(mesh, pc_scan, pc_reg)
    assert basis_pc == "surface_deviation_only"
    assert float(np.max(rho_pc)) <= 1.0
    assert float(np.max(s_pc)) <= 1.0
    assert float(np.min(rho_pc)) < 0.90
    assert float(np.min(s_pc)) < 0.90

    # Deep interior elements (no node on surface and centroid > 2 * h_e from skin)
    # must remain at 1.0. Verify on a 6x6x6 cube where h_e = 2 mm and 2*h_e = 4 mm.
    deep_mesh = make_brick_tet4_mesh(12.0, 12.0, 12.0, 6, 6, 6)
    deep_pts = _brick_surface_points(12.0, 12.0, 12.0, step=2.0)
    deep_pts[np.isclose(deep_pts[:, 2], 12.0), 2] -= 1.0
    deep_csv = tmp_path / "deep_underbuilt.csv"
    deep_csv.write_text(
        "\n".join(["x_mm,y_mm,z_mm"] + [f"{p[0]},{p[1]},{p[2]}" for p in deep_pts]),
        encoding="utf-8",
    )
    deep_scan = load_inspection_scan(deep_csv)
    rho_deep, _, _ = map_as_built_element_scales(
        deep_mesh, deep_scan, _identity_registration(deep_mesh, deep_scan)
    )
    deep_nodes = np.asarray(deep_mesh.nodes, dtype=np.float64)
    deep_surf = {int(i) for tri in deep_mesh.surface_triangles for i in tri}
    deep_interior = [
        idx
        for idx, cell in enumerate(deep_mesh.cells)
        if not any(n in deep_surf for n in cell)
        and np.all(deep_nodes[list(cell), :].mean(axis=0) > 4.0)
        and np.all(deep_nodes[list(cell), :].mean(axis=0) < 8.0)
    ]
    assert deep_interior
    np.testing.assert_allclose(rho_deep[deep_interior], 1.0)
    assert float(np.min(rho_deep)) < 0.90
    assert float(np.max(rho_deep)) <= 1.0

    pc_pores = extract_internal_pores(mesh, pc_scan, pc_reg)
    assert not pc_pores.internal_inspection_available
    bcs = [DirichletBC3D("clamp", ("x_min",), ("x", "y", "z"), (0.0, 0.0, 0.0))]
    loads = [TractionBC3D("pull", ("x_max",), (10.0, 0.0, 0.0))]
    res_pc, _ = evaluate_as_built_stiffness(
        mesh,
        pc_scan,
        pc_reg,
        pc_pores,
        youngs_modulus_mpa=70_000.0,
        poisson_ratio=0.30,
        density_g_per_cm3=2.70,
        dirichlet_bcs=bcs,
        load_cases=loads,
    )
    assert res_pc.mapping_basis == "surface_deviation_only"
    assert res_pc.as_built_stiffness_n_per_mm < res_pc.nominal_stiffness_n_per_mm
    assert res_pc.threshold_sensitivity_pct == 0.0
    assert (
        res_pc.threshold_stiffness_band_n_per_mm[0]
        == res_pc.as_built_stiffness_n_per_mm
    )

    # 2. Open STL (drop triangles on x_min so open_edges > 0) with inward shift on z_max
    nodes = np.asarray(mesh.nodes, dtype=np.float64).copy()
    tris = np.asarray(mesh.surface_triangles, dtype=np.int64)
    drop = set(mesh.semantic_face_tags["x_min"])
    keep = np.array([i for i in range(len(tris)) if i not in drop], dtype=np.int64)
    on_top_nodes = np.isclose(nodes[:, 2], lz)
    nodes[on_top_nodes, 2] -= 1.0
    open_stl = tmp_path / "open_underbuilt.stl"
    _write_binary_stl(open_stl, nodes, tris[keep])
    stl_scan = load_inspection_scan(open_stl)
    assert stl_scan.skin is not None and stl_scan.skin.open_edges > 0
    rho_open, s_open, basis_open = map_as_built_element_scales(
        mesh, stl_scan, _identity_registration(mesh, stl_scan)
    )
    assert basis_open == "surface_deviation_only"
    assert float(np.max(rho_open)) <= 1.0
    assert float(np.min(s_open)) < 0.95


def test_fixture_compliance_separation_and_unphysical_refusal() -> None:
    from piginot.as_built.mechanics import (
        AsBuiltError,
        FixtureComplianceSpec,
        calibrate_fixture_compliance_from_records,
        separate_fixture_compliance,
    )

    # Exact series-spring truth: K_spec_true = 400 N/mm, K_fix_true = 1000 N/mm
    k_spec_true = 400.0
    k_fix_true = 1000.0
    k_meas = 1.0 / (1.0 / k_spec_true + 1.0 / k_fix_true)  # 285.714...
    u_meas = 2.0
    u_fix = 20.0
    fixture = FixtureComplianceSpec(
        fixture_stiffness_n_per_mm=k_fix_true,
        fixture_stiffness_std_n_per_mm=u_fix,
        source="stated",
    )
    corr = separate_fixture_compliance(k_meas, fixture, measurement_std_n_per_mm=u_meas)
    assert corr.corrected_specimen_stiffness_n_per_mm == pytest.approx(
        k_spec_true, rel=1.0e-12
    )
    expected_std = (k_spec_true**2) * math.sqrt(
        (u_meas / (k_meas**2)) ** 2 + (u_fix / (k_fix_true**2)) ** 2
    )
    assert corr.corrected_std_n_per_mm == pytest.approx(expected_std, rel=1.0e-12)

    # Unphysical refusals: K_meas >= K_fix, K_meas <= 0, negative std, bad fixture
    with pytest.raises(AsBuiltError):
        separate_fixture_compliance(k_fix_true, fixture)
    with pytest.raises(AsBuiltError):
        separate_fixture_compliance(k_fix_true + 50.0, fixture)
    with pytest.raises(AsBuiltError):
        separate_fixture_compliance(0.0, fixture)
    with pytest.raises(AsBuiltError):
        separate_fixture_compliance(k_meas, fixture, measurement_std_n_per_mm=-1.0)
    with pytest.raises(AsBuiltError):
        FixtureComplianceSpec(fixture_stiffness_n_per_mm=-100.0)
    with pytest.raises(AsBuiltError):
        FixtureComplianceSpec(
            fixture_stiffness_n_per_mm=100.0, fixture_stiffness_std_n_per_mm=-0.1
        )

    # Calibration from training specimens recovers K_fix (robust to outlier)
    pairs = [
        (1.0 / (1.0 / 300.0 + 1.0 / 1000.0), 300.0),
        (1.0 / (1.0 / 450.0 + 1.0 / 1000.0), 450.0),
        (1.0 / (1.0 / 500.0 + 1.0 / 1020.0), 500.0),
        (1.0 / (1.0 / 350.0 + 1.0 / 980.0), 350.0),
        (1.0 / (1.0 / 400.0 + 1.0 / 400.0), 400.0),  # outlier
    ]
    cal = calibrate_fixture_compliance_from_records(pairs)
    assert cal is not None
    assert cal.source == "calibrated_from_training_specimens"
    assert cal.fixture_stiffness_n_per_mm == pytest.approx(1000.0, rel=0.05)
    assert cal.fixture_stiffness_std_n_per_mm >= 0.0

    # Zero / negative net compliance -> None
    assert calibrate_fixture_compliance_from_records([]) is None
    assert (
        calibrate_fixture_compliance_from_records([(500.0, 500.0), (600.0, 550.0)])
        is None
    )


def test_murakami_fatigue_criticality_ranks_surface_high_stress_pore_first_and_never_claims_life() -> (
    None
):
    from piginot.as_built.mechanics import (
        FATIGUE_RANKING_SCOPE_WARNING,
        rank_fatigue_critical_locations,
        rank_specimens_by_fatigue_criticality,
    )
    from piginot.as_built.metrology import (
        DetectedPore,
        FaceDeviationSummary,
        PoreAnalysisResult,
        RegistrationResult,
    )

    mesh = make_brick_tet4_mesh(30.0, 10.0, 10.0, 3, 2, 2)
    n_elem = len(mesh.cells)
    # Assign higher uniaxial tensile sigma_xx (200 MPa) on x < 10 elements,
    # lower (50 MPa) on x >= 20 elements.
    sigma_elem = np.zeros((n_elem, 3, 3), dtype=np.float64)
    nodes = np.asarray(mesh.nodes, dtype=np.float64)
    for e_idx, cell in enumerate(mesh.cells):
        cx = float(np.mean(nodes[list(cell), 0]))
        s_xx = 200.0 if cx < 10.0 else (100.0 if cx < 20.0 else 50.0)
        sigma_elem[e_idx, 0, 0] = s_xx

    reg = RegistrationResult(
        status="REGISTERED",
        modality="ct_volume",
        rotation_matrix=((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)),
        translation_mm=(0.0, 0.0, 0.0),
        rms_deviation_mm=0.0,
        mean_signed_deviation_mm=0.0,
        p95_abs_deviation_mm=0.0,
        max_abs_deviation_mm=0.0,
        max_underbuild_mm=0.0,
        max_overbuild_mm=0.0,
        surface_coverage_fraction=1.0,
        face_deviations={
            tag: FaceDeviationSummary(tag, 10, 0.0, 0.0, 0.0, 0.0, 1.0)
            for tag in sorted(mesh.semantic_face_tags)
        },
        refusal_reasons=(),
        icp_iterations=1,
    )
    pore_surf_high = DetectedPore(
        pore_id="P001",
        centroid_mm=(5.0, 5.0, 5.0),
        voxel_count=8,
        volume_mm3=8.0,
        equivalent_diameter_mm=2.0,
        bounding_box_mm=(2.0, 2.0, 2.0),
        sphericity=0.8,
        projected_area_mm2=1.0,
        sqrt_area_mm=1.0,
        distance_to_surface_mm=0.0,
        surface_connected=True,
        near_surface=True,
        nearest_face_tag="y_max",
    )
    pore_int_same_stress = DetectedPore(
        pore_id="P002",
        centroid_mm=(5.0, 5.0, 5.0),
        voxel_count=8,
        volume_mm3=8.0,
        equivalent_diameter_mm=2.0,
        bounding_box_mm=(2.0, 2.0, 2.0),
        sphericity=0.8,
        projected_area_mm2=1.0,
        sqrt_area_mm=1.0,
        distance_to_surface_mm=3.0,
        surface_connected=False,
        near_surface=False,
        nearest_face_tag=None,
    )
    pore_int_low_stress = DetectedPore(
        pore_id="P003",
        centroid_mm=(25.0, 5.0, 5.0),
        voxel_count=8,
        volume_mm3=8.0,
        equivalent_diameter_mm=2.0,
        bounding_box_mm=(2.0, 2.0, 2.0),
        sphericity=0.8,
        projected_area_mm2=1.0,
        sqrt_area_mm=1.0,
        distance_to_surface_mm=3.0,
        surface_connected=False,
        near_surface=False,
        nearest_face_tag=None,
    )
    pa = PoreAnalysisResult(
        internal_inspection_available=True,
        status="EVALUATED",
        threshold_used=500.0,
        sensitivity_method="none",
        nominal_solid_volume_mm3=3000.0,
        as_built_solid_volume_mm3=2976.0,
        internal_porosity_fraction=24.0 / 3000.0,
        total_pore_count=3,
        pores=(pore_surf_high, pore_int_same_stress, pore_int_low_stress),
        threshold_sweep=(),
        warnings=(),
    )
    fc = rank_fatigue_critical_locations(mesh, reg, pa, sigma_elem, top_k=2)
    assert fc.internal_pores_evaluated
    assert fc.absolute_fatigue_life_claimed is False
    assert fc.cycles_to_failure_predicted is None
    assert fc.fatigue_scope_warning == FATIGUE_RANKING_SCOPE_WARNING
    assert len(fc.top_locations) == 2
    assert [loc.rank for loc in fc.top_locations] == [1, 2]
    assert [loc.location_id for loc in fc.top_locations] == ["P001", "P002"]
    assert fc.top_locations[0].source_kind == "surface_connected_pore"
    assert fc.top_locations[0].geometry_factor_y == pytest.approx(0.65)
    assert fc.top_locations[1].geometry_factor_y == pytest.approx(0.50)
    expected_k1 = 0.65 * 200.0 * math.sqrt(math.pi * 1.0e-3)
    expected_k2 = 0.50 * 200.0 * math.sqrt(math.pi * 1.0e-3)
    assert fc.top_locations[0].k_proxy_mpa_sqrt_m == pytest.approx(expected_k1)
    assert fc.top_locations[1].k_proxy_mpa_sqrt_m == pytest.approx(expected_k2)
    assert fc.specimen_criticality_index_mpa_sqrt_m == pytest.approx(expected_k1)
    assert (
        strict_json_loads(json.dumps(fc.document()))["cycles_to_failure_predicted"]
        is None
    )

    # Surface-only scan ranks surface underbuild and marks internal_pores_evaluated=False
    surf_reg = replace(
        reg,
        modality="point_cloud",
        face_deviations={
            **reg.face_deviations,
            "z_max": FaceDeviationSummary("z_max", 10, -0.4, 0.4, 0.6, 0.0, 1.0),
        },
    )
    surf_pa = PoreAnalysisResult(
        internal_inspection_available=False,
        status="NOT_OBSERVABLE_FROM_SURFACE_SCAN",
        threshold_used=None,
        sensitivity_method="none",
        nominal_solid_volume_mm3=3000.0,
        as_built_solid_volume_mm3=None,
        internal_porosity_fraction=None,
        total_pore_count=None,
        pores=(),
        threshold_sweep=(),
        warnings=("not observable",),
    )
    fc_surf = rank_fatigue_critical_locations(mesh, surf_reg, surf_pa, sigma_elem)
    assert not fc_surf.internal_pores_evaluated
    assert fc_surf.absolute_fatigue_life_claimed is False
    assert fc_surf.cycles_to_failure_predicted is None
    assert len(fc_surf.top_locations) == 1
    assert fc_surf.top_locations[0].source_kind == "surface_underbuild"
    assert fc_surf.top_locations[0].nearest_face_tag == "z_max"
    assert fc_surf.warnings

    # Specimen ranking orders descending and never claims life
    ranked = rank_specimens_by_fatigue_criticality(
        [("SN-B", 2.0), ("SN-A", 8.5), ("SN-C", 4.1)]
    )
    assert [r["serial_number"] for r in ranked] == ["SN-A", "SN-C", "SN-B"]
    assert [r["rank"] for r in ranked] == [1, 2, 3]
    assert all(r["absolute_fatigue_life_claimed"] is False for r in ranked)
    assert all(r["cycles_to_failure_predicted"] is None for r in ranked)


def test_receipt_applicability_distinguishes_all_four_verdicts_across_all_four_artifacts() -> (
    None
):
    from piginot.as_built.mechanics import (
        FATIGUE_RANKING_SCOPE_WARNING,
        ApplicabilityThresholds,
        AsBuiltStiffnessResult,
        FatigueCriticalityReport,
        FatigueCriticalLocation,
        evaluate_receipt_applicability,
    )
    from piginot.as_built.metrology import (
        DetectedPore,
        FaceDeviationSummary,
        PoreAnalysisResult,
        RegistrationResult,
    )

    mesh = make_brick_tet4_mesh(20.0, 10.0, 10.0, 2, 2, 2)
    brief_doc = _make_brief_doc(mesh, allowable_mpa=250.0, safety_factor_target=1.5)
    part_check_doc = _make_part_check_doc(
        mesh, brief_doc, nominal_sf=3.0, nominal_disp_mm=0.01, nominal_vm_mpa=80.0
    )
    env_doc = _make_load_envelope_doc(
        mesh, brief_doc, basis_face="x_max", verified_sf=3.0, verified_disp_mm=0.01
    )
    reg_suite = FailureRegressionSuite(
        geometry_id=mesh.mesh_id,
        cases=(
            FailureRegressionCase(
                case_id="case-1",
                label="Saved failure",
                face_forces=(FaceForceEntry("y_max", (0.0, 200.0, 0.0)),),
                discovered_on_geometry_id=mesh.mesh_id,
                discovered_on_brief_sha256=brief_doc["brief_sha256"],
                trigger_qoi="safety_factor",
                discovered_value=1.2,
                limit_value=1.5,
            ),
        ),
        last_brief_sha256="0" * 64,  # intentionally differs -> note only, NOT refused
    )
    contract = RequirementContract(
        requirements=(
            Requirement(
                id="stiff",
                qoi="stiffness_n_per_mm",
                min=90.0,
                evidence=Evidence.FEM,
            ),
        ),
        load_case_sha256=load_case_digest(brief_doc),
    )
    saved: dict[str, tuple[str, dict[str, Any]]] = {
        "part_check": ("certification_3d/part_check.json", part_check_doc),
        "load_envelope": ("certification_3d/load_envelope.json", env_doc),
        "failure_regression": (
            "certification_3d/failure_regression_cases.json",
            reg_suite.signed_document(),
        ),
        "requirement_contract": (
            "requirement_contract_3d.json",
            contract.signed_document(),
        ),
    }

    base_faces = {
        tag: FaceDeviationSummary(tag, 10, 0.0, 0.05, 0.05, 0.05, 1.0)
        for tag in sorted(mesh.semantic_face_tags)
    }
    base_reg = RegistrationResult(
        status="REGISTERED",
        modality="ct_volume",
        rotation_matrix=((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)),
        translation_mm=(0.0, 0.0, 0.0),
        rms_deviation_mm=0.05,
        mean_signed_deviation_mm=0.0,
        p95_abs_deviation_mm=0.05,
        max_abs_deviation_mm=0.05,
        max_underbuild_mm=0.05,
        max_overbuild_mm=0.05,
        surface_coverage_fraction=0.98,
        face_deviations=base_faces,
        refusal_reasons=(),
        icp_iterations=1,
    )
    base_pa = PoreAnalysisResult(
        internal_inspection_available=True,
        status="EVALUATED",
        threshold_used=500.0,
        sensitivity_method="none",
        nominal_solid_volume_mm3=2000.0,
        as_built_solid_volume_mm3=1998.0,
        internal_porosity_fraction=0.001,
        total_pore_count=0,
        pores=(),
        threshold_sweep=(),
        warnings=(),
    )
    base_stiff = AsBuiltStiffnessResult(
        homogenization_law="mori_tanaka",
        mapping_basis="ct_voxel_occupancy",
        nominal_stiffness_n_per_mm=100.0,
        as_built_stiffness_n_per_mm=98.0,
        stiffness_ratio=0.98,
        stiffness_change_pct=-2.0,
        threshold_stiffness_band_n_per_mm=(96.0, 99.0),
        threshold_sensitivity_pct=3.06,
        nominal_peak_von_mises_mpa=80.0,
        as_built_macro_peak_von_mises_mpa=84.0,
        stress_amplification_ratio=1.05,
        nominal_max_displacement_mm=0.01,
        as_built_max_displacement_mm=0.0102,
        displacement_amplification_ratio=1.02,
        effective_solid_fraction=0.99,
        nominal_mass_g=5.4,
        as_built_mass_g=5.35,
        warnings=(),
    )
    base_fc = FatigueCriticalityReport(
        internal_pores_evaluated=True,
        absolute_fatigue_life_claimed=False,
        cycles_to_failure_predicted=None,
        specimen_criticality_index_mpa_sqrt_m=0.0,
        specimen_vm_criticality_index_mpa_sqrt_m=0.0,
        top_locations=(),
        fatigue_scope_warning=FATIGUE_RANKING_SCOPE_WARNING,
        warnings=(),
    )

    # 1. STILL_APPLICABLE across all four artifacts (note suite.last_brief_sha256 mismatch is not refusal)
    rep_ok = evaluate_receipt_applicability(
        brief_doc, base_reg, base_pa, base_stiff, base_fc, saved_receipts=saved
    )
    assert rep_ok.overall_status == "STILL_APPLICABLE"
    assert len(rep_ok.items) == 4
    assert all(item.status == "STILL_APPLICABLE" for item in rep_ok.items)
    assert all(item.verified_hash and item.binding_matched for item in rep_ok.items)

    # 2. RESCAN_RECOMMENDED: threshold stiffness band straddles contract limit (88..94 vs min=90)
    straddle_stiff = replace(
        base_stiff,
        as_built_stiffness_n_per_mm=92.0,
        stiffness_ratio=0.92,
        stiffness_change_pct=-8.0,
        threshold_stiffness_band_n_per_mm=(88.0, 94.0),
        threshold_sensitivity_pct=6.5,
    )
    rep_rescan = evaluate_receipt_applicability(
        brief_doc, base_reg, base_pa, straddle_stiff, base_fc, saved_receipts=saved
    )
    assert rep_rescan.overall_status == "RESCAN_RECOMMENDED"
    item_by_kind = {i.artifact_kind: i for i in rep_rescan.items}
    assert item_by_kind["requirement_contract"].status == "RESCAN_RECOMMENDED"

    # Also RESCAN_RECOMMENDED for marginal surface coverage (< warn_surface_coverage)
    low_cov_reg = replace(base_reg, surface_coverage_fraction=0.70)
    rep_cov = evaluate_receipt_applicability(
        brief_doc, low_cov_reg, base_pa, base_stiff, base_fc, saved_receipts=saved
    )
    assert rep_cov.overall_status == "RESCAN_RECOMMENDED"

    # 3. RESOLVE_REQUIRED: face underbuild on regression face, stiffness drop, high-stress pore,
    # and CERTIFIED_BOUND contract requirement
    underbuilt_reg = replace(
        base_reg,
        max_underbuild_mm=0.8,
        face_deviations={
            **base_faces,
            "y_max": FaceDeviationSummary("y_max", 10, -0.5, 0.7, 0.8, 0.0, 1.0),
        },
    )
    rep_resolve_face = evaluate_receipt_applicability(
        brief_doc,
        underbuilt_reg,
        base_pa,
        base_stiff,
        base_fc,
        saved_receipts=saved,
        thresholds=ApplicabilityThresholds(max_surface_deviation_mm=0.5),
    )
    assert rep_resolve_face.overall_status == "RESOLVE_REQUIRED"
    assert {i.artifact_kind: i for i in rep_resolve_face.items}[
        "failure_regression"
    ].status == "RESOLVE_REQUIRED"

    high_pore = DetectedPore(
        "P001",
        (5.0, 5.0, 5.0),
        8,
        8.0,
        2.0,
        (2.0, 2.0, 2.0),
        0.8,
        0.64,
        0.8,
        2.0,
        False,
        False,
        None,
    )
    pore_pa = replace(base_pa, total_pore_count=1, pores=(high_pore,))
    pore_fc = replace(
        base_fc,
        specimen_criticality_index_mpa_sqrt_m=2.0,
        top_locations=(
            FatigueCriticalLocation(
                1,
                "P001",
                "internal_pore",
                (5.0, 5.0, 5.0),
                0.8,
                2.0,
                False,
                False,
                0.5,
                60.0,
                60.0,
                1.5,
                1.5,
                None,
            ),
        ),
    )
    rep_pore = evaluate_receipt_applicability(
        brief_doc, base_reg, pore_pa, base_stiff, pore_fc, saved_receipts=saved
    )
    assert rep_pore.overall_status == "RESOLVE_REQUIRED"

    # CERTIFIED_BOUND contract guard
    cert_contract = RequirementContract(
        requirements=(
            Requirement(
                id="stiff-cert",
                qoi="stiffness_n_per_mm",
                min=50.0,
                evidence=Evidence.CERTIFIED_BOUND,
            ),
        ),
        load_case_sha256=load_case_digest(brief_doc),
    )
    rep_cert = evaluate_receipt_applicability(
        brief_doc,
        base_reg,
        base_pa,
        base_stiff,
        base_fc,
        saved_receipts={
            "requirement_contract": (
                "requirement_contract_3d.json",
                cert_contract.signed_document(),
            )
        },
    )
    assert rep_cert.overall_status == "RESOLVE_REQUIRED"

    # 4. REFUSED: tampered hash on part_check.json overrides RESOLVE_REQUIRED (precedence!)
    tampered_pc = copy.deepcopy(part_check_doc)
    tampered_pc["verdict"] = "FAIL"
    rep_ref = evaluate_receipt_applicability(
        brief_doc,
        underbuilt_reg,
        base_pa,
        base_stiff,
        base_fc,
        saved_receipts={**saved, "part_check": ("part_check.json", tampered_pc)},
    )
    assert rep_ref.overall_status == "REFUSED"
    assert {i.artifact_kind: i for i in rep_ref.items}[
        "part_check"
    ].verified_hash is False


def test_verify_as_built_report_detects_tamper_mixed_keys_and_epistemic_violations(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from piginot.as_built.mechanics import (
        AS_BUILT_REPORT_SCHEMA,
        AS_BUILT_SCOPE,
        inspect_as_built_specimen,
        verify_as_built_report,
    )

    lx, ly, lz = 16.0, 10.0, 10.0
    mesh = make_brick_tet4_mesh(lx, ly, lz, 2, 2, 2)
    brief_doc = _make_brief_doc(mesh)
    bcs = [DirichletBC3D("clamp", ("x_min",), ("x", "y", "z"), (0.0, 0.0, 0.0))]
    loads = [TractionBC3D("pull", ("x_max",), (10.0, 0.0, 0.0))]

    ct_scan = _brick_ct_scan(tmp_path, "inspect_nom", lx, ly, lz, (1.0, 1.0, 1.0))
    report = inspect_as_built_specimen(
        mesh,
        ct_scan,
        serial_number="SN-001",
        brief_doc=brief_doc,
        youngs_modulus_mpa=70_000.0,
        poisson_ratio=0.30,
        density_g_per_cm3=2.70,
        dirichlet_bcs=bcs,
        load_cases=loads,
        initial_rotation=np.eye(3),
        initial_translation_mm=np.zeros(3),
    )
    doc = report.document()
    assert doc["schema"] == AS_BUILT_REPORT_SCHEMA
    assert doc["claim"] == {
        "numerical_only": True,
        "experimental_validation_tier": "UNVALIDATED",
        "absolute_fatigue_life_claimed": False,
        "scope": AS_BUILT_SCOPE,
    }
    ok, errs = verify_as_built_report(doc)
    assert ok, errs

    # Tampered payload fails digest check
    tampered = copy.deepcopy(doc)
    tampered["serial_number"] = "SN-TAMPERED"
    ok_t, errs_t = verify_as_built_report(tampered)
    assert not ok_t
    assert any("receipt_sha256" in e for e in errs_t)

    # Non-string key does NOT crash with TypeError
    mixed: dict[Any, Any] = copy.deepcopy(doc)
    mixed[42] = "bad"
    ok_m, errs_m = verify_as_built_report(mixed)
    assert not ok_m
    assert any("42" in e for e in errs_m)

    # Epistemic violation: claiming absolute fatigue life or experimental validation fails
    def _resign(d: dict[str, Any]) -> dict[str, Any]:
        unsigned = {k: v for k, v in d.items() if k != "receipt_sha256"}
        return {**unsigned, "receipt_sha256": _sha256_canonical(unsigned)}

    bad_claim = copy.deepcopy(doc)
    bad_claim["claim"]["experimental_validation_tier"] = "VALIDATED"
    bad_claim["claim"]["absolute_fatigue_life_claimed"] = True
    ok_c, errs_c = verify_as_built_report(_resign(bad_claim))
    assert not ok_c
    assert len(errs_c) >= 2

    bad_life = copy.deepcopy(doc)
    bad_life["fatigue_criticality"]["cycles_to_failure_predicted"] = 10_000.0
    ok_l, errs_l = verify_as_built_report(_resign(bad_life))
    assert not ok_l
    assert any("cycles_to_failure_predicted" in e for e in errs_l)

    bad_surf = copy.deepcopy(doc)
    bad_surf["pore_analysis"]["internal_inspection_available"] = False
    bad_surf["pore_analysis"]["status"] = "EVALUATED"
    ok_s, errs_s = verify_as_built_report(_resign(bad_surf))
    assert not ok_s
    assert any("internal_inspection_available" in e for e in errs_s)

    # Refused registration fails closed WITHOUT invoking LinearPart
    def _forbid_linear_part(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("LinearPart must not be invoked on REFUSED registration")

    monkeypatch.setattr(
        "piginot.optimization.linear_part_3d.LinearPart", _forbid_linear_part
    )
    ref_report = inspect_as_built_specimen(
        mesh,
        ct_scan,
        serial_number="SN-REF",
        brief_doc=brief_doc,
        youngs_modulus_mpa=70_000.0,
        poisson_ratio=0.30,
        density_g_per_cm3=2.70,
        dirichlet_bcs=bcs,
        load_cases=loads,
        max_registration_rms_mm=1.0e-9,
    )
    assert ref_report.overall_status == "REFUSED"
    assert ref_report.pore_analysis.status == "REFUSED"
    assert ref_report.stiffness is None
    assert ref_report.fatigue_criticality is None
    assert ref_report.receipt_applicability.overall_status == "REFUSED"
    ok_r, errs_r = verify_as_built_report(ref_report.document())
    assert ok_r, errs_r

    # Confirm PEP 562 laziness still holds for piginot.as_built
    code = (
        "import sys, piginot.as_built\n"
        "loaded = set(sys.modules)\n"
        "bad = loaded & {'piginot.as_built.metrology', 'piginot.as_built.mechanics', 'torch', 'piginot.fem', 'scipy.sparse'}\n"
        "assert not bad, f'eagerly imported: {sorted(bad)}'\n"
        "fn = piginot.as_built.inspect_as_built_specimen\n"
        "assert callable(fn)\n"
        "assert 'piginot.as_built.mechanics' in sys.modules\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"stdout={proc.stdout}\nstderr={proc.stderr}"


def test_receipt_binding_rejects_null_or_empty_identifiers_and_malformed_part_check() -> (
    None
):
    from piginot.as_built.mechanics import (
        FATIGUE_RANKING_SCOPE_WARNING,
        AsBuiltStiffnessResult,
        FatigueCriticalityReport,
        evaluate_receipt_applicability,
    )
    from piginot.as_built.metrology import (
        FaceDeviationSummary,
        PoreAnalysisResult,
        RegistrationResult,
    )

    mesh = make_brick_tet4_mesh(20.0, 10.0, 10.0, 2, 2, 2)
    base_brief = _make_brief_doc(mesh, allowable_mpa=250.0, safety_factor_target=1.5)
    base_reg = RegistrationResult(
        status="REGISTERED",
        modality="ct_volume",
        rotation_matrix=((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)),
        translation_mm=(0.0, 0.0, 0.0),
        rms_deviation_mm=0.02,
        mean_signed_deviation_mm=0.0,
        p95_abs_deviation_mm=0.02,
        max_abs_deviation_mm=0.02,
        max_underbuild_mm=0.02,
        max_overbuild_mm=0.02,
        surface_coverage_fraction=0.99,
        face_deviations={
            tag: FaceDeviationSummary(tag, 10, 0.0, 0.02, 0.02, 0.02, 1.0)
            for tag in sorted(mesh.semantic_face_tags)
        },
        refusal_reasons=(),
        icp_iterations=1,
    )
    base_pa = PoreAnalysisResult(
        internal_inspection_available=True,
        status="EVALUATED",
        threshold_used=500.0,
        sensitivity_method="none",
        nominal_solid_volume_mm3=2000.0,
        as_built_solid_volume_mm3=1998.0,
        internal_porosity_fraction=0.001,
        total_pore_count=0,
        pores=(),
        threshold_sweep=(),
        warnings=(),
    )
    base_stiff = AsBuiltStiffnessResult(
        homogenization_law="mori_tanaka",
        mapping_basis="ct_voxel_occupancy",
        nominal_stiffness_n_per_mm=100.0,
        as_built_stiffness_n_per_mm=99.0,
        stiffness_ratio=0.99,
        stiffness_change_pct=-1.0,
        threshold_stiffness_band_n_per_mm=(98.0, 100.0),
        threshold_sensitivity_pct=2.0,
        nominal_peak_von_mises_mpa=80.0,
        as_built_macro_peak_von_mises_mpa=81.0,
        stress_amplification_ratio=1.0125,
        nominal_max_displacement_mm=0.01,
        as_built_max_displacement_mm=0.0101,
        displacement_amplification_ratio=1.01,
        effective_solid_fraction=0.995,
        nominal_mass_g=5.4,
        as_built_mass_g=5.37,
        warnings=(),
    )
    base_fc = FatigueCriticalityReport(
        internal_pores_evaluated=True,
        absolute_fatigue_life_claimed=False,
        cycles_to_failure_predicted=None,
        specimen_criticality_index_mpa_sqrt_m=0.0,
        specimen_vm_criticality_index_mpa_sqrt_m=0.0,
        top_locations=(),
        fatigue_scope_warning=FATIGUE_RANKING_SCOPE_WARNING,
        warnings=(),
    )

    # 1. Missing and empty identifiers on BOTH brief and receipts MUST NOT match (None != None, "" != "")
    for missing_val in (None, ""):
        brief_bad = copy.deepcopy(base_brief)
        pc_bad = _make_part_check_doc(mesh, base_brief)
        env_bad = _make_load_envelope_doc(mesh, base_brief)
        if missing_val is None:
            brief_bad.pop("geometry_id")
            brief_bad.pop("brief_sha256")
            pc_bad["part"].pop("mesh_id")
            pc_bad["provenance"].pop("brief_sha256")
            env_bad.pop("geometry_id")
            env_bad.pop("brief_sha256")
        else:
            brief_bad["geometry_id"] = ""
            brief_bad["brief_sha256"] = ""
            pc_bad["part"]["mesh_id"] = ""
            pc_bad["provenance"]["brief_sha256"] = ""
            env_bad["geometry_id"] = ""
            env_bad["brief_sha256"] = ""
        pc_bad["receipt_sha256"] = part_check_receipt(pc_bad)
        env_unsigned = {k: v for k, v in env_bad.items() if k != "receipt_sha256"}
        env_bad["receipt_sha256"] = _sha256_canonical(env_unsigned)

        rep_null = evaluate_receipt_applicability(
            brief_bad,
            base_reg,
            base_pa,
            base_stiff,
            base_fc,
            saved_receipts={
                "part_check": ("certification_3d/part_check.json", pc_bad),
                "load_envelope": ("certification_3d/load_envelope.json", env_bad),
            },
        )
        assert rep_null.overall_status == "REFUSED"
        for item in rep_null.items:
            assert item.status == "REFUSED"
            assert item.binding_matched is False

        # Also check the registration.status == "REFUSED" branch
        ref_reg = replace(base_reg, status="REFUSED", refusal_reasons=("bad rms",))
        rep_null_ref = evaluate_receipt_applicability(
            brief_bad,
            ref_reg,
            base_pa,
            None,
            None,
            saved_receipts={
                "part_check": ("certification_3d/part_check.json", pc_bad),
                "load_envelope": ("certification_3d/load_envelope.json", env_bad),
            },
        )
        assert rep_null_ref.overall_status == "REFUSED"
        for item in rep_null_ref.items:
            assert item.binding_matched is False

    # 2a. Non-canonical part_check (NaN) fails closed without raising
    pc_nan = _make_part_check_doc(mesh, base_brief)
    pc_nan["scenarios"][0]["max_displacement_mm"] = float("nan")
    rep_nan = evaluate_receipt_applicability(
        base_brief,
        base_reg,
        base_pa,
        base_stiff,
        base_fc,
        saved_receipts={"part_check": ("certification_3d/part_check.json", pc_nan)},
    )
    assert rep_nan.overall_status == "REFUSED"
    assert rep_nan.items[0].status == "REFUSED"
    assert rep_nan.items[0].verified_hash is False

    # Also non-canonical part_check on REFUSED registration branch
    ref_reg = replace(base_reg, status="REFUSED", refusal_reasons=("bad rms",))
    rep_nan_ref = evaluate_receipt_applicability(
        base_brief,
        ref_reg,
        base_pa,
        None,
        None,
        saved_receipts={"part_check": ("certification_3d/part_check.json", pc_nan)},
    )
    assert rep_nan_ref.overall_status == "REFUSED"
    assert rep_nan_ref.items[0].verified_hash is False

    # 2b. safety_factor_target: None in signed part_check or load_envelope fails safely
    pc_none_sf = _make_part_check_doc(mesh, base_brief)
    pc_none_sf["requirement"]["safety_factor_target"] = None
    pc_none_sf["receipt_sha256"] = part_check_receipt(pc_none_sf)
    env_none_sf = _make_load_envelope_doc(mesh, base_brief)
    env_none_sf["requirement_summary"]["safety_factor_target"] = None
    env_none_sf_unsigned = {
        k: v for k, v in env_none_sf.items() if k != "receipt_sha256"
    }
    env_none_sf["receipt_sha256"] = _sha256_canonical(env_none_sf_unsigned)

    rep_none_sf = evaluate_receipt_applicability(
        base_brief,
        base_reg,
        base_pa,
        base_stiff,
        base_fc,
        saved_receipts={
            "part_check": ("certification_3d/part_check.json", pc_none_sf),
            "load_envelope": ("certification_3d/load_envelope.json", env_none_sf),
        },
    )
    assert rep_none_sf.overall_status == "REFUSED"
    assert all(item.status == "REFUSED" for item in rep_none_sf.items)


def test_high_stress_compressive_pore_beyond_top_k_still_triggers_resolve_required() -> (
    None
):
    from piginot.as_built.mechanics import (
        AsBuiltStiffnessResult,
        evaluate_receipt_applicability,
        rank_fatigue_critical_locations,
    )
    from piginot.as_built.metrology import (
        DetectedPore,
        FaceDeviationSummary,
        PoreAnalysisResult,
        RegistrationResult,
    )

    mesh = make_brick_tet4_mesh(20.0, 10.0, 10.0, 2, 2, 2)
    brief_doc = _make_brief_doc(mesh, allowable_mpa=250.0, safety_factor_target=1.5)
    nodes = np.asarray(mesh.nodes, dtype=np.float64)
    n_elem = len(mesh.cells)
    # x < 10: modest uniaxial tension (+40 MPa < 50% of 100 MPa peak)
    # x >= 10: high uniaxial compression (-100 MPa -> sigma_1 = 0, sigma_vm = 100 MPa)
    sigma_elem = np.zeros((n_elem, 3, 3), dtype=np.float64)
    for e_idx, cell in enumerate(mesh.cells):
        cx = float(np.mean(nodes[list(cell), 0]))
        sigma_elem[e_idx, 0, 0] = 40.0 if cx < 10.0 else -100.0

    reg = RegistrationResult(
        status="REGISTERED",
        modality="ct_volume",
        rotation_matrix=((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)),
        translation_mm=(0.0, 0.0, 0.0),
        rms_deviation_mm=0.02,
        mean_signed_deviation_mm=0.0,
        p95_abs_deviation_mm=0.02,
        max_abs_deviation_mm=0.02,
        max_underbuild_mm=0.02,
        max_overbuild_mm=0.02,
        surface_coverage_fraction=0.99,
        face_deviations={
            tag: FaceDeviationSummary(tag, 10, 0.0, 0.02, 0.02, 0.02, 1.0)
            for tag in sorted(mesh.semantic_face_tags)
        },
        refusal_reasons=(),
        icp_iterations=1,
    )
    # 17 larger tensile pores fill top_k=16; 18th pore is compressive with k_proxy == 0
    # and high von Mises (100 MPa >= 50% of 100 MPa nominal peak).
    pores = tuple(
        DetectedPore(
            pore_id=f"P{i:03d}",
            centroid_mm=(4.0, 5.0, 5.0),
            voxel_count=8,
            volume_mm3=8.0,
            equivalent_diameter_mm=2.0,
            bounding_box_mm=(2.0, 2.0, 2.0),
            sphericity=0.8,
            projected_area_mm2=1.0,
            sqrt_area_mm=1.0,
            distance_to_surface_mm=2.0,
            surface_connected=False,
            near_surface=False,
            nearest_face_tag=None,
        )
        for i in range(1, 18)
    ) + (
        DetectedPore(
            pore_id="P018",
            centroid_mm=(16.0, 5.0, 5.0),
            voxel_count=8,
            volume_mm3=8.0,
            equivalent_diameter_mm=2.0,
            bounding_box_mm=(2.0, 2.0, 2.0),
            sphericity=0.8,
            projected_area_mm2=0.64,
            sqrt_area_mm=0.8,
            distance_to_surface_mm=2.0,
            surface_connected=False,
            near_surface=False,
            nearest_face_tag=None,
        ),
    )
    pa = PoreAnalysisResult(
        internal_inspection_available=True,
        status="EVALUATED",
        threshold_used=500.0,
        sensitivity_method="none",
        nominal_solid_volume_mm3=2000.0,
        as_built_solid_volume_mm3=1900.0,
        internal_porosity_fraction=0.05,
        total_pore_count=18,
        pores=pores,
        threshold_sweep=(),
        warnings=(),
    )
    fc = rank_fatigue_critical_locations(mesh, reg, pa, sigma_elem, top_k=16)
    assert len(fc.top_locations) == 16
    assert all(loc.location_id != "P018" for loc in fc.top_locations)
    assert all(loc.nominal_von_mises_mpa < 50.0 for loc in fc.top_locations)

    stiff = AsBuiltStiffnessResult(
        homogenization_law="mori_tanaka",
        mapping_basis="ct_voxel_occupancy",
        nominal_stiffness_n_per_mm=100.0,
        as_built_stiffness_n_per_mm=98.0,
        stiffness_ratio=0.98,
        stiffness_change_pct=-2.0,
        threshold_stiffness_band_n_per_mm=(97.0, 99.0),
        threshold_sensitivity_pct=2.0,
        nominal_peak_von_mises_mpa=100.0,
        as_built_macro_peak_von_mises_mpa=102.0,
        stress_amplification_ratio=1.02,
        nominal_max_displacement_mm=0.01,
        as_built_max_displacement_mm=0.0102,
        displacement_amplification_ratio=1.02,
        effective_solid_fraction=0.95,
        nominal_mass_g=5.4,
        as_built_mass_g=5.13,
        warnings=(),
    )
    rep = evaluate_receipt_applicability(
        brief_doc, reg, pa, stiff, fc, saved_receipts={}
    )
    assert rep.overall_status == "RESOLVE_REQUIRED"
    assert any("P018" in r for r in rep.reasons)


def test_final_review_fix_wave_mechanics_and_verifier_invariants(
    tmp_path: Path,
) -> None:
    from piginot.as_built.mechanics import (
        FATIGUE_RANKING_SCOPE_WARNING,
        ApplicabilityThresholds,
        AsBuiltStiffnessResult,
        FatigueCriticalityReport,
        evaluate_as_built_stiffness,
        evaluate_receipt_applicability,
        inspect_as_built_specimen,
        rank_fatigue_critical_locations,
        verify_as_built_report,
    )
    from piginot.as_built.metrology import (
        AsBuiltError,
        FaceDeviationSummary,
        PoreAnalysisResult,
        RegistrationResult,
        extract_internal_pores,
        register_scan_to_nominal,
    )

    mesh = make_brick_tet4_mesh(20.0, 10.0, 10.0, 2, 2, 2)
    brief_doc = _make_brief_doc(mesh, allowable_mpa=250.0, safety_factor_target=1.5)
    base_reg = RegistrationResult(
        status="REGISTERED",
        modality="ct_volume",
        rotation_matrix=((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)),
        translation_mm=(0.0, 0.0, 0.0),
        rms_deviation_mm=0.02,
        mean_signed_deviation_mm=0.0,
        p95_abs_deviation_mm=0.02,
        max_abs_deviation_mm=0.02,
        max_underbuild_mm=0.02,
        max_overbuild_mm=0.02,
        surface_coverage_fraction=0.99,
        face_deviations={
            tag: FaceDeviationSummary(tag, 10, 0.0, 0.02, 0.02, 0.02, 1.0)
            for tag in sorted(mesh.semantic_face_tags)
        },
        refusal_reasons=(),
        icp_iterations=1,
    )
    base_pa = PoreAnalysisResult(
        internal_inspection_available=True,
        status="EVALUATED",
        threshold_used=500.0,
        sensitivity_method="none",
        nominal_solid_volume_mm3=2000.0,
        as_built_solid_volume_mm3=1998.0,
        internal_porosity_fraction=0.001,
        total_pore_count=0,
        pores=(),
        threshold_sweep=(),
        warnings=(),
    )
    base_fc = FatigueCriticalityReport(
        internal_pores_evaluated=True,
        absolute_fatigue_life_claimed=False,
        cycles_to_failure_predicted=None,
        specimen_criticality_index_mpa_sqrt_m=0.0,
        specimen_vm_criticality_index_mpa_sqrt_m=0.0,
        top_locations=(),
        fatigue_scope_warning=FATIGUE_RANKING_SCOPE_WARNING,
        warnings=(),
    )

    # Critical #1: alpha_sigma < 1.0 and alpha_u < 1.0 must clamp at >= 1.0
    low_amp_stiff = AsBuiltStiffnessResult(
        homogenization_law="mori_tanaka",
        mapping_basis="ct_voxel_occupancy",
        nominal_stiffness_n_per_mm=100.0,
        as_built_stiffness_n_per_mm=99.0,
        stiffness_ratio=0.99,
        stiffness_change_pct=-1.0,
        threshold_stiffness_band_n_per_mm=(98.0, 100.0),
        threshold_sensitivity_pct=2.0,
        nominal_peak_von_mises_mpa=100.0,
        as_built_macro_peak_von_mises_mpa=70.0,
        stress_amplification_ratio=0.7,
        nominal_max_displacement_mm=1.0,
        as_built_max_displacement_mm=0.8,
        displacement_amplification_ratio=0.8,
        effective_solid_fraction=0.99,
        nominal_mass_g=5.4,
        as_built_mass_g=5.35,
        warnings=(),
    )
    pc_low_sf = _make_part_check_doc(mesh, brief_doc)
    pc_low_sf["scenarios"][0]["safety_factor"] = 1.4  # below target 1.5
    pc_low_sf["receipt_sha256"] = part_check_receipt(pc_low_sf)
    env_doc = _make_load_envelope_doc(mesh, brief_doc)
    env_doc["requirement_summary"]["max_displacement_mm_limit"] = 0.85
    env_doc["verified_vertices"][0]["safety_factor"] = 1.4
    env_doc["verified_vertices"][0]["max_displacement_mm"] = 0.90  # above 0.85
    env_doc["receipt_sha256"] = _sha256_canonical(
        {k: v for k, v in env_doc.items() if k != "receipt_sha256"}
    )
    rep_clamp = evaluate_receipt_applicability(
        brief_doc,
        base_reg,
        base_pa,
        low_amp_stiff,
        base_fc,
        saved_receipts={
            "part_check": ("certification_3d/part_check.json", pc_low_sf),
            "load_envelope": ("certification_3d/load_envelope.json", env_doc),
        },
    )
    assert rep_clamp.overall_status == "RESOLVE_REQUIRED"
    by_kind = {item.artifact_kind: item for item in rep_clamp.items}
    assert by_kind["part_check"].status == "RESOLVE_REQUIRED"
    assert any("alpha_sigma 1.00" in r for r in by_kind["part_check"].reasons)
    assert by_kind["load_envelope"].status == "RESOLVE_REQUIRED"
    assert any(
        "0.9 mm exceeds limit 0.85 mm" in r for r in by_kind["load_envelope"].reasons
    )

    # Damaged CT cantilever with stress redistribution check
    ct_damaged = _brick_ct_scan(
        tmp_path,
        "damaged_redist",
        20.0,
        10.0,
        10.0,
        void_boxes=[((8.0, 12.0), (0.0, 5.0), (0.0, 10.0))],
    )
    bcs = [DirichletBC3D("clamp", ("x_min",), ("x", "y", "z"), (0.0, 0.0, 0.0))]
    loads = [TractionBC3D("pull", ("x_max",), (10.0, 0.0, 0.0))]
    reg_dmg = register_scan_to_nominal(mesh, ct_damaged)
    pa_dmg = extract_internal_pores(mesh, ct_damaged, reg_dmg)
    stiff_dmg, sigma_dmg = evaluate_as_built_stiffness(
        mesh,
        ct_damaged,
        reg_dmg,
        pa_dmg,
        youngs_modulus_mpa=70_000.0,
        poisson_ratio=0.30,
        density_g_per_cm3=2.70,
        dirichlet_bcs=bcs,
        load_cases=loads,
    )
    assert stiff_dmg.stress_amplification_ratio > 1.0
    assert stiff_dmg.as_built_stiffness_n_per_mm < stiff_dmg.nominal_stiffness_n_per_mm

    # Important #10: conflicting threshold and thresholds[1] rejected
    with pytest.raises(AsBuiltError, match="Conflicting threshold"):
        evaluate_as_built_stiffness(
            mesh,
            ct_damaged,
            reg_dmg,
            pa_dmg,
            youngs_modulus_mpa=70_000.0,
            poisson_ratio=0.30,
            density_g_per_cm3=2.70,
            dirichlet_bcs=bcs,
            load_cases=loads,
            threshold=400.0,
            thresholds=(300.0, 500.0, 700.0),
        )
    stiff_match, _ = evaluate_as_built_stiffness(
        mesh,
        ct_damaged,
        reg_dmg,
        pa_dmg,
        youngs_modulus_mpa=70_000.0,
        poisson_ratio=0.30,
        density_g_per_cm3=2.70,
        dirichlet_bcs=bcs,
        load_cases=loads,
        threshold=500.0,
        thresholds=(300.0, 500.0, 700.0),
    )
    assert math.isfinite(stiff_match.as_built_stiffness_n_per_mm)

    # Important #9: NaN/Inf stress tensors rejected; REFUSED registration checked first
    bad_stress = np.array(sigma_dmg, copy=True)
    bad_stress[0, 0, 0] = float("nan")
    with pytest.raises(AsBuiltError, match="finite"):
        rank_fatigue_critical_locations(mesh, reg_dmg, pa_dmg, bad_stress)

    surf_pa = PoreAnalysisResult(
        internal_inspection_available=False,
        status="NOT_OBSERVABLE_FROM_SURFACE_SCAN",
        threshold_used=None,
        sensitivity_method="none",
        nominal_solid_volume_mm3=2000.0,
        as_built_solid_volume_mm3=None,
        internal_porosity_fraction=None,
        total_pore_count=None,
        pores=(),
        threshold_sweep=(),
        warnings=("surface only",),
    )
    ref_reg = replace(
        base_reg,
        modality="stl_surface",
        status="REFUSED",
        refusal_reasons=("bad registration",),
        face_deviations={
            tag: FaceDeviationSummary(tag, 10, -0.5, 0.5, 0.8, 0.0, 0.4)
            for tag in sorted(mesh.semantic_face_tags)
        },
    )
    fc_ref = rank_fatigue_critical_locations(mesh, ref_reg, surf_pa, sigma_dmg)
    assert fc_ref.top_locations == ()
    assert fc_ref.specimen_criticality_index_mpa_sqrt_m == 0.0
    assert fc_ref.internal_pores_evaluated is False

    # Important #4: cycles_until_crack invalidated by >2% stiffness drop or >0.5*max_surface_deviation_mm
    contract = RequirementContract(
        load_case_sha256=load_case_digest(brief_doc),
        requirements=(
            Requirement(
                id="r_cyc",
                qoi="cycles_until_crack",
                min=10_000.0,
                evidence=Evidence.FEM,
            ),
        ),
    )
    contract_doc = contract.signed_document()
    stiff_drop_3pct = replace(
        low_amp_stiff,
        as_built_stiffness_n_per_mm=97.0,
        stiffness_ratio=0.97,
        stiffness_change_pct=-3.0,
        threshold_stiffness_band_n_per_mm=(96.0, 98.0),
        threshold_sensitivity_pct=2.0,
        stress_amplification_ratio=1.0,
        displacement_amplification_ratio=1.0,
    )
    rep_cyc_drop = evaluate_receipt_applicability(
        brief_doc,
        base_reg,
        base_pa,
        stiff_drop_3pct,
        base_fc,
        saved_receipts={
            "requirement_contract": ("requirement_contract_3d.json", contract_doc)
        },
        thresholds=ApplicabilityThresholds(
            max_surface_deviation_mm=0.5, max_stiffness_drop_pct=10.0
        ),
    )
    assert rep_cyc_drop.overall_status == "RESOLVE_REQUIRED"
    assert rep_cyc_drop.items[0].status == "RESOLVE_REQUIRED"

    reg_dev_03 = replace(
        base_reg,
        p95_abs_deviation_mm=0.30,
        max_abs_deviation_mm=0.30,
        max_underbuild_mm=0.30,
        face_deviations={
            tag: FaceDeviationSummary(tag, 10, -0.1, 0.30, 0.30, 0.0, 1.0)
            for tag in sorted(mesh.semantic_face_tags)
        },
    )
    stiff_ok_1pct = replace(
        low_amp_stiff,
        stress_amplification_ratio=1.0,
        displacement_amplification_ratio=1.0,
    )
    rep_cyc_dev = evaluate_receipt_applicability(
        brief_doc,
        reg_dev_03,
        base_pa,
        stiff_ok_1pct,
        base_fc,
        saved_receipts={
            "requirement_contract": ("requirement_contract_3d.json", contract_doc)
        },
        thresholds=ApplicabilityThresholds(
            max_surface_deviation_mm=0.5, max_stiffness_drop_pct=10.0
        ),
    )
    assert rep_cyc_dev.overall_status == "RESOLVE_REQUIRED"
    assert rep_cyc_dev.items[0].status == "RESOLVE_REQUIRED"

    rep_cyc_ok = evaluate_receipt_applicability(
        brief_doc,
        base_reg,
        base_pa,
        stiff_ok_1pct,
        base_fc,
        saved_receipts={
            "requirement_contract": ("requirement_contract_3d.json", contract_doc)
        },
        thresholds=ApplicabilityThresholds(
            max_surface_deviation_mm=0.5, max_stiffness_drop_pct=10.0
        ),
    )
    assert rep_cyc_ok.overall_status == "STILL_APPLICABLE"

    # Important #5: threshold band straddling max_stiffness_drop_pct floor -> RESCAN_RECOMMENDED
    stiff_straddle = replace(
        stiff_ok_1pct,
        nominal_stiffness_n_per_mm=100.0,
        as_built_stiffness_n_per_mm=92.0,
        stiffness_ratio=0.92,
        stiffness_change_pct=-8.0,
        threshold_stiffness_band_n_per_mm=(88.0, 95.0),
        threshold_sensitivity_pct=7.61,
    )
    rep_straddle = evaluate_receipt_applicability(
        brief_doc,
        base_reg,
        base_pa,
        stiff_straddle,
        base_fc,
        saved_receipts={},
        thresholds=ApplicabilityThresholds(max_stiffness_drop_pct=10.0),
    )
    assert rep_straddle.overall_status == "RESCAN_RECOMMENDED"
    assert any("straddles" in r for r in rep_straddle.reasons)

    # Minor 2: non-finite allowable_von_mises_mpa treated as missing/invalid
    from piginot.as_built.mechanics import _evaluate_requirement_contract_item

    sf_contract = RequirementContract(
        load_case_sha256=load_case_digest(brief_doc),
        requirements=(
            Requirement(
                id="r_sf",
                qoi="safety_factor",
                min=1.2,
                evidence=Evidence.FEM,
            ),
        ),
    )
    brief_inf_allow = copy.deepcopy(brief_doc)
    brief_inf_allow["material"] = {"allowable_von_mises_mpa": float("inf")}
    # Via evaluate_receipt_applicability, non-canonical inf fails closed at digest time.
    rep_inf_allow = evaluate_receipt_applicability(
        brief_inf_allow,
        base_reg,
        base_pa,
        stiff_ok_1pct,
        base_fc,
        saved_receipts={
            "requirement_contract": (
                "requirement_contract_3d.json",
                sf_contract.signed_document(),
            )
        },
    )
    assert rep_inf_allow.overall_status == "REFUSED"
    # Direct helper check with matching digest hits the math.isfinite guard.
    item_inf = _evaluate_requirement_contract_item(
        "requirement_contract_3d.json",
        sf_contract.signed_document(),
        brief_inf_allow,
        base_reg,
        base_pa,
        stiff_ok_1pct,
        False,
        ApplicabilityThresholds(),
        "STILL_APPLICABLE",
        (),
        (),
    )
    assert item_inf.status == "REFUSED"
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(
            "piginot.as_built.mechanics.load_case_digest",
            lambda _b: sf_contract.load_case_sha256,
        )
        item_inf_matched = _evaluate_requirement_contract_item(
            "requirement_contract_3d.json",
            sf_contract.signed_document(),
            brief_inf_allow,
            base_reg,
            base_pa,
            stiff_ok_1pct,
            False,
            ApplicabilityThresholds(),
            "STILL_APPLICABLE",
            (),
            (),
        )
    assert item_inf_matched.status == "RESOLVE_REQUIRED"
    assert any("lacks allowable stress" in r for r in item_inf_matched.reasons)

    # Important #2: verify_as_built_report cross-field, REFUSED, and scan_source_sha256 invariants
    def _resign(d: dict[str, Any]) -> dict[str, Any]:
        unsigned = {k: v for k, v in d.items() if k != "receipt_sha256"}
        d["receipt_sha256"] = _sha256_canonical(unsigned)
        return d

    base_rep = inspect_as_built_specimen(
        mesh,
        ct_damaged,
        serial_number="SN-VER",
        brief_doc=brief_doc,
        youngs_modulus_mpa=70_000.0,
        poisson_ratio=0.30,
        density_g_per_cm3=2.70,
        dirichlet_bcs=bcs,
        load_cases=loads,
    ).document()
    assert verify_as_built_report(base_rep) == (True, ())

    bad_status_match = copy.deepcopy(base_rep)
    bad_status_match["overall_status"] = "STILL_APPLICABLE"
    bad_status_match["receipt_applicability"]["overall_status"] = "RESOLVE_REQUIRED"
    ok_sm, errs_sm = verify_as_built_report(_resign(bad_status_match))
    assert not ok_sm
    assert any("overall_status" in e for e in errs_sm)

    bad_sha = copy.deepcopy(base_rep)
    bad_sha["scan_source_sha256"] = "NOT_A_SHA256"
    ok_sha, errs_sha = verify_as_built_report(_resign(bad_sha))
    assert not ok_sha
    assert any("scan_source_sha256" in e for e in errs_sha)

    bad_ref_overall = copy.deepcopy(base_rep)
    bad_ref_overall["registration"]["status"] = "REFUSED"
    bad_ref_overall["overall_status"] = "STILL_APPLICABLE"
    bad_ref_overall["receipt_applicability"]["overall_status"] = "STILL_APPLICABLE"
    ok_ro, errs_ro = verify_as_built_report(_resign(bad_ref_overall))
    assert not ok_ro
    assert any("REFUSED" in e for e in errs_ro)
    assert any("pore_analysis" in e for e in errs_ro)
    assert any("stiffness" in e for e in errs_ro)
    assert any("fatigue_criticality" in e for e in errs_ro)
