"""Tests for SE(3)-invariant Canonical Region Graph (CRG) & NURBS IR (W2.1)."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np

from piginot.cad.crg import (
    build_crg_from_brep_inspection,
    build_crg_from_mesh3d,
    evaluate_nurbs_surface,
    make_bilinear_nurbs_patch,
    transform_brep_inspection_se3,
)
from piginot.cad.kernel_protocol import BRepFaceDescriptor, BRepSolidInspection
from piginot.cad.ocp_nurbs import build_crg_from_step_file
from piginot.geometry.mesh3d import make_brick_tet4_mesh


def _random_so3(seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    a = rng.normal(size=(3, 3))
    q, _ = np.linalg.qr(a)
    if np.linalg.det(q) < 0.0:
        q[:, 0] = -q[:, 0]
    return q


def _mk_face(
    idx: int,
    label: str,
    kind: str,
    area: float,
    centroid: tuple[float, float, float],
    normal: tuple[float, float, float],
) -> BRepFaceDescriptor:
    return BRepFaceDescriptor(
        face_index=idx,
        surface_kind=kind,
        area_mm2=area,
        centroid_mm=centroid,
        normal_mm=normal,
        bbox_min_mm=centroid,
        bbox_max_mm=centroid,
        label=label,
    )


def _asymmetric_lug_inspection() -> BRepSolidInspection:
    """Asymmetric 6-face stepped block with unambiguous principal moments."""
    faces = (
        _mk_face(0, "f_root", "planar", 120.0, (0.0, 5.0, 4.0), (-1.0, 0.0, 0.0)),
        _mk_face(1, "f_tip", "planar", 45.0, (30.0, 4.0, 4.0), (1.0, 0.0, 0.0)),
        _mk_face(2, "f_bottom", "planar", 240.0, (12.0, 0.0, 4.0), (0.0, -1.0, 0.0)),
        _mk_face(3, "f_top", "planar", 210.0, (11.0, 10.0, 4.0), (0.0, 1.0, 0.0)),
        _mk_face(4, "f_front", "planar", 190.0, (13.0, 4.5, 8.0), (0.0, 0.0, 1.0)),
        _mk_face(5, "f_back", "planar", 185.0, (13.0, 4.5, 0.0), (0.0, 0.0, -1.0)),
    )
    return BRepSolidInspection(
        kernel_id="unit-test",
        license_spdx="MIT",
        isolation_mode="in_process_mit",
        step_path="asymmetric_lug.step",
        step_sha256="0" * 64,
        solid_count=1,
        face_count=len(faces),
        edge_count=12,
        vertex_count=8,
        volume_mm3=2400.0,
        surface_area_mm2=sum(f.area_mm2 for f in faces),
        center_of_mass_mm=(13.0, 4.8, 4.0),
        bbox_min_mm=(0.0, 0.0, 0.0),
        bbox_max_mm=(30.0, 10.0, 8.0),
        is_valid_manifold=True,
        faces=faces,
    )


def test_crg_is_strictly_se3_invariant_under_rotations_translations_and_reordering() -> (
    None
):
    base = _asymmetric_lug_inspection()
    crg0 = build_crg_from_brep_inspection(base)
    assert crg0.iso_10303_42_valid is True
    assert crg0.merged_region_count == 6

    for seed in (1, 7, 42):
        rot = _random_so3(seed)
        trans = np.array([150.0 * seed, -75.0, 42.5], dtype=np.float64)
        moved = transform_brep_inspection_se3(base, rot, trans)
        shuffled = BRepSolidInspection(
            kernel_id=moved.kernel_id,
            license_spdx=moved.license_spdx,
            isolation_mode=moved.isolation_mode,
            step_path=moved.step_path,
            step_sha256=moved.step_sha256,
            solid_count=moved.solid_count,
            face_count=moved.face_count,
            edge_count=moved.edge_count,
            vertex_count=moved.vertex_count,
            volume_mm3=moved.volume_mm3,
            surface_area_mm2=moved.surface_area_mm2,
            center_of_mass_mm=moved.center_of_mass_mm,
            bbox_min_mm=moved.bbox_min_mm,
            bbox_max_mm=moved.bbox_max_mm,
            is_valid_manifold=moved.is_valid_manifold,
            faces=tuple(reversed(moved.faces)),
        )
        crg_t = build_crg_from_brep_inspection(shuffled)
        assert crg_t.invariant_digest == crg0.invariant_digest
        assert [r.canonical_face_id for r in crg_t.regions] == [
            r.canonical_face_id for r in crg0.regions
        ]


def test_crg_merges_split_coanalytic_planar_faces_to_identical_digest() -> None:
    base = _asymmetric_lug_inspection()
    crg_whole = build_crg_from_brep_inspection(base)

    # Split f_bottom (area 240 at x=12, y=0, z=4) into two co-planar halves (120 + 120)
    split_faces = (
        base.faces[0],
        base.faces[1],
        _mk_face(2, "f_bottom_a", "planar", 120.0, (6.0, 0.0, 4.0), (0.0, -1.0, 0.0)),
        _mk_face(6, "f_bottom_b", "planar", 120.0, (18.0, 0.0, 4.0), (0.0, -1.0, 0.0)),
        base.faces[3],
        base.faces[4],
        base.faces[5],
    )
    split_insp = BRepSolidInspection(
        kernel_id="freecad-split",
        license_spdx="MIT",
        isolation_mode="in_process_mit",
        step_path=base.step_path,
        step_sha256=base.step_sha256,
        solid_count=1,
        face_count=len(split_faces),
        edge_count=13,
        vertex_count=10,
        volume_mm3=base.volume_mm3,
        surface_area_mm2=base.surface_area_mm2,
        center_of_mass_mm=base.center_of_mass_mm,
        bbox_min_mm=base.bbox_min_mm,
        bbox_max_mm=base.bbox_max_mm,
        is_valid_manifold=True,
        faces=split_faces,
    )
    crg_merged = build_crg_from_brep_inspection(split_insp, merge_coanalytic=True)
    assert crg_merged.raw_face_count == 7
    assert crg_merged.merged_region_count == 6
    assert crg_merged.total_surface_area_mm2 == crg_whole.total_surface_area_mm2
    bottom_reg = [r for r in crg_merged.regions if len(r.source_face_ids) == 2]
    assert len(bottom_reg) == 1
    assert math.isclose(bottom_reg[0].area_mm2, 240.0, rel_tol=1e-9)


def test_crg_from_mesh3d_and_exact_nurbs_patch_evaluation() -> None:
    mesh = make_brick_tet4_mesh(lx=30.0, ly=12.0, lz=8.0, nx=3, ny=2, nz=2)
    crg = build_crg_from_mesh3d(mesh, source_name="brick-30x12x8")
    assert crg.iso_10303_42_valid is True
    assert crg.merged_region_count == 6
    assert len(crg.adjacency_edges) == 12

    patch = make_bilinear_nurbs_patch(
        np.array([1.0, 2.0, 3.0]),
        np.array([0.0, 0.0, 1.0]),
        area_mm2=16.0,
        extent_u=4.0,
        extent_v=4.0,
    )
    pts = evaluate_nurbs_surface(patch, [0.0, 0.5, 1.0], [0.0, 0.5, 1.0])
    assert pts.shape == (3, 3, 3)
    assert np.allclose(pts[:, :, 2], 3.0, atol=1e-12)
    assert np.allclose(pts[1, 1], [1.0, 2.0, 3.0], atol=1e-12)


def test_crg_on_real_nist_ambench_127_face_step_when_cached() -> None:
    step_path = (
        Path(__file__).resolve().parents[2]
        / ".formamech-runs"
        / "datasets"
        / "nist-ambench"
        / "AMB2022-01-AMMT-PartCAD.STEP"
    )
    if not step_path.is_file():
        return
    crg = build_crg_from_step_file(step_path)
    assert crg.iso_10303_42_valid is True
    assert crg.raw_face_count == 127
    assert crg.merged_region_count <= 127
    assert len(crg.invariant_digest) == 64
