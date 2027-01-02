"""Tests for FormaMech v0.9 as-built scan metrology, registration, and pore extraction."""

from __future__ import annotations

import json
import math
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from piginot.contracts import Unit
from piginot.contracts.canonical import strict_json_loads
from piginot.geometry.mesh3d import (
    CanonicalMesh3D,
    CellType3D,
    make_brick_hex8_mesh,
)


def _write_binary_stl(path: Path, vertices: np.ndarray, triangles: np.ndarray) -> None:
    """Write a minimal binary STL file from vertices (N, 3) and triangles (M, 3)."""
    tri_corners = vertices[triangles].astype(np.float32)
    e1 = tri_corners[:, 1] - tri_corners[:, 0]
    e2 = tri_corners[:, 2] - tri_corners[:, 0]
    normals = np.cross(e1, e2)
    norms = np.linalg.norm(normals, axis=1, keepdims=True)
    normals = np.divide(normals, np.maximum(norms, 1.0e-12))

    header = b"FormaMech test STL".ljust(80, b"\x00")
    count = np.uint32(len(triangles)).tobytes()
    record = np.dtype([("normal", "<f4", 3), ("at", "<f4", (3, 3)), ("rest", "<u2")])
    records = np.zeros(len(triangles), dtype=record)
    records["normal"] = normals
    records["at"] = tri_corners
    path.write_bytes(header + count + records.tobytes())


def _make_holed_plate_mesh(
    outer_lx: float = 36.0,
    outer_ly: float = 24.0,
    thickness: float = 12.0,
    hole_half: float = 4.0,
    hole_center: tuple[float, float] | None = None,
) -> CanonicalMesh3D:
    """Build a watertight HEX8 plate with a rectangular through-hole along Z."""
    cx, cy = (0.5 * outer_lx, 0.5 * outer_ly) if hole_center is None else hole_center
    # 3x3 grid in XY with the center cell omitted to form a genuine through-hole.
    xs = (0.0, cx - hole_half, cx + hole_half, outer_lx)
    ys = (0.0, cy - hole_half, cy + hole_half, outer_ly)
    zs = (0.0, thickness)

    nodes: list[tuple[float, float, float]] = []
    idx_map: dict[tuple[int, int, int], int] = {}
    for k, z in enumerate(zs):
        for j, y in enumerate(ys):
            for i, x in enumerate(xs):
                idx_map[(i, j, k)] = len(nodes)
                nodes.append((x, y, z))

    active = {(i, j) for i in range(3) for j in range(3) if (i, j) != (1, 1)}
    cells: list[tuple[int, ...]] = []
    tris: list[tuple[int, int, int]] = []
    tags: dict[str, list[int]] = {
        "x_min": [],
        "x_max": [],
        "y_min": [],
        "y_max": [],
        "z_min": [],
        "z_max": [],
        "hole_wall": [],
    }

    def add_quad(tag: str, a: int, b: int, c: int, d: int) -> None:
        tags[tag].append(len(tris))
        tris.append((a, b, c))
        tags[tag].append(len(tris))
        tris.append((a, c, d))

    for i, j in sorted(active):
        p000 = idx_map[(i, j, 0)]
        p100 = idx_map[(i + 1, j, 0)]
        p110 = idx_map[(i + 1, j + 1, 0)]
        p010 = idx_map[(i, j + 1, 0)]
        p001 = idx_map[(i, j, 1)]
        p101 = idx_map[(i + 1, j, 1)]
        p111 = idx_map[(i + 1, j + 1, 1)]
        p011 = idx_map[(i, j + 1, 1)]
        cells.append((p000, p100, p110, p010, p001, p101, p111, p011))

        # z faces
        add_quad("z_min", p000, p010, p110, p100)
        add_quad("z_max", p001, p101, p111, p011)
        # x faces
        if (i - 1, j) not in active:
            add_quad("x_min" if i == 0 else "hole_wall", p000, p001, p011, p010)
        if (i + 1, j) not in active:
            add_quad("x_max" if i == 2 else "hole_wall", p100, p110, p111, p101)
        # y faces
        if (i, j - 1) not in active:
            add_quad("y_min" if j == 0 else "hole_wall", p000, p100, p101, p001)
        if (i, j + 1) not in active:
            add_quad("y_max" if j == 2 else "hole_wall", p010, p011, p111, p110)

    return CanonicalMesh3D(
        nodes=tuple(nodes),
        cells=tuple(cells),
        cell_type=CellType3D.HEX8,
        surface_triangles=tuple(tris),
        semantic_face_tags={k: tuple(v) for k, v in tags.items()},
        metadata={"kind": "holed-plate-hex8"},
    )


def _rotation_z(deg: float) -> np.ndarray:
    rad = math.radians(deg)
    c, s = math.cos(rad), math.sin(rad)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)


def _brick_surface_points(
    lx: float, ly: float, lz: float, step: float = 2.0
) -> np.ndarray:
    """Deterministic grid of points on all 6 faces of [0, lx] x [0, ly] x [0, lz]."""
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


def _solid_brick_ct(
    lx: float,
    ly: float,
    lz: float,
    voxel_size: tuple[float, float, float],
    pad_voxels: int = 2,
    *,
    binary: bool = False,
    invert: bool = False,
) -> tuple[np.ndarray, tuple[float, float, float]]:
    """Build a synthetic CT array containing [0, lx] x [0, ly] x [0, lz]."""
    dx, dy, dz = voxel_size
    origin = (-pad_voxels * dx, -pad_voxels * dy, -pad_voxels * dz)
    nx = int(round(lx / dx)) + 2 * pad_voxels
    ny = int(round(ly / dy)) + 2 * pad_voxels
    nz = int(round(lz / dz)) + 2 * pad_voxels
    xs = origin[0] + (np.arange(nx) + 0.5) * dx
    ys = origin[1] + (np.arange(ny) + 0.5) * dy
    zs = origin[2] + (np.arange(nz) + 0.5) * dz
    gx, gy, gz = np.meshgrid(xs, ys, zs, indexing="ij")
    inside = (
        (gx >= 0.0) & (gx <= lx) & (gy >= 0.0) & (gy <= ly) & (gz >= 0.0) & (gz <= lz)
    )
    if binary:
        vol = (~inside if invert else inside).astype(np.uint8)
    else:
        solid_val, air_val = (100.0, 900.0) if invert else (900.0, 100.0)
        vol = np.where(inside, solid_val, air_val).astype(np.float64)
    return vol, origin


def test_load_inspection_scan_supports_npz_npy_raw_stl_csv_and_rejects_bad_inputs(
    tmp_path: Path,
) -> None:
    from piginot.as_built.metrology import AsBuiltError, load_inspection_scan

    # 1. Continuous .npz with auto Otsu threshold and anisotropic voxel size
    vol, origin = _solid_brick_ct(10.0, 10.0, 10.0, (0.5, 1.0, 2.0))
    npz_path = tmp_path / "scan_cont.npz"
    np.savez(
        npz_path,
        volume=vol,
        voxel_size_mm=np.array([0.5, 1.0, 2.0]),
        origin_mm=np.array(origin),
    )
    scan_npz = load_inspection_scan(npz_path)
    assert scan_npz.modality == "ct_volume"
    assert not scan_npz.is_binary
    assert scan_npz.voxel_size_mm == (0.5, 1.0, 2.0)
    assert scan_npz.origin_mm == origin
    assert scan_npz.default_threshold is not None
    assert 100.0 < scan_npz.default_threshold < 900.0
    doc = scan_npz.document()
    assert strict_json_loads(json.dumps(doc))["modality"] == "ct_volume"

    # 2. Binary .npz auto-detected + inverted intensity flag
    bin_vol, _ = _solid_brick_ct(8.0, 8.0, 8.0, (1.0, 1.0, 1.0), binary=True)
    bin_npz = tmp_path / "scan_bin.npz"
    np.savez(bin_npz, volume=bin_vol.astype(bool), voxel_size_mm=1.0)
    scan_bin = load_inspection_scan(bin_npz)
    assert scan_bin.is_binary
    assert scan_bin.voxel_size_mm == (1.0, 1.0, 1.0)
    assert scan_bin.origin_mm == (0.0, 0.0, 0.0)
    assert scan_bin.default_threshold == 0.5

    # 3. .npy 3D CT with default sidecar + explicit metadata_path changing sha256
    npy_ct = tmp_path / "ct_arr.npy"
    np.save(npy_ct, vol.astype(np.float32))
    sidecar = tmp_path / "ct_arr.json"
    sidecar.write_text(
        json.dumps({"voxel_size_mm": [0.5, 1.0, 2.0], "threshold": 500.0}),
        encoding="utf-8",
    )
    scan_npy_a = load_inspection_scan(npy_ct)
    assert scan_npy_a.modality == "ct_volume"
    assert scan_npy_a.default_threshold == 500.0
    alt_sidecar = tmp_path / "ct_alt.json"
    alt_sidecar.write_text(
        json.dumps({"voxel_size_mm": [0.5, 1.0, 2.0], "threshold": 550.0}),
        encoding="utf-8",
    )
    scan_npy_b = load_inspection_scan(npy_ct, metadata_path=alt_sidecar)
    assert scan_npy_b.source_sha256 != scan_npy_a.source_sha256

    # 4. .npy 2D point cloud (no sidecar)
    pts = _brick_surface_points(10.0, 8.0, 6.0, step=4.0)
    npy_pc = tmp_path / "cloud.npy"
    np.save(npy_pc, pts)
    scan_pc_npy = load_inspection_scan(npy_pc)
    assert scan_pc_npy.modality == "point_cloud"
    assert scan_pc_npy.points_mm is not None
    assert scan_pc_npy.points_mm.shape == pts.shape

    # 5. .raw uint16 and <f4 with sidecar
    raw_u16 = tmp_path / "vol_u16.raw"
    raw_data = vol.astype("<u2")
    raw_u16.write_bytes(raw_data.tobytes())
    raw_u16.with_suffix(".json").write_text(
        json.dumps(
            {
                "shape": list(raw_data.shape),
                "dtype": "<uint16",
                "voxel_size_mm": [0.5, 1.0, 2.0],
                "invert_intensity": False,
            }
        ),
        encoding="utf-8",
    )
    scan_raw = load_inspection_scan(raw_u16)
    assert scan_raw.modality == "ct_volume"
    assert scan_raw.volume is not None
    assert scan_raw.volume.shape == raw_data.shape

    raw_f32 = tmp_path / "vol_f32.raw"
    raw_f32_data = vol.astype("<f4")
    raw_f32.write_bytes(raw_f32_data.tobytes())
    raw_f32.with_suffix(".json").write_text(
        json.dumps(
            {
                "shape": list(raw_f32_data.shape),
                "dtype": "<float32",
                "voxel_size_mm": 1.0,
            }
        ),
        encoding="utf-8",
    )
    assert load_inspection_scan(raw_f32).modality == "ct_volume"

    # 6. .stl surface scan with unit scaling
    mesh = make_brick_hex8_mesh(1.0, 2.0, 3.0, 1, 1, 1)
    stl_path = tmp_path / "part.stl"
    _write_binary_stl(
        stl_path,
        np.asarray(mesh.nodes, dtype=np.float64),
        np.asarray(mesh.surface_triangles, dtype=np.int64),
    )
    scan_stl = load_inspection_scan(stl_path, unit=Unit.CM)
    assert scan_stl.modality == "stl_surface"
    assert scan_stl.skin is not None
    np.testing.assert_allclose(
        np.ptp(scan_stl.skin.vertices, axis=0), [10.0, 20.0, 30.0], atol=1.0e-4
    )

    # 7. .csv point clouds with x,y,z (scaled by unit) and x_mm,y_mm,z_mm
    csv_cm = tmp_path / "pts_cm.csv"
    lines_cm = ["x,y,z"] + [f"{p[0] / 10.0},{p[1] / 10.0},{p[2] / 10.0}" for p in pts]
    csv_cm.write_text("\n".join(lines_cm), encoding="utf-8")
    scan_csv_cm = load_inspection_scan(csv_cm, unit=Unit.CM)
    assert scan_csv_cm.modality == "point_cloud"
    assert scan_csv_cm.points_mm is not None
    np.testing.assert_allclose(scan_csv_cm.points_mm, pts, atol=1.0e-9)

    csv_mm = tmp_path / "pts_mm.csv"
    lines_mm = ["x_mm,y_mm,z_mm"] + [f"{p[0]},{p[1]},{p[2]}" for p in pts]
    csv_mm.write_text("\n".join(lines_mm), encoding="utf-8")
    scan_csv_mm = load_inspection_scan(csv_mm)
    assert scan_csv_mm.points_mm is not None
    np.testing.assert_allclose(scan_csv_mm.points_mm, pts, atol=1.0e-9)

    # Rejections
    with pytest.raises(AsBuiltError):
        load_inspection_scan(tmp_path / "missing.npz")
    bad_ext = tmp_path / "scan.bin"
    bad_ext.write_bytes(b"1234")
    with pytest.raises(AsBuiltError):
        load_inspection_scan(bad_ext)
    # Truncated .raw
    bad_raw = tmp_path / "bad.raw"
    bad_raw.write_bytes(raw_data.tobytes()[:-4])
    bad_raw.with_suffix(".json").write_text(
        json.dumps(
            {
                "shape": list(raw_data.shape),
                "dtype": "uint16",
                "voxel_size_mm": 1.0,
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(AsBuiltError):
        load_inspection_scan(bad_raw)
    # Disallowed .raw dtype
    bad_dtype_raw = tmp_path / "bad_dtype.raw"
    bad_dtype_raw.write_bytes(b"\x00" * 64)
    bad_dtype_raw.with_suffix(".json").write_text(
        json.dumps({"shape": [2, 2, 2], "dtype": "int64", "voxel_size_mm": 1.0}),
        encoding="utf-8",
    )
    with pytest.raises(AsBuiltError):
        load_inspection_scan(bad_dtype_raw)
    # Duplicate keys in sidecar JSON
    dup_json = tmp_path / "dup.json"
    dup_json.write_text(
        '{"voxel_size_mm": 1.0, "voxel_size_mm": 2.0}', encoding="utf-8"
    )
    with pytest.raises(AsBuiltError):
        load_inspection_scan(npy_ct, metadata_path=dup_json)
    # Missing .npz key
    bad_npz = tmp_path / "bad.npz"
    np.savez(bad_npz, volume=vol)
    with pytest.raises(AsBuiltError):
        load_inspection_scan(bad_npz)
    # Non-finite volume
    nan_vol = vol.copy()
    nan_vol[0, 0, 0] = np.nan
    nan_npz = tmp_path / "nan.npz"
    np.savez(nan_npz, volume=nan_vol, voxel_size_mm=1.0)
    with pytest.raises(AsBuiltError):
        load_inspection_scan(nan_npz)
    # Negative voxel size
    neg_npz = tmp_path / "neg.npz"
    np.savez(neg_npz, volume=vol, voxel_size_mm=[1.0, -1.0, 1.0])
    with pytest.raises(AsBuiltError):
        load_inspection_scan(neg_npz)
    # Too few CSV points
    few_csv = tmp_path / "few.csv"
    few_csv.write_text("x,y,z\n0,0,0\n1,0,0\n0,1,0\n", encoding="utf-8")
    with pytest.raises(AsBuiltError):
        load_inspection_scan(few_csv)
    # Modality mismatch
    with pytest.raises(AsBuiltError):
        load_inspection_scan(csv_mm, modality="ct_volume")


def test_registration_recovers_rigid_pose_preserves_aligned_symmetry_and_refuses_bad_scans(
    tmp_path: Path,
) -> None:
    from piginot.as_built.metrology import (
        AsBuiltError,
        InspectionScan,
        load_inspection_scan,
        register_scan_to_nominal,
    )

    lx, ly, lz = 30.0, 18.0, 10.0
    mesh = make_brick_hex8_mesh(lx, ly, lz, 3, 2, 1)

    # 1. Already-aligned symmetric brick MUST keep identity (never flip 180 deg)
    aligned_pts = _brick_surface_points(lx, ly, lz, step=2.0)
    aligned_csv = tmp_path / "aligned.csv"
    aligned_csv.write_text(
        "\n".join(["x_mm,y_mm,z_mm"] + [f"{p[0]},{p[1]},{p[2]}" for p in aligned_pts]),
        encoding="utf-8",
    )
    aligned_scan = load_inspection_scan(aligned_csv)
    reg_aligned = register_scan_to_nominal(mesh, aligned_scan)
    assert reg_aligned.status == "REGISTERED"
    np.testing.assert_allclose(reg_aligned.rotation_matrix, np.eye(3), atol=1.0e-6)
    np.testing.assert_allclose(reg_aligned.translation_mm, np.zeros(3), atol=1.0e-6)
    assert reg_aligned.rms_deviation_mm < 1.0e-6
    assert reg_aligned.surface_coverage_fraction == pytest.approx(1.0)
    assert set(reg_aligned.face_deviations) == set(mesh.semantic_face_tags)
    reg_doc = reg_aligned.document()
    assert strict_json_loads(json.dumps(reg_doc))["status"] == "REGISTERED"

    # 2. Coarse auto-alignment (initial_rotation=None) recovers exact rigid pose
    # on a genuinely asymmetric plate (off-center hole breaks all non-trivial SO(3) symmetries).
    asym_plate = _make_holed_plate_mesh(
        36.0, 24.0, 12.0, hole_half=3.5, hole_center=(10.0, 8.0)
    )
    r_true = _rotation_z(35.0)
    t_true = np.array([14.0, -9.0, 6.0], dtype=np.float64)
    # Scan frame satisfies: x_cad = R_true @ x_scan + t_true => x_scan = R_true.T @ (x_cad - t_true)
    cad_nodes = np.asarray(asym_plate.nodes, dtype=np.float64)
    scan_nodes = (cad_nodes - t_true) @ r_true
    stl_rot = tmp_path / "plate_rot.stl"
    _write_binary_stl(
        stl_rot, scan_nodes, np.asarray(asym_plate.surface_triangles, dtype=np.int64)
    )
    rot_scan = load_inspection_scan(stl_rot)
    reg_rot = register_scan_to_nominal(asym_plate, rot_scan)
    assert reg_rot.status == "REGISTERED"
    r_est = np.asarray(reg_rot.rotation_matrix, dtype=np.float64)
    t_est = np.asarray(reg_rot.translation_mm, dtype=np.float64)
    # Default 40 trimmed ICP iterations recover the unique pose (rejecting all
    # 180-degree flips) to < 0.1 deg rotation / < 0.05 mm translation.
    assert np.linalg.det(r_est) == pytest.approx(1.0, abs=1.0e-6)
    np.testing.assert_allclose(r_est, r_true, atol=5.0e-3)
    np.testing.assert_allclose(t_est, t_true, atol=1.0e-1)
    assert reg_rot.rms_deviation_mm < 5.0e-2

    # 3. Signed overbuild / underbuild detection on semantic faces
    defected_pts = aligned_pts.copy()
    on_top = np.isclose(defected_pts[:, 2], lz)
    defected_pts[on_top, 2] += 0.4  # overbuild on z_max
    on_bottom = np.isclose(defected_pts[:, 2], 0.0)
    defected_pts[on_bottom, 2] += 0.25  # underbuild on z_min (shifted inward)
    defected_csv = tmp_path / "defected.csv"
    defected_csv.write_text(
        "\n".join(["x_mm,y_mm,z_mm"] + [f"{p[0]},{p[1]},{p[2]}" for p in defected_pts]),
        encoding="utf-8",
    )
    reg_def = register_scan_to_nominal(
        mesh,
        load_inspection_scan(defected_csv),
        initial_rotation=np.eye(3),
        initial_translation_mm=np.zeros(3),
        max_icp_iters=1,
        trim_quantile=0.50,
    )
    assert reg_def.max_overbuild_mm > 0.2
    assert reg_def.max_underbuild_mm > 0.1
    assert reg_def.face_deviations["z_max"].max_overbuild_mm > 0.2
    assert reg_def.face_deviations["z_min"].max_underbuild_mm > 0.1

    # 4. Coarse auto-alignment (no initial_rotation) recovers rotated brick within symmetry
    rot_pts = (aligned_pts - t_true) @ r_true
    rot_csv = tmp_path / "brick_rot.csv"
    rot_csv.write_text(
        "\n".join(["x_mm,y_mm,z_mm"] + [f"{p[0]},{p[1]},{p[2]}" for p in rot_pts]),
        encoding="utf-8",
    )
    reg_auto = register_scan_to_nominal(mesh, load_inspection_scan(rot_csv))
    assert reg_auto.status == "REGISTERED"
    assert reg_auto.rms_deviation_mm < 1.0e-2
    assert np.linalg.det(np.asarray(reg_auto.rotation_matrix)) == pytest.approx(
        1.0, abs=1.0e-6
    )

    # 5. Refusals: bad initial rotation, oversized RMS, insufficient coverage, empty CT
    with pytest.raises(AsBuiltError):
        register_scan_to_nominal(
            mesh, aligned_scan, initial_rotation=np.diag([1.0, 1.0, -1.0])
        )
    noisy_pts = aligned_pts.copy()
    noisy_pts[:, 0] *= 1.8
    noisy_csv = tmp_path / "noisy.csv"
    noisy_csv.write_text(
        "\n".join(["x_mm,y_mm,z_mm"] + [f"{p[0]},{p[1]},{p[2]}" for p in noisy_pts]),
        encoding="utf-8",
    )
    reg_bad_rms = register_scan_to_nominal(
        mesh, load_inspection_scan(noisy_csv), max_registration_rms_mm=0.25
    )
    assert reg_bad_rms.status == "REFUSED"
    assert reg_bad_rms.refusal_reasons

    partial_pts = aligned_pts[aligned_pts[:, 2] >= lz - 1.0e-6]
    partial_csv = tmp_path / "partial.csv"
    partial_csv.write_text(
        "\n".join(["x_mm,y_mm,z_mm"] + [f"{p[0]},{p[1]},{p[2]}" for p in partial_pts]),
        encoding="utf-8",
    )
    reg_partial = register_scan_to_nominal(
        mesh, load_inspection_scan(partial_csv), min_surface_coverage=0.50
    )
    assert reg_partial.status == "REFUSED"
    assert reg_partial.surface_coverage_fraction < 0.50

    empty_ct = InspectionScan(
        modality="ct_volume",
        source_path="empty.npz",
        source_sha256="0" * 64,
        volume=np.zeros((6, 6, 6), dtype=np.float64),
        voxel_size_mm=(1.0, 1.0, 1.0),
        origin_mm=(0.0, 0.0, 0.0),
        default_threshold=0.5,
        is_binary=True,
    )
    reg_empty = register_scan_to_nominal(mesh, empty_ct)
    assert reg_empty.status == "REFUSED"


def test_anisotropic_ct_ignores_nominal_hole_and_extracts_planted_pores(
    tmp_path: Path,
) -> None:
    from piginot.as_built.metrology import (
        ct_sweep_solid_masks,
        extract_internal_pores,
        load_inspection_scan,
        register_scan_to_nominal,
    )

    lx, ly, lz, hole_half = 36.0, 24.0, 12.0, 4.0
    mesh = _make_holed_plate_mesh(lx, ly, lz, hole_half)
    voxel_size = (0.5, 1.0, 2.0)
    dx, dy, dz = voxel_size
    pad = 2
    origin = (-pad * dx, -pad * dy, -pad * dz)
    nx = int(round(lx / dx)) + 2 * pad
    ny = int(round(ly / dy)) + 2 * pad
    nz = int(round(lz / dz)) + 2 * pad
    xs = origin[0] + (np.arange(nx) + 0.5) * dx
    ys = origin[1] + (np.arange(ny) + 0.5) * dy
    zs = origin[2] + (np.arange(nz) + 0.5) * dz
    gx, gy, gz = np.meshgrid(xs, ys, zs, indexing="ij")

    cx, cy = 0.5 * lx, 0.5 * ly
    in_outer = (
        (gx >= 0.0) & (gx <= lx) & (gy >= 0.0) & (gy <= ly) & (gz >= 0.0) & (gz <= lz)
    )
    in_hole = (
        (gx > cx - hole_half)
        & (gx < cx + hole_half)
        & (gy > cy - hole_half)
        & (gy < cy + hole_half)
    )
    solid = in_outer & (~in_hole)

    # Plant 1: closed internal elongated pore in left solid ligament
    # x in [5.0, 9.0] (8 vox), y in [10.0, 12.0] (2 vox), z in [4.0, 8.0] (2 vox) -> 32 voxels = 32 mm^3
    closed_pore_mask = (
        (gx >= 5.0)
        & (gx <= 9.0)
        & (gy >= 10.0)
        & (gy <= 12.0)
        & (gz >= 4.0)
        & (gz <= 8.0)
    )
    # Plant 2: narrow-neck surface-connected pocket on the right solid ligament breaching interior
    # Cavity: x in [27.0, 30.0], y in [10.0, 13.0], z in [4.0, 8.0]; narrow neck to x_max at y in [11, 12], z in [4, 6]
    pocket_cavity = (
        (gx >= 27.0)
        & (gx <= 30.0)
        & (gy >= 10.0)
        & (gy <= 13.0)
        & (gz >= 4.0)
        & (gz <= 8.0)
    )
    pocket_neck = (
        (gx >= 30.0)
        & (gx <= lx)
        & (gy >= 11.0)
        & (gy <= 12.0)
        & (gz >= 4.0)
        & (gz <= 6.0)
    )
    pocket_mask = pocket_cavity | pocket_neck

    solid = solid & (~closed_pore_mask) & (~pocket_mask)
    # Continuous CT with partial-value halo around boundaries so threshold sweep varies volume
    vol = np.where(solid, 900.0, 100.0).astype(np.float64)
    # Soften one voxel ring adjacent to pores so low/high thresholds move pore boundaries
    from scipy.ndimage import (  # type: ignore[import-untyped]
        binary_dilation,
        generate_binary_structure,
    )

    halo = binary_dilation(closed_pore_mask, generate_binary_structure(3, 1)) & solid
    vol[halo] = 520.0

    ct_path = tmp_path / "holed_plate_ct.npz"
    np.savez(
        ct_path,
        volume=vol,
        voxel_size_mm=np.array(voxel_size),
        origin_mm=np.array(origin),
        threshold=500.0,
    )
    scan = load_inspection_scan(ct_path)
    reg = register_scan_to_nominal(mesh, scan)
    assert reg.status == "REGISTERED"

    res = extract_internal_pores(
        mesh, scan, reg, threshold=500.0, threshold_delta=100.0
    )
    assert res.internal_inspection_available
    assert res.status == "EVALUATED"
    assert res.total_pore_count == 2
    assert len(res.pores) == 2

    closed = [p for p in res.pores if not p.surface_connected]
    connected = [p for p in res.pores if p.surface_connected]
    assert len(closed) == 1
    assert len(connected) == 1

    p_closed = closed[0]
    expected_vox = int(np.sum(closed_pore_mask))
    assert p_closed.voxel_count == expected_vox
    assert p_closed.volume_mm3 == pytest.approx(expected_vox * dx * dy * dz)
    assert p_closed.equivalent_diameter_mm == pytest.approx(
        (6.0 * p_closed.volume_mm3 / math.pi) ** (1.0 / 3.0)
    )
    assert 0.0 < p_closed.sphericity <= 1.0
    assert p_closed.distance_to_surface_mm > 0.0
    assert p_closed.projected_area_mm2 == pytest.approx(
        max(
            float(np.sum(np.any(closed_pore_mask, axis=0)) * dy * dz),
            float(np.sum(np.any(closed_pore_mask, axis=1)) * dx * dz),
            float(np.sum(np.any(closed_pore_mask, axis=2)) * dx * dy),
        )
    )
    assert p_closed.sqrt_area_mm == pytest.approx(
        math.sqrt(p_closed.projected_area_mm2)
    )

    p_conn = connected[0]
    assert p_conn.surface_connected
    assert p_conn.near_surface
    assert p_conn.distance_to_surface_mm == 0.0

    # Principal load axis along X projects closed pore onto YZ plane (smaller than XZ/XY).
    # Allow small margin for voxel-quantized registration tilt (~1.6 deg on 2 mm z-spacing),
    # and also check exact axis-aligned projection with identity pose.
    res_x = extract_internal_pores(
        mesh, scan, reg, threshold=500.0, principal_load_axis=(1.0, 0.0, 0.0)
    )
    p_closed_x = next(p for p in res_x.pores if not p.surface_connected)
    yz_area = float(np.sum(np.any(closed_pore_mask, axis=0)) * dy * dz)
    assert p_closed_x.projected_area_mm2 == pytest.approx(yz_area, rel=0.05)
    assert p_closed_x.projected_area_mm2 < p_closed.projected_area_mm2
    reg_id = register_scan_to_nominal(
        mesh,
        scan,
        initial_rotation=np.eye(3),
        initial_translation_mm=np.zeros(3),
        max_icp_iters=1,
        icp_tol_mm=1.0e9,
    )
    from dataclasses import replace

    reg_exact_id = replace(
        reg_id,
        rotation_matrix=((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)),
        translation_mm=(0.0, 0.0, 0.0),
    )
    res_x_exact = extract_internal_pores(
        mesh, scan, reg_exact_id, threshold=500.0, principal_load_axis=(1.0, 0.0, 0.0)
    )
    p_closed_x_exact = next(p for p in res_x_exact.pores if not p.surface_connected)
    assert p_closed_x_exact.projected_area_mm2 == pytest.approx(yz_area)

    # Threshold sweep parity with ct_sweep_solid_masks
    assert res.sensitivity_method == "intensity_threshold_sweep"
    assert [pt.label for pt in res.threshold_sweep] == ["low", "nominal", "high"]
    low_pt, nom_pt, high_pt = res.threshold_sweep
    assert low_pt.solid_volume_fraction >= nom_pt.solid_volume_fraction
    assert nom_pt.solid_volume_fraction >= high_pt.solid_volume_fraction
    assert nom_pt.pore_count == res.total_pore_count
    assert nom_pt.internal_porosity_fraction == pytest.approx(
        res.internal_porosity_fraction or 0.0
    )
    assert res.as_built_solid_volume_mm3 == pytest.approx(
        res.nominal_solid_volume_mm3 * nom_pt.solid_volume_fraction
    )
    method, masks = ct_sweep_solid_masks(scan, threshold=500.0, threshold_delta=100.0)
    assert method == res.sensitivity_method
    assert [m[0] for m in masks] == ["low", "nominal", "high"]

    doc = res.document()
    assert strict_json_loads(json.dumps(doc))["status"] == "EVALUATED"


def test_inverted_intensity_and_single_voxel_speckle_filtering(tmp_path: Path) -> None:
    from piginot.as_built.metrology import (
        ct_solid_mask_for_threshold,
        ct_sweep_solid_masks,
        extract_internal_pores,
        load_inspection_scan,
        register_scan_to_nominal,
    )

    lx, ly, lz = 16.0, 16.0, 12.0
    mesh = make_brick_hex8_mesh(lx, ly, lz, 2, 2, 2)
    vol, origin = _solid_brick_ct(lx, ly, lz, (1.0, 1.0, 1.0), invert=True)
    # Plant one 2x2x2 internal pore (bright air = 900.0) and one 1-voxel speckle
    vol[6:8, 6:8, 6:8] = 900.0
    vol[12, 12, 6] = 900.0

    ct_path = tmp_path / "inverted_ct.npz"
    np.savez(
        ct_path,
        volume=vol,
        voxel_size_mm=1.0,
        origin_mm=np.array(origin),
        invert_intensity=True,
    )
    scan = load_inspection_scan(ct_path)
    assert scan.invert_intensity
    solid_mask, t_used = ct_solid_mask_for_threshold(scan)
    assert 100.0 < t_used < 900.0
    # Center of planted pore must be air (False), solid wall must be True
    assert not solid_mask[6, 6, 6]
    assert solid_mask[4, 4, 4]

    _, sweep = ct_sweep_solid_masks(scan, threshold=500.0, threshold_delta=100.0)
    assert int(sweep[0][2].sum()) <= int(sweep[1][2].sum()) <= int(sweep[2][2].sum())

    reg = register_scan_to_nominal(mesh, scan)
    assert reg.status == "REGISTERED"

    res_min2 = extract_internal_pores(mesh, scan, reg, min_pore_voxels=2)
    assert res_min2.total_pore_count == 1
    assert res_min2.pores[0].voxel_count == 8

    res_min1 = extract_internal_pores(mesh, scan, reg, min_pore_voxels=1)
    assert res_min1.total_pore_count == 2


def test_surface_only_scans_report_pores_not_observable_and_binary_morph_sensitivity(
    tmp_path: Path,
) -> None:
    from piginot.as_built.metrology import (
        MAX_REPORTED_PORES,
        ct_sweep_solid_masks,
        extract_internal_pores,
        load_inspection_scan,
        register_scan_to_nominal,
    )

    lx, ly, lz = 20.0, 14.0, 10.0
    mesh = make_brick_hex8_mesh(lx, ly, lz, 2, 2, 1)

    # 1. STL surface scan -> NOT_OBSERVABLE_FROM_SURFACE_SCAN
    stl_path = tmp_path / "brick.stl"
    _write_binary_stl(
        stl_path,
        np.asarray(mesh.nodes, dtype=np.float64),
        np.asarray(mesh.surface_triangles, dtype=np.int64),
    )
    stl_scan = load_inspection_scan(stl_path)
    reg_stl = register_scan_to_nominal(mesh, stl_scan)
    assert reg_stl.status == "REGISTERED"
    pores_stl = extract_internal_pores(mesh, stl_scan, reg_stl)
    assert not pores_stl.internal_inspection_available
    assert pores_stl.status == "NOT_OBSERVABLE_FROM_SURFACE_SCAN"
    assert pores_stl.pores == ()
    assert pores_stl.total_pore_count is None
    assert pores_stl.internal_porosity_fraction is None
    assert pores_stl.as_built_solid_volume_mm3 is None
    assert pores_stl.warnings

    # 2. Point cloud scan -> NOT_OBSERVABLE_FROM_SURFACE_SCAN
    pts = _brick_surface_points(lx, ly, lz, step=2.0)
    csv_path = tmp_path / "brick.csv"
    csv_path.write_text(
        "\n".join(["x_mm,y_mm,z_mm"] + [f"{p[0]},{p[1]},{p[2]}" for p in pts]),
        encoding="utf-8",
    )
    pc_scan = load_inspection_scan(csv_path)
    reg_pc = register_scan_to_nominal(mesh, pc_scan)
    pores_pc = extract_internal_pores(mesh, pc_scan, reg_pc)
    assert not pores_pc.internal_inspection_available
    assert pores_pc.status == "NOT_OBSERVABLE_FROM_SURFACE_SCAN"
    assert pores_pc.pores == ()

    # 3. Binary CT scan morphological 1-voxel sensitivity + truncation at MAX_REPORTED_PORES
    big_lx, big_ly, big_lz = 30.0, 30.0, 18.0
    big_mesh = make_brick_hex8_mesh(big_lx, big_ly, big_lz, 2, 2, 2)
    bin_vol, bin_origin = _solid_brick_ct(
        big_lx, big_ly, big_lz, (1.0, 1.0, 1.0), binary=True
    )
    # Plant 260 isolated 2-voxel pores strictly inside the solid (indices 4..26)
    planted = 0
    for k in range(5, 16, 3):
        for j in range(5, 27, 2):
            for i in range(5, 25, 3):
                if planted >= 260:
                    break
                bin_vol[i : i + 2, j, k] = 0
                planted += 1
    assert planted == 260

    bin_path = tmp_path / "binary_many_pores.npz"
    np.savez(
        bin_path, volume=bin_vol, voxel_size_mm=1.0, origin_mm=np.array(bin_origin)
    )
    bin_scan = load_inspection_scan(bin_path)
    assert bin_scan.is_binary
    method, sweep = ct_sweep_solid_masks(bin_scan, binary_morph_sensitivity=True)
    assert method == "morphological_1voxel"
    assert [m[0] for m in sweep] == [
        "dilated_low_porosity",
        "nominal",
        "eroded_high_porosity",
    ]
    assert int(sweep[0][2].sum()) >= int(sweep[1][2].sum()) >= int(sweep[2][2].sum())

    reg_bin = register_scan_to_nominal(big_mesh, bin_scan)
    assert reg_bin.status == "REGISTERED"
    res_bin = extract_internal_pores(big_mesh, bin_scan, reg_bin)
    assert res_bin.sensitivity_method == "morphological_1voxel"
    assert res_bin.total_pore_count == 260
    assert len(res_bin.pores) == MAX_REPORTED_PORES
    assert res_bin.pores[0].pore_id == "P001"
    assert res_bin.pores[-1].pore_id == f"P{MAX_REPORTED_PORES:03d}"
    assert res_bin.warnings

    # 4. Refused CT registration propagates REFUSED status
    refused_reg = register_scan_to_nominal(
        big_mesh, bin_scan, max_registration_rms_mm=1.0e-9
    )
    assert refused_reg.status == "REFUSED"
    res_ref = extract_internal_pores(big_mesh, bin_scan, refused_reg)
    assert res_ref.internal_inspection_available
    assert res_ref.status == "REFUSED"
    assert res_ref.pores == ()


def test_as_built_init_is_pep562_lazy() -> None:
    code = (
        "import sys, piginot.as_built\n"
        "loaded = set(sys.modules)\n"
        "bad = loaded & {'piginot.as_built.metrology', 'torch', 'piginot.fem', 'scipy.sparse'}\n"
        "assert not bad, f'eagerly imported: {sorted(bad)}'\n"
        "fn = piginot.as_built.load_inspection_scan\n"
        "assert callable(fn)\n"
        "assert 'piginot.as_built.metrology' in sys.modules\n"
        "try:\n"
        "    _ = piginot.as_built.nonexistent_symbol_xyz\n"
        "except AttributeError:\n"
        "    pass\n"
        "else:\n"
        "    raise AssertionError('expected AttributeError')\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"stdout={proc.stdout}\nstderr={proc.stderr}"


def test_pseudo_normals_zero_initialized_and_fall_back_to_face_normal() -> None:
    from piginot.as_built.metrology import _NominalSurfaceQuery

    mesh = make_brick_hex8_mesh(10.0, 10.0, 10.0, 2, 2, 2)
    sq = _NominalSurfaceQuery(mesh)
    assert np.all(np.isfinite(sq._edge_normals))
    assert np.all(np.isfinite(sq._vertex_normals))

    # Query a point outside the (+x, +y, +z) corner and an edge; zeroing the stored
    # pseudo-normals must fall back cleanly to finite face normals (positive outside).
    sq._edge_normals.fill(0.0)
    sq._vertex_normals.fill(0.0)
    pts = np.array([[11.0, 11.0, 11.0], [11.0, 11.0, 5.0]], dtype=np.float64)
    _, signed, dist, _ = sq.query(pts)
    assert np.all(np.isfinite(signed))
    assert np.all(dist > 0.0)
    assert np.all(signed > 0.0)


def test_dense_eval_deviations_raw_dtype_newline_and_masked_as_built_volume(
    tmp_path: Path,
) -> None:
    from piginot.as_built.metrology import (
        AsBuiltError,
        extract_internal_pores,
        load_inspection_scan,
        register_scan_to_nominal,
    )

    lx, ly, lz = 20.0, 14.0, 10.0
    mesh = make_brick_hex8_mesh(lx, ly, lz, 2, 2, 1)
    # Important #12: face deviation sample_count uses eval_scan_pts (> max_icp_points)
    pts = _brick_surface_points(lx, ly, lz, step=1.0)
    assert len(pts) > 200
    csv_path = tmp_path / "dense.csv"
    csv_path.write_text(
        "\n".join(["x_mm,y_mm,z_mm"] + [f"{p[0]},{p[1]},{p[2]}" for p in pts]),
        encoding="utf-8",
    )
    pc_scan = load_inspection_scan(csv_path)
    reg = register_scan_to_nominal(mesh, pc_scan, max_icp_points=100)
    assert reg.status == "REGISTERED"
    total_samples = sum(fd.sample_count for fd in reg.face_deviations.values())
    assert total_samples == len(pts)
    assert total_samples > 100

    # Important #8: stray solid voxels outside nominal CAD must not inflate as_built_solid_volume_mm3
    vol, origin = _solid_brick_ct(lx, ly, lz, (1.0, 1.0, 1.0), pad_voxels=3)
    vol[0:2, 0:2, 0:2] = 900.0  # outside nominal CAD
    ct_path = tmp_path / "stray.npz"
    np.savez(ct_path, volume=vol, voxel_size_mm=1.0, origin_mm=np.array(origin))
    ct_scan = load_inspection_scan(ct_path)
    reg_ct = register_scan_to_nominal(
        mesh,
        ct_scan,
        initial_rotation=np.eye(3),
        initial_translation_mm=np.zeros(3),
        max_icp_iters=1,
        icp_tol_mm=1.0e9,
    )
    res_ct = extract_internal_pores(mesh, ct_scan, reg_ct, threshold=500.0)
    nom_sweep = next(p for p in res_ct.threshold_sweep if p.label == "nominal")
    assert res_ct.as_built_solid_volume_mm3 == pytest.approx(
        res_ct.nominal_solid_volume_mm3 * nom_sweep.solid_volume_fraction
    )

    # Minor 1: trailing newline in raw dtype must be rejected (\Z anchor)
    raw_path = tmp_path / "bad_dtype.raw"
    raw_path.write_bytes(np.zeros((2, 2, 2), dtype="<f4").tobytes())
    raw_path.with_suffix(".json").write_text(
        json.dumps(
            {
                "shape": [2, 2, 2],
                "dtype": "float32\n",
                "voxel_size_mm": [1.0, 1.0, 1.0],
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(AsBuiltError, match="dtype"):
        load_inspection_scan(raw_path)
