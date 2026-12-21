"""IPC 3D contact: broad phase near large triangles, and the Hertz check."""

from __future__ import annotations

import math

import numpy as np
import pytest

from piginot.contracts import CanonicalQuantity, MaterialSpec, Unit
from piginot.fem.ipc_contact_3d import (
    IpcContact3DConfig,
    SurfaceContactTopology3D,
    _broadphase_candidates,
    assemble_ipc_contact_3d,
    compute_ccd_max_step,
    extract_surface_contact_topology,
)
from piginot.fem.ipc_hertz_check import (
    HERTZ_CHECK_SCHEMA,
    HertzCheckConfig,
    hertz_force_n,
    run_hertz_check,
)
from piginot.geometry import CanonicalMesh3D, make_brick_tet4_mesh
from piginot.geometry.assembly_3d import AssemblyMesh3D, merge_3d_parts


def _mat() -> MaterialSpec:
    return MaterialSpec(
        name="ipc-bp",
        model="compressible_neo_hookean",
        properties={
            "elastic_modulus": CanonicalQuantity(10.0, Unit.MPA),
            "poisson_ratio": CanonicalQuantity(0.3, Unit.ONE),
        },
    )


def _shift(mesh: CanonicalMesh3D, dx: float, dy: float, dz: float) -> CanonicalMesh3D:
    return CanonicalMesh3D(
        nodes=tuple((x + dx, y + dy, z + dz) for x, y, z in mesh.nodes),
        cells=mesh.cells,
        cell_type=mesh.cell_type,
        surface_triangles=mesh.surface_triangles,
        semantic_face_tags=mesh.semantic_face_tags,
        metadata=mesh.metadata,
    )


def _small_block_over_large_triangle(
    gap_mm: float,
) -> tuple[AssemblyMesh3D, SurfaceContactTopology3D]:
    # One 10 mm cell below (large surface triangles), a finely meshed 0.5 mm
    # block above it near the far corner, away from the large triangles' min corner.
    low = make_brick_tet4_mesh(10.0, 10.0, 1.0, nx=1, ny=1, nz=1)
    up = _shift(make_brick_tet4_mesh(0.5, 0.5, 0.5, 4, 4, 4), 7.0, 7.0, 1.0 + gap_mm)
    asm = merge_3d_parts([("low", low, _mat()), ("up", up, _mat())])
    return asm, extract_surface_contact_topology(asm)


def test_broad_phase_keeps_pairs_near_a_triangle_too_large_to_hash() -> None:
    asm, topo = _small_block_over_large_triangle(gap_mm=0.01)
    x = np.asarray(asm.mesh.nodes, dtype=np.float64)
    pt, _ = _broadphase_candidates(
        x, x, topo, pad=0.03, enable_self_contact=False, enable_edge_edge=False
    )
    low_top = {
        t
        for t, tri in enumerate(topo.surface_triangles)
        if topo.triangle_part_id[t] == 0
        and all(abs(x[v, 2] - 1.0) < 1e-12 for v in tri)
    }
    up_bottom = {
        int(v)
        for v in topo.surface_vertices
        if topo.vertex_part_id[v] == 1 and abs(x[v, 2] - 1.01) < 1e-12
    }
    found = {v for v, t in pt if t in low_top}
    # Every bottom vertex of the small block is 0.01 mm above the large face.
    assert found == up_bottom
    cfg = IpcContact3DConfig(d_hat_mm=0.03, enable_self_contact=False)
    energy, _, _, min_d, active_pt, _, _ = assemble_ipc_contact_3d(x, x, topo, cfg)
    assert energy > 0.0
    assert active_pt >= len(up_bottom)
    assert min_d == pytest.approx(0.01, abs=1e-12)


def test_ccd_stops_a_block_before_it_passes_through_a_large_triangle() -> None:
    asm, topo = _small_block_over_large_triangle(gap_mm=0.2)
    x = np.asarray(asm.mesh.nodes, dtype=np.float64)
    du = np.zeros_like(x)
    du[topo.vertex_part_id == 1, 2] = -0.6  # would pass 0.4 mm through the face
    alpha = compute_ccd_max_step(
        x, du, topo, d_hat_mm=0.03, enable_self_contact=False, enable_edge_edge=True
    )
    assert 0.0 < alpha < 0.2 / 0.6


def test_hertz_force_formula() -> None:
    e_star = 10.0 / (1.0 - 0.3**2)
    assert hertz_force_n(0.1, 20.0, e_star) == pytest.approx(
        4.0 / 3.0 * e_star * math.sqrt(20.0) * 0.1**1.5, rel=1e-15
    )
    assert hertz_force_n(0.0, 20.0, e_star) == 0.0
    with pytest.raises(ValueError, match="poisson_ratio"):
        HertzCheckConfig(poisson_ratio=0.5)
    with pytest.raises(ValueError, match="indentations_mm"):
        run_hertz_check((0.0,))


def test_ipc_contact_force_approaches_hertz_as_the_mesh_is_refined() -> None:
    coarse = run_hertz_check((0.1,), HertzCheckConfig(block_cells=6, indenter_cells=4))
    finer = run_hertz_check((0.1,), HertzCheckConfig(block_cells=8, indenter_cells=5))
    for report in (coarse, finer):
        assert report.all_converged
        (p,) = report.points
        # Barrier keeps the surfaces apart: no penetration, gap below d_hat.
        assert 0.0 < p.min_surface_distance_mm < report.config.d_hat_mm
        # Linear tets on a finite block are stiffer than Hertz's half-space.
        assert 1.0 < p.force_ratio < 1.5
    assert abs(finer.points[0].force_ratio - 1.0) < abs(
        coarse.points[0].force_ratio - 1.0
    )
    assert finer.max_force_error == pytest.approx(finer.points[0].force_ratio - 1.0)
    doc = finer.document()
    assert doc["schema"] == HERTZ_CHECK_SCHEMA
    assert len(doc["receipt_sha256"]) == 64
    assert "Not experimental validation" in doc["scope"]
    assert doc["fitted_exponent"] is None  # one point: nothing to fit
