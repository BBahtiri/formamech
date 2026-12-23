"""IPC 3D contact: broad phase near large triangles, and the Hertz check."""

from __future__ import annotations

import math

import numpy as np
import pytest

from piginot.contracts import CanonicalQuantity, MaterialSpec, Unit
from piginot.fem.backend_3d import DirichletBC3D
from piginot.fem.ipc_contact_3d import (
    IpcContact3DConfig,
    SurfaceContactTopology3D,
    _broadphase_candidates,
    _elastic_energy_rounding,
    assemble_ipc_contact_3d,
    compute_ccd_max_step,
    extract_surface_contact_topology,
    solve_ipc_deformable_contact_3d,
)
from piginot.fem.ipc_hertz_check import (
    HERTZ_CHECK_SCHEMA,
    HertzCheckConfig,
    hertz_force_n,
    run_hertz_check,
)
from piginot.geometry import CanonicalMesh3D, make_brick_tet4_mesh
from piginot.geometry.assembly_3d import AssemblyMesh3D, merge_3d_parts


def _mat(elastic_modulus_mpa: float = 10.0) -> MaterialSpec:
    return MaterialSpec(
        name="ipc-bp",
        model="compressible_neo_hookean",
        properties={
            "elastic_modulus": CanonicalQuantity(elastic_modulus_mpa, Unit.MPA),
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


@pytest.mark.parametrize(
    ("modulus_mpa", "size_mm", "barrier_stiffness", "push_mm"),
    [
        (1.0e3, 60.0, 1.0e3, 0.045),
        (1.0e3, 60.0, 1.0e4, 0.045),
        (1.0e4, 20.0, 1.0e5, 0.03),
        (1.0e4, 60.0, 1.0e3, 0.06),
        (1.0e4, 60.0, 1.0e4, 0.045),
        (1.0e4, 60.0, 1.0e5, 0.045),
    ],
)
def test_rounding_of_the_energy_does_not_stop_a_stiff_contact(
    modulus_mpa: float, size_mm: float, barrier_stiffness: float, push_mm: float
) -> None:
    # In stiff blocks the last Newton steps change the energy by less than its rounding
    # error. They were refused, and the solve ended just above its tolerance. Which of
    # these cases stopped depends on the machine.
    s = size_mm
    low = make_brick_tet4_mesh(s, s, s / 2, 3, 3, 2)
    up = _shift(
        make_brick_tet4_mesh(s / 2, s / 2, s / 2, 2, 2, 2),
        s / 4 + 0.3,
        s / 4 + 0.2,
        s / 2 + 0.02,
    )
    mat = _mat(modulus_mpa)
    asm = merge_3d_parts([("low", low, mat), ("up", up, mat)])
    fixed = ("x", "y", "z")
    cfg = IpcContact3DConfig(
        d_hat_mm=0.01,
        barrier_stiffness=barrier_stiffness,
        enable_self_contact=False,
        enable_edge_edge=False,
        load_steps=2,
        max_newton_iterations=60,
        residual_tol=1.0e-6,
    )
    res = solve_ipc_deformable_contact_3d(
        asm,
        dirichlet_bcs=(
            DirichletBC3D("base", ("low:z_min",), fixed, (0.0, 0.0, 0.0)),
            DirichletBC3D("push", ("up:z_max",), fixed, (0.0, 0.0, -push_mm)),
        ),
        config=cfg,
    )
    assert res.converged, res.reason
    # Solved to the tolerance itself: a step is still taken only if the residual falls.
    assert res.convergence is not None
    # The report gives each residual over its tolerance.
    assert all(
        r <= 1.0 for r in res.convergence.document()["increments"]["final_residual"]
    )


def test_energy_rounding_grows_with_stiffness_and_volume() -> None:
    small = np.full(4, 0.25)
    base = _elastic_energy_rounding([(small, _mat(10.0))])
    # Largest entry of the tangent at rest: E (1 - nu) / ((1 + nu) (1 - 2 nu)).
    stiffness = 10.0 * 0.7 / (1.3 * 0.4)
    assert base == pytest.approx(np.finfo(np.float64).eps * stiffness, rel=1e-12)
    assert _elastic_energy_rounding([(small, _mat(1000.0))]) == pytest.approx(
        100 * base
    )
    assert _elastic_energy_rounding([(8 * small, _mat(10.0))]) == pytest.approx(
        8 * base
    )
    both = _elastic_energy_rounding([(small, _mat(10.0)), (small, _mat(1000.0))])
    assert both == pytest.approx(101 * base)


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
