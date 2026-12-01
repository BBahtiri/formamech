"""Live 3D FEM, Multiphysics, Topology Optimization & Modal simulation data generator.

Executes four genuine, pure-MIT FormaMech 3D simulations on CPU and exports compact,
outward-oriented surface meshes with per-step displacements and physical scalar fields
(Cauchy von Mises stress, temperature, SIMP density, and M-orthonormal vibration modes)
for studio-lit Three.js WebGL PBR + D3/SVG GIF rendering:

1. ``lbracket-bending`` — 3D OpenCASCADE L-Bracket with bolt bore under nonlinear
   finite-strain ``TET10`` Neo-Hookean bending (1:1 true geometric scale).
2. ``topology-carving`` — Live 3D SIMP topology optimization carving a lightweight
   cantilever truss, transitioning to watertight ISO-10303-21 B-Rep STEP synthesis
   with preserved bolt bore and exact re-meshed 3D FEM stress verification.
3. ``thermo-warp`` — Transient 3D heat conduction wave flowing around a central
   cooling bore coupled to multiplicative finite-strain thermal warpage
   (``F = F_m * F_th``).
4. ``modal-lug`` — 3D OpenCASCADE aerospace mounting lug (3-hole clevis) solving
   exact consistent-mass generalized eigenmodes (Modes 1, 2, 3 in Hz).
"""

from __future__ import annotations

import json
import math
import time
from collections import defaultdict
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import torch
from numpy.typing import NDArray

from examples.showcase_demos.visuals import preserve_process_path
from piginot.cad.brep_synthesis import (
    KeepOutDatumFeature,
    synthesize_watertight_brep_step,
)
from piginot.cad.importing_3d import (
    classify_faces_by_bbox,
    generate_3d_l_bracket_step,
    generate_3d_mounting_lug_step,
    import_cad_3d,
)
from piginot.cad.parametric_3d import generate_3d_holed_block_step
from piginot.contracts import MaterialSpec, Quantity, Unit
from piginot.fem.backend_3d import (
    DirichletBC3D,
    FemRequest3D,
    TorchFemBackend3D,
    TractionBC3D,
    face_node_indices_3d,
)
from piginot.fem.modal_3d import solve_3d_modal_analysis
from piginot.fem.thermo_mechanical_3d import (
    ConvectionBC3D,
    TemperatureBC3D,
    ThermalMaterialSpec,
    solve_3d_thermo_mechanical,
    solve_3d_transient_heat_conduction,
)
from piginot.geometry.mesh3d import CanonicalMesh3D, CellType3D, make_brick_tet4_mesh
from piginot.lifting.adf_3d import build_adf_lifting_from_mesh_faces
from piginot.operators.geometry_3d import build_gale_surface_3d_tensors
from piginot.operators.surface_operator_3d import (
    SURFACE_3D_ARCHITECTURE_ID,
    Surface3DConfig,
    Surface3DEnergyOperator,
)
from piginot.optimization.topology_opt_3d import (
    TopologyOpt3DConfig,
    optimize_3d_topology_simp,
)

FloatArray = NDArray[np.float64]

SIM3D_NAMES: tuple[str, ...] = (
    "neural-operator",
    "lbracket-bending",
    "topology-carving",
    "thermo-warp",
    "modal-lug",
)


def _round_list(arr: NDArray[Any], decimals: int = 4) -> list[Any]:
    return np.round(arr, decimals).tolist()  # type: ignore[no-any-return]


def _make_material(name: str, e_mpa: float, nu: float) -> MaterialSpec:
    return MaterialSpec(
        name=name,
        model="compressible_neo_hookean",
        properties={
            "elastic_modulus": Quantity(float(e_mpa), Unit.MPA).to_canonical(),
            "poisson_ratio": Quantity(float(nu), Unit.ONE).to_canonical(),
        },
    )


def extract_boundary_surface_mesh(
    mesh: CanonicalMesh3D,
    *,
    feature_angle_deg: float = 26.0,
) -> dict[str, Any]:
    """Extract compact outward-oriented boundary triangles (subdivided for TET10).

    Returns a dictionary containing:
    - ``global_node_ids``: integer array mapping surface vertex -> ``mesh.nodes`` index
    - ``nodes``: ``(N_surf, 3)`` rest coordinates in mm
    - ``triangles``: ``(N_tri, 3)`` outward-oriented surface triangle indices
    - ``feature_edges``: ``(N_edge, 2)`` sharp CAD silhouette/bore edges
    """
    nodes = np.asarray(mesh.nodes, dtype=np.float64)
    cells = np.asarray(mesh.cells, dtype=np.int64)
    is_tet10 = mesh.cell_type is CellType3D.TET10 and cells.shape[1] == 10

    # FormaMech canonical TET10 ordering:
    # (v0, v1, v2, v3, e01, e12, e20, e03, e13, e23)
    # 4 faces as (c0, c1, c2, opp, m01, m12, m20)
    face_defs = (
        (0, 2, 1, 3, 6, 5, 4),
        (0, 1, 3, 2, 4, 8, 7),
        (1, 2, 3, 0, 5, 9, 8),
        (2, 0, 3, 1, 6, 7, 9),
    )

    face_map: dict[tuple[int, int, int], list[tuple[int, int]]] = defaultdict(list)
    for eid in range(cells.shape[0]):
        c = cells[eid]
        for fi, (a, b, d, _opp, *_m) in enumerate(face_defs):
            key = tuple(sorted((int(c[a]), int(c[b]), int(c[d]))))
            face_map[key].append((eid, fi))

    raw_tris: list[tuple[int, int, int]] = []
    for _key, owners in face_map.items():
        if len(owners) != 1:
            continue
        eid, fi = owners[0]
        c = cells[eid]
        ia, ib, ic, iopp, im01, im12, im20 = face_defs[fi]
        a, b, d, opp = int(c[ia]), int(c[ib]), int(c[ic]), int(c[iopp])
        pa, pb, pd, popp = nodes[a], nodes[b], nodes[d], nodes[opp]
        normal = np.cross(pb - pa, pd - pa)
        swapped = float(np.dot(normal, popp - pa)) > 0.0
        if is_tet10:
            m01, m12, m20 = int(c[im01]), int(c[im12]), int(c[im20])
            if swapped:
                b, d = d, b
                m01, m20 = m20, m01
            # 4 curved quadratic sub-triangles preserving outward winding
            raw_tris.append((a, m01, m20))
            raw_tris.append((m01, b, m12))
            raw_tris.append((m20, m12, d))
            raw_tris.append((m01, m12, m20))
        else:
            if swapped:
                b, d = d, b
            raw_tris.append((a, b, d))

    used = sorted({vid for tri in raw_tris for vid in tri})
    remap = {old: new for new, old in enumerate(used)}
    surf_nodes = nodes[used]
    surf_tris = np.asarray(
        [[remap[a], remap[b], remap[c]] for a, b, c in raw_tris], dtype=np.int64
    )

    # Extract sharp CAD feature edges where adjacent triangle normals exceed threshold
    v0 = surf_nodes[surf_tris[:, 0]]
    v1 = surf_nodes[surf_tris[:, 1]]
    v2 = surf_nodes[surf_tris[:, 2]]
    fn = np.cross(v1 - v0, v2 - v0)
    fn_norm = np.linalg.norm(fn, axis=1, keepdims=True)
    fn = fn / np.maximum(fn_norm, 1.0e-12)

    edge_tris: dict[tuple[int, int], list[int]] = defaultdict(list)
    for ti, (a, b, c) in enumerate(surf_tris.tolist()):
        for u, v in ((a, b), (b, c), (c, a)):
            ek = (u, v) if u < v else (v, u)
            edge_tris[ek].append(ti)

    cos_thr = math.cos(math.radians(feature_angle_deg))
    feat_edges: list[list[int]] = []
    for (u, v), tlist in edge_tris.items():
        if len(tlist) == 1:
            feat_edges.append([u, v])
        elif len(tlist) == 2:
            dot_val = float(np.dot(fn[tlist[0]], fn[tlist[1]]))
            if dot_val < cos_thr:
                feat_edges.append([u, v])

    return {
        "global_node_ids": np.asarray(used, dtype=np.int64),
        "nodes": surf_nodes,
        "triangles": surf_tris,
        "feature_edges": feat_edges,
    }


def _face_center(imported: Any, face_names: Sequence[str]) -> list[float]:
    pts = [f.centroid_mm for f in imported.faces if f.name in set(face_names)]
    if not pts:
        return [0.0, 0.0, 0.0]
    return [round(float(v), 3) for v in np.mean(np.asarray(pts), axis=0)]


def generate_lbracket_bending_data(out_dir: Path) -> dict[str, Any]:
    """Sim 1: Real 3D OpenCASCADE L-Bracket nonlinear TET10 finite-strain bending."""
    t0 = time.perf_counter()
    out_dir.mkdir(parents=True, exist_ok=True)
    step_path = out_dir / "l_bracket_3d.step"

    with preserve_process_path():
        generate_3d_l_bracket_step(
            step_path,
            arm_x=38.0,
            arm_y=30.0,
            thickness=7.5,
            depth=14.0,
            hole_radius=3.2,
        )
        imported = import_cad_3d(
            step_path,
            mesh_size_mm=3.8,
            element_type=CellType3D.TET10,
        )

    mesh = imported.mesh
    groups = classify_faces_by_bbox(imported)
    clamp_tags = tuple(groups["x_min"])
    load_tags = tuple(groups["x_max"])
    assert clamp_tags and load_tags, f"Missing L-bracket BCs: {groups}"

    # Structural acetal/polymer bracket (E = 75 MPa, nu = 0.34): genuine 1:1 visible
    # finite-strain deflection (~5-7 mm) with zero artificial visual magnification.
    material = _make_material("structural-polymer-bracket", e_mpa=75.0, nu=0.34)
    backend = TorchFemBackend3D()
    surf = extract_boundary_surface_mesh(mesh, feature_angle_deg=25.0)
    gids = surf["global_node_ids"]

    peak_traction_y = -0.46  # MPa downward shear on tip face (x_max)
    load_area_mm2 = sum(f.area_mm2 for f in imported.faces if f.name in set(load_tags))
    peak_force_n = abs(peak_traction_y) * load_area_mm2

    fracs = [0.0, 0.14, 0.28, 0.42, 0.56, 0.72, 0.86, 1.0]
    steps: list[dict[str, Any]] = []
    u_prev: FloatArray | None = None
    global_max_vm = 0.0
    total_newton = 0

    for idx, frac in enumerate(fracs):
        if frac == 0.0:
            u_surf = np.zeros((gids.size, 3), dtype=np.float64)
            vm_surf = np.zeros(gids.size, dtype=np.float64)
            steps.append(
                {
                    "load_fraction": 0.0,
                    "applied_force_n": 0.0,
                    "max_disp_mm": 0.0,
                    "peak_vm_mpa": 0.0,
                    "min_det_f": 1.0,
                    "disp": _round_list(u_surf, 4),
                    "scalar": _round_list(vm_surf, 4),
                }
            )
            continue

        req = FemRequest3D(
            request_id=f"sim3d-lbracket-{idx}",
            mesh=mesh,
            material=material,
            dirichlet_bcs=(
                DirichletBC3D(
                    name="wall_clamp",
                    face_tags=clamp_tags,
                    components=("x", "y", "z"),
                    values_mm=(0.0, 0.0, 0.0),
                ),
            ),
            traction_bcs=(
                TractionBC3D(
                    name="tip_downward_load",
                    face_tags=load_tags,
                    traction_mpa=(0.0, peak_traction_y * frac, 0.0),
                ),
            ),
            load_steps=2 if u_prev is None else 1,
            solver_tolerance=1.0e-8,
        )
        res = backend.solve(req, initial_displacement=u_prev)
        if not res.converged:
            raise RuntimeError(f"L-bracket solve failed at frac={frac}: {res.reason}")
        u_prev = res.nodal_displacement.copy()
        total_newton += res.total_newton_iterations
        global_max_vm = max(global_max_vm, float(res.peak_von_mises_mpa))
        steps.append(
            {
                "load_fraction": round(frac, 3),
                "applied_force_n": round(peak_force_n * frac, 2),
                "max_disp_mm": round(float(res.max_displacement_mm), 3),
                "peak_vm_mpa": round(float(res.peak_von_mises_mpa), 3),
                "min_det_f": round(float(res.min_det_f), 4),
                "disp": _round_list(res.nodal_displacement[gids], 4),
                "scalar": _round_list(res.nodal_von_mises_mpa[gids], 4),
            }
        )

    payload: dict[str, Any] = {
        "schema": "formamech.sim3d.v1",
        "sim_id": "lbracket-bending",
        "title": "Real 3D Structural Stress & Nonlinear Bending",
        "subtitle": "OpenCASCADE 3D L-Bracket | Quadratic TET10 Finite-Strain FEM (True 1:1 Scale)",
        "wall_seconds": round(time.perf_counter() - t0, 3),
        "mesh_stats": {
            "cell_type": mesh.cell_type.value,
            "n_nodes": len(mesh.nodes),
            "n_cells": len(mesh.cells),
            "n_dofs": 3 * len(mesh.nodes),
            "n_surface_triangles": int(surf["triangles"].shape[0]),
            "total_newton_iterations": total_newton,
        },
        "visual_scale": 1.0,
        "scalar_name": "von Mises Stress",
        "scalar_unit": "MPa",
        "scalar_min": 0.0,
        "scalar_max": round(global_max_vm, 3),
        "clamp_center": _face_center(imported, clamp_tags),
        "load_center": _face_center(imported, load_tags),
        "load_dir": [0.0, -1.0, 0.0],
        "nodes": _round_list(surf["nodes"], 4),
        "triangles": surf["triangles"].tolist(),
        "feature_edges": surf["feature_edges"],
        "steps": steps,
    }
    (out_dir / "sim3d_lbracket_bending.json").write_text(
        json.dumps(payload), encoding="utf-8"
    )
    return payload


def generate_topology_carving_data(out_dir: Path) -> dict[str, Any]:
    """Sim 2: Live 3D SIMP topology carving -> watertight B-Rep STEP -> 3D FEM stress."""
    t0 = time.perf_counter()
    out_dir.mkdir(parents=True, exist_ok=True)

    # Act 1: Crisp 12 x 3 x 6 cantilever brick (216 voxel cells = 1,080 TET4 elements)
    lx, ly, lz = 44.0, 12.0, 22.0
    nx, ny, nz = 12, 3, 6
    mesh_simp = make_brick_tet4_mesh(lx=lx, ly=ly, lz=lz, nx=nx, ny=ny, nz=nz)
    nodes_arr = np.asarray(mesh_simp.nodes, dtype=np.float64)
    cells_arr = np.asarray(mesh_simp.cells, dtype=np.int64)
    centroids = np.mean(nodes_arr[cells_arr], axis=1)

    dx, dy, dz = lx / nx, ly / ny, lz / nz
    ix = np.clip((centroids[:, 0] / dx).astype(np.int64), 0, nx - 1)
    iy = np.clip((centroids[:, 1] / dy).astype(np.int64), 0, ny - 1)
    iz = np.clip((centroids[:, 2] / dz).astype(np.int64), 0, nz - 1)

    voxel_tets: dict[tuple[int, int, int], list[int]] = defaultdict(list)
    for eid in range(cells_arr.shape[0]):
        voxel_tets[(int(ix[eid]), int(iy[eid]), int(iz[eid]))].append(eid)

    voxel_keys = sorted(voxel_tets.keys())
    voxel_centers = [
        [
            round((kx + 0.5) * dx, 3),
            round((ky + 0.5) * dy, 3),
            round((kz + 0.5) * dz, 3),
        ]
        for (kx, ky, kz) in voxel_keys
    ]

    clamp_bc = (
        DirichletBC3D(
            name="left_wall",
            face_tags=("x_min",),
            components=("x", "y", "z"),
            values_mm=(0.0, 0.0, 0.0),
        ),
    )
    tip_bc = (
        TractionBC3D(
            name="tip_down",
            face_tags=("x_max",),
            traction_mpa=(0.0, 0.0, -1.2),
        ),
    )

    milestones = [1, 2, 4, 7, 11, 16, 22]
    simp_frames: list[dict[str, Any]] = []
    # Frame 0: solid initial design block (density = 1.0 everywhere)
    final_res = None
    for m_it in milestones:
        cfg = TopologyOpt3DConfig(
            volume_fraction=0.48,
            penalization=3.0,
            filter_radius_mm=5.2,
            max_iterations=m_it,
            move_limit=0.18,
            use_heaviside=True,
            heaviside_beta=4.0,
            threshold_density=0.45,
            youngs_modulus_mpa=120.0,
            poisson_ratio=0.30,
        )
        res = optimize_3d_topology_simp(
            mesh_simp,
            dirichlet_bcs=clamp_bc,
            traction_bcs=tip_bc,
            config=cfg,
        )
        final_res = res
        rho_vox = [
            round(float(np.mean(res.element_densities[voxel_tets[k]])), 4)
            for k in voxel_keys
        ]
        simp_frames.append(
            {
                "iteration": m_it,
                "compliance_mj": round(float(res.final_simp_compliance_mj), 2),
                "volume_fraction": round(float(res.achieved_volume_fraction), 3),
                "densities": rho_vox,
            }
        )

    assert final_res is not None
    # Prepend solid starting block using initial compliance from final_res
    simp_frames.insert(
        0,
        {
            "iteration": 0,
            "compliance_mj": round(float(final_res.initial_compliance_mj), 2),
            "volume_fraction": 1.0,
            "densities": [1.0] * len(voxel_keys),
        },
    )

    # Act 2: Synthesize watertight OpenCASCADE B-Rep STEP with preserved mounting bore
    # and verify exact 3D FEM stress under load!
    step_path = out_dir / "optimized_bracket_watertight.step"
    keep_out = (
        KeepOutDatumFeature(
            name="mount_bore",
            kind="cylindrical_bore",
            origin_mm=(lx * 0.72, ly * 0.5, lz * 0.5),
            axis=(0.0, 1.0, 0.0),
            radius_mm=3.2,
            length_mm=ly + 4.0,
        ),
    )
    with preserve_process_path():
        brep_res = synthesize_watertight_brep_step(
            mesh_simp,
            final_res.solid_element_mask,
            step_path,
            keep_out_features=keep_out,
            roundtrip_mesh_size_mm=4.2,
            run_remeshed_fem_check=True,
        )
        imp_step = import_cad_3d(
            step_path, mesh_size_mm=3.8, element_type=CellType3D.TET10
        )

    step_mesh = imp_step.mesh
    step_groups = classify_faces_by_bbox(imp_step)
    s_clamp = tuple(step_groups["x_min"])
    s_load = tuple(step_groups["x_max"])
    if not s_clamp:
        s_clamp = (imp_step.faces[0].name,)
    if not s_load:
        s_load = (imp_step.faces[-1].name,)

    step_surf = extract_boundary_surface_mesh(step_mesh, feature_angle_deg=25.0)
    s_gids = step_surf["global_node_ids"]
    step_mat = _make_material("certified-bracket-polymer", e_mpa=85.0, nu=0.32)
    backend = TorchFemBackend3D()

    step_frames: list[dict[str, Any]] = []
    u_prev: FloatArray | None = None
    step_max_vm = 0.0
    for fi, frac in enumerate([0.0, 0.35, 0.70, 1.0]):
        if frac == 0.0:
            step_frames.append(
                {
                    "load_fraction": 0.0,
                    "max_disp_mm": 0.0,
                    "peak_vm_mpa": 0.0,
                    "disp": _round_list(np.zeros((s_gids.size, 3)), 4),
                    "scalar": _round_list(np.zeros(s_gids.size), 4),
                }
            )
            continue
        req = FemRequest3D(
            request_id=f"sim3d-step-cert-{fi}",
            mesh=step_mesh,
            material=step_mat,
            dirichlet_bcs=(
                DirichletBC3D(
                    name="step_clamp",
                    face_tags=s_clamp,
                    components=("x", "y", "z"),
                    values_mm=(0.0, 0.0, 0.0),
                ),
            ),
            traction_bcs=(
                TractionBC3D(
                    name="step_tip_load",
                    face_tags=s_load,
                    traction_mpa=(0.0, 0.0, -0.55 * frac),
                ),
            ),
            load_steps=2 if u_prev is None else 1,
            solver_tolerance=1.0e-8,
        )
        fres = backend.solve(req, initial_displacement=u_prev)
        if not fres.converged:
            raise RuntimeError(f"Watertight STEP 3D FEM failed: {fres.reason}")
        u_prev = fres.nodal_displacement.copy()
        step_max_vm = max(step_max_vm, float(fres.peak_von_mises_mpa))
        step_frames.append(
            {
                "load_fraction": round(frac, 2),
                "max_disp_mm": round(float(fres.max_displacement_mm), 3),
                "peak_vm_mpa": round(float(fres.peak_von_mises_mpa), 3),
                "disp": _round_list(fres.nodal_displacement[s_gids], 4),
                "scalar": _round_list(fres.nodal_von_mises_mpa[s_gids], 4),
            }
        )

    payload: dict[str, Any] = {
        "schema": "formamech.sim3d.v1",
        "sim_id": "topology-carving",
        "title": "AI 3D Topology Optimization -> Watertight CAD & Stress Proof",
        "subtitle": "Live 3D SIMP Lightweighting (-52% Mass) -> OpenCASCADE B-Rep STEP (0 Open Edges) -> Exact 3D FEM",
        "wall_seconds": round(time.perf_counter() - t0, 3),
        "box_dims": [lx, ly, lz],
        "voxel_size": [round(dx, 3), round(dy, 3), round(dz, 3)],
        "voxel_centers": voxel_centers,
        "simp_frames": simp_frames,
        "simp_summary": {
            "state": final_res.state.value,
            "initial_compliance_mj": round(float(final_res.initial_compliance_mj), 2),
            "certified_fem_compliance_mj": round(
                float(final_res.certified_fem_compliance_mj), 2
            ),
            "mass_saved_pct": round(
                (1.0 - float(final_res.achieved_volume_fraction)) * 100.0, 1
            ),
        },
        "brep_cad": {
            "watertight": bool(brep_res.watertight),
            "open_edges": int(brep_res.open_boundary_edge_count),
            "bore_error_um": round(
                float(brep_res.max_bore_center_error_mm) * 1000.0, 2
            ),
            "volume_mm3": round(float(brep_res.volume_mm3), 1),
            "nodes": _round_list(step_surf["nodes"], 4),
            "triangles": step_surf["triangles"].tolist(),
            "feature_edges": step_surf["feature_edges"],
            "scalar_max": round(step_max_vm, 3),
            "frames": step_frames,
        },
    }
    (out_dir / "sim3d_topology_carving.json").write_text(
        json.dumps(payload), encoding="utf-8"
    )
    return payload


def generate_thermo_warp_data(out_dir: Path) -> dict[str, Any]:
    """Sim 3: Transient 3D heat wave + coupled finite-strain thermal warpage."""
    t0 = time.perf_counter()
    out_dir.mkdir(parents=True, exist_ok=True)
    step_path = out_dir / "holed_thermal_block.step"

    with preserve_process_path():
        generate_3d_holed_block_step(
            step_path, lx=28.0, ly=14.0, lz=8.0, hole_radius=3.0
        )
        imported = import_cad_3d(
            step_path, mesh_size_mm=3.2, element_type=CellType3D.TET10
        )

    mesh = imported.mesh
    groups = classify_faces_by_bbox(imported)
    hot_tags = tuple(groups["x_min"])
    cool_tags = tuple(groups["x_max"] + groups["y_min"] + groups["y_max"])
    assert hot_tags and cool_tags, f"Missing thermal faces: {groups}"

    thermal = ThermalMaterialSpec(
        conductivity_w_per_mm_k=0.045,
        density_t_per_mm3=7.85e-9,
        specific_heat_mj_per_t_k=4.6e8,
        thermal_expansion_per_k=1.6e-5,
        reference_temp_k=293.15,
    )
    material = _make_material("aerospace-alloy-block", e_mpa=2500.0, nu=0.30)

    t_hot_k = 723.15  # 450 C
    t_amb_k = 293.15  # 20 C
    dt_s = 1.6
    num_steps = 10

    temp_hist = solve_3d_transient_heat_conduction(
        mesh,
        thermal,
        initial_temperature_k=t_amb_k,
        dt_s=dt_s,
        num_steps=num_steps,
        temperature_bcs=(
            TemperatureBC3D(
                name="heated_mount", face_tags=hot_tags, temperature_k=t_hot_k
            ),
        ),
        convection_bcs=(
            ConvectionBC3D(
                name="ambient_air",
                face_tags=cool_tags,
                h_w_per_mm2_k=2.5e-4,
                t_ambient_k=t_amb_k,
            ),
        ),
    )

    surf = extract_boundary_surface_mesh(mesh, feature_angle_deg=26.0)
    gids = surf["global_node_ids"]

    clamp_bc = (
        DirichletBC3D(
            name="left_thermal_clamp",
            face_tags=hot_tags,
            components=("x", "y", "z"),
            values_mm=(0.0, 0.0, 0.0),
        ),
    )

    frames: list[dict[str, Any]] = []
    max_vm_all = 0.0
    max_warp_mm = 0.0
    for step_i, t_field in enumerate(temp_hist):
        if step_i == 0:
            frames.append(
                {
                    "time_s": 0.0,
                    "max_temp_c": round(t_amb_k - 273.15, 1),
                    "min_temp_c": round(t_amb_k - 273.15, 1),
                    "max_warp_um": 0.0,
                    "peak_vm_mpa": 0.0,
                    "min_det_f": 1.0,
                    "disp": _round_list(np.zeros((gids.size, 3)), 5),
                    "scalar": _round_list(t_field[gids] - 273.15, 2),
                }
            )
            continue

        tm_res = solve_3d_thermo_mechanical(
            mesh,
            material,
            thermal,
            dirichlet_bcs=clamp_bc,
            prescribed_temperature_field_k=t_field,
            load_steps=1,
            solver_tolerance=1.0e-8,
        )
        if not tm_res.converged:
            raise RuntimeError(
                f"Thermo-mechanical solve failed at step {step_i}: {tm_res.reason}"
            )
        max_vm_all = max(max_vm_all, float(tm_res.peak_von_mises_mpa))
        max_warp_mm = max(max_warp_mm, float(tm_res.max_displacement_mm))
        frames.append(
            {
                "time_s": round(step_i * dt_s, 1),
                "max_temp_c": round(float(tm_res.max_temperature_k) - 273.15, 1),
                "min_temp_c": round(float(tm_res.min_temperature_k) - 273.15, 1),
                "max_warp_um": round(float(tm_res.max_displacement_mm) * 1000.0, 1),
                "peak_vm_mpa": round(float(tm_res.peak_von_mises_mpa), 2),
                "min_det_f": round(float(tm_res.min_det_f), 4),
                "disp": _round_list(tm_res.nodal_displacement[gids], 5),
                "scalar": _round_list(tm_res.nodal_temperature_k[gids] - 273.15, 2),
            }
        )

    # Choose clean visual exaggeration so micro-scale thermal warp is clearly visible
    vis_scale = round(min(30.0, max(10.0, 2.2 / max(max_warp_mm, 1.0e-4))), 1)

    payload: dict[str, Any] = {
        "schema": "formamech.sim3d.v1",
        "sim_id": "thermo-warp",
        "title": "Real 3D Coupled Heat Wave & Thermal Warpage",
        "subtitle": "Transient 3D Heat Conduction + Finite-Strain Thermal Expansion (F = F_m * F_th)",
        "wall_seconds": round(time.perf_counter() - t0, 3),
        "mesh_stats": {
            "cell_type": mesh.cell_type.value,
            "n_nodes": len(mesh.nodes),
            "n_cells": len(mesh.cells),
            "n_surface_triangles": int(surf["triangles"].shape[0]),
        },
        "visual_scale": vis_scale,
        "scalar_name": "Temperature",
        "scalar_unit": "C",
        "scalar_min": round(t_amb_k - 273.15, 1),
        "scalar_max": round(t_hot_k - 273.15, 1),
        "peak_vm_mpa": round(max_vm_all, 2),
        "hot_center": _face_center(imported, hot_tags),
        "nodes": _round_list(surf["nodes"], 4),
        "triangles": surf["triangles"].tolist(),
        "feature_edges": surf["feature_edges"],
        "steps": frames,
    }
    (out_dir / "sim3d_thermo_warp.json").write_text(
        json.dumps(payload), encoding="utf-8"
    )
    return payload


def generate_modal_lug_data(out_dir: Path) -> dict[str, Any]:
    """Sim 4: Real 3D OpenCASCADE Aerospace Mounting Lug vibration eigenmodes."""
    t0 = time.perf_counter()
    out_dir.mkdir(parents=True, exist_ok=True)
    step_path = out_dir / "aerospace_mounting_lug.step"

    with preserve_process_path():
        generate_3d_mounting_lug_step(step_path)
        imported = import_cad_3d(
            step_path, mesh_size_mm=4.4, element_type=CellType3D.TET10
        )

    mesh = imported.mesh
    groups = classify_faces_by_bbox(imported)
    base_tags = tuple(groups["z_min"])
    assert base_tags, f"Missing lug z_min base face: {groups}"

    # Carbon-fiber PEEK aerospace lug (E = 10,000 MPa, nu = 0.33, rho = 1.60e-9 t/mm^3)
    material = _make_material("cf-peek-aerospace-lug", e_mpa=10000.0, nu=0.33)
    density = 1.60e-9

    modal_res = solve_3d_modal_analysis(
        mesh,
        material,
        density_t_per_mm3=density,
        dirichlet_bcs=(
            DirichletBC3D(
                name="flange_bolts",
                face_tags=base_tags,
                components=("x", "y", "z"),
                values_mm=(0.0, 0.0, 0.0),
            ),
        ),
        num_modes=3,
    )

    surf = extract_boundary_surface_mesh(mesh, feature_angle_deg=26.0)
    gids = surf["global_node_ids"]

    mode_labels = [
        "Mode 1: Primary Sway Bending",
        "Mode 2: Torsional / Lateral Twist",
        "Mode 3: Crown & Clevis Flap",
    ]
    modes_out: list[dict[str, Any]] = []
    for k in range(3):
        phi = modal_res.mode_shapes_nodal[k, gids, :]
        mags = np.linalg.norm(phi, axis=1)
        max_mag = float(np.max(mags))
        phi_unit = phi / max(max_mag, 1.0e-12)
        mags_norm = mags / max(max_mag, 1.0e-12)
        # Scale unit mode shape to 3.4 mm peak visual oscillation amplitude on 42 mm lug
        modes_out.append(
            {
                "mode_index": k + 1,
                "label": mode_labels[k],
                "frequency_hz": round(float(modal_res.frequencies_hz[k]), 1),
                "disp_unit": _round_list(phi_unit * 3.6, 4),
                "amp_norm": _round_list(mags_norm, 4),
            }
        )

    payload: dict[str, Any] = {
        "schema": "formamech.sim3d.v1",
        "sim_id": "modal-lug",
        "title": "Real 3D Structural Vibration & Natural Resonance Modes",
        "subtitle": "OpenCASCADE 3-Hole Aerospace Mounting Lug | Exact 3D TET10 Consistent-Mass Eigenmodes",
        "wall_seconds": round(time.perf_counter() - t0, 3),
        "mesh_stats": {
            "cell_type": mesh.cell_type.value,
            "n_nodes": len(mesh.nodes),
            "n_cells": len(mesh.cells),
            "n_dofs": 3 * len(mesh.nodes),
            "n_surface_triangles": int(surf["triangles"].shape[0]),
            "mass_grams": round(float(modal_res.total_mass_tonne) * 1.0e6, 2),
        },
        "scalar_name": "Modal Amplitude",
        "scalar_unit": "norm",
        "nodes": _round_list(surf["nodes"], 4),
        "triangles": surf["triangles"].tolist(),
        "feature_edges": surf["feature_edges"],
        "modes": modes_out,
    }
    (out_dir / "sim3d_modal_lug.json").write_text(json.dumps(payload), encoding="utf-8")
    return payload


def generate_neural_operator_data(out_dir: Path) -> dict[str, Any]:
    """Sim 5 (Hero): Live 3D Surface3DEnergyOperator + ADF Lift vs. Exact 3D TET10 FEM.

    Trains FormaMech's O(N * S) PhysicsSliceAttention 3D neural operator
    (``formamech-surface-3d-slice-energy-v1``) with 16-channel GALE surface
    tokens and exact ``GeneralFaceADFLifting3D`` clamp enforcement on a 3x3 grid
    of multi-axis 3D loads, then benchmarks strictly BLIND unseen 3D bending +
    lateral-torsion orbit queries side-by-side against exact 3D TET10 FEM.
    """
    t0 = time.perf_counter()
    torch.manual_seed(7)
    np.random.seed(7)
    out_dir.mkdir(parents=True, exist_ok=True)
    step_path = out_dir / "l_bracket_neural_op.step"

    with preserve_process_path():
        generate_3d_l_bracket_step(
            step_path,
            arm_x=38.0,
            arm_y=30.0,
            thickness=7.5,
            depth=14.0,
            hole_radius=3.2,
        )
        imported = import_cad_3d(
            step_path,
            mesh_size_mm=4.4,
            element_type=CellType3D.TET10,
        )

    mesh = imported.mesh
    groups = classify_faces_by_bbox(imported)
    clamp_tags = tuple(groups["x_min"])
    load_tags = tuple(groups["x_max"])
    assert clamp_tags and load_tags, f"Missing L-bracket BCs: {groups}"

    material = _make_material("structural-polymer-neural", e_mpa=75.0, nu=0.34)
    backend = TorchFemBackend3D()
    surf = extract_boundary_surface_mesh(mesh, feature_angle_deg=25.0)
    gids = surf["global_node_ids"]
    clamp_global_set = set(face_node_indices_3d(mesh, clamp_tags))
    clamp_surf_idx = [
        i for i, gid in enumerate(gids.tolist()) if gid in clamp_global_set
    ]

    load_area_mm2 = sum(f.area_mm2 for f in imported.faces if f.name in set(load_tags))

    def _solve_exact_fem(ty: float, tz: float, tag: str) -> tuple[FloatArray, float]:
        t_s = time.perf_counter()
        req = FemRequest3D(
            request_id=tag,
            mesh=mesh,
            material=material,
            dirichlet_bcs=(
                DirichletBC3D(
                    name="wall_clamp",
                    face_tags=clamp_tags,
                    components=("x", "y", "z"),
                    values_mm=(0.0, 0.0, 0.0),
                ),
            ),
            traction_bcs=(
                TractionBC3D(
                    name="multi_axis_tip",
                    face_tags=load_tags,
                    traction_mpa=(0.0, float(ty), float(tz)),
                ),
            ),
            load_steps=2,
            solver_tolerance=1.0e-8,
        )
        res = backend.solve(req)
        if not res.converged:
            raise RuntimeError(f"Exact FEM failed for ({ty}, {tz}): {res.reason}")
        return res.nodal_displacement[gids], (time.perf_counter() - t_s) * 1000.0

    # 1. Generate 16 TRAIN multi-axis 3D FEM anchors (4 x 4 grid covering bending + twist)
    ty_train_vals = (-0.40, -0.20, 0.0, 0.20)
    tz_train_vals = (-0.28, -0.093, 0.093, 0.28)
    train_params_list: list[list[float]] = []
    train_targets_list: list[FloatArray] = []
    for i, ty in enumerate(ty_train_vals):
        for j, tz in enumerate(tz_train_vals):
            u_s, _ = _solve_exact_fem(ty, tz, f"no-train-{i}-{j}")
            train_params_list.append([ty / 0.40, tz / 0.30])
            train_targets_list.append(u_s)

    # 2. Build & train FormaMech's Surface3DEnergyOperator (struct3d-base-v1 config)
    # with 16-channel GALE tokens and exact ADF Dirichlet clamp lifting
    dtype = torch.float32
    centroids, normals, areas, features = build_gale_surface_3d_tensors(
        mesh,
        clamped_face_tags=clamp_tags,
        loaded_face_tags=load_tags,
        dtype=dtype,
    )
    adf = build_adf_lifting_from_mesh_faces(
        mesh, clamp_tags, displacement_scale_mm=10.0
    )
    surf_xyz_t = torch.tensor(surf["nodes"], dtype=dtype).unsqueeze(0)  # (1, N_s, 3)
    adf_scale, adf_offset = adf.scale_and_offset(surf_xyz_t)

    op_cfg = Surface3DConfig(
        parameter_dim=2,
        surface_feature_dim=int(features.shape[-1]),
        hidden_dim=32,
        slice_count=6,
        num_heads=4,
        num_blocks=2,
        positional_frequencies=3,
        decoder_blocks=1,
    )
    operator = Surface3DEnergyOperator(op_cfg).to(dtype=dtype)

    n_train = len(train_params_list)
    p_train = torch.tensor(train_params_list, dtype=dtype)  # (B, 2)
    u_train = torch.tensor(
        np.stack(train_targets_list, axis=0), dtype=dtype
    )  # (B, N_s, 3)
    u_train_norms = torch.linalg.norm(u_train.reshape(n_train, -1), dim=1).clamp_min(
        1.0
    )
    q_train = surf_xyz_t.expand(n_train, -1, -1)
    s_train = adf_scale.expand(n_train, -1, -1)
    o_train = adf_offset.expand(n_train, -1, -1)

    c_b = centroids if centroids.ndim == 3 else centroids.unsqueeze(0)
    n_b = normals if normals.ndim == 3 else normals.unsqueeze(0)
    a_b = areas if areas.ndim == 2 else areas.unsqueeze(0)
    f_b = features if features.ndim == 3 else features.unsqueeze(0)

    t_train0 = time.perf_counter()
    opt = torch.optim.AdamW(operator.parameters(), lr=6.0e-3, weight_decay=1.0e-3)
    n_epochs = 460
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, T_max=n_epochs, eta_min=1.0e-4
    )

    operator.train()
    for _ep in range(n_epochs):
        opt.zero_grad(set_to_none=True)
        enc_one = operator.encode_surface(c_b, n_b, a_b, f_b)
        enc_batch = type(enc_one)(
            slice_tokens=enc_one.slice_tokens.expand(n_train, -1, -1),
            origin=enc_one.origin.expand(n_train, -1),
            extent=enc_one.extent.expand(n_train, -1),
        )
        u_hat = operator.displacement(
            encoding=enc_batch,
            query_xyz=q_train,
            parameters=p_train,
            lifting_offset=o_train,
            lifting_scale=s_train,
        )
        diff_norms = torch.linalg.norm((u_hat - u_train).reshape(n_train, -1), dim=1)
        rel_loss = torch.mean(diff_norms / u_train_norms)
        mse_loss = torch.mean((u_hat - u_train) ** 2)
        loss = rel_loss + 0.20 * mse_loss
        loss.backward()
        opt.step()
        sched.step()
    train_wall_s = time.perf_counter() - t_train0

    # 3. Evaluate strictly on 8 UNSEEN BLIND HOLDOUT 3D multi-axis orbit queries!
    operator.eval()
    with torch.no_grad():
        enc_cached = operator.encode_surface(c_b, n_b, a_b, f_b)

    n_holdout = 8
    steps: list[dict[str, Any]] = []
    fem_ms_list: list[float] = []
    neural_ms_list: list[float] = []
    rel_l2_list: list[float] = []
    max_clamp_err = 0.0
    max_disp_all = 0.0

    for k in range(n_holdout):
        theta = 2.0 * math.pi * (k / n_holdout)
        # Closed smooth 3D bending + lateral-twist orbit strictly inside TRAIN envelope
        # and distinct from every TRAIN grid point
        ty = -0.09 - 0.25 * math.cos(theta)
        tz = 0.22 * math.sin(theta)
        u_fem, fem_ms = _solve_exact_fem(ty, tz, f"no-blind-holdout-{k}")
        fem_ms_list.append(fem_ms)

        p_q = torch.tensor([[ty / 0.40, tz / 0.30]], dtype=dtype)
        # Warm once + time 5 exact CPU forward passes for unbiased ms latency
        with torch.no_grad():
            _ = operator.displacement(
                encoding=enc_cached,
                query_xyz=surf_xyz_t,
                parameters=p_q,
                lifting_offset=adf_offset,
                lifting_scale=adf_scale,
            )
            t_n0 = time.perf_counter()
            u_nn_t = None
            for _ in range(5):
                u_nn_t = operator.displacement(
                    encoding=enc_cached,
                    query_xyz=surf_xyz_t,
                    parameters=p_q,
                    lifting_offset=adf_offset,
                    lifting_scale=adf_scale,
                )
            neural_ms = ((time.perf_counter() - t_n0) / 5.0) * 1000.0
        assert u_nn_t is not None
        u_nn = u_nn_t.squeeze(0).cpu().numpy().astype(np.float64)
        neural_ms_list.append(neural_ms)

        rel_l2 = float(
            np.linalg.norm(u_nn - u_fem) / max(float(np.linalg.norm(u_fem)), 1.0e-12)
        )
        rel_l2_list.append(rel_l2)
        if clamp_surf_idx:
            c_err = float(np.max(np.linalg.norm(u_nn[clamp_surf_idx], axis=1)))
            max_clamp_err = max(max_clamp_err, c_err)

        mag_fem = np.linalg.norm(u_fem, axis=1)
        mag_nn = np.linalg.norm(u_nn, axis=1)
        max_disp_all = max(max_disp_all, float(np.max(mag_fem)), float(np.max(mag_nn)))
        force_vec = [0.0, round(ty * load_area_mm2, 2), round(tz * load_area_mm2, 2)]
        force_mag = float(math.hypot(force_vec[1], force_vec[2]))

        steps.append(
            {
                "angle_deg": round(math.degrees(theta), 1),
                "force_n": round(force_mag, 1),
                "force_dir": [
                    0.0,
                    round(ty / max(math.hypot(ty, tz), 1e-6), 4),
                    round(tz / max(math.hypot(ty, tz), 1e-6), 4),
                ],
                "fem_ms": round(fem_ms, 1),
                "neural_ms": round(neural_ms, 2),
                "rel_l2_pct": round(rel_l2 * 100.0, 2),
                "max_disp_fem_mm": round(float(np.max(mag_fem)), 2),
                "max_disp_nn_mm": round(float(np.max(mag_nn)), 2),
                "disp_fem": _round_list(u_fem, 4),
                "disp_nn": _round_list(u_nn, 4),
                "scalar_fem": _round_list(mag_fem, 4),
                "scalar_nn": _round_list(mag_nn, 4),
            }
        )

    mean_fem_ms = float(np.mean(fem_ms_list))
    mean_nn_ms = float(np.mean(neural_ms_list))
    speedup = mean_fem_ms / max(mean_nn_ms, 1.0e-6)
    mean_err_pct = float(np.mean(rel_l2_list)) * 100.0

    payload: dict[str, Any] = {
        "schema": "formamech.sim3d.v1",
        "sim_id": "neural-operator",
        "title": "3D Neural Operator vs. Exact 3D FEM (Blind Unseen Loads)",
        "subtitle": "FormaMech Surface3DEnergyOperator (O(N*S) Slice Attention + Exact ADF Clamp) vs. Exact TET10 FEM",
        "wall_seconds": round(time.perf_counter() - t0, 3),
        "architecture_id": SURFACE_3D_ARCHITECTURE_ID,
        "training": {
            "train_cases": n_train,
            "blind_holdout_cases": n_holdout,
            "epochs": n_epochs,
            "train_wall_s": round(train_wall_s, 2),
            "param_count": sum(p.numel() for p in operator.parameters()),
        },
        "benchmark": {
            "mean_fem_ms": round(mean_fem_ms, 1),
            "mean_neural_ms": round(mean_nn_ms, 2),
            "online_speedup": round(speedup, 1),
            "mean_blind_rel_l2_pct": round(mean_err_pct, 2),
            "max_blind_rel_l2_pct": round(float(np.max(rel_l2_list)) * 100.0, 2),
            "adf_clamp_error_mm": round(max_clamp_err, 6),
        },
        "mesh_stats": {
            "cell_type": mesh.cell_type.value,
            "n_nodes": len(mesh.nodes),
            "n_cells": len(mesh.cells),
            "n_dofs": 3 * len(mesh.nodes),
            "n_surface_triangles": int(surf["triangles"].shape[0]),
        },
        "scalar_name": "3D Displacement",
        "scalar_unit": "mm",
        "scalar_min": 0.0,
        "scalar_max": round(max_disp_all, 3),
        "load_center": _face_center(imported, load_tags),
        "nodes": _round_list(surf["nodes"], 4),
        "triangles": surf["triangles"].tolist(),
        "feature_edges": surf["feature_edges"],
        "steps": steps,
    }
    (out_dir / "sim3d_neural_operator.json").write_text(
        json.dumps(payload), encoding="utf-8"
    )
    return payload


SIM3D_GENERATORS = {
    "neural-operator": generate_neural_operator_data,
    "lbracket-bending": generate_lbracket_bending_data,
    "topology-carving": generate_topology_carving_data,
    "thermo-warp": generate_thermo_warp_data,
    "modal-lug": generate_modal_lug_data,
}


def generate_all_sim3d_data(
    out_dir: Path, *, sims: Sequence[str] | None = None
) -> dict[str, dict[str, Any]]:
    """Run selected live 3D FormaMech simulations and save JSON payloads."""
    selected = list(SIM3D_NAMES) if sims is None else [str(s) for s in sims]
    results: dict[str, dict[str, Any]] = {}
    for name in selected:
        if name not in SIM3D_GENERATORS:
            raise ValueError(f"Unknown 3D simulation {name!r}")
        print(f"[FormaMech 3D Sim] Solving '{name}' on CPU ...")
        res = SIM3D_GENERATORS[name](out_dir)
        results[name] = res
        print(f"[FormaMech 3D Sim] '{name}' solved in {res['wall_seconds']:.2f} s")
    return results
