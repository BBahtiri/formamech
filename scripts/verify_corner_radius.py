"""How well the radius that the part check names for a sharp inner corner fits.

Two walls of 6 mm meet at an angle, one is held at its end and the other is loaded at its
end. The bracket is solved with a sharp inner corner on four meshes, and with radii of 0.25
to 2 mm on elements of a half and a quarter of the radius. For the stress of each radius the
sharp corner is then asked which radius it needs (:mod:`piginot.certify.sharp_corners`).
About ten minutes on four cores; ``--only`` runs one angle.

    python -m scripts.verify_corner_radius --out docs/assets/validation/corner_radius_check.json
"""

from __future__ import annotations

import argparse
import json
import math
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from piginot.cad.importing_3d import import_cad_3d
from piginot.certify.part_check import face_areas_mm2, neo_hookean_material_spec
from piginot.certify.sharp_corners import corner_exponent, radius_needed_mm
from piginot.fem.backend_3d import (
    DirichletBC3D,
    FemRequest3D,
    TorchFemBackend3D,
    TractionBC3D,
)
from piginot.geometry.refinement_3d import longest_edges

FloatArray = NDArray[np.float64]

WALL_MM, ARM_MM, WIDTH_MM = 6.0, 30.0, 8.0
SIZES_MM = (1.0, 0.5, 0.25, 0.12)
RADII_MM = (0.25, 0.5, 1.0, 2.0)
#: Angle that the material fills at the corner, and the force on the loaded end (N).
CASES: tuple[tuple[float, tuple[float, float]], ...] = (
    (210.0, (0.0, -100.0)),
    (225.0, (0.0, -100.0)),
    (240.0, (50.0, 80.0)),
    (270.0, (0.0, -100.0)),
    (300.0, (0.0, -100.0)),
)


def arms(angle_deg: float) -> tuple[FloatArray, FloatArray]:
    """Directions in the x-z plane in which the two walls run from the corner."""
    between = math.radians(360.0 - angle_deg)
    return np.array([0.0, 1.0]), np.array([math.sin(between), math.cos(between)])


def bracket_step(path: Path, angle_deg: float, radius_mm: float) -> None:
    """The bracket, with its inner corner on the y axis."""
    import gmsh

    up, out = arms(angle_deg)
    into_up, into_out = np.array([-1.0, 0.0]), np.array([out[1], -out[0]])
    way = np.linalg.solve(
        np.array([up, -out]).T, WALL_MM * into_out - WALL_MM * into_up
    )
    outline = [
        up * ARM_MM,
        up * ARM_MM + into_up * WALL_MM,
        WALL_MM * into_up + way[0] * up,
        out * ARM_MM + into_out * WALL_MM,
        out * ARM_MM,
    ]
    gmsh.initialize(interruptible=False)
    try:
        gmsh.option.setNumber("General.Terminal", 0)
        occ = gmsh.model.occ

        def point(at: FloatArray) -> int:
            return int(occ.addPoint(float(at[0]), 0.0, float(at[1])))

        ends = [point(p) for p in outline]
        lines = [occ.addLine(a, b) for a, b in zip(ends, ends[1:], strict=False)]
        if radius_mm == 0.0:
            corner = point(np.zeros(2))
            lines += [occ.addLine(ends[-1], corner), occ.addLine(corner, ends[0])]
        else:
            half = math.radians(360.0 - angle_deg) / 2.0
            along = radius_mm / math.tan(half)
            middle = (up + out) / np.linalg.norm(up + out) * radius_mm / math.sin(half)
            a, b, centre = point(out * along), point(up * along), point(middle)
            lines += [
                occ.addLine(ends[-1], a),
                occ.addCircleArc(a, centre, b),
                occ.addLine(b, ends[0]),
            ]
        side = occ.addPlaneSurface([occ.addCurveLoop(lines)])
        occ.extrude([(2, side)], 0.0, WIDTH_MM, 0.0)
        occ.synchronize()
        gmsh.write(str(path))
    finally:
        gmsh.finalize()


def corner_stress(
    path: Path,
    angle_deg: float,
    force_n: tuple[float, float],
    size_mm: float,
    reach_mm: float,
) -> tuple[float, float, int]:
    """Highest stress near the corner, the element size there, and the nodes of the mesh."""
    up, out = arms(angle_deg)
    count = 1 + int(WIDTH_MM / max(2.0 * size_mm, 0.5))
    mesh = import_cad_3d(
        path,
        mesh_size_mm=3.0,
        second_order_linear=False,
        finer_at=[
            (0.0, float(y), 0.0, size_mm) for y in np.linspace(0, WIDTH_MM, count)
        ],
    ).mesh
    nodes = np.asarray(mesh.nodes)
    triangles = np.asarray(mesh.surface_triangles)

    def end_of(arm: FloatArray) -> str:
        return next(
            name
            for name, ids in mesh.semantic_face_tags.items()
            if np.allclose(nodes[triangles[list(ids)]][:, :, [0, 2]] @ arm, ARM_MM)
        )

    held, loaded = end_of(up), end_of(out)
    area = face_areas_mm2(mesh)[loaded]
    result = TorchFemBackend3D().solve(
        FemRequest3D(
            request_id="corner-radius",
            mesh=mesh,
            material=neo_hookean_material_spec(210_000.0, 0.3),
            dirichlet_bcs=(
                DirichletBC3D("held", (held,), ("x", "y", "z"), (0.0,) * 3),
            ),
            traction_bcs=(
                TractionBC3D(
                    "load", (loaded,), (force_n[0] / area, 0.0, force_n[1] / area)
                ),
            ),
            load_steps=1,
            solver_tolerance=2.1e-7,
        )
    )
    assert result.converged and result.element_peak_von_mises_mpa is not None
    centres, sizes = longest_edges(mesh)
    points = np.concatenate((nodes, centres))
    stress = np.concatenate(
        (result.nodal_von_mises_mpa, result.element_peak_von_mises_mpa)
    )
    near = np.hypot(points[:, 0], points[:, 2]) < reach_mm
    at = points[int(np.argmax(np.where(near, stress, -np.inf)))]
    around = np.argsort(np.linalg.norm(centres - at, axis=1))[:6]
    return float(stress[near].max()), float(np.median(sizes[around])), len(nodes)


def check(
    angle_deg: float, force_n: tuple[float, float], folder: Path
) -> dict[str, Any]:
    step = folder / f"{angle_deg:g}.step"
    bracket_step(step, angle_deg, 0.0)
    sharp = [corner_stress(step, angle_deg, force_n, size, 1.5) for size in SIZES_MM]
    rows = []
    for radius in RADII_MM:
        bracket_step(step, angle_deg, radius)
        coarse, last = (
            corner_stress(step, angle_deg, force_n, radius / k, 3.0 * radius + 1.0)[0]
            for k in (2.0, 4.0)
        )
        named = [
            radius_needed_mm(
                angle_deg=angle_deg,
                stress_mpa=stress,
                element_size_mm=size,
                allowed_mpa=last,
            )
            for stress, size, _ in sharp
        ]
        rows.append(
            {
                "radius_mm": radius,
                "stress_mpa": last,
                "changed_on_last_mesh": last / coarse - 1.0,
                "named_radius_mm": named,
            }
        )
    return {
        "angle_deg": angle_deg,
        "force_n": force_n,
        "exponent": corner_exponent(angle_deg),
        "sharp": [
            {"stress_mpa": stress, "element_size_mm": size, "nodes": nodes}
            for stress, size, nodes in sharp
        ],
        "with_radius": rows,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--only", type=float, choices=[angle for angle, _ in CASES])
    args = parser.parse_args()
    found = []
    with tempfile.TemporaryDirectory() as folder:
        for angle, force in CASES:
            if args.only in (None, angle):
                found.append(check(angle, force, Path(folder)))
                print(json.dumps(found[-1], indent=2), flush=True)
    shares = [
        named / row["radius_mm"]
        for case in found
        for row in case["with_radius"]
        for named in row["named_radius_mm"]
    ]
    summary = {
        "named_over_real_radius": {
            "lowest": min(shares),
            "median": float(np.median(shares)),
            "highest": max(shares),
            "compared": len(shares),
        }
    }
    print(json.dumps(summary, indent=2))
    if args.out is not None:
        text = json.dumps({**summary, "cases": found}, indent=2)
        args.out.write_text(text + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
