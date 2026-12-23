"""Mesh study of the contact on a part against Hertz: a rigid ball, and a second part.

Presses a rigid ball into a block, and a dome into a block of the same material, to three
depths on three meshes each, the way ``fem.solve_sdf_contact_3d`` does it, and writes the
forces, areas and largest pressures beside Hertz's. Takes about ten minutes on four CPU
cores.

    python scripts/verify_part_contact.py --out docs/assets/validation/part_contact_check.json
"""

from __future__ import annotations

import argparse
import json
import math
from collections.abc import Mapping
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np

from piginot.certify.part_check import neo_hookean_material_spec
from piginot.fem.backend_3d import DirichletBC3D
from piginot.fem.tool_contact_3d import RigidTool3D, ToolContact3D, ToolShape
from piginot.geometry.mesh3d import (
    CanonicalMesh3D,
    elevate_to_tet10,
    make_brick_tet4_mesh,
    make_brick_tet10_mesh,
)
from piginot.geometry.round_faces_3d import with_round_faces
from piginot.stateful.constitutive import StatelessHyperelasticModel
from piginot.stateful.load_history_3d import LoadHistoryConfig
from piginot.stateful.part_histories_3d import PartHistory
from piginot.stateful.pressing_3d import (
    PressedBody,
    aimed_at,
    bring_together,
    expected_contact,
    press_parts,
    press_tool,
    refined_for_tool,
)

E_MPA, NU = 1000.0, 0.3
DOWN = (0.0, 0.0, -1.0)
#: Elements across the width of the contact. The capability takes four by itself.
ACROSS = (2, 4, 6)
BALL_RADIUS_MM, BALL_DEPTHS_MM = 20.0, (0.05, 0.1, 0.2)
DOME_RADIUS_MM, DOME_DEPTHS_MM = 60.0, (0.02, 0.05, 0.1)
MAX_NODES = 40_000


def _clamped(tag: str) -> tuple[DirichletBC3D, ...]:
    return (DirichletBC3D("held", (tag,), ("x", "y", "z"), (0.0, 0.0, 0.0)),)


def _beside_hertz(
    pressed: PartHistory, radius_mm: float, modulus_mpa: float, across: int
) -> dict[str, Any]:
    """``modulus_mpa``: the contact modulus of the two bodies together."""
    if not pressed.converged:
        raise RuntimeError(pressed.result.convergence.reason)
    found: Mapping[str, Any] = pressed.findings
    depth, force = found["tool_travel_mm"], found["tool_force_n"]
    hertz = 4.0 / 3.0 * modulus_mpa * math.sqrt(radius_mm) * depth**1.5
    area = math.pi * radius_mm * depth
    peak = 1.5 * hertz / area
    row = {
        "depth_mm": depth,
        "elements_across": across,
        "nodes": len(pressed.mesh.nodes),
        "force_n": force,
        "hertz_force_n": hertz,
        "force_ratio": force / hertz,
        "area_ratio": found["contact_area_mm2"] / area,
        "peak_pressure_ratio": found["peak_contact_pressure_mpa"] / peak,
    }
    print(
        f"  {depth:.2f} mm, {across} elements across, {row['nodes']:>6} nodes: "
        f"force {row['force_ratio']:.3f}, area {row['area_ratio']:.3f}, "
        f"largest pressure {row['peak_pressure_ratio']:.3f} of Hertz"
    )
    return row


def _ball(depth_mm: float, across: int) -> dict[str, Any]:
    block = make_brick_tet10_mesh(60.0, 60.0, 60.0, 6, 6, 6)
    tool = RigidTool3D(
        ToolShape.BALL, (29.3, 31.1, 60.0), DOWN, radius_mm=BALL_RADIUS_MM
    )
    free = [t for t in block.semantic_face_tags if t != "z_min"]
    probe = ToolContact3D(block, tool, free, stiffness_mpa=E_MPA)
    pressed = press_tool(
        refined_for_tool(
            block,
            probe,
            expected_contact(probe, E_MPA, depth_mm=depth_mm),
            size_mm=2.0 * math.sqrt(BALL_RADIUS_MM * depth_mm) / across,
            max_nodes=MAX_NODES,
        ),
        StatelessHyperelasticModel(neo_hookean_material_spec(E_MPA, NU)),
        tool,
        dirichlet_bcs=_clamped("z_min"),
        contact_faces=free,
        stiffness_mpa=E_MPA,
        depth_mm=depth_mm,
        load_steps=1,
        lift_off=False,
        config=LoadHistoryConfig(relative_tolerance=1.0e-4),
    )
    return _beside_hertz(pressed, BALL_RADIUS_MM, E_MPA / (1.0 - NU**2), across)


def _dome() -> CanonicalMesh3D:
    """30 mm wide and high, with a round top, on flat facets first as from a CAD file."""
    flat = make_brick_tet4_mesh(30.0, 30.0, 30.0, 6, 6, 2)
    p = np.asarray(flat.nodes, dtype=np.float64)
    beside = np.sum((p[:, :2] - 15.0) ** 2, axis=1)
    drop = DOME_RADIUS_MM - np.sqrt(DOME_RADIUS_MM**2 - beside)
    p[:, 2] *= 1.0 - drop / 30.0
    return with_round_faces(
        elevate_to_tet10(replace(flat, nodes=tuple(map(tuple, p.tolist()))))
    )


def _body(mesh: CanonicalMesh3D) -> PressedBody:
    spec = neo_hookean_material_spec(E_MPA, NU)
    law = StatelessHyperelasticModel(spec)
    return PressedBody(mesh, spec, law, ("z_min",), _clamped("z_min"), E_MPA)


def _two_parts(depth_mm: float, across: int) -> dict[str, Any]:
    top, _ = aimed_at(_dome(), ["z_min"], (19.0, 21.0, 80.0), DOWN)
    pair = bring_together(
        _body(make_brick_tet10_mesh(40.0, 40.0, 40.0, 4, 4, 4)),
        _body(top),
        DOWN,
        depth_mm=depth_mm,
        size_mm=2.0 * math.sqrt(DOME_RADIUS_MM * depth_mm) / across,
        max_nodes=MAX_NODES,
    )
    pressed = press_parts(
        pair,
        depth_mm=depth_mm,
        load_steps=1,
        lift_off=False,
        config=LoadHistoryConfig(relative_tolerance=1.0e-4),
    )
    return _beside_hertz(pressed, DOME_RADIUS_MM, E_MPA / (2.0 * (1.0 - NU**2)), across)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("--out", type=Path, required=True, help="JSON file to write")
    args = parser.parse_args(argv)
    print("Rigid ball on a block")
    ball = [_ball(d, n) for d in BALL_DEPTHS_MM for n in ACROSS]
    print("Dome on a block, both of the same material")
    dome = [_two_parts(d, n) for d in DOME_DEPTHS_MM for n in ACROSS]
    document = {
        "youngs_modulus_mpa": E_MPA,
        "poisson_ratio": NU,
        "ball_radius_mm": BALL_RADIUS_MM,
        "dome_radius_mm": DOME_RADIUS_MM,
        "rigid_ball_on_block": ball,
        "dome_on_block": dome,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(
        json.dumps(document, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
