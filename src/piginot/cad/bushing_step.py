"""STEP solid of a bushing's rubber body, with its kidney voids as the FEM mesh cut them.

The rubber is an annulus between the inner and outer sleeve radii over the length; each kidney
void is an annular sector through the full length. The voids are written as the design mesh
analysed them (whole elements: radially the middle third of the wall, angularly in 15 degree
steps), so the CAD and the FEM describe the same part. The sleeves are not part of the solid.

Uses the OpenCASCADE kernel of the optional ``formamech[cad-gpl]`` Gmsh binding, like the other
parametric STEP generators; without it the caller gets a :class:`~piginot.cad._errors.CadImportError`
with the install hint.
"""

from __future__ import annotations

import hashlib
import math
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from piginot.cad.importing_3d import _gmsh_module


def write_bushing_step(
    destination: Path | str,
    *,
    inner_radius_mm: float,
    outer_radius_mm: float,
    length_mm: float,
    voids: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Write the rubber body as ISO 10303-21 STEP; returns the path, hash and solid volume."""
    if not (0.0 < inner_radius_mm < outer_radius_mm and length_mm > 0.0):
        raise ValueError(
            "need 0 < inner_radius_mm < outer_radius_mm and a positive length"
        )
    dest = Path(destination).resolve()
    dest.parent.mkdir(parents=True, exist_ok=True)
    gmsh = _gmsh_module()
    gmsh.initialize([], readConfigFiles=False, interruptible=False)
    try:
        gmsh.option.setNumber("General.Terminal", 0)
        gmsh.model.add("formamech-bushing")
        occ = gmsh.model.occ
        outer = occ.addCylinder(0.0, 0.0, 0.0, 0.0, 0.0, length_mm, outer_radius_mm)
        bore = occ.addCylinder(
            0.0, 0.0, -1.0, 0.0, 0.0, length_mm + 2.0, inner_radius_mm
        )
        body, _ = occ.cut([(3, outer)], [(3, bore)])
        if voids:
            r_in = float(voids["inner_radius_mm"])
            r_out = float(voids["outer_radius_mm"])
            half = math.radians(float(voids["half_angle_deg"]))
            axis_angle = 0.5 * math.pi if str(voids.get("axis", "y")) == "y" else 0.0
            tools: list[tuple[int, int]] = []
            for centre in (axis_angle, axis_angle + math.pi):
                sector = occ.addCylinder(
                    0.0, 0.0, -1.0, 0.0, 0.0, length_mm + 2.0, r_out, angle=2.0 * half
                )
                core = occ.addCylinder(
                    0.0, 0.0, -1.0, 0.0, 0.0, length_mm + 2.0, r_in, angle=2.0 * half
                )
                ring, _ = occ.cut([(3, sector)], [(3, core)])
                occ.rotate(ring, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, centre - half)
                tools.extend(ring)
            body, _ = occ.cut(body, tools)
        occ.synchronize()
        solids = [tag for dim, tag in body if dim == 3]
        if len(solids) != 1:
            raise RuntimeError(
                f"the bushing body came out as {len(solids)} solids, not one"
            )
        volume = float(occ.getMass(3, solids[0]))
        gmsh.write(str(dest))
    finally:
        gmsh.finalize()
    return {
        "path": str(dest),
        "sha256": hashlib.sha256(dest.read_bytes()).hexdigest(),
        "volume_mm3": volume,
    }


__all__ = ("write_bushing_step",)
