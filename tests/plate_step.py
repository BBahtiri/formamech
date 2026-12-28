"""A plate with a bore at one end and two holes at the other, as a STEP file."""

from __future__ import annotations

from pathlib import Path

LENGTH, WIDTH, THICKNESS = 120.0, 60.0, 8.0
#: Middle and radius of the bore and of the two screw holes.
HOLES = ((105.0, 30.0, 8.0), (12.0, 12.0, 4.0), (12.0, 48.0, 4.0))


def write_plate(path: Path) -> Path:
    import gmsh  # type: ignore[import-untyped]

    gmsh.initialize([], readConfigFiles=False, interruptible=False)
    try:
        gmsh.option.setNumber("General.Terminal", 0)
        gmsh.model.add("plate")
        occ = gmsh.model.occ
        plate = occ.addBox(0, 0, 0, LENGTH, WIDTH, THICKNESS)
        holes = [
            (3, occ.addCylinder(x, y, -1, 0, 0, THICKNESS + 2, r)) for x, y, r in HOLES
        ]
        occ.cut([(3, plate)], holes)
        occ.synchronize()
        path.parent.mkdir(parents=True, exist_ok=True)
        gmsh.write(str(path))
    finally:
        gmsh.finalize()
    return path
