"""Lessons for a judge of designs, and the test of it, from FormaMech's own solvers.

A family is read from one part of it, with its supports, its load and its material. Every
other design of the family is held and loaded at the same holes. An elastic solve of a design
is a lesson (:func:`elastic_lesson`), and a phase-field solve that breaks it
(:func:`break_design`) says how far the judge can be trusted
(:meth:`piginot.serving.design_judge_3d.JudgeBand.of`).
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any, Final

import numpy as np
from numpy.typing import NDArray

from piginot.cad.skin_3d import Skin3D, round_face
from piginot.contracts.convergence import StopCause
from piginot.fem.backend_3d import DirichletBC3D, TractionBC3D
from piginot.geometry.filled_cells_3d import CellGrid
from piginot.geometry.mesh3d import CanonicalMesh3D
from piginot.serving.design_judge_3d import (
    BrittleLaw,
    BrokenDesign,
    DesignCells,
    DesignFamily,
    FamilyHole,
    FamilyLoad,
)
from piginot.training.design_judge_3d import DesignLesson, mean_in_balls

FloatArray = NDArray[np.float64]
IntArray = NDArray[np.int64]
Vector = tuple[float, float, float]

#: Radius of the ball over which the stress is averaged, over the length in which a crack
#: forms (E G / f^2). On jet engine brackets, 0.45 to 0.9 times that did about as well.
_BALL_TO_ZONE: Final = 0.6
#: A grid with more cells than this takes the operator too long.
_MOST_CELLS: Final = 400_000
#: Two walls are one hole when their axes are this close, as a share of the radius.
_SAME_AXIS: Final = 0.1


class NotBrokenError(RuntimeError):
    """The phase-field solver could not follow a design until it broke."""


def holes_of(
    skin: Skin3D, held: Mapping[str, IntArray], loaded: Mapping[str, IntArray]
) -> tuple[FamilyHole, ...]:
    """The holes at which a part is held and loaded.

    ``held`` and ``loaded``: the triangles of each face, by its name. A hole of which the
    wall is cut into faces is one hole.
    """
    found: list[FamilyHole] = []
    for faces, is_loaded in ((held, False), (loaded, True)):
        for name, triangles in faces.items():
            face = round_face(skin, np.asarray(triangles, dtype=np.int64))
            if face is None or not face.hole:
                raise ValueError(
                    f"the part is {'loaded' if is_loaded else 'held'} at {name}, which "
                    "is no round hole. The designs of a family are held and loaded at "
                    "round holes that all of them have at the same places"
                )
            assert face.axis is not None and face.middle_mm is not None
            assert face.radius_mm is not None
            hole = FamilyHole(
                name, face.axis, face.middle_mm, face.radius_mm, is_loaded
            )
            if not any(_one_hole(hole, other) for other in found):
                found.append(hole)
    return tuple(found)


def _one_hole(a: FamilyHole, b: FamilyHole) -> bool:
    off = np.linalg.norm(b.from_axis(np.asarray([a.through_mm])))
    along = abs(float(np.dot(a.axis, b.axis)))
    return (
        a.loaded == b.loaded
        and along > math.cos(math.radians(2.0))
        and float(off) < _SAME_AXIS * a.radius_mm
        and abs(a.radius_mm - b.radius_mm) < _SAME_AXIS * a.radius_mm
    )


def family_around(
    name: str,
    holes: Sequence[FamilyHole],
    force_n: Vector,
    law: BrittleLaw,
    corners_mm: FloatArray,
    *,
    intact_within_mm: float | None = None,
    cell_mm: float | None = None,
) -> DesignFamily:
    """The family of the designs that lie within ``corners_mm`` (any number of points).

    ``intact_within_mm``: how far around the holes no crack forms, because a bolt or a pin
    presses there. Default: the radius of the smallest hole. ``cell_mm``: of the grid that
    the operator reads. Default: the radius of the ball over which the stress is averaged,
    or as small as the size of the parts allows.
    """
    ball = _BALL_TO_ZONE * law.zone_mm
    low, high = corners_mm.min(axis=0), corners_mm.max(axis=0)
    least = float(np.prod(high - low) / _MOST_CELLS) ** (1.0 / 3.0)
    cell = max(ball, least) if cell_mm is None else cell_mm
    if cell < least:
        raise ValueError(
            f"cells of {cell:.3g} mm are too many for designs of this size: give at "
            f"least {least:.3g} mm"
        )
    # One empty cell around the designs, and an even number, as the operator folds them.
    corner = np.floor(low / cell - 1.0) * cell
    x, y, z = (2 * math.ceil(n / 2.0) for n in (high - corner) / cell + 1.0)
    return DesignFamily(
        name=name,
        grid=CellGrid(
            (float(corner[0]), float(corner[1]), float(corner[2])), (x, y, z), cell
        ),
        holes=tuple(holes),
        loads=(FamilyLoad("load", force_n),),
        law=law,
        ball_mm=max(ball, 0.5 * cell),
        intact_within_mm=(
            min(h.radius_mm for h in holes)
            if intact_within_mm is None
            else intact_within_mm
        ),
    )


def faces_at_holes(
    family: DesignFamily, mesh: CanonicalMesh3D
) -> dict[str, tuple[str, ...]]:
    """The faces of a mesh on the wall of each hole of its family."""
    skin = Skin3D.of_mesh(mesh)
    out: dict[str, tuple[str, ...]] = {}
    for hole in family.holes:
        wall = hole.wall(skin)
        out[hole.name] = tuple(
            name
            for name, triangles in mesh.semantic_face_tags.items()
            if len(triangles) and np.mean(np.isin(np.asarray(triangles), wall)) > 0.9
        )
        if not out[hole.name]:
            raise ValueError(
                f"the hole {hole.name} was not found as a face of the meshed part: use a "
                "smaller mesh_size_mm"
            )
    return out


def held_and_loaded(
    family: DesignFamily, mesh: CanonicalMesh3D
) -> tuple[tuple[DirichletBC3D, ...], tuple[TractionBC3D, ...]]:
    """Supports and loads of a design, with the load even over the walls that carry it."""
    faces, skin = faces_at_holes(family, mesh), Skin3D.of_mesh(mesh)
    held = tuple(f for h in family.holes if not h.loaded for f in faces[h.name])
    loaded = tuple(f for h in family.holes if h.loaded for f in faces[h.name])
    on = np.concatenate([np.asarray(mesh.semantic_face_tags[f]) for f in loaded])
    x, y, z = np.asarray(family.loads[0].force_n) / float(skin.areas[on].sum())
    return (
        (DirichletBC3D("held", held, ("x", "y", "z"), (0.0, 0.0, 0.0)),),
        (TractionBC3D("loaded", loaded, (float(x), float(y), float(z))),),
    )


def _iron(law: BrittleLaw) -> Any:
    from piginot.stateful.crack_models import BrittleMaterial

    return BrittleMaterial(
        law.youngs_modulus_mpa,
        law.poisson_ratio,
        law.toughness_n_per_mm,
        law.tensile_strength_mpa,
    )


def crack_length_mm(law: BrittleLaw) -> float:
    """The length over which the crack is smeared in every design that is broken.

    The longest with which the material still breaks at its strength, so that the mesh is as
    coarse as it may be, and the same for all of them.
    """
    longest = float(_iron(law).law(1.0).longest_length_scale_mm)
    return longest * (1.0 - 1.0e-9)


def elastic_lesson(
    family: DesignFamily, name: str, design: DesignCells, mesh: CanonicalMesh3D
) -> DesignLesson:
    """Solve a design under the load of its family, and average the stress in it."""
    from piginot.fem.interface_stiffness_3d import elastic_stress_3d
    from piginot.stateful.crack_mesh_3d import CrackSetup, curved_solution

    if len(family.loads) != 1:
        raise ValueError("a lesson is solved for the one load of its family")
    law = family.law
    supports, loads = held_and_loaded(family, mesh)
    setup = CrackSetup(
        _iron(law).law(crack_length_mm(law)), supports, loads, (), len(mesh.nodes)
    )
    moved, _ = curved_solution(mesh, setup)
    points, volumes, stress = elastic_stress_3d(
        mesh, moved, law.youngs_modulus_mpa, law.poisson_ratio
    )
    pressure = np.trace(stress, axis1=1, axis2=2) / 3.0
    shape = stress - pressure[:, None, None] * np.eye(3)
    size = np.sqrt(1.5 * np.sum(shape**2, axis=(1, 2)))
    signed = np.where(pressure < 0.0, -size, size) / law.tensile_strength_mpa
    places = family.grid.middles(design.cells)
    averaged = mean_in_balls(points, volumes, signed[:, None], places, family.ball_mm)
    return DesignLesson(name, design, averaged.T.astype(np.float32))


def break_design(
    family: DesignFamily,
    name: str,
    mesh: CanonicalMesh3D,
    *,
    max_nodes: int,
    starts_near_mm: Sequence[Sequence[float]] = (),
    stop_at: float = math.inf,
) -> BrokenDesign | None:
    """Break a design with the phase-field solver. ``None`` when the time ran out."""
    from piginot.stateful.crack_growth_3d import CrackGrowthConfig
    from piginot.stateful.part_fracture_3d import break_part

    supports, loads = held_and_loaded(family, mesh)
    history = break_part(
        mesh,
        _iron(family.law),
        dirichlet_bcs=supports,
        traction_bcs=loads,
        intact_faces=(*supports[0].face_tags, *loads[0].face_tags),
        intact_within_mm=family.intact_within_mm,
        length_scale_mm=crack_length_mm(family.law),
        max_nodes=max_nodes,
        # The breaking load is known a little after it.
        config=CrackGrowthConfig(follow_until=0.98, stop_at=stop_at),
        starts_near_mm=starts_near_mm,
    )
    found = history.findings
    if not found["highest_load_known"]:
        ended = history.result.convergence
        if ended.stopped_by is StopCause.TIME_LIMIT:
            return None
        raise NotBrokenError(ended.reason or "the solve ended before it broke")
    top = next(s for s in history.states if s.id == "highest_load")
    damage = np.asarray(top.fields.extra["nodal_damage"])
    x, y, z = np.asarray(history.mesh.nodes)[int(np.argmax(damage))]
    return BrokenDesign(
        name, float(found["highest_load_factor"]), (float(x), float(y), float(z))
    )


__all__ = (
    "NotBrokenError",
    "break_design",
    "crack_length_mm",
    "elastic_lesson",
    "faces_at_holes",
    "family_around",
    "held_and_loaded",
    "holes_of",
)
