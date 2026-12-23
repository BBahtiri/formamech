"""What happens to a part when a tool, or another part, is pressed into it.

A rigid tool or a second part that deforms as well is pressed in to a depth or to a force
and lifted again. The mesh is made finer where they touch before that, from an estimate of
the contact. The answers: the force, the size and pressure of the contact, and the dent
that stays.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from functools import partial
from typing import NamedTuple

import numpy as np
from numpy.typing import NDArray
from scipy.spatial import cKDTree  # type: ignore[import-untyped]

from piginot.contracts import MaterialSpec
from piginot.fem.backend_3d import DirichletBC3D
from piginot.fem.part_contact_3d import Approach, PartContact3D, parts_overlap
from piginot.fem.surface_facets_3d import SurfaceFacets3D
from piginot.fem.tool_contact_3d import RigidTool3D, ToolContact3D, ToolShape
from piginot.geometry.assembly_3d import merge_3d_parts
from piginot.geometry.mesh3d import CanonicalMesh3D
from piginot.geometry.refinement_3d import longest_edges, refine_tetrahedra
from piginot.stateful.constitutive import ConstitutiveModel
from piginot.stateful.law_assembly_3d import LawOfElements
from piginot.stateful.load_history_3d import LoadHistory3D, LoadHistoryConfig
from piginot.stateful.part_histories_3d import (
    Leg,
    PartHistory,
    PartState,
    play,
    stopped_at,
)

FloatArray = NDArray[np.float64]


def _press_to_force(
    history: LoadHistory3D,
    force_n: float,
    *,
    first_travel_mm: float,
    steps: int,
    tolerance: float = 1.0e-2,
    max_tries: int = 12,
) -> bool:
    """Move the tool on until it presses with ``force_n``.

    The steps on the way are for the curve, so their forces are not met exactly. Only a step
    that goes past the last one is taken back.
    """
    most = force_n * (1.0 + tolerance)
    for k in range(1, steps + 1):
        target = force_n * k / steps
        enough = target - (tolerance if k == steps else 0.35 / steps) * force_n
        history.count_by(k, lambda point: steps * point.tool_force_n / force_n)
        too_far: tuple[float, float] | None = None
        for attempt in range(max_tries + 1):
            here = history.points[-1]
            travel, force = here.tool_travel_mm, here.tool_force_n
            if force >= enough:
                break
            if too_far is not None:
                share = (target - force) / (too_far[1] - force)
                move = min(max(share, 0.05), 0.95) * (too_far[0] - travel)
            elif force > 0.0:
                move = travel * min(
                    (target / force) ** (1.0 / _rise(history)) - 1.0, 2.0
                )
            else:
                move = max(first_travel_mm * k / steps, 2.0 * travel)
            start = history.snapshot()
            if not history.advance(here.time_s + 1.0, 0.0, travel + move):
                return False
            if history.tool_force_n > most and attempt < max_tries:
                too_far = (travel + move, history.tool_force_n)
                history.go_back(start)
    history.count_by(steps, None)
    return True


def _rise(history: LoadHistory3D) -> float:
    """Power of the travel that the force has been growing with, from the last points.

    1.5 for a ball, 1 for a flat tool, less for a part that gives way more and more.
    """
    last, before = history.points[-1], history.points[-2]
    if not before.tool_force_n > 0.0:
        return 1.5
    power = math.log(last.tool_force_n / before.tool_force_n) / math.log(
        last.tool_travel_mm / before.tool_travel_mm
    )
    return min(max(power, 0.5), 3.0)


class ExpectedContact(NamedTuple):
    """About how a tool will press, before anything is solved."""

    depth_mm: float
    half_width_mm: float
    #: Mean pressure. ``None`` where only the depth is known, and for a plate.
    pressure_mpa: float | None = None


def _from_force(
    contact: ToolContact3D,
    stiffness_mpa: float,
    force_n: float,
    *,
    yield_stress_mpa: float | None,
) -> ExpectedContact:
    return expected_contact(
        contact, stiffness_mpa, force_n=force_n, yield_stress_mpa=yield_stress_mpa
    )


def expected_contact(
    contact: ToolContact3D,
    stiffness_mpa: float,
    *,
    force_n: float | None = None,
    depth_mm: float | None = None,
    yield_stress_mpa: float | None = None,
) -> ExpectedContact:
    """Depth and half width of the contact under a force or at a depth.

    From Hertz for an elastic part, and from a mean pressure of three times the yield
    stress (Tabor's rule for the hardness of a metal) where the metal flows. Close enough
    to choose element sizes and the first step.
    """
    tool = contact.tool
    radius = tool.radius_mm
    if tool.shape in (ToolShape.ROUND_PUNCH, ToolShape.BLOCK, ToolShape.PLATE):
        half = {
            ToolShape.ROUND_PUNCH: 0.5 * radius,
            ToolShape.BLOCK: 0.25 * min(tool.size_mm),
        }.get(tool.shape, contact.extent_mm)
        width = {
            ToolShape.ROUND_PUNCH: 2.0 * radius,
            ToolShape.BLOCK: 2.0 * math.sqrt(math.prod(tool.size_mm)),
        }.get(tool.shape, contact.extent_mm)
        if depth_mm is not None:
            return ExpectedContact(depth_mm, half)
        force = _positive(force_n)
        end = {
            ToolShape.ROUND_PUNCH: math.pi * radius**2,
            ToolShape.BLOCK: math.prod(tool.size_mm),
        }.get(tool.shape)
        return ExpectedContact(
            force / (width * stiffness_mpa), half, None if end is None else force / end
        )
    if tool.shape is ToolShape.BALL:
        if depth_mm is not None:
            return ExpectedContact(depth_mm, math.sqrt(radius * min(depth_mm, radius)))
        force = _positive(force_n)
        half = (0.75 * force * radius / stiffness_mpa) ** (1.0 / 3.0)
        depth = half**2 / radius
        if yield_stress_mpa is not None:
            flowing = math.sqrt(force / (3.0 * math.pi * yield_stress_mpa))
            if flowing > half:
                half, depth = flowing, max(depth, flowing**2 / (2.0 * radius))
        half = min(half, radius)
        # On an edge the contact has another shape, and these are only a first guess.
        mean = None if contact.on_edge else force / (math.pi * half**2)
        return ExpectedContact(depth, half, mean)
    # A roller. The part gives way by several times the depth of its imprint.
    share = 6.0
    if depth_mm is not None:
        half = math.sqrt(2.0 * radius * min(depth_mm, radius) / share)
        return ExpectedContact(depth_mm, half)
    line_load = _positive(force_n) / contact.length_along_axis_mm
    half = math.sqrt(4.0 * line_load * radius / (math.pi * stiffness_mpa))
    if yield_stress_mpa is not None:
        half = max(half, line_load / (6.0 * yield_stress_mpa))
    half = min(half, radius)
    return ExpectedContact(
        share * half**2 / (2.0 * radius), half, line_load / (2.0 * half)
    )


def _positive(force_n: float | None) -> float:
    if force_n is None or not (math.isfinite(force_n) and force_n > 0.0):
        raise ValueError("give depth_mm, or a force_n that is finite and positive")
    return force_n


#: Elements from the middle of the contact to its edge. Two are within 4% of Hertz in the
#: force, three within 3% (docs/contact-hertz-check.md).
ELEMENTS_TO_CONTACT_EDGE = 2.0


def refined_for_tool(
    mesh: CanonicalMesh3D,
    contact: ToolContact3D,
    expected: ExpectedContact,
    *,
    size_mm: float | None = None,
    max_nodes: int = 12_000,
) -> CanonicalMesh3D:
    """The mesh with elements under the tool that are small beside the contact.

    ``contact`` is the tool on ``mesh``. ``size_mm``: longest edge there. Default: from the
    width of the contact. Where that would take more than ``max_nodes`` nodes, the elements
    get a little larger.
    """
    if size_mm is None:
        if contact.tool.shape is ToolShape.PLATE:
            return mesh
        size_mm = expected.half_width_mm / ELEMENTS_TO_CONTACT_EDGE
    elif not (math.isfinite(size_mm) and size_mm > 0.0):
        raise ValueError("size_mm must be finite and positive")

    def wanted(points: FloatArray, small: float) -> FloatArray:
        return small + contact.beside_contact_mm(
            points, expected.depth_mm, expected.half_width_mm
        )

    small = size_mm
    while small < contact.extent_mm:
        refined = refine_tetrahedra(
            mesh, partial(wanted, small=small), max_nodes=max_nodes
        )
        centers, lengths = longest_edges(refined)
        if np.all(lengths <= wanted(centers, small)):
            return refined
        small *= 1.25
    return mesh


def _goal(depth_mm: float | None, force_n: float | None) -> None:
    if (depth_mm is None) == (force_n is None):
        raise ValueError("give either depth_mm or force_n")
    goal = depth_mm if force_n is None else force_n
    assert goal is not None
    if not (math.isfinite(goal) and goal > 0.0):
        raise ValueError("depth_mm or force_n must be finite and positive")


def _press(
    history: LoadHistory3D,
    mesh: CanonicalMesh3D,
    *,
    depth_mm: float | None,
    force_n: float | None,
    estimate: Callable[[float], ExpectedContact],
    shape: str,
    load_steps: int,
    lift_steps: int,
    bodies: Mapping[str, tuple[slice, slice]],
) -> PartHistory:
    """Press to a depth or a force, lift, and read the answers.

    ``estimate`` gives the contact for a force. ``shape``: "all" of a face, "flat",
    "curved", whose contact has a size of its own, or "edge" where an edge is pressed.
    ``bodies``: the nodes and elements of each part, by what the names of its answers begin
    with.
    """
    who = "Tool" if len(bodies) == 1 else "Other part"
    pressed = ("pressed", f"{who} pressed in")
    states: list[PartState] = []
    if force_n is None:
        assert depth_mm is not None
        leg = Leg(1.0, 0.0, depth_mm, steps=load_steps, state=pressed)
        done = play(history, (leg,), states)
    else:
        done = _press_to_force(
            history,
            force_n,
            first_travel_mm=estimate(force_n).depth_mm,
            steps=load_steps,
        )
        states.append(
            PartState(*pressed, history.fields()) if done else stopped_at(history)
        )
    deepest = history.points[-1]
    across = history.elements_across_contact
    stress = {
        f"{name}peak_von_mises_mpa": history.peak_von_mises_mpa(cells)
        for name, (_, cells) in bodies.items()
    }
    if done and lift_steps:
        away = Leg(
            deepest.time_s + 1.0, steps=lift_steps, state=("lifted", f"{who} lifted")
        )
        done = play(history, (away,), states)
    if done:
        history.end_here()
    area = deepest.contact_area_mm2
    warnings: list[str] = []
    pressed_in = deepest.tool_force_n > 0.0
    # A contact inside one or two elements has their size, not its own.
    resolved = pressed_in and shape != "edge" and (shape != "curved" or across >= 1.5)
    by_formula = estimate(deepest.tool_force_n) if pressed_in else None
    if pressed_in and shape == "edge":
        warnings.append(
            "The tool rests on an edge of the part. The model has it perfectly sharp, so "
            "the pressure, the stress and the yielding there depend on the element size "
            "alone. The force and the movement of the part hold. To press on a face, aim "
            "the tool away from edges and holes."
        )
    elif by_formula is not None and not resolved:
        finer = by_formula.half_width_mm / ELEMENTS_TO_CONTACT_EDGE
        warnings.append(
            "The contact is narrower than the elements below it, so this solve does not "
            "tell its size and pressure, nor whether the metal below it yields. The force "
            "and the movement of the part hold. A contact_mesh_size_mm of about "
            f"{finer:.2g} would show the contact."
        )
    elif pressed_in and across < 3.0 and shape != "all":
        warnings.append(
            f"The contact is only about {across:.1f} elements wide, so its pressure and "
            "the stress below it are rough. A smaller contact_mesh_size_mm helps."
        )
    dents: dict[str, float | None] = dict.fromkeys(f"{name}dent_mm" for name in bodies)
    if done and lift_steps and resolved:
        left = np.linalg.norm(states[-1].fields.displacement_mm, axis=1)
        dents = {f"{n}dent_mm": float(np.max(left[k])) for n, (k, _) in bodies.items()}
    return PartHistory(
        result=history.result(),
        mesh=mesh,
        states=tuple(states),
        findings={
            "tool_force_n": deepest.tool_force_n,
            "tool_travel_mm": deepest.tool_travel_mm,
            "contact_resolved": resolved,
            "contact_area_mm2": area if resolved else None,
            "mean_contact_pressure_mpa": (
                deepest.tool_force_n / area if resolved else None
            ),
            "peak_contact_pressure_mpa": (
                deepest.peak_contact_pressure_mpa if resolved else None
            ),
            "estimated_contact_pressure_mpa": (
                None if by_formula is None else by_formula.pressure_mpa
            ),
            **stress,
            **{
                f"{name}largest_plastic_strain": (
                    history.peak_state(cells).get("plastic_strain", 0.0)
                    if resolved
                    else None
                )
                for name, (_, cells) in bodies.items()
            },
            **dents,
        },
        warnings=tuple(warnings),
    )


def press_tool(
    mesh: CanonicalMesh3D,
    law: ConstitutiveModel,
    tool: RigidTool3D,
    *,
    dirichlet_bcs: Sequence[DirichletBC3D],
    contact_faces: Sequence[str],
    stiffness_mpa: float,
    depth_mm: float | None = None,
    force_n: float | None = None,
    yield_stress_mpa: float | None = None,
    load_steps: int = 8,
    lift_off: bool = True,
    config: LoadHistoryConfig | None = None,
) -> PartHistory:
    """Press a rigid tool into the part, to a depth or to a force, and lift it again.

    ``yield_stress_mpa`` of a metal is used to estimate the contact, not to solve it.
    """
    _goal(depth_mm, force_n)
    contact = ToolContact3D(mesh, tool, contact_faces, stiffness_mpa=stiffness_mpa)
    lift_steps = 2 if lift_off else 0
    history = LoadHistory3D(
        mesh,
        law,
        dirichlet_bcs=dirichlet_bcs,
        config=config,
        tool=contact,
        expected_steps=load_steps + lift_steps,
    )
    return _press(
        history,
        mesh,
        depth_mm=depth_mm,
        force_n=force_n,
        estimate=partial(
            _from_force, contact, stiffness_mpa, yield_stress_mpa=yield_stress_mpa
        ),
        shape={
            ToolShape.PLATE: "all",
            ToolShape.BLOCK: "flat",
            ToolShape.ROUND_PUNCH: "flat",
        }.get(tool.shape, "edge" if contact.on_edge else "curved"),
        load_steps=load_steps,
        lift_steps=lift_steps,
        bodies={"": (slice(None), slice(None))},
    )


# -- a second part instead of a tool -------------------------------------------------------


@dataclass(frozen=True, slots=True, eq=False)
class PressedBody:
    """One of two parts that are pressed together."""

    mesh: CanonicalMesh3D
    material: MaterialSpec
    law: ConstitutiveModel
    #: The faces it is held by. Those of the second part move.
    held_faces: tuple[str, ...]
    supports: tuple[DirichletBC3D, ...]
    youngs_modulus_mpa: float
    yield_stress_mpa: float | None = None

    @property
    def free_faces(self) -> tuple[str, ...]:
        return tuple(
            t for t in self.mesh.semantic_face_tags if t not in self.held_faces
        )

    def surface(self) -> tuple[FloatArray, NDArray[np.int64]]:
        """Nodes, and the facets that may touch."""
        facets = SurfaceFacets3D.on_faces(self.mesh, self.free_faces).nodes
        return _nodes_of(self.mesh), facets


def expected_between(
    approach: Approach,
    stiffness_mpa: float,
    *,
    force_n: float | None = None,
    depth_mm: float | None = None,
    yield_stress_mpa: float | None = None,
) -> ExpectedContact:
    """:func:`expected_contact` for two parts of any shape.

    ``stiffness_mpa`` is that of both together, as of two springs in a row. Two bodies touch
    where they would overlap at half their approach, which is exact for balls and good
    enough for the rest.
    """
    if depth_mm is not None:
        return ExpectedContact(depth_mm, approach.zone(0.5 * depth_mm).half_width_mm)
    force = _positive(force_n)

    def round_as(area_mm2: float) -> float:
        return math.sqrt(area_mm2 / math.pi)

    widest = round_as(approach.zone(math.inf).area_mm2)
    depth = 0.75 * force / (stiffness_mpa * widest)
    power = 1.5
    before: tuple[float, float] | None = None
    for _ in range(8):
        half = round_as(approach.zone(0.5 * depth).area_mm2)
        held = 4.0 / 3.0 * stiffness_mpa * max(half, 1.0e-6 * widest) * depth
        if abs(held / force - 1.0) < 0.05:
            break
        if before is not None and before[0] != depth:
            power = math.log(held / before[1]) / math.log(depth / before[0])
            power = min(max(power, 1.0), 3.0)
        before = (depth, held)
        depth *= (force / held) ** (1.0 / power)
    zone = approach.zone(0.5 * depth)
    if yield_stress_mpa is not None:
        # Where metal flows, its pressure stays at three times the yield stress.
        needed = min(force / (3.0 * yield_stress_mpa), 0.95 * math.pi * widest**2)
        if zone.area_mm2 < needed:
            shallow, deep = 0.5 * depth, 0.5 * depth
            while zone.area_mm2 < needed:
                shallow, deep = deep, 2.0 * deep
                zone = approach.zone(deep)
            for _ in range(4):
                middle = 0.5 * (shallow + deep)
                between = approach.zone(middle)
                if between.area_mm2 < needed:
                    shallow = middle
                else:
                    deep, zone = middle, between
            depth = max(depth, deep)
    if not zone.area_mm2 > 0.0:
        raise ValueError("the two parts do not meet on the way")
    return ExpectedContact(depth, zone.half_width_mm, force / zone.area_mm2)


def _nodes_of(mesh: CanonicalMesh3D) -> FloatArray:
    return np.asarray(mesh.nodes, dtype=np.float64)


def _with_nodes(mesh: CanonicalMesh3D, nodes: FloatArray) -> CanonicalMesh3D:
    return replace(mesh, nodes=tuple(map(tuple, nodes.tolist())))


def aimed_at(
    mesh: CanonicalMesh3D,
    held_faces: Sequence[str],
    aim_mm: Sequence[float],
    direction: Sequence[float],
) -> tuple[CanonicalMesh3D, float]:
    """The mesh turned and moved so that it comes along ``direction`` with its back held.

    The faces it is held by end up behind it, with their middle on the line through
    ``aim_mm``. Also returns the angle it was turned by, in degrees. Faces that look every
    way, such as a bore, have no back: then it is not turned.
    """
    way = np.asarray(direction, dtype=np.float64)
    way = way / np.linalg.norm(way)
    faces = sorted({i for t in held_faces for i in mesh.semantic_face_tags[t]})
    centers, normals, areas = (
        np.asarray(v, dtype=np.float64)[faces] for v in mesh.surface_geometry()
    )
    total = float(np.sum(areas))
    middle = areas @ centers / total
    looks = areas @ normals / total
    turn, angle = np.eye(3), 0.0
    if float(np.linalg.norm(looks)) > 0.5:
        turn, angle = _turn_onto(looks / np.linalg.norm(looks), -way)
    to = np.asarray(aim_mm, dtype=np.float64)
    nodes = (_nodes_of(mesh) - middle) @ turn.T + to
    return _with_nodes(mesh, nodes), angle


def _turn_onto(start: FloatArray, end: FloatArray) -> tuple[FloatArray, float]:
    """The shortest rotation of one unit vector onto another, and its angle in degrees."""
    axis = np.cross(start, end)
    sine, cosine = float(np.linalg.norm(axis)), float(start @ end)
    if sine < 1.0e-6:
        if cosine > 0.0:
            return np.eye(3), 0.0
        # Half a turn, about the coordinate axis that is the most square to it.
        side = np.zeros(3, dtype=np.float64)
        side[int(np.argmin(np.abs(start)))] = 1.0
        axis = side - (side @ start) * start
        sine = 0.0
    axis = axis / np.linalg.norm(axis)
    cross = np.cross(np.eye(3), axis)
    turn = np.eye(3) + sine * cross + (1.0 - cosine) * cross @ cross
    return np.asarray(turn, dtype=np.float64), math.degrees(math.atan2(sine, cosine))


@dataclass(frozen=True, slots=True, eq=False)
class PressedPair:
    """Two parts about to touch, in one mesh that is fine where they do."""

    mesh: CanonicalMesh3D
    first: PressedBody
    second: PressedBody
    direction: tuple[float, float, float]
    approach: Approach
    stiffness_mpa: float

    @property
    def yield_stress_mpa(self) -> float | None:
        """Of the metal that flows first."""
        known = [
            b.yield_stress_mpa
            for b in (self.first, self.second)
            if b.yield_stress_mpa is not None
        ]
        return min(known) if known else None


def bring_together(
    first: PressedBody,
    second: PressedBody,
    direction: Sequence[float],
    *,
    depth_mm: float | None = None,
    force_n: float | None = None,
    size_mm: float | None = None,
    max_nodes: int = 12_000,
    ahead_only: bool = False,
) -> PressedPair:
    """Move the second part along ``direction`` until it touches, and refine the contact.

    ``size_mm``: longest edge there. Default: from the estimated width of the contact.
    ``ahead_only``: the second part starts where it is; otherwise it comes from outside.
    """
    _goal(depth_mm, force_n)
    if size_mm is not None and not (math.isfinite(size_mm) and size_mm > 0.0):
        raise ValueError("size_mm must be finite and positive")
    way = np.asarray(direction, dtype=np.float64)
    way = way / np.linalg.norm(way)
    if ahead_only and parts_overlap(first.mesh, second.mesh):
        raise ValueError(
            "the two parts overlap where they are modelled, so they can not be pressed "
            "together from there"
        )
    approach = Approach(first.surface(), second.surface(), way, ahead_only=ahead_only)
    second = replace(
        second,
        mesh=_with_nodes(second.mesh, _nodes_of(second.mesh) + approach.way_mm * way),
    )
    together = 1.0 / (1.0 / first.youngs_modulus_mpa + 1.0 / second.youngs_modulus_mpa)
    pair = PressedPair(
        first.mesh,
        first,
        second,
        (float(way[0]), float(way[1]), float(way[2])),
        approach,
        together,
    )
    expected = expected_between(
        approach,
        together,
        force_n=force_n,
        depth_mm=depth_mm,
        yield_stress_mpa=pair.yield_stress_mpa,
    )
    # The contact ends where the parts would overlap at half their approach.
    zone = cKDTree(approach.zone(0.5 * expected.depth_mm).points)

    def wanted(points: FloatArray, small: float) -> FloatArray:
        return np.asarray(small + zone.query(points)[0], dtype=np.float64)

    extent = min(_extent(b.mesh) for b in (first, second))
    small = size_mm or expected.half_width_mm / ELEMENTS_TO_CONTACT_EDGE
    meshes = [first.mesh, second.mesh]
    while small < extent:
        field = partial(wanted, small=small)
        made = [
            refine_tetrahedra(b.mesh, field, max_nodes=max_nodes)
            for b in (first, second)
        ]
        fine = all(
            np.all(lengths <= field(centers))
            for centers, lengths in map(longest_edges, made)
        )
        if fine and sum(len(m.nodes) for m in made) <= max_nodes:
            meshes = made
            break
        small *= 1.25
    first, second = (
        replace(b, mesh=m) for b, m in zip((first, second), meshes, strict=True)
    )
    merged = merge_3d_parts(
        [
            ("part", first.mesh, first.material),
            ("pressed", second.mesh, second.material),
        ]
    ).mesh
    return replace(pair, mesh=merged, first=first, second=second)


def _named(bcs: Sequence[DirichletBC3D], name: str) -> tuple[DirichletBC3D, ...]:
    """Supports of one of the parts, on the mesh of both."""
    return tuple(
        replace(b, face_tags=tuple(f"{name}:{t}" for t in b.face_tags)) for b in bcs
    )


def press_parts(
    pair: PressedPair,
    *,
    depth_mm: float | None = None,
    force_n: float | None = None,
    load_steps: int = 8,
    lift_off: bool = True,
    config: LoadHistoryConfig | None = None,
) -> PartHistory:
    """Press the second part into the first, by its supports, and lift it again.

    The answers about the second part are named ``other_part_…``. It comes after the first
    in the mesh.
    """
    _goal(depth_mm, force_n)
    first, second = pair.first, pair.second
    n_first, n_cells = len(first.mesh.cells), len(pair.mesh.cells)
    contact = PartContact3D(
        pair.mesh,
        [f"part:{t}" for t in first.free_faces],
        [f"pressed:{t}" for t in second.free_faces],
        direction=pair.direction,
        stiffness_mpa=min(first.youngs_modulus_mpa, second.youngs_modulus_mpa),
    )
    carried = DirichletBC3D(
        "carried",
        tuple(f"pressed:{t}" for t in second.held_faces),
        ("x", "y", "z"),
        pair.direction,
    )
    lift_steps = 2 if lift_off else 0
    history = LoadHistory3D(
        pair.mesh,
        (
            LawOfElements(first.law, 0, n_first),
            LawOfElements(second.law, n_first, n_cells),
        ),
        dirichlet_bcs=_named(first.supports, "part"),
        carried_bcs=(carried,),
        config=config,
        tool=contact,
        expected_steps=load_steps + lift_steps,
    )

    def estimate(force: float) -> ExpectedContact:
        return expected_between(
            pair.approach,
            pair.stiffness_mpa,
            force_n=force,
            yield_stress_mpa=pair.yield_stress_mpa,
        )

    # A contact that hardly grows with the depth is that of two flat faces.
    small, large = (
        pair.approach.zone(f * 1.0e-3 * _extent(first.mesh)) for f in (0.1, 1.0)
    )
    return _press(
        history,
        pair.mesh,
        depth_mm=depth_mm,
        force_n=force_n,
        estimate=estimate,
        shape="flat" if small.area_mm2 > 0.7 * large.area_mm2 else "curved",
        load_steps=load_steps,
        lift_steps=lift_steps,
        bodies={
            "": (slice(len(first.mesh.nodes)), slice(n_first)),
            "other_part_": (slice(len(first.mesh.nodes), None), slice(n_first, None)),
        },
    )


def _extent(mesh: CanonicalMesh3D) -> float:
    """Diagonal of the box around a mesh."""
    return float(np.linalg.norm(np.ptp(np.asarray(mesh.nodes), axis=0)))


__all__ = (
    "ELEMENTS_TO_CONTACT_EDGE",
    "ExpectedContact",
    "PressedBody",
    "PressedPair",
    "aimed_at",
    "bring_together",
    "expected_between",
    "expected_contact",
    "press_parts",
    "press_tool",
    "refined_for_tool",
)
