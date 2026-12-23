"""Your own soft fingertip: how hard it pushes back, and when it starts to slip.

The grasp check's built-in pad is a flat 18 x 24 x 4 mm brick. A real fingertip has its own shape: a
dome, a rounded pad, a rib pattern, on a carrier of its own thickness. :func:`measure_fingertip`
takes the meshed part itself, bonded to the finger on the faces that hold it, and presses a rigid
ball of the object's radius into its contact face with the finite-strain contact FEM
(:func:`piginot.fem.diff_contact_3d.solve_3d_sdf_contact`), at three squeezes up to the largest
one the fingers use. At each squeeze the ball is then dragged sideways until half of the contact
slips. One solve covers one squeeze: the ball moves on from each converged state, so the next step
is placed from the force the last one gave.

What comes out (:class:`FingertipLaw`) is saved beside the robot and read by the grasp check
without another solve: the depth, the tangential force at which half the contact slips, the share
slipping on the way there, and the twist about its normal the patch holds. Between two measured
squeezes the law is interpolated in the logarithm of the force, along which contacts of a ball follow
straight lines; outside the measured range it says so instead of guessing.

The law holds for the object radius and the friction it was measured with. The material is a
neo-Hookean rubber of the stated stiffness; wear, rate dependence and adhesion are left out.
"""

from __future__ import annotations

import hashlib
import math
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Final

import numpy as np
from numpy.typing import NDArray

from piginot.contracts.canonical import canonical_json_bytes
from piginot.fem.backend_3d import DirichletBC3D, face_node_indices_3d
from piginot.fem.diff_contact_3d import (
    ContactStep,
    RigidSdfIndenter3D,
    SdfPrimitiveKind,
    solve_3d_sdf_contact,
)
from piginot.fem.linear_solvers import LinearSolverConfig, LinearSolverMethod
from piginot.geometry.mesh3d import CanonicalMesh3D
from piginot.robotics.contact_pressure import nodal_areas, pad_material

FloatArray = NDArray[np.float64]

FINGERTIP_SCHEMA: Final = "formamech.fingertip-pad-v1"
SQUEEZE_SHARES: Final = (0.25, 0.5, 1.0)
"""The squeezes that are measured, as shares of the largest one."""
FEM_SOLVES: Final = len(SQUEEZE_SHARES)
HALF_SLIPS: Final = 0.5
"""The grasp counts as lost once this share of a pad's normal force is at the friction limit."""
MAX_NODES: Final = 4_000
# What a squeeze takes: about this many load steps, each growing with the mesh like this.
_USUAL_STEPS: Final = 8
_TIME_POWER: Final = 1.7
# A contact node counts as slipping at this share of its Coulomb limit (the solver's friction
# law rounds the corner between sticking and sliding).
_AT_LIMIT: Final = 0.95
# The ball goes no deeper than this share of the pad under it.
_MAX_DEPTH_SHARE: Final = 0.5
_FORCE_TOLERANCE: Final = 0.08
_MAX_PRESS_STEPS: Final = 12
# Sideways travel of the ball at each shear step, in units of friction times depth.
_SHEARS: Final = (0.15, 0.4, 0.8, 1.3, 2.0, 3.0, 4.5, 6.5, 9.0)
# Stiffness of the contact against the rubber's own, and the overlap left, against the depth.
_PENALTY: Final = 30.0
_PENETRATION: Final = 0.01
# Each step is solved until the forces balance to this share of the squeeze.
_FORCE_BALANCE: Final = 1.0e-5
# A step that does not converge is halved, at most this often in one squeeze.
_MAX_CUT_BACKS: Final = 8
# Fewer loaded mesh nodes than this say nothing about where the contact slips.
_MIN_LOADED_NODES: Final = 12
_LOADED: Final = 0.02
# A face whose directions cancel out by more than this has no one direction to press along.
_MIN_FACING: Final = 0.6


def _sha(doc: object) -> str:
    return hashlib.sha256(canonical_json_bytes(doc)).hexdigest()


@dataclass(frozen=True, slots=True)
class TouchFrame:
    """Where the ball meets the pad and the directions it presses and drags along (part axes)."""

    normal: FloatArray
    """Out of the pad, towards the object."""
    shear_axis: FloatArray
    shear_axis_name: str
    touch_mm: FloatArray
    ball_center_mm: FloatArray
    """Centre of the ball as it just touches."""
    thickness_mm: float
    """Pad between the touch point and the bonded faces, along the normal."""
    area_mm2: float
    size_mm: tuple[float, float]


def touch_frame(
    mesh: CanonicalMesh3D,
    contact_faces: Sequence[str],
    bonded_faces: Sequence[str],
    object_radius_mm: float,
) -> TouchFrame:
    """Press along the contact face's mean normal, through its middle, or say why that fails."""
    for tag in (*contact_faces, *bonded_faces):
        if tag not in mesh.semantic_face_tags:
            raise LookupError(
                f"the part has no face {tag!r}; its faces are {sorted(mesh.semantic_face_tags)}"
            )
    both = sorted(set(contact_faces) & set(bonded_faces))
    if both:
        raise ValueError(
            f"face {both[0]!r} cannot both touch the object and be bonded to the finger"
        )
    nodes = np.asarray(mesh.nodes, dtype=np.float64)
    tris = np.asarray(
        [
            mesh.surface_triangles[i]
            for tag in contact_faces
            for i in mesh.semantic_face_tags[tag]
        ],
        dtype=np.int64,
    )
    if tris.size == 0:
        raise ValueError("the contact face has no surface triangles")
    a, b, c = nodes[tris[:, 0]], nodes[tris[:, 1]], nodes[tris[:, 2]]
    areas = 0.5 * np.cross(b - a, c - a)
    size = np.linalg.norm(areas, axis=1)
    area = float(size.sum())
    facing = areas.sum(axis=0)
    if float(np.linalg.norm(facing)) < _MIN_FACING * area:
        raise ValueError(
            "the contact face wraps too far around the part to have one direction to press "
            "along; choose only the part of the surface that touches the object"
        )
    normal = facing / float(np.linalg.norm(facing))
    middle = (size[:, None] * (a + b + c) / 3.0).sum(axis=0) / area

    face = nodes[list(face_node_indices_3d(mesh, tuple(contact_faces)))]
    rel = face - middle
    height = rel @ normal
    aside = np.linalg.norm(rel - height[:, None] * normal, axis=1)
    under = aside < object_radius_mm
    if not np.any(under):
        raise ValueError(
            f"an object of {object_radius_mm:g} mm radius fits through the contact face "
            "without touching it; give the radius of the object where the finger touches it"
        )
    reach = height[under] + np.sqrt(object_radius_mm**2 - aside[under] ** 2)
    center = middle + float(reach.max()) * normal
    touch = center - object_radius_mm * normal

    contact_ids = set(face_node_indices_3d(mesh, tuple(contact_faces)))
    others = np.asarray(
        [p for i, p in enumerate(nodes) if i not in contact_ids], dtype=np.float64
    )
    if others.size:
        inside = object_radius_mm - np.linalg.norm(others - center, axis=1)
        if float(inside.max()) > 1.0e-3 * object_radius_mm:
            raise ValueError(
                f"an object of {object_radius_mm:g} mm radius reaches another face of the part "
                "before the contact face; add the faces it touches to interface_faces"
            )
    bonded = nodes[list(face_node_indices_3d(mesh, tuple(bonded_faces)))]
    thickness = float((touch - bonded.mean(axis=0)) @ normal)
    if thickness <= 0.0:
        raise ValueError(
            "the faces bonded to the finger lie in front of the contact face; the finger holds "
            "the pad from behind"
        )
    # Drag along the part axis nearest to the face's shorter side: the softer way for a long pad.
    options = []
    for k, name in enumerate("xyz"):
        axis = np.eye(3)[k] - normal[k] * normal
        length = float(np.linalg.norm(axis))
        if length > 0.7:
            axis = axis / length
            options.append((float(np.ptp(face @ axis)), k, name, axis))
    options.sort(key=lambda o: (round(o[0], 6), o[1]))
    extent, _, name, shear = options[0]
    across = float(np.ptp(face @ np.cross(normal, shear)))
    return TouchFrame(
        normal=normal,
        shear_axis=shear,
        shear_axis_name=name,
        touch_mm=touch,
        ball_center_mm=center,
        thickness_mm=thickness,
        area_mm2=area,
        size_mm=(extent, across),
    )


@dataclass(frozen=True, slots=True)
class _Reading:
    """What one converged step says about the contact."""

    depth_mm: float
    shear_mm: float
    normal_n: float
    tangential_n: float
    slipping_share: float
    patch_radius_mm: float
    twist_n_mm: float
    loaded_nodes: int


@dataclass(slots=True)
class _Clock:
    """Stops a measurement that cannot finish in the time one call has."""

    started: float
    deadline: float | None
    squeezes: int
    steps: int = 0

    def expected_s(self) -> float:
        """The whole measurement at the pace so far."""
        pace = (time.perf_counter() - self.started) / max(self.steps, 1)
        return pace * _USUAL_STEPS * self.squeezes

    def out_of_time(self) -> bool:
        if self.deadline is None:
            return False
        if time.perf_counter() > self.deadline:
            return True
        # Early on, only a clear miss counts: the pace is still rough.
        return (
            self.steps == 4
            and self.started + self.expected_s()
            > self.started + 2.0 * (self.deadline - self.started)
        )

    def refusal(self, nodes: int) -> str:
        have = (self.deadline or 0.0) - self.started
        need = max(self.expected_s(), 1.2 * have)
        fits = int(nodes * (have / need) ** (1.0 / _TIME_POWER) // 100 * 100)
        return (
            f"a fingertip of {nodes} mesh nodes takes about {need:.0f} s to measure here, more "
            f"than the {have:.0f} s this call has: mesh it coarser away from the contact face "
            f"(about {max(fits, 100)} nodes)"
        )


@dataclass(slots=True)
class _Squeeze:
    """One squeeze: press to its force, then drag until half the contact slips."""

    frame: TouchFrame
    nodes: FloatArray
    ball: RigidSdfIndenter3D
    target_n: float
    first_depth_mm: float
    max_depth_mm: float
    friction_mu: float
    known: list[tuple[float, float]]
    clock: _Clock
    press: list[_Reading] = field(default_factory=list)
    drag: list[_Reading] = field(default_factory=list)
    stopped: str = ""
    cut_backs: int = 0
    _at: tuple[float, float] = (0.0, 0.0)

    def _place(self, depth: float, shear: float) -> RigidSdfIndenter3D:
        self._at = (depth, shear)
        f, b = self.frame, self.ball
        center = f.ball_center_mm - depth * f.normal
        shift = shear * f.shear_axis
        return RigidSdfIndenter3D(
            name=b.name,
            kind=b.kind,
            contact_face_tags=b.contact_face_tags,
            center_mm=(float(center[0]), float(center[1]), float(center[2])),
            radius_mm=b.radius_mm,
            tangential_shift_mm=(float(shift[0]), float(shift[1]), float(shift[2])),
            penalty_mpa_per_mm=b.penalty_mpa_per_mm,
            friction_mu=b.friction_mu if shear > 0.0 else 0.0,
            friction_reg_mm=b.friction_reg_mm,
        )

    def _read(self, step: ContactStep) -> _Reading:
        n = self.frame.normal
        depth, shear = self._at
        f = step.contact_node_forces_n
        x = self.nodes[list(step.contact_node_indices)]
        x = x + step.contact_node_displacement_mm
        center = self.frame.ball_center_mm - depth * n
        # The ball pushes each node along its own radius; the rest of the force is friction.
        out = x - center
        out = out / np.linalg.norm(out, axis=1)[:, None]
        push = np.maximum(np.einsum("ij,ij->i", f, out), 0.0)
        rub = np.linalg.norm(f - push[:, None] * out, axis=1)
        total = float(push.sum())
        force = step.total_contact_force_n
        normal_n = float(-(force @ n))
        side = force + normal_n * n
        if total <= 0.0:
            return _Reading(depth, shear, 0.0, 0.0, 0.0, 0.0, 0.0, 0)
        loaded = push > _LOADED * float(push.max())
        at_limit = loaded & (rub >= _AT_LIMIT * self.friction_mu * push)
        middle = (push[:, None] * x).sum(axis=0) / total
        r = x - middle
        r = np.linalg.norm(r - (r @ n)[:, None] * n, axis=1)
        return _Reading(
            depth_mm=depth,
            shear_mm=shear,
            normal_n=normal_n,
            tangential_n=float(np.linalg.norm(side)),
            slipping_share=float(push[at_limit].sum() / total),
            # The radius of the Hertz patch whose pressure is spread as widely as this one's.
            patch_radius_mm=float(math.sqrt(2.5 * float((push * r * r).sum()) / total)),
            twist_n_mm=float(self.friction_mu * (push * r).sum()),
            loaded_nodes=int(loaded.sum()),
        )

    def _next_depth(self) -> float:
        points = sorted(
            {(p.depth_mm, p.normal_n) for p in self.press} | set(self.known)
        )
        points = [p for p in points if p[1] > 0.0]
        now = self.press[-1].depth_mm
        if not points:
            return min(2.0 * now, self.max_depth_mm)
        # Along log F over log d, from the two known points nearest the target.
        points.sort(key=lambda p: abs(math.log(p[1] / self.target_n)))
        d, force = points[0]
        slope = 1.5
        if len(points) > 1 and points[1][0] != d and points[1][1] != force:
            slope = math.log(points[1][1] / force) / math.log(points[1][0] / d)
            slope = min(max(slope, 0.8), 6.0)
        depth = d * (self.target_n / force) ** (1.0 / slope)
        return min(depth, 1.7 * now, self.max_depth_mm)

    def _smaller(self) -> RigidSdfIndenter3D | None:
        """Half the step that did not converge, from the last place that did."""
        self.cut_backs += 1
        if self.cut_backs > _MAX_CUT_BACKS:
            return None
        last = [*self.press, *self.drag]
        depth, shear = (last[-1].depth_mm, last[-1].shear_mm) if last else (0.0, 0.0)
        return self._place(0.5 * (depth + self._at[0]), 0.5 * (shear + self._at[1]))

    def next(self, step: ContactStep | None) -> RigidSdfIndenter3D | None:
        """The ball's next place, from the last converged step; ``None`` once it is measured."""
        if step is None:
            return self._place(min(self.first_depth_mm, self.max_depth_mm), 0.0)
        self.clock.steps += 1
        if self.clock.out_of_time():
            self.stopped = "time"
            return None
        if not step.converged:
            return self._smaller()
        reading = self._read(step)
        if not self.drag and reading.shear_mm == 0.0:
            self.press.append(reading)
            short = reading.normal_n < (1.0 - _FORCE_TOLERANCE) * self.target_n
            far = reading.normal_n > (1.0 + _FORCE_TOLERANCE) * self.target_n
            if short and reading.depth_mm >= self.max_depth_mm:
                self.stopped = "too soft"
                return None
            if short or far:
                if len(self.press) >= _MAX_PRESS_STEPS:
                    # Few nodes come into contact one by one, and the force jumps with each.
                    few = reading.loaded_nodes < _MIN_LOADED_NODES
                    self.stopped = "coarse" if few else "press"
                    return None
                return self._place(self._next_depth(), 0.0)
            if reading.loaded_nodes < _MIN_LOADED_NODES:
                self.stopped = "coarse"
                return None
        else:
            self.drag.append(reading)
            if reading.slipping_share >= HALF_SLIPS:
                return None
        depth = self.press[-1].depth_mm
        for part in _SHEARS:
            shear = part * self.friction_mu * depth
            if shear > 1.1 * reading.shear_mm:
                return self._place(depth, shear)
        self.stopped = "sticks"
        return None

    def level(self) -> dict[str, Any]:
        """The measured squeeze as the law keeps it."""
        pressed = self.press[-1]
        steps = [pressed, *self.drag]
        share = [0.0, *(r.slipping_share for r in self.drag)]
        rub = [0.0, *(r.tangential_n for r in self.drag)]
        half = float(np.interp(HALF_SLIPS, share[-2:], rub[-2:]))
        return {
            "normal_force_n": pressed.normal_n,
            "depth_mm": pressed.depth_mm,
            "patch_radius_mm": pressed.patch_radius_mm,
            "twist_capacity_n_mm": pressed.twist_n_mm,
            "half_slip_tangential_force_n": half,
            "loaded_nodes": pressed.loaded_nodes,
            "shear_mm": [r.shear_mm for r in steps],
            "tangential_force_n": rub,
            "slipping_share": share,
            "normal_force_while_sheared_n": [r.normal_n for r in steps],
        }


def _refusal(run: _Squeeze, reason: str, mesh_hint_mm: float) -> str:
    force = run.press[-1].normal_n if run.press else 0.0
    depth = run.press[-1].depth_mm if run.press else 0.0
    if run.stopped == "too soft":
        return (
            f"the fingertip carries only {force:.3g} N with the object "
            f"{_MAX_DEPTH_SHARE:.0%} of its {run.frame.thickness_mm:.3g} mm thickness deep, not "
            f"the {run.target_n:.3g} N asked for: lower squeeze_force_n, or use a stiffer "
            "material or a thicker pad"
        )
    if run.stopped == "coarse":
        return (
            f"only {run.press[-1].loaded_nodes} nodes of the mesh touch the object at "
            f"{force:.3g} N, too few to see where the contact slips: mesh the part finer at the "
            f"contact face (about {mesh_hint_mm:.2g} mm), or raise squeeze_force_n"
        )
    if run.stopped == "press":
        return (
            f"the fingertip could not be pressed to {run.target_n:.3g} N in "
            f"{_MAX_PRESS_STEPS} steps ({force:.3g} N at {depth:.3g} mm)"
        )
    if run.stopped == "sticks":
        return (
            f"at {force:.3g} N the fingertip still holds after the object moved "
            f"{run.drag[-1].shear_mm:.3g} mm sideways, so its slip limit was not found: lower "
            "friction_mu if it is not measured, or use a stiffer material"
        )
    where = (
        f"while dragging the object at {force:.3g} N"
        if run.drag
        else f"while pressing past {depth:.3g} mm ({force:.3g} N)"
    )
    return (
        f"the contact FEM stopped {where}: {reason}. Lower squeeze_force_n, or mesh the part "
        "finer at the contact face"
    )


class FingertipRefusedError(ValueError):
    """The fingertip cannot be measured this way; the message says what to change."""

    def __init__(self, message: str, fem_solves: int) -> None:
        super().__init__(message)
        self.fem_solves = fem_solves


def measure_fingertip(
    mesh: CanonicalMesh3D,
    *,
    contact_faces: Sequence[str],
    bonded_faces: Sequence[str],
    youngs_modulus_mpa: float,
    poisson_ratio: float,
    friction_mu: float,
    object_radius_mm: float,
    squeeze_force_n: float,
    squeeze_shares: Sequence[float] = SQUEEZE_SHARES,
    deadline: float | None = None,
) -> dict[str, Any]:
    """Press the object into the fingertip at three squeezes and drag it until half slips.

    Returns the report with its law (``levels``); :class:`FingertipLaw` reads it. Refuses, with
    what to change, when the mesh is too coarse for the contact, the pad too soft for the
    squeeze or the solver does not converge, or when it would run past ``deadline`` (a
    ``time.perf_counter()`` value).
    """
    t0 = time.perf_counter()
    for name, value in (
        ("friction_mu", friction_mu),
        ("object_radius_mm", object_radius_mm),
        ("squeeze_force_n", squeeze_force_n),
        ("youngs_modulus_mpa", youngs_modulus_mpa),
    ):
        if not math.isfinite(value) or value <= 0.0:
            raise ValueError(f"{name} must be positive")
    if len(mesh.nodes) > MAX_NODES:
        raise ValueError(
            f"the part's mesh has {len(mesh.nodes)} nodes; a fingertip is measured with at most "
            f"{MAX_NODES}. Mesh it coarser away from the contact face"
        )
    nu = float(poisson_ratio)
    frame = touch_frame(mesh, contact_faces, bonded_faces, object_radius_mm)
    material = pad_material(youngs_modulus_mpa, nu, "fingertip")
    share = nodal_areas(mesh, contact_faces)
    spacing = math.sqrt(sum(share.values()) / max(len(share), 1))
    e_star = youngs_modulus_mpa / (1.0 - nu**2)
    max_depth = min(_MAX_DEPTH_SHARE * frame.thickness_mm, 0.5 * object_radius_mm)
    nodes = np.asarray(mesh.nodes, dtype=np.float64)
    ball = RigidSdfIndenter3D(
        name="object",
        kind=SdfPrimitiveKind.SPHERE,
        contact_face_tags=tuple(contact_faces),
        center_mm=(0.0, 0.0, 0.0),
        radius_mm=object_radius_mm,
        penalty_mpa_per_mm=_PENALTY * e_star * spacing,
        friction_mu=friction_mu,
    )
    clock = _Clock(started=t0, deadline=deadline, squeezes=len(squeeze_shares))
    known: list[tuple[float, float]] = []
    levels: list[dict[str, Any]] = []
    press: list[tuple[float, float]] = []
    steps = 0
    newton = 0
    for k, part in enumerate(squeeze_shares):
        target = part * squeeze_force_n
        # Hertz for a ball on a half-space as the first guess; later squeezes start from the
        # depths already measured.
        guess = (3.0 * target / (4.0 * e_star * math.sqrt(object_radius_mm))) ** (
            2.0 / 3.0
        )
        if known:
            guess = max(d for d, _ in known)
        run = _Squeeze(
            frame=frame,
            nodes=nodes,
            ball=_with_scales(ball, friction_mu * min(guess, max_depth)),
            target_n=target,
            first_depth_mm=0.6 * guess,
            max_depth_mm=max_depth,
            friction_mu=friction_mu,
            known=known,
            clock=clock,
        )
        result = solve_3d_sdf_contact(
            mesh,
            material,
            dirichlet_bcs=(
                DirichletBC3D(
                    "finger", tuple(bonded_faces), ("x", "y", "z"), (0.0, 0.0, 0.0)
                ),
            ),
            indenter=run.ball,
            load_steps=_MAX_PRESS_STEPS + len(_SHEARS) + 2 * _MAX_CUT_BACKS + 1,
            max_al_iterations=20,
            penetration_tol_mm=_PENETRATION * min(guess, max_depth),
            solver_tolerance=_FORCE_BALANCE * target,
            # Nearly incompressible rubber: an iterative solve stalls where a direct one takes
            # seconds.
            linear_solver=LinearSolverConfig(method=LinearSolverMethod.DIRECT),
            next_indenter=run.next,
        )
        steps += len(run.press) + len(run.drag)
        newton += result.total_newton_iterations
        if run.stopped == "time":
            raise FingertipRefusedError(
                clock.refusal(len(mesh.nodes)), fem_solves=k + 1
            )
        if run.stopped or not result.converged:
            patch = run.press[-1].patch_radius_mm if run.press else spacing
            raise FingertipRefusedError(
                _refusal(run, result.reason, 0.35 * patch), fem_solves=k + 1
            )
        levels.append(run.level())
        press.extend((r.depth_mm, r.normal_n) for r in run.press)
        known = [(r.depth_mm, r.normal_n) for r in run.press]
    top = levels[-1]
    doc: dict[str, Any] = {
        "schema": FINGERTIP_SCHEMA,
        "contact_faces": [str(t) for t in contact_faces],
        "bonded_faces": [str(t) for t in bonded_faces],
        "material": {
            "youngs_modulus_mpa": float(youngs_modulus_mpa),
            "poisson_ratio": nu,
        },
        "friction_mu": float(friction_mu),
        "object_radius_mm": float(object_radius_mm),
        "squeeze_force_n": float(squeeze_force_n),
        "range_n": [
            float(levels[0]["normal_force_n"]),
            float(top["normal_force_n"]),
        ],
        "geometry": {
            "thickness_mm": frame.thickness_mm,
            "contact_area_mm2": frame.area_mm2,
            "size_mm": [float(v) for v in frame.size_mm],
            "touch_mm": [float(v) for v in frame.touch_mm],
            "normal": [float(v) for v in frame.normal],
            "shear_axis": frame.shear_axis_name,
        },
        "levels": levels,
        "press": [
            {"depth_mm": float(d), "force_n": float(f)} for d, f in sorted(set(press))
        ],
        "sticking_share_of_friction": float(
            min(
                lv["half_slip_tangential_force_n"]
                / (friction_mu * lv["normal_force_n"])
                for lv in levels
            )
        ),
        "fem": {
            "element": mesh.cell_type.value,
            "nodes": len(mesh.nodes),
            "cells": len(mesh.cells),
            "fem_solves": len(levels),
            "load_steps": steps,
            "newton_iterations": newton,
            "node_spacing_mm": spacing,
            "wall_time_s": time.perf_counter() - t0,
        },
        "scope": (
            "Finite-strain contact FEM of your part as a neo-Hookean rubber bonded to a rigid "
            "finger, pressed by a rigid ball of the object's radius and dragged along the "
            f"part's {frame.shear_axis_name} axis at fixed depth. The slip force is where "
            "half the pad's normal force has reached the friction limit. Valid for this object "
            "radius and friction and for the squeezes measured. No wear, rate dependence or "
            "adhesion; a model number, not a test of the real fingertip."
        ),
    }
    doc["receipt_sha256"] = _sha(doc)
    return doc


def _with_scales(ball: RigidSdfIndenter3D, slide_mm: float) -> RigidSdfIndenter3D:
    """The ball with the friction law's rounding small against the slide that is measured."""
    return RigidSdfIndenter3D(
        name=ball.name,
        kind=ball.kind,
        contact_face_tags=ball.contact_face_tags,
        center_mm=ball.center_mm,
        radius_mm=ball.radius_mm,
        penalty_mpa_per_mm=ball.penalty_mpa_per_mm,
        friction_mu=ball.friction_mu,
        friction_reg_mm=min(1.0e-3, 0.005 * slide_mm),
    )


@dataclass(frozen=True, slots=True)
class PadState:
    """The fingertip at one squeeze, read off the measured levels."""

    normal_force_n: float
    depth_mm: float
    patch_radius_mm: float
    twist_capacity_n_mm: float
    half_slip_tangential_force_n: float
    inside_range: bool


class FingertipLaw:
    """The measured fingertip, for any squeeze in the measured range."""

    def __init__(self, document: Mapping[str, Any]) -> None:
        if document.get("schema") != FINGERTIP_SCHEMA:
            raise ValueError("not a fingertip measured with robotics.fingertip_pad")
        self.document = document
        self.levels = sorted(
            document["levels"], key=lambda lv: float(lv["normal_force_n"])
        )
        self.friction_mu = float(document["friction_mu"])
        self.object_radius_mm = float(document["object_radius_mm"])
        self._force = np.asarray([float(lv["normal_force_n"]) for lv in self.levels])

    @property
    def range_n(self) -> tuple[float, float]:
        return float(self._force[0]), float(self._force[-1])

    def _read(self, key: str, force: float, power: float) -> float:
        """Straight in log over log between the squeezes; a Hertz power law past the ends."""
        values = np.asarray([float(lv[key]) for lv in self.levels])
        lo, hi = self.range_n
        inside = min(max(force, lo), hi)
        value = math.exp(
            float(np.interp(math.log(inside), np.log(self._force), np.log(values)))
        )
        return float(value * (force / inside) ** power)

    def at(self, normal_force_n: float) -> PadState:
        """The pad pressed to ``normal_force_n``; ``inside_range`` is off where it was not measured."""
        force = float(normal_force_n)
        if force <= 0.0:
            return PadState(0.0, 0.0, 0.0, 0.0, 0.0, False)
        lo, hi = self.range_n
        slack = 1.0 + _FORCE_TOLERANCE
        return PadState(
            normal_force_n=force,
            depth_mm=self._read("depth_mm", force, 2.0 / 3.0),
            patch_radius_mm=self._read("patch_radius_mm", force, 1.0 / 3.0),
            twist_capacity_n_mm=self._read("twist_capacity_n_mm", force, 4.0 / 3.0),
            half_slip_tangential_force_n=self._read(
                "half_slip_tangential_force_n", force, 1.0
            ),
            inside_range=lo / slack <= force <= hi * slack,
        )

    def half_slip_forces(
        self, normal_force_n: FloatArray
    ) -> tuple[FloatArray, NDArray[np.bool_]]:
        """``at(...).half_slip_tangential_force_n`` and ``inside_range`` for many squeezes."""
        lo, hi = self.range_n
        slack = 1.0 + _FORCE_TOLERANCE
        inside = np.clip(normal_force_n, lo, hi)
        values = [float(lv["half_slip_tangential_force_n"]) for lv in self.levels]
        half = np.exp(np.interp(np.log(inside), np.log(self._force), np.log(values)))
        return (
            np.asarray(half * normal_force_n / inside, dtype=np.float64),
            np.asarray(
                (normal_force_n >= lo / slack) & (normal_force_n <= hi * slack),
                dtype=np.bool_,
            ),
        )

    def slipping_share(self, normal_force_n: float, tangential_force_n: float) -> float:
        """Share of the contact already slipping under this load (0 to 1)."""
        load = tangential_force_n / normal_force_n
        shares = [
            float(
                np.interp(
                    load,
                    np.asarray(lv["tangential_force_n"], dtype=np.float64)
                    / float(lv["normal_force_n"]),
                    np.asarray(lv["slipping_share"], dtype=np.float64),
                )
            )
            for lv in self.levels
        ]
        return float(
            np.interp(math.log(normal_force_n), np.log(self._force), np.asarray(shares))
        )

    def shear_mm(self, normal_force_n: float, tangential_force_n: float) -> float:
        """How far the object moves sideways on the pad under this load."""
        load = tangential_force_n / normal_force_n
        travel = [
            float(
                np.interp(
                    load,
                    np.asarray(lv["tangential_force_n"], dtype=np.float64)
                    / float(lv["normal_force_n"]),
                    np.asarray(lv["shear_mm"], dtype=np.float64)
                    / float(lv["depth_mm"]),
                )
            )
            for lv in self.levels
        ]
        return self.at(normal_force_n).depth_mm * float(
            np.interp(math.log(normal_force_n), np.log(self._force), np.asarray(travel))
        )


__all__ = (
    "FEM_SOLVES",
    "FINGERTIP_SCHEMA",
    "FingertipLaw",
    "FingertipRefusedError",
    "PadState",
    "TouchFrame",
    "measure_fingertip",
    "touch_frame",
)
