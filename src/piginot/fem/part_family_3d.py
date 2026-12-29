"""The family of a part: the part itself under other loads, and in other proportions.

A member is a few numbers from 0 to 1, one for each thing that changes. So members can be
drawn evenly, and a load that somebody asks about can be told apart from one that is no
member: :meth:`PartMembers.place_of` is the way back from the loads to the numbers.
"""

from __future__ import annotations

import dataclasses
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Final

import numpy as np
from numpy.typing import NDArray

from piginot.fem.backend_3d import DirichletBC3D, FemRequest3D, TractionBC3D
from piginot.fem.pin_load_3d import pin_axis

FloatArray = NDArray[np.float64]

#: Loads of a part that can shift against each other. With more, they keep their shares.
_MOST_GROUPS: Final = 4
#: Two loads this close to each other, relative to their size, are the same.
_SAME_LOAD: Final = 1.0e-6


@dataclass(frozen=True, slots=True)
class PartFamily:
    """How far the members of a family are from the part it is built around."""

    #: Smallest and largest load, as multiples of the part's own.
    load_from: float = 0.2
    load_to: float = 1.5
    turn_deg: float = 15.0
    #: Loads on different faces are up to this share larger or smaller than the others.
    shift: float = 0.25
    #: Length, width and height are up to this share larger or smaller.
    proportions: float = 0.0

    def __post_init__(self) -> None:
        if not 0.0 < self.load_from < self.load_to or not math.isfinite(self.load_to):
            raise ValueError("load_from must be above 0 and below load_to")
        if not 0.0 <= self.turn_deg <= 45.0:
            raise ValueError("turn_deg must be from 0 to 45")
        if not 0.0 <= self.shift <= 0.9:
            raise ValueError("shift must be from 0 to 0.9")
        if not 0.0 <= self.proportions <= 0.3:
            raise ValueError("proportions must be from 0 to 0.3")

    def document(self) -> dict[str, float]:
        return dataclasses.asdict(self)


def _groups(request: FemRequest3D) -> list[list[int]]:
    """Loads and forced movements that belong together, as indices of both in a row.

    A force on several faces is one load, though each face has its own entry.
    """
    seen: dict[tuple[Any, ...], list[int]] = {}
    for i, bc in enumerate((*request.traction_bcs, *request.dirichlet_bcs)):
        vector = getattr(bc, "traction_mpa", None) or getattr(bc, "values_mm", ())
        if any(vector):
            seen.setdefault((type(bc).__name__, *vector), []).append(i)
    return list(seen.values())


class PartMembers:
    """Members of the family of a part, drawn evenly from it."""

    def __init__(
        self, base: FemRequest3D, family: PartFamily, *, seed: int = 0
    ) -> None:
        """``base`` is the part with the loads the family is built around."""
        self._base = base
        self._family = family
        groups = _groups(base)
        if not groups:
            raise ValueError("nothing loads or moves the part")
        loads = [np.asarray(bc.traction_mpa) for bc in base.traction_bcs]
        shifts = family.shift > 0.0 and 2 <= len(groups) <= _MOST_GROUPS
        self._groups = groups if shifts else []
        self._stretches = 3 if family.proportions > 0.0 else 0
        self._axes = np.zeros((0, 3))
        self._main = 0
        if any(map(np.any, loads)):
            self._main = int(np.argmax([np.linalg.norm(t) for t in loads]))
            # Two directions square to the largest load, to turn it about.
            self._axes = np.linalg.svd(loads[self._main].reshape(1, 3))[2][1:]
            # A pin only turns around its hole, where its force keeps pressing on it.
            around = pin_axis(base.mesh, base.traction_bcs)
            if around is not None:
                self._axes = around.reshape(1, 3)
        self._turns = len(self._axes) if family.turn_deg > 0.0 else 0
        #: How many numbers make a member.
        self.numbers = (
            1
            + self._turns
            + (len(self._groups) - 1 if self._groups else 0)
            + self._stretches
        )
        self._seed = seed

    def places(self, count: int) -> FloatArray:
        """``count`` members, each as numbers from 0 to 1."""
        from scipy.stats import qmc  # type: ignore[import-untyped]

        return np.asarray(
            qmc.Halton(d=self.numbers, scramble=True, seed=self._seed).random(count)
        )

    def member(self, place: FloatArray, name: str) -> FemRequest3D:
        """The request that solves one member."""
        base, family = self._base, self._family
        left = list(2.0 * np.asarray(place, dtype=np.float64) - 1.0)
        size = family.load_from + 0.5 * (left.pop(0) + 1.0) * (
            family.load_to - family.load_from
        )
        rotation = np.eye(3)
        if self._turns:
            about = math.radians(family.turn_deg) * sum(
                (left.pop(0) * axis for axis in self._axes), np.zeros(3)
            )
            rotation = _rotation(about)
        factors = np.full(len(base.traction_bcs) + len(base.dirichlet_bcs), size)
        for group in self._groups[1:]:
            factors[group] *= 1.0 + family.shift * left.pop(0)
        stretch = 1.0 + family.proportions * np.asarray(left or [0.0, 0.0, 0.0])
        n_loads = len(base.traction_bcs)

        mesh = base.mesh
        if self._stretches:
            nodes = np.asarray(mesh.nodes) * stretch
            mesh = dataclasses.replace(mesh, nodes=tuple(map(tuple, nodes.tolist())))
        return dataclasses.replace(
            base,
            request_id=name,
            mesh=mesh,
            traction_bcs=tuple(
                dataclasses.replace(
                    bc,
                    traction_mpa=_three(f * (rotation @ np.asarray(bc.traction_mpa))),
                )
                for bc, f in zip(base.traction_bcs, factors[:n_loads], strict=True)
            ),
            dirichlet_bcs=tuple(
                dataclasses.replace(
                    bc, values_mm=tuple(float(f * v) for v in bc.values_mm)
                )
                for bc, f in zip(base.dirichlet_bcs, factors[n_loads:], strict=True)
            ),
        )

    def loaded(
        self,
        name: str,
        *,
        size: float = 1.0,
        tilt_deg: Sequence[float] = (0.0, 0.0),
        face_factors: Mapping[str, float] | None = None,
        tractions_mpa: Mapping[str, Sequence[float]] | None = None,
    ) -> FemRequest3D:
        """The part under a load that somebody asks about, of the family or not.

        ``size`` is a multiple of the part's own loads, ``tilt_deg`` moves the largest
        load towards either of :attr:`tilts` and turns the others with it, ``face_factors``
        change the load on single faces, and ``tractions_mpa`` replaces it.
        """
        base = self._base
        rotation = np.eye(3)
        if any(tilt_deg):
            if not len(self._axes):
                raise ValueError("nothing pushes the part that could be tilted")
            rotation = _rotation(np.radians(np.asarray(tilt_deg)) @ self._axes)
        factors, given = dict(face_factors or {}), dict(tractions_mpa or {})
        loaded = {tag for bc in base.traction_bcs for tag in bc.face_tags}
        unknown = {*factors, *given} - loaded
        if unknown:
            raise ValueError(
                f"no load acts on {', '.join(sorted(unknown))}. Loaded: "
                f"{', '.join(sorted(loaded)) or 'none'}"
            )

        def on(bc: TractionBC3D) -> tuple[float, float, float]:
            pushed = size * (rotation @ np.asarray(bc.traction_mpa))
            for tag in bc.face_tags:
                pushed = np.asarray(given.get(tag, factors.get(tag, 1.0) * pushed))
            return _three(pushed)

        return dataclasses.replace(
            base,
            request_id=name,
            traction_bcs=tuple(
                dataclasses.replace(bc, traction_mpa=on(bc)) for bc in base.traction_bcs
            ),
            dirichlet_bcs=tuple(
                dataclasses.replace(
                    bc, values_mm=tuple(size * float(v) for v in bc.values_mm)
                )
                for bc in base.dirichlet_bcs
            ),
        )

    def place_of(self, request: FemRequest3D) -> FloatArray:
        """The numbers of ``request``, the way back from :meth:`member`.

        From 0 to 1 inside the family, and beyond that for a load that is larger, smaller
        or more turned. :class:`NotOfTheFamilyError` when no numbers give this request.
        """
        base, family = self._base, self._family
        if (request.mesh.mesh_id, request.material) != (
            base.mesh.mesh_id,
            base.material,
        ):
            raise NotOfTheFamilyError("the part has another mesh or another material")
        ours: tuple[TractionBC3D | DirichletBC3D, ...] = (
            *base.traction_bcs,
            *base.dirichlet_bcs,
        )
        theirs: tuple[TractionBC3D | DirichletBC3D, ...] = (
            *request.traction_bcs,
            *request.dirichlet_bcs,
        )
        if [(type(b), b.face_tags) for b in ours] != [
            (type(b), b.face_tags) for b in theirs
        ]:
            raise NotOfTheFamilyError("the loads or supports are on other faces")
        n_loads = len(base.traction_bcs)
        known = [_vector(b) for b in ours]
        given = [_vector(b) for b in theirs]
        about: FloatArray = np.zeros(3)
        if self._turns == 1:  # around the hole of a pin
            about = _turn_around(self._axes[0], known[self._main], given[self._main])
        elif self._turns:
            about = _turn_between(known[self._main], given[self._main])
        rotation = _rotation(about)
        factors = np.ones(len(ours))
        for i, (old, new) in enumerate(zip(known, given, strict=True)):
            turned = rotation @ old if i < n_loads else old
            square = float(turned @ turned)
            factors[i] = 1.0 if square == 0.0 else float(new @ turned) / square
            if np.linalg.norm(new - factors[i] * turned) > _SAME_LOAD * max(
                float(np.linalg.norm(new)), math.sqrt(square)
            ):
                raise NotOfTheFamilyError(
                    "the loads point in directions that the family does not have"
                )
        together = _groups(base)
        sizes = [factors[group] for group in together]
        if any(np.ptp(s) > _SAME_LOAD * np.max(np.abs(s)) for s in sizes):
            raise NotOfTheFamilyError(
                "one load is spread over its faces in another way"
            )
        each = [float(s[0]) for s in sizes]
        if not self._groups and np.ptp(each) > _SAME_LOAD * np.max(np.abs(each)):
            raise NotOfTheFamilyError("the loads do not grow together")
        size = each[0]
        if size <= 0.0:
            raise NotOfTheFamilyError("nothing pushes the part, or it is pushed back")
        numbers = [
            2.0 * (size - family.load_from) / (family.load_to - family.load_from)
        ]
        numbers[0] -= 1.0
        if self._turns:
            numbers += list(self._axes @ about / math.radians(family.turn_deg))
        if self._groups:
            numbers += [(e / size - 1.0) / family.shift for e in each[1:]]
        numbers += [0.0] * self._stretches
        return np.asarray(0.5 * (np.asarray(numbers) + 1.0))

    def names(self) -> tuple[str, ...]:
        """What each number stands for, in words."""
        return (
            "the size of the loads",
            *(["the direction of the loads"] * self._turns),
            *(["the share of the loads"] * max(len(self._groups) - 1, 0)),
            *(["the proportions of the part"] * self._stretches),
        )

    @property
    def tilts(self) -> FloatArray:
        """Where the largest load moves when it is turned about each axis: ``(2, 3)``.

        ``(1, 3)`` with a pin load, which only turns around its hole.
        """
        if not len(self._axes):
            return self._axes
        main = np.asarray(self._base.traction_bcs[self._main].traction_mpa)
        return np.asarray(np.cross(self._axes, main / np.linalg.norm(main)))


class NotOfTheFamilyError(ValueError):
    """The loads are of another kind than those of the family."""


def _three(vector: FloatArray) -> tuple[float, float, float]:
    x, y, z = vector.tolist()
    return x, y, z


def _vector(bc: TractionBC3D | DirichletBC3D) -> FloatArray:
    if isinstance(bc, TractionBC3D):
        return np.asarray(bc.traction_mpa, dtype=np.float64)
    moved = np.zeros(3)
    for axis, value in zip(bc.components, bc.values_mm, strict=True):
        moved["xyz".index(axis)] = value
    return moved


def _turn_between(old: FloatArray, new: FloatArray) -> FloatArray:
    """The smallest turn from the direction of ``old`` to that of ``new``."""
    across = np.cross(old, new)
    size = float(np.linalg.norm(across))
    if size == 0.0:
        return np.zeros(3)
    return np.asarray(across / size * math.atan2(size, float(old @ new)))


def _turn_around(axis: FloatArray, old: FloatArray, new: FloatArray) -> FloatArray:
    """The turn around ``axis`` that brings ``old`` closest to the direction of ``new``."""
    a = old - (old @ axis) * axis
    b = new - (new @ axis) * axis
    return np.asarray(axis * math.atan2(float(axis @ np.cross(a, b)), float(a @ b)))


def _rotation(about: FloatArray) -> FloatArray:
    """The turn by ``|about|`` around the direction of ``about``."""
    from scipy.spatial.transform import (  # type: ignore[import-untyped]
        Rotation,
    )

    return np.asarray(Rotation.from_rotvec(about).as_matrix())


__all__ = ("NotOfTheFamilyError", "PartFamily", "PartMembers")
