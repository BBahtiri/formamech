"""What a part does under load, learned from a few dozen solves of it.

The model belongs to one part, with its supports and the way it is loaded. Inside its family,
which is the part under smaller and larger loads, turned loads, another stiffness and other
proportions, it predicts how every node moves, on any mesh of the part. So solves on a coarse
mesh teach it what a fine one needs.

A prediction is a place to start the solver from (:mod:`piginot.serving.trained_start_3d`).
It is not a result.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import math
import os
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final

import numpy as np
from numpy.typing import NDArray

from piginot.contracts import canonical_json_bytes
from piginot.fem.backend_3d import DirichletBC3D, FemRequest3D
from piginot.geometry.mesh3d import CanonicalMesh3D
from piginot.geometry.point_location_3d import TetMeshInterpolator
from piginot.physics import reference_modulus
from piginot.serving.field_regression import FieldInterpolation, FieldRegression

FloatArray = NDArray[np.float64]

PART_MODEL_3D_SCHEMA: Final = "formamech.part-model-3d-v1"

#: A support or load is the one that was learned when its middle is this close to it, in
#: units of the part's bounding box.
_SAME_PLACE: Final = 0.12
#: The part fills its bounding box as it did, to this share.
_SAME_FILLING: Final = 0.35
#: This far past the range it was trained on, a quantity counts as outside.
_MARGIN: Final = 0.05


class OtherPartError(ValueError):
    """The model was trained on another part, or on this one held or loaded elsewhere."""


@dataclass(frozen=True, slots=True)
class Action:
    """A load on some faces, or a movement that is forced on them."""

    kind: str  # "load" or "movement"
    centre: tuple[float, ...]  # of its faces, in units of the bounding box
    vector: tuple[float, ...]  # MPa or mm


@dataclass(frozen=True, slots=True)
class PartSetup:
    """What a request says about the part, apart from its mesh."""

    low_mm: tuple[float, ...]
    size_mm: tuple[float, ...]
    filling: float  # volume over that of the bounding box
    supports: tuple[tuple[float, ...], ...]  # centres of the held faces
    actions: tuple[Action, ...]
    stiffness_mpa: float

    @classmethod
    def of(cls, request: FemRequest3D) -> PartSetup:
        nodes = np.asarray(request.mesh.nodes, dtype=np.float64)
        low = nodes.min(axis=0)
        size = nodes.max(axis=0) - low
        corners = nodes[np.asarray(request.mesh.cells, dtype=np.int64)[:, :4]]
        volume = np.sum(np.linalg.det(corners[:, 1:] - corners[:, :1])) / 6.0

        def centre(tags: Sequence[str]) -> tuple[float, ...]:
            return _rounded((_middle(request.mesh, nodes, tags) - low) / size)

        supports = []
        actions = []
        for bc in request.dirichlet_bcs:
            moved = [0.0, 0.0, 0.0]
            for axis, value in zip(bc.components, bc.values_mm, strict=True):
                moved["xyz".index(axis)] = value
            if any(moved):
                actions.append(Action("movement", centre(bc.face_tags), tuple(moved)))
            else:
                supports.append(centre(bc.face_tags))
        actions += [
            Action("load", centre(bc.face_tags), tuple(bc.traction_mpa))
            for bc in request.traction_bcs
            if any(bc.traction_mpa)
        ]
        if not actions:
            raise OtherPartError("nothing loads or moves the part")
        return cls(
            low_mm=tuple(low.tolist()),
            size_mm=tuple(size.tolist()),
            filling=float(volume / np.prod(size)),
            supports=tuple(supports),
            actions=tuple(actions),
            stiffness_mpa=reference_modulus(request.material),
        )

    def pushes(self) -> FloatArray:
        """The vectors of all actions, loads as a share of the stiffness."""
        return np.concatenate(
            [
                np.asarray(a.vector, dtype=np.float64)
                / (self.stiffness_mpa if a.kind == "load" else 1.0)
                for a in self.actions
            ]
        )

    def document(self) -> dict[str, Any]:
        return {
            "low_mm": list(self.low_mm),
            "size_mm": list(self.size_mm),
            "filling": self.filling,
            "supports": [list(c) for c in self.supports],
            "actions": [
                {"kind": a.kind, "centre": list(a.centre), "vector": list(a.vector)}
                for a in self.actions
            ],
            "stiffness_mpa": self.stiffness_mpa,
        }

    @classmethod
    def from_document(cls, doc: Mapping[str, Any]) -> PartSetup:
        return cls(
            low_mm=tuple(doc["low_mm"]),
            size_mm=tuple(doc["size_mm"]),
            filling=float(doc["filling"]),
            supports=tuple(tuple(c) for c in doc["supports"]),
            actions=tuple(
                Action(a["kind"], tuple(a["centre"]), tuple(a["vector"]))
                for a in doc["actions"]
            ),
            stiffness_mpa=float(doc["stiffness_mpa"]),
        )


def _rounded(values: FloatArray) -> tuple[float, ...]:
    return tuple(round(float(v), 9) for v in values)


def _middle(
    mesh: CanonicalMesh3D, nodes: FloatArray, tags: Sequence[str]
) -> FloatArray:
    """The middle of some faces, by area."""
    triangles = np.asarray(mesh.surface_triangles, dtype=np.int64)
    corners = nodes[
        triangles[[t for tag in tags for t in mesh.semantic_face_tags[tag]]]
    ]
    area = np.linalg.norm(
        np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0]), axis=1
    )
    return np.asarray(np.average(corners.mean(axis=1), axis=0, weights=area))


def _in_order(
    learned: Sequence[tuple[float, ...]], here: Sequence[tuple[float, ...]], what: str
) -> list[int]:
    """Which of the places ``here`` is each learned one."""
    if len(learned) != len(here):
        raise OtherPartError(
            f"it was trained with {len(learned)} {what}, and here are {len(here)}"
        )
    left = list(range(len(here)))
    order = []
    for place in learned:
        near = min(left, key=lambda i: math.dist(place, here[i]))
        if math.dist(place, here[near]) > _SAME_PLACE:
            raise OtherPartError(f"it was trained with {what} in other places")
        order.append(near)
        left.remove(near)
    return order


@dataclass(frozen=True, slots=True, eq=False)
class PartPrediction:
    displacement_mm: FloatArray  # (N, 3)
    #: What is outside the range the model was trained on, in words.
    outside: tuple[str, ...]
    #: How far off it is likely to be, relative to its size.
    expected_error: float


@dataclass(frozen=True, slots=True, eq=False)
class PartModel3D:
    """Displacement of one part, for any member of its family."""

    setup: PartSetup
    nodes: FloatArray  # of the mesh it was trained on
    cells: NDArray[np.int64]
    #: Directions in which the loads turn and shift against each other.
    turns: FloatArray  # (q, 3 per action)
    #: Smallest and largest value of each number in training: size of the loads, turns,
    #: proportions.
    ranges: FloatArray  # (1 + q + 3, 2)
    #: Farthest the direction of the loads was from the part's own in training.
    farthest_turn: FloatArray  # ()
    #: What the displacement is between the solved members: a regression, or the plain
    #: interpolation that it is measured against.
    regression: FieldRegression | FieldInterpolation
    #: How it was trained and how well it did on solves it had not seen.
    training: Mapping[str, Any]
    #: A finer mesh of the part, and what its solutions add to those of the coarse one.
    fine_nodes: FloatArray | None = None
    fine: FieldRegression | None = None

    @classmethod
    def fit(
        cls,
        base: FemRequest3D,
        members: Sequence[FemRequest3D],
        displacements_mm: Sequence[FloatArray],
        training: Mapping[str, Any] | None = None,
        *,
        field_model: type[FieldRegression | FieldInterpolation] = FieldRegression,
    ) -> PartModel3D:
        """Learn from solved ``members`` of the family of ``base``, on meshes like its own."""
        setup = PartSetup.of(base)
        size, pushes, stretch = (
            np.asarray(v)
            for v in zip(
                *(_numbers(setup, PartSetup.of(m)) for m in members), strict=True
            )
        )
        _, strength, turns = np.linalg.svd(
            pushes - pushes.mean(axis=0), full_matrices=False
        )
        # What else changes as the loads turn, such as their part along the first
        # direction, follows from the turn and is small beside it.
        turns = turns[strength > max(0.1 * float(strength[0]), 1.0e-9 * len(members))]
        numbers = np.concatenate((size[:, None], pushes @ turns.T, stretch), axis=1)
        ranges = np.stack((numbers.min(axis=0), numbers.max(axis=0)), axis=1)
        u = np.stack(
            [np.asarray(d, dtype=np.float64).ravel() for d in displacements_mm]
        )
        return cls(
            setup=setup,
            nodes=np.asarray(base.mesh.nodes, dtype=np.float64),
            cells=np.asarray(base.mesh.cells, dtype=np.int64),
            turns=turns,
            ranges=ranges,
            farthest_turn=np.max(np.linalg.norm(pushes, axis=1)),
            # Per unit of load, so that it is as good for small loads as for large ones.
            regression=field_model.fit(_scaled(numbers, ranges), u / size[:, None]),
            training=dict(training or {}),
        )

    def refined(
        self,
        base: FemRequest3D,
        members: Sequence[FemRequest3D],
        displacements_mm: Sequence[FloatArray],
    ) -> PartModel3D:
        """The same model, closer to the solutions on the mesh of ``base``.

        A few solved ``members`` on that mesh are enough: the difference from what the
        model says already is small and changes slowly from load to load.
        """
        plain = dataclasses.replace(self, fine_nodes=None, fine=None)
        at, missed = [], []
        for member, moved in zip(members, displacements_mm, strict=True):
            size, pushes, stretch = _numbers(self.setup, PartSetup.of(member))
            numbers = np.concatenate(([size], self.turns @ pushes, stretch))
            at.append(_scaled(numbers[None], self.ranges)[0])
            said = plain.predict(member).displacement_mm
            missed.append((np.asarray(moved) - said).ravel() / size)
        return dataclasses.replace(
            plain,
            fine_nodes=self._home(np.asarray(base.mesh.nodes), PartSetup.of(base)),
            fine=FieldRegression.fit(np.stack(at), np.stack(missed)),
        )

    def with_taught_loads(self, request: FemRequest3D) -> FemRequest3D:
        """``request`` under the loads that the family was built around."""
        here = PartSetup.of(request)
        _numbers(self.setup, here)  # refuses another part
        stiffer = here.stiffness_mpa / self.setup.stiffness_mpa
        new: dict[str, list[tuple[float, float, float]]] = {}
        for kind, factor in (("load", stiffer), ("movement", 1.0)):
            known = [a for a in self.setup.actions if a.kind == kind]
            given = [a for a in here.actions if a.kind == kind]
            order = _in_order(
                [a.centre for a in known], [a.centre for a in given], kind + "s"
            )
            new[kind] = [(0.0, 0.0, 0.0)] * len(given)
            for action, i in zip(known, order, strict=True):
                x, y, z = action.vector
                new[kind][i] = (factor * x, factor * y, factor * z)
        loads, moves = iter(new["load"]), iter(new["movement"])
        return dataclasses.replace(
            request,
            traction_bcs=tuple(
                dataclasses.replace(bc, traction_mpa=next(loads))
                if any(bc.traction_mpa)
                else bc
                for bc in request.traction_bcs
            ),
            dirichlet_bcs=tuple(
                _moved_to(bc, next(moves)) if any(bc.values_mm) else bc
                for bc in request.dirichlet_bcs
            ),
        )

    def _home(self, nodes: FloatArray, here: PartSetup) -> FloatArray:
        """The nodes of a part in the proportions that the model was trained on."""
        stretch = np.asarray(self.setup.size_mm) / np.asarray(here.size_mm)
        moved = (nodes - np.asarray(here.low_mm)) * stretch
        return np.asarray(np.asarray(self.setup.low_mm) + moved)

    def _same_nodes(self, there: FloatArray, known: FloatArray | None) -> bool:
        return (
            known is not None
            and there.shape == known.shape
            and np.allclose(there, known, atol=1.0e-9 * max(self.setup.size_mm))
        )

    def predict(self, request: FemRequest3D) -> PartPrediction:
        """How the part of ``request`` moves. :class:`OtherPartError` when it is another."""
        here = PartSetup.of(request)
        size, pushes, stretch = _numbers(self.setup, here)
        numbers = np.concatenate(([size], self.turns @ pushes, stretch))
        at = _scaled(numbers[None], self.ranges)[0]
        field = size * self.regression(at)
        there = self._home(np.asarray(request.mesh.nodes, dtype=np.float64), here)
        moved: FloatArray = field.reshape(-1, 3)
        if not self._same_nodes(there, self.nodes):
            mesh = TetMeshInterpolator.from_arrays(self.nodes, self.cells)
            moved = mesh.interpolate(moved, *mesh.nearest(there))
        if self.fine is not None and self._same_nodes(there, self.fine_nodes):
            moved = moved + size * self.fine(at).reshape(-1, 3)
        return PartPrediction(
            moved, self._outside(numbers, pushes), self.regression.expected_error(at)
        )

    def _outside(self, numbers: FloatArray, pushes: FloatArray) -> tuple[str, ...]:
        low, high = self.ranges[:, 0], self.ranges[:, 1]
        room = np.maximum(_MARGIN * (high - low), 2.0e-3)
        out = (numbers < low - room) | (numbers > high + room)
        names = []
        if out[0]:
            names.append(
                f"loads of {numbers[0]:.3g} times those it was trained around "
                f"(trained from {low[0]:.3g} to {high[0]:.3g})"
            )
        turned = float(np.linalg.norm(pushes))
        if np.any(out[1:-3]) or turned > 1.05 * float(self.farthest_turn) + 2.0e-3:
            names.append("the direction of the loads, or their share of each other")
        if np.any(out[-3:]):
            names.append("the proportions of the part")
        return tuple(names)

    # -- on disk -------------------------------------------------------------------------

    def _arrays(self) -> dict[str, NDArray[Any]]:
        return {
            "nodes": self.nodes,
            "cells": self.cells,
            "turns": self.turns,
            "ranges": self.ranges,
            "farthest_turn": self.farthest_turn,
            **{f"regression_{k}": v for k, v in self.regression.arrays().items()},
            **(
                {}
                if self.fine is None or self.fine_nodes is None
                else {
                    "fine_nodes": self.fine_nodes,
                    **{f"fine_{k}": v for k, v in self.fine.arrays().items()},
                }
            ),
        }

    @property
    def sha256(self) -> str:
        """Of everything a prediction depends on."""
        digest = hashlib.sha256(
            canonical_json_bytes(
                {"schema": PART_MODEL_3D_SCHEMA, "setup": self.setup.document()}
            )
        )
        for name, values in sorted(self._arrays().items()):
            array = np.ascontiguousarray(values)
            digest.update(f"{name}{array.dtype.str}{array.shape}".encode())
            digest.update(array.tobytes())
        return digest.hexdigest()

    def document(self) -> dict[str, Any]:
        return {
            "schema": PART_MODEL_3D_SCHEMA,
            "model_sha256": self.sha256,
            "setup": self.setup.document(),
            "training": dict(self.training),
        }

    def save(self, folder: Path) -> tuple[Path, Path]:
        """Write the model and its report. Both paths."""
        folder.mkdir(parents=True, exist_ok=True)
        weights, report = folder / _WEIGHTS, folder / _REPORT
        # numpy adds the ending when it is missing.
        fresh = folder / f".fresh-{_WEIGHTS}"
        np.savez(fresh, **self._arrays())  # type: ignore[arg-type]
        os.replace(fresh, weights)
        text = json.dumps(self.document(), indent=2, sort_keys=True, allow_nan=False)
        report.write_text(text + "\n", encoding="utf-8")
        return weights, report

    @classmethod
    def load(cls, folder: Path) -> PartModel3D | None:
        """The model kept in ``folder``, or ``None``. Refused when it was changed."""
        weights, report = folder / _WEIGHTS, folder / _REPORT
        if not weights.is_file() or not report.is_file():
            return None
        doc = json.loads(report.read_text(encoding="utf-8"))
        if doc.get("schema") != PART_MODEL_3D_SCHEMA:
            raise ValueError(f"{report.name} is no part model of this version")
        with np.load(weights, allow_pickle=False) as data:
            arrays = {k: np.asarray(data[k]) for k in data.files}
        model = cls(
            setup=PartSetup.from_document(doc["setup"]),
            nodes=arrays["nodes"],
            cells=arrays["cells"],
            turns=arrays["turns"],
            ranges=arrays["ranges"],
            farthest_turn=arrays["farthest_turn"],
            regression=_regression(arrays),
            training=doc["training"],
            fine_nodes=arrays.get("fine_nodes"),
            fine=FieldRegression.from_arrays(_under("fine_", arrays))
            if "fine_nodes" in arrays
            else None,
        )
        if model.sha256 != doc.get("model_sha256"):
            raise ValueError("the model does not have the hash its report gives")
        return model


def _under(prefix: str, arrays: Mapping[str, FloatArray]) -> dict[str, FloatArray]:
    return {
        k.removeprefix(prefix): v
        for k, v in arrays.items()
        if k.startswith(prefix) and k != "fine_nodes"
    }


def _regression(
    arrays: Mapping[str, FloatArray],
) -> FieldRegression | FieldInterpolation:
    kept = _under("regression_", arrays)
    # Only the interpolation keeps the solved fields themselves.
    if "fields" in kept:
        return FieldInterpolation.from_arrays(kept)
    return FieldRegression.from_arrays(kept)


def _moved_to(bc: DirichletBC3D, vector: tuple[float, ...]) -> DirichletBC3D:
    return dataclasses.replace(
        bc, values_mm=tuple(vector["xyz".index(axis)] for axis in bc.components)
    )


_WEIGHTS: Final = "model.npz"
_REPORT: Final = "report.json"


def _numbers(
    learned: PartSetup, here: PartSetup
) -> tuple[float, FloatArray, FloatArray]:
    """Where ``here`` is in the family: size and turn of the loads, and proportions."""
    if abs(here.filling / learned.filling - 1.0) > _SAME_FILLING:
        raise OtherPartError("it was trained on a part of another shape")
    _in_order(learned.supports, here.supports, "supports")
    vectors: list[FloatArray] = []
    references: list[FloatArray] = []
    for kind, what in (("load", "loads"), ("movement", "forced movements")):
        known = [a for a in learned.actions if a.kind == kind]
        given = [a for a in here.actions if a.kind == kind]
        order = _in_order([a.centre for a in known], [a.centre for a in given], what)
        if not known:
            continue
        reference = np.concatenate([a.vector for a in known])
        reference_size = float(np.linalg.norm(reference))
        soft = learned.stiffness_mpa / here.stiffness_mpa if kind == "load" else 1.0
        vector = soft * np.concatenate([given[i].vector for i in order])
        vectors.append(vector / reference_size)
        references.append(reference / reference_size)
    push, base = np.concatenate(vectors), np.concatenate(references)
    size = float(np.linalg.norm(push) / np.linalg.norm(base))
    stretch = np.asarray(here.size_mm) / np.asarray(learned.size_mm) - 1.0
    return size, push / size - base, stretch


def _scaled(numbers: FloatArray, ranges: FloatArray) -> FloatArray:
    """Each number from -1 to 1 over its range. Zero where it never changed."""
    half = 0.5 * (ranges[:, 1] - ranges[:, 0])
    changes = half > 1.0e-9
    middle = 0.5 * (ranges[:, 1] + ranges[:, 0])
    return np.asarray(((numbers - middle) / np.where(changes, half, 1.0))[:, changes])


__all__ = (
    "PART_MODEL_3D_SCHEMA",
    "Action",
    "OtherPartError",
    "PartModel3D",
    "PartPrediction",
    "PartSetup",
)
