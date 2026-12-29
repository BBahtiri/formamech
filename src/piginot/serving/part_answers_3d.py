"""Answer what a load does to a part from what was learned about it, without a solve.

The part model says how every node moves (:mod:`piginot.serving.part_model_3d`), and from
that the stresses follow exactly as a solver would report them. How far such an answer is
from the solver was measured on loads of the family that the model had not seen, and the
largest gaps give an error band that holds for a stated share of loads with a stated
confidence (:func:`~piginot.bounds.conformal.confident_bound`).

An answer is trusted only when everything the band rests on holds: the same mesh and
material, a load of the family, a state that is possible, forces about as well balanced as
in the test loads, and a band no wider than what was asked for. Anything else is for the
solver.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final

import numpy as np
from numpy.typing import NDArray

from piginot.bounds.conformal import confident_bound
from piginot.contracts import canonical_json_bytes
from piginot.fem.backend_3d import FemRequest3D
from piginot.fem.loaded_part_3d import DisplacedState, LoadedPart3D
from piginot.fem.part_family_3d import NotOfTheFamilyError, PartFamily, PartMembers
from piginot.serving.part_model_3d import OtherPartError, PartModel3D

FloatArray = NDArray[np.float64]

ANSWER_BANDS_SCHEMA: Final = "formamech.part-answer-bands-3d-v1"
BANDS_FILE: Final = "answer_bands.json"

#: What is said about a load, and in which unit.
QUANTITIES: Final[Mapping[str, str]] = {
    "max_displacement_mm": "mm",
    "peak_von_mises_mpa": "MPa",
    "quadrature_peak_von_mises_mpa": "MPa",
}
FIELDS: Final[Mapping[str, str]] = {"von_mises_mpa": "MPa", "displacement_mm": "mm"}
#: This far past the ends of the family, a load is still one of it (rounding only).
_EDGE: Final = 1.0e-6


def quantities_of(state: DisplacedState) -> dict[str, float]:
    return {
        "max_displacement_mm": float(
            np.max(np.linalg.norm(state.displacement_mm, axis=1))
        ),
        "peak_von_mises_mpa": float(np.max(state.nodal_von_mises_mpa)),
        "quadrature_peak_von_mises_mpa": state.quadrature_peak_von_mises_mpa,
    }


@dataclass(frozen=True, slots=True)
class AnswerBands:
    """How far the answers of a model are from the solver, on loads it had not seen."""

    model_sha256: str
    mesh_id: str
    material_sha256: str
    #: The loads the family is built around, and how far it goes from there.
    loads_sha256: str
    family: PartFamily
    #: At least ``coverage`` of the loads of the family are within the bands, with
    #: ``confidence``, each quantity taken by itself.
    coverage: float
    confidence: float
    #: Share of the part's nodes at which a field is within its band.
    share_of_part: float
    test_loads: int
    #: Half width of each band, relative to the answer.
    quantities: Mapping[str, float]
    #: The same for the fields, relative to the largest value in the part.
    fields: Mapping[str, float]
    #: Largest force that was out of balance in a test load, relative to the load.
    out_of_balance: float

    @classmethod
    def measure(
        cls,
        model: PartModel3D,
        base: FemRequest3D,
        family: PartFamily,
        tested: Sequence[tuple[FemRequest3D, FloatArray]],
        *,
        coverage: float = 0.9,
        confidence: float = 0.95,
        share_of_part: float = 0.95,
    ) -> tuple[AnswerBands, list[dict[str, float]]]:
        """Compare the model with solved loads it has not seen: the bands and each gap."""
        if not 0.5 <= share_of_part <= 1.0:
            raise ValueError("share_of_part must be from 0.5 to 1")
        gaps = gaps_to_solver(model, base, tested, share_of_part=share_of_part)
        alpha = 1.0 - coverage

        def band(name: str) -> float:
            return confident_bound([g[name] for g in gaps], alpha, confidence).bound

        bands = cls(
            model_sha256=model.sha256,
            mesh_id=base.mesh.mesh_id,
            material_sha256=_material_sha256(base),
            loads_sha256=_loads_sha256(base),
            family=family,
            coverage=float(coverage),
            confidence=float(confidence),
            share_of_part=float(share_of_part),
            test_loads=len(gaps),
            quantities={name: band(name) for name in QUANTITIES},
            fields={name: band(name) for name in FIELDS},
            out_of_balance=max(g["out_of_balance"] for g in gaps),
        )
        return bands, gaps

    @property
    def widest(self) -> float:
        """The widest band of a quantity."""
        return max(self.quantities.values())

    @property
    def half_widths(self) -> dict[str, float]:
        """Every band, by the name of its gap in :meth:`measure`."""
        return {**self.quantities, **self.fields}

    def document(self) -> dict[str, Any]:
        doc = {
            "schema": ANSWER_BANDS_SCHEMA,
            **{
                f.name: getattr(self, f.name)
                for f in dataclasses.fields(self)
                if f.name != "family"
            },
            "family": self.family.document(),
            "quantities": dict(self.quantities),
            "fields": dict(self.fields),
        }
        return {**doc, "bands_sha256": _sha256(doc)}

    @property
    def sha256(self) -> str:
        return str(self.document()["bands_sha256"])

    @classmethod
    def from_document(cls, doc: Mapping[str, Any]) -> AnswerBands:
        """Refused when it was changed."""
        body = {k: v for k, v in doc.items() if k != "bands_sha256"}
        if doc.get("schema") != ANSWER_BANDS_SCHEMA:
            raise ValueError("these are no answer bands of this version")
        if doc.get("bands_sha256") != _sha256(body):
            raise ValueError("the answer bands do not have the hash they give")
        values = {k: v for k, v in body.items() if k != "schema"}
        return cls(**{**values, "family": PartFamily(**values["family"])})

    def save(self, folder: Path) -> Path:
        path = folder / BANDS_FILE
        text = json.dumps(self.document(), indent=2, sort_keys=True, allow_nan=False)
        path.write_text(text + "\n", encoding="utf-8")
        return path

    @classmethod
    def load(cls, folder: Path) -> AnswerBands | None:
        path = folder / BANDS_FILE
        if not path.is_file():
            return None
        return cls.from_document(json.loads(path.read_text(encoding="utf-8")))


def gaps_to_solver(
    model: PartModel3D,
    base: FemRequest3D,
    tested: Sequence[tuple[FemRequest3D, FloatArray]],
    *,
    share_of_part: float = 0.95,
) -> list[dict[str, float]]:
    """How far the model is from the solver on each solved load, relative to the answer."""
    part = LoadedPart3D(base)
    gaps = []
    for request, moved in tested:
        there = part.under(request)
        gaps.append(_off_by(model, there, request, there.state(moved), share_of_part))
    return gaps


def _off_by(
    model: PartModel3D,
    part: LoadedPart3D,
    request: FemRequest3D,
    solved: DisplacedState,
    share: float,
) -> dict[str, float]:
    """:func:`gaps_between` of what the model says about ``part``, which is under ``request``."""
    moved = model.predict(request).displacement_mm
    return gaps_between(part.state(part.on_supports(moved)), solved, share)


def gaps_between(
    said: DisplacedState, solved: DisplacedState, share: float
) -> dict[str, float]:
    """How far one answer is from the solver, relative to the answer."""
    ours, true = quantities_of(said), quantities_of(solved)
    gaps = {k: abs(true[k] - v) / max(v, 1.0e-300) for k, v in ours.items()}
    for name, a, b in (
        ("von_mises_mpa", said.nodal_von_mises_mpa, solved.nodal_von_mises_mpa),
        (
            "displacement_mm",
            np.linalg.norm(said.displacement_mm, axis=1),
            np.linalg.norm(solved.displacement_mm, axis=1),
        ),
    ):
        # So that at this share of the nodes, and no fewer, the gap is no larger.
        gaps[name] = float(np.quantile(np.abs(a - b), share, method="higher")) / max(
            float(np.max(a)), 1.0e-300
        )
    gaps["out_of_balance"] = said.out_of_balance
    return gaps


@dataclass(frozen=True, slots=True)
class Check:
    """One condition of a trusted answer."""

    name: str
    passed: bool
    #: What was found, in words that follow "The solver was asked because".
    because: str = ""
    value: float | None = None
    limit: float | None = None

    def document(self) -> dict[str, Any]:
        return {
            k: v for k, v in dataclasses.asdict(self).items() if v not in ("", None)
        }


@dataclass(frozen=True, slots=True, eq=False)
class PartAnswer:
    """What the model says about one load, and whether that can be trusted."""

    checks: tuple[Check, ...]
    #: ``None`` when the model has nothing to say about this part.
    state: DisplacedState | None

    @property
    def trusted(self) -> bool:
        return self.state is not None and all(c.passed for c in self.checks)

    @property
    def doubts(self) -> tuple[str, ...]:
        failed = [c for c in self.checks if not c.passed]
        # What is wrong with a load of another kind follows from that.
        kind = [c for c in failed if c.name in ("same_part", "family")]
        return tuple(c.because for c in kind or failed)


class PartAnswers3D:
    """Answers for one part, from its model and the bands that were measured for it."""

    def __init__(
        self, model: PartModel3D, bands: AnswerBands, request: FemRequest3D
    ) -> None:
        """``request`` is the part as it is now, under any loads it was taught."""
        if bands.model_sha256 != model.sha256:
            raise ValueError("the bands were measured for another model")
        self.model, self.bands = model, bands
        #: Why no load of this part can be answered, if so.
        self._changed: Check | None = None
        if (request.mesh.mesh_id, _material_sha256(request)) != (
            bands.mesh_id,
            bands.material_sha256,
        ):
            self._changed = Check(
                "same_part",
                False,
                "the mesh or the material of the part has changed since the bands were "
                "measured",
            )
            return
        try:
            base = model.with_taught_loads(request)
        except OtherPartError as exc:
            self._changed = Check("same_part", False, f"the part has changed: {exc}")
            return
        if _loads_sha256(base) != bands.loads_sha256:
            self._changed = Check(
                "same_part", False, "the part is held or loaded in another way"
            )
            return
        self.base = base
        self.members = PartMembers(base, bands.family)
        self._part = LoadedPart3D(base)

    @property
    def changed(self) -> str | None:
        """Why the bands do not hold for the part as it is now, or ``None``."""
        return None if self._changed is None else self._changed.because

    def answer(self, request: FemRequest3D, *, tolerance: float) -> PartAnswer:
        """What the model says, with every check. ``tolerance`` is the widest band allowed."""
        if self._changed is not None:
            return PartAnswer((self._changed,), None)
        checks = [Check("same_part", True), self._of_the_family(request)]
        try:
            moved = self.model.predict(request).displacement_mm
            part = self._part.under(request)
        except ValueError as exc:
            checks.append(Check("answer", False, f"the model has no answer: {exc}"))
            return PartAnswer(tuple(checks), None)
        state = part.state(part.on_supports(moved))
        possible = math.isfinite(state.out_of_balance)
        checks.append(
            Check(
                "possible",
                possible,
                "" if possible else "the predicted shape turns material inside out",
                state.min_det_f,
                0.0,
            )
        )
        limit = self.bands.out_of_balance
        balanced = state.out_of_balance <= limit
        checks.append(
            Check(
                "balance",
                balanced,
                ""
                if balanced
                else "the forces in the predicted shape are further from balancing the "
                "load than in any test load",
                state.out_of_balance if possible else None,
                limit,
            )
        )
        narrow = self.bands.widest <= tolerance
        checks.append(
            Check(
                "tolerance",
                narrow,
                ""
                if narrow
                else f"the error band of ±{self.bands.widest:.2g} is wider than the "
                f"±{tolerance:.2g} asked for",
                self.bands.widest,
                tolerance,
            )
        )
        return PartAnswer(tuple(checks), state if possible else None)

    def gaps(self, request: FemRequest3D, solved: DisplacedState) -> dict[str, float]:
        """How far the model is from a later solve, counted as when the bands were measured."""
        if self._changed is not None:
            raise ValueError(self._changed.because)
        part = self._part.under(request)
        gaps = _off_by(self.model, part, request, solved, self.bands.share_of_part)
        return {name: gaps[name] for name in self.bands.half_widths}

    def _of_the_family(self, request: FemRequest3D) -> Check:
        try:
            place = self.members.place_of(request)
        except NotOfTheFamilyError as exc:
            return Check("family", False, str(exc))
        beyond = np.maximum(-place, place - 1.0)
        out = beyond > _EDGE
        if not np.any(out):
            return Check("family", True)
        names = dict.fromkeys(
            n for n, o in zip(self.members.names(), out, strict=True) if o
        )
        return Check(
            "family",
            False,
            f"{' and '.join(names)} {'is' if len(names) == 1 else 'are'} outside of what "
            "was learned",
            float(np.max(beyond)),
            0.0,
        )


def _sha256(doc: Mapping[str, Any]) -> str:
    return hashlib.sha256(canonical_json_bytes(dict(doc))).hexdigest()


def _material_sha256(request: FemRequest3D) -> str:
    return hashlib.sha256(repr(request.material).encode()).hexdigest()


def _loads_sha256(request: FemRequest3D) -> str:
    """Of the supports and the directions and sizes of the loads."""
    return _sha256(
        {
            "loads": [
                [list(bc.face_tags), [round(float(v), 9) for v in bc.traction_mpa]]
                + (["pin"] if bc.pin else [])
                for bc in request.traction_bcs
            ],
            "supports": [
                [
                    list(bc.face_tags),
                    list(bc.components),
                    [round(float(v), 9) for v in bc.values_mm],
                ]
                for bc in request.dirichlet_bcs
            ],
        }
    )


__all__ = (
    "ANSWER_BANDS_SCHEMA",
    "BANDS_FILE",
    "FIELDS",
    "QUANTITIES",
    "AnswerBands",
    "Check",
    "PartAnswer",
    "PartAnswers3D",
    "quantities_of",
    "gaps_to_solver",
)
