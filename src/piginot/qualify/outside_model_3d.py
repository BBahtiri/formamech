"""Check a model built elsewhere against the solver, on load cases of one part.

FormaMech writes the load cases (:func:`write_test`). The model answers them wherever it
runs, and its answers come back as arrays (:func:`read_predictions`): nothing of it is run
here. The solver solves the same cases, and :func:`compare` sets the two side by side and
says whether the forces of each answer balance. The verdict and the tamper-evident dossiers
are those of :mod:`piginot.qualify.external` (:func:`assess`).

A gap is how far the solver is from the model's answer, relative to that answer, as for
FormaMech's own quick answers. So a band of 5 % reads "the solver's value is within 5 % of
what the model says".
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import math
import zipfile
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Final

import numpy as np
from numpy.typing import NDArray

from piginot import __version__
from piginot.bounds.picp import PhysicsInformedConformalCalibrator
from piginot.contracts.canonical import canonical_json_bytes
from piginot.fem.backend_3d import (
    FemRequest3D,
    assemble_surface_tractions_3d,
    face_node_indices_3d,
)
from piginot.fem.loaded_part_3d import DisplacedState, LoadedPart3D
from piginot.fem.part_family_3d import PartFamily, PartMembers
from piginot.fem.tangent_assembly_3d import MIN_DET_F
from piginot.qualify.external import (
    ExternalQualificationDossier,
    qualify_external_from_document,
)
from piginot.serving.part_answers_3d import gaps_between, quantities_of

FloatArray = NDArray[np.float64]

TEST_SCHEMA: Final = "formamech.outside-model-test-3d-v1"
TEST_FILE: Final = "test.json"
CASES_FILE: Final = "cases.npz"
PRACTICE_FILE: Final = "practice.npz"
SPLITS: Final = ("calibration", "validation", "holdout")
#: Share of the part's nodes that a field gap is stated for.
SHARE_OF_PART: Final = 0.95
#: A gap this large says that there is no answer to compare.
_NO_ANSWER: Final = 1.0e3
#: A held-out load is sent to the solver when its force balance is this many times
#: worse than the worst one seen while calibrating.
_UNLIKE_CALIBRATION: Final = 2.0
#: Below this share of the load, a force out of balance is no reason to distrust.
_IN_BALANCE: Final = 0.01
#: The draws of the test loads, apart from those of FormaMech's own models.
_TEST_DRAW: Final = 41

#: What is compared, by its name in the report: its name in a solved state, and its unit.
QUANTITIES: Final[Mapping[str, tuple[str, str]]] = {
    "peak_von_mises": ("peak_von_mises_mpa", "MPa"),
    "max_displacement": ("max_displacement_mm", "mm"),
}

LIMITS: Final = (
    "The reference is the solver on the same mesh. Agreement with it says nothing about "
    "the mesh, the material model or a test in the lab.",
    "The coverage holds for new loads drawn the same way as these. It is a statistical "
    "statement, not a bound on the worst case.",
    "One part, with its supports and the faces its loads act on. For another part, mesh, "
    "material or kind of load this check says nothing.",
    "The test is blind only if the model did not learn from these loads or their solutions.",
)


class PredictionsError(ValueError):
    """The predictions can not be compared with this test."""


class TestChangedError(ValueError):
    """The test is not the one that was written, or the part is no longer the one it is of."""


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def material_document(request: FemRequest3D) -> dict[str, Any]:
    material = request.material
    return {
        "name": material.name,
        "model": material.model,
        "properties": {
            name: {"value": float(q.value), "unit": str(q.unit.value)}
            for name, q in material.properties.items()
        },
    }


# -- the load cases --------------------------------------------------------------------------


def draw_cases(
    own: FemRequest3D, family: PartFamily, counts: Mapping[str, int], seed: int
) -> list[tuple[str, str, FemRequest3D]]:
    """``(case_id, split, request)`` of every load of the test.

    Drawn at random and evenly, so that the splits are alike.
    """
    members = PartMembers(own, family)
    splits = [split for split in SPLITS for _ in range(counts.get(split, 0))]
    places = np.random.default_rng([seed, _TEST_DRAW]).random(
        (len(splits), members.numbers)
    )
    cases = []
    for i, (split, place) in enumerate(zip(splits, places, strict=True)):
        name = f"case-{i:03d}"
        cases.append((name, split, members.member(place, name)))
    return cases


def draw_practice(
    own: FemRequest3D, family: PartFamily, count: int, seed: int
) -> list[tuple[str, FemRequest3D]]:
    """Loads that are solved and handed out with their answers. None of them is tested."""
    members = PartMembers(own, family, seed=seed + 1)
    return [
        (
            f"practice-{i:03d}",
            members.member(place, f"practice-{i:03d}"),
        )
        for i, place in enumerate(members.places(count))
    ]


def _loaded_faces(own: FemRequest3D) -> tuple[str, ...]:
    return tuple(sorted({tag for bc in own.traction_bcs for tag in bc.face_tags}))


def _held(request: FemRequest3D) -> tuple[NDArray[np.bool_], FloatArray]:
    """Which displacements are prescribed, ``(N, 3)``, and their values."""
    held = np.zeros((len(request.mesh.nodes), 3), dtype=bool)
    values = np.zeros((len(request.mesh.nodes), 3))
    for bc in request.dirichlet_bcs:
        nodes = list(face_node_indices_3d(request.mesh, bc.face_tags))
        for axis, value in zip(bc.components, bc.values_mm, strict=True):
            held[nodes, "xyz".index(axis)] = True
            values[nodes, "xyz".index(axis)] = value
    return held, values


def case_arrays(
    own: FemRequest3D, named: Sequence[tuple[str, FemRequest3D]]
) -> dict[str, Any]:
    """What a model gets to know of the part and of each load: no answer among it."""
    mesh = own.mesh
    faces = _loaded_faces(own)
    held_faces = tuple(
        sorted({tag for bc in own.dirichlet_bcs for tag in bc.face_tags})
    )
    tractions = np.zeros((len(named), len(faces), 3))
    forces = np.zeros((len(named), len(mesh.nodes), 3))
    moved = np.zeros((len(named), len(mesh.nodes), 3))
    for k, (_, request) in enumerate(named):
        for bc in request.traction_bcs:
            for tag in bc.face_tags:
                tractions[k, faces.index(tag)] += bc.traction_mpa
        forces[k] = assemble_surface_tractions_3d(request.mesh, request.traction_bcs)
        moved[k] = _held(request)[1]
    arrays: dict[str, Any] = {
        "nodes_mm": np.asarray(mesh.nodes, dtype=np.float64),
        "cells": np.asarray(mesh.cells, dtype=np.int64),
        "held": _held(own)[0],
        "case_id": np.asarray([name for name, _ in named], dtype=np.str_),
        "face_name": np.asarray(faces, dtype=np.str_),
        "face_traction_mpa": tractions,
        "nodal_force_n": forces,
        "held_displacement_mm": moved,
    }
    for tag in (*faces, *held_faces):
        arrays[f"face_nodes__{tag}"] = np.asarray(
            face_node_indices_3d(mesh, (tag,)), dtype=np.int64
        )
    return arrays


@dataclass(frozen=True, slots=True, eq=False)
class ModelTest:
    """A test as it was written: its document and which case is of which split."""

    folder: Path
    document: Mapping[str, Any]
    case_ids: tuple[str, ...]
    splits: tuple[str, ...]

    @property
    def sha256(self) -> str:
        return str(self.document["test_sha256"])

    @property
    def family(self) -> PartFamily:
        return PartFamily(**self.document["family"])

    @property
    def nodes(self) -> int:
        return int(self.document["part"]["nodes"])

    def count(self, split: str) -> int:
        return self.splits.count(split)

    def cases(self, own: FemRequest3D) -> list[tuple[str, str, FemRequest3D]]:
        """The loads of the test on the part as it is now.

        :class:`TestChangedError` when the part is not the one the test is of.
        """
        cases = draw_cases(
            own,
            self.family,
            self.document["cases"],
            int(self.document["seed"]),
        )
        with np.load(self.folder / CASES_FILE, allow_pickle=False) as kept:
            now = case_arrays(own, [(name, request) for name, _, request in cases])
            same = set(now) == set(kept.files) and all(
                now[key].shape == kept[key].shape
                and (
                    np.array_equal(now[key], kept[key])
                    if now[key].dtype.kind in "biuU"
                    else np.allclose(now[key], kept[key], rtol=1.0e-9, atol=1.0e-9)
                )
                for key in kept.files
            )
        part = self.document["part"]
        if not same or part["material"] != material_document(own):
            raise TestChangedError(
                "the part, its mesh, material, supports or loads changed since this "
                "test was written. Write a new test"
            )
        return cases


def write_test(
    folder: Path,
    own: FemRequest3D,
    *,
    family: PartFamily,
    counts: Mapping[str, int],
    seed: int,
    part_arguments: Mapping[str, Any],
    practice: Sequence[tuple[str, FemRequest3D, FloatArray]] = (),
) -> ModelTest:
    """Write the load cases, and the solved practice loads if there are any."""
    cases = draw_cases(own, family, counts, seed)
    named = [(name, request) for name, _, request in cases]
    folder.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(folder / CASES_FILE, **case_arrays(own, named))
    files = [CASES_FILE]
    (folder / PRACTICE_FILE).unlink(missing_ok=True)
    if practice:
        part = LoadedPart3D(own)
        states = [part.under(request).state(moved) for _, request, moved in practice]
        np.savez_compressed(
            folder / PRACTICE_FILE,
            **case_arrays(own, [(name, request) for name, request, _ in practice]),
            displacement_mm=np.stack([s.displacement_mm for s in states]),
            von_mises_mpa=np.stack([s.nodal_von_mises_mpa for s in states]),
        )
        files.append(PRACTICE_FILE)
    document: dict[str, Any] = {
        "schema": TEST_SCHEMA,
        "formamech_version": __version__,
        "created_utc": datetime.now(tz=UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "units": {"length": "mm", "force": "N", "stress": "MPa"},
        "part": {
            "nodes": len(own.mesh.nodes),
            "cells": len(own.mesh.cells),
            "cell_type": own.mesh.cell_type.value,
            "material": material_document(own),
            "loaded_faces": list(_loaded_faces(own)),
            "arguments": dict(part_arguments),
        },
        "family": family.document(),
        "seed": seed,
        "cases": {split: int(counts.get(split, 0)) for split in SPLITS},
        "practice_cases": len(practice),
        "files": {name: _sha256((folder / name).read_bytes()) for name in files},
        "answer": {
            "file": "an .npz file",
            "case_id": f"the {len(named)} names of case_id in {CASES_FILE}, in any order",
            "displacement_mm": "(cases, nodes, 3), in the order of nodes_mm",
            "von_mises_mpa": "(cases, nodes): optional, or alone without a displacement",
        },
    }
    document["test_sha256"] = _sha256(canonical_json_bytes(document))
    (folder / TEST_FILE).write_text(
        json.dumps(document, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return read_test(folder)


def read_test(folder: Path) -> ModelTest:
    """Read a test, and refuse it when it was changed."""
    path = folder / TEST_FILE
    if not path.is_file():
        raise FileNotFoundError(
            f"no test in {folder.name}. Write one first (validate.prepare_model_test_3d)"
        )
    document = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(document, dict) or document.get("schema") != TEST_SCHEMA:
        raise TestChangedError(f"{TEST_FILE} is no test of this version")
    body = {k: v for k, v in document.items() if k != "test_sha256"}
    if document.get("test_sha256") != _sha256(canonical_json_bytes(body)):
        raise TestChangedError(f"{TEST_FILE} does not have the hash it gives")
    for name, expected in document["files"].items():
        file = folder / name
        if not file.is_file() or _sha256(file.read_bytes()) != expected:
            raise TestChangedError(f"{name} of the test is missing or was changed")
    with np.load(folder / CASES_FILE, allow_pickle=False) as data:
        ids = tuple(str(v) for v in data["case_id"])
    splits = tuple(
        split for split in SPLITS for _ in range(int(document["cases"][split]))
    )
    return ModelTest(folder, document, ids, splits)


# -- the answers of the model ----------------------------------------------------------------


@dataclass(frozen=True, slots=True, eq=False)
class Predictions:
    """The answers of a model, in the order of the cases of the test."""

    displacement_mm: FloatArray | None  # (K, N, 3)
    von_mises_mpa: FloatArray | None  # (K, N)
    sha256: str


def read_predictions(path: Path, test: ModelTest) -> Predictions:
    """Read the answers. :class:`PredictionsError` says what is wrong with them."""
    if not path.is_file():
        raise FileNotFoundError(f"no predictions at {path.name}")
    try:
        with np.load(path, allow_pickle=False) as data:
            arrays = {
                name: np.asarray(data[name])
                for name in ("case_id", "displacement_mm", "von_mises_mpa")
                if name in data.files
            }
    except (ValueError, OSError, zipfile.BadZipFile) as exc:
        raise PredictionsError(f"{path.name} is no readable .npz file: {exc}") from exc
    if "case_id" not in arrays:
        raise PredictionsError("the predictions have no case_id array")
    given = [str(v) for v in arrays["case_id"].ravel()]
    wanted = set(test.case_ids)
    if len(set(given)) != len(given) or set(given) != wanted:
        missing = sorted(wanted - set(given))
        unknown = sorted(set(given) - wanted)
        raise PredictionsError(
            "case_id must name every case of the test once. "
            f"Missing: {', '.join(missing[:5]) or 'none'} ({len(missing)}). "
            f"Not of the test: {', '.join(unknown[:5]) or 'none'} ({len(unknown)})."
        )
    order = [given.index(name) for name in test.case_ids]
    cases, nodes = len(test.case_ids), test.nodes

    def field(name: str, shape: tuple[int, ...]) -> FloatArray | None:
        if name not in arrays:
            return None
        if arrays[name].shape != shape or arrays[name].dtype.kind not in "fiu":
            raise PredictionsError(
                f"{name} must be numbers of shape {shape}, got "
                f"{arrays[name].dtype} {arrays[name].shape}"
            )
        values = np.asarray(arrays[name], dtype=np.float64)[order]
        if not np.all(np.isfinite(values)):
            raise PredictionsError(f"{name} has values that are not finite numbers")
        return values

    displacement = field("displacement_mm", (cases, nodes, 3))
    von_mises = field("von_mises_mpa", (cases, nodes))
    if displacement is None and von_mises is None:
        raise PredictionsError(
            "the predictions need displacement_mm, von_mises_mpa or both"
        )
    if von_mises is not None and float(von_mises.min()) < 0.0:
        raise PredictionsError("von_mises_mpa has negative values")
    return Predictions(displacement, von_mises, _sha256(path.read_bytes()))


def load_keys(
    own: FemRequest3D, named: Sequence[tuple[str, FemRequest3D]]
) -> list[str]:
    """A short hash of each load on the part, to know it again in another test."""
    arrays = case_arrays(own, named)
    nodes = arrays["nodes_mm"].tobytes()
    return [_sha256(nodes + load.tobytes())[:16] for load in arrays["nodal_force_n"]]


# -- the two side by side --------------------------------------------------------------------


@dataclass(frozen=True, slots=True, eq=False)
class CaseCheck:
    """One load: what the solver found, what the model said, and how far apart."""

    case_id: str
    split: str
    solver: Mapping[str, float]
    model: Mapping[str, float]
    gaps: Mapping[str, float]
    #: Force out of balance relative to the loads; ``None`` without a displacement.
    out_of_balance: float | None
    min_det_f: float | None
    #: How far the model's displacement was from the supports, before it was put there.
    support_error_mm: float | None
    #: Elements turned inside out: no part can look like this.
    impossible: bool
    #: A held node was moved by more than the tolerance times the largest displacement.
    off_supports: bool
    #: The fields of the answer and of the solver, for the viewer.
    said: DisplacedState
    #: ``None`` where the solver found no solution.
    solved: DisplacedState | None

    @property
    def rejected(self) -> bool:
        """No gap to speak of: the case counts against the model."""
        return self.impossible or self.off_supports or self.solved is None

    def document(self) -> dict[str, Any]:
        return {
            "case_id": self.case_id,
            "split": self.split,
            "solver": dict(self.solver),
            "model": dict(self.model),
            "gap": dict(self.gaps),
            "out_of_balance": self.out_of_balance,
            "min_det_f": self.min_det_f,
            "support_error_mm": self.support_error_mm,
            "impossible": self.impossible,
            "off_supports": self.off_supports,
            "solved": self.solved is not None,
        }


def _capped(value: float) -> float:
    return min(value, _NO_ANSWER) if math.isfinite(value) else _NO_ANSWER


def compare(
    own: FemRequest3D,
    cases: Sequence[tuple[str, str, FemRequest3D]],
    predictions: Predictions,
    references: Sequence[FloatArray | None],
    tolerance: float,
) -> list[CaseCheck]:
    """Every load of the test, with ``None`` in ``references`` where the solver failed.

    A calibration or held-out load without a solution is kept and counts against the
    model: leaving it out would judge the model only on the loads that are easy.
    """
    part = LoadedPart3D(own)
    checks = []
    for k, ((name, split, request), reference) in enumerate(
        zip(cases, references, strict=True)
    ):
        if reference is None and split == "validation":
            continue
        there = part.under(request)
        solved = None if reference is None else there.state(reference)
        stress = None
        if predictions.von_mises_mpa is not None:
            stress = predictions.von_mises_mpa[k]
        if predictions.displacement_mm is None:
            assert stress is not None
            moved = np.zeros((len(stress), 3)) if reference is None else reference
            said = DisplacedState(moved, stress, float(np.max(stress)), 1.0, 0.0)
            balance = det = support = None
            impossible = False
        else:
            moved = predictions.displacement_mm[k]
            on_supports = there.on_supports(moved)
            support = float(np.max(np.abs(on_supports - moved)))
            said = there.state(on_supports)
            det = said.min_det_f
            impossible = not det > MIN_DET_F
            balance = None if impossible else said.out_of_balance
            if stress is not None:
                said = dataclasses.replace(said, nodal_von_mises_mpa=stress)
            elif impossible:
                # The solver's formula has no stress there.
                said = dataclasses.replace(
                    said, nodal_von_mises_mpa=np.zeros(len(moved))
                )
        quantities = ["peak_von_mises"]
        fields = {"von_mises_field": "von_mises_mpa"}
        if predictions.displacement_mm is not None:
            quantities.append("max_displacement")
            fields["displacement_field"] = "displacement_mm"
        keys = {q: QUANTITIES[q][0] for q in quantities}
        ours = quantities_of(said)
        true = {} if solved is None else quantities_of(solved)
        largest = (true or ours)["max_displacement_mm"]
        off_supports = support is not None and support > tolerance * largest
        gap_to = (
            None
            if solved is None or impossible or off_supports
            else gaps_between(said, solved, SHARE_OF_PART)
        )
        gaps = {
            label: _NO_ANSWER if gap_to is None else _capped(gap_to[key])
            for label, key in (*keys.items(), *fields.items())
        }
        checks.append(
            CaseCheck(
                case_id=name,
                split=split,
                solver={key: true[key] for key in keys.values() if true},
                model={key: ours[key] for key in keys.values()},
                gaps=gaps,
                out_of_balance=balance,
                min_det_f=det,
                support_error_mm=support,
                impossible=impossible,
                off_supports=off_supports,
                said=said,
                solved=solved,
            )
        )
    return checks


# -- the verdict -----------------------------------------------------------------------------


@dataclass(frozen=True, slots=True, eq=False)
class Assessed:
    """One quantity: the study the dossier was made from, and what it says."""

    quantity: str
    study: Mapping[str, Any]
    dossier: ExternalQualificationDossier
    #: ``case_id`` of the held-out cases that the model can answer within the tolerance.
    answered: tuple[str, ...]
    #: Of those, the ones that the solver found to be further off than that.
    wrongly_answered: tuple[str, ...]
    #: Held-out cases sent to the solver because their balance is unlike calibration.
    unlike_calibration: tuple[str, ...]

    def summary(self, checks: Sequence[CaseCheck], tolerance: float) -> dict[str, Any]:
        held = [c for c in checks if c.split == "holdout"]
        gaps = [c.gaps[self.quantity] for c in held if not c.rejected]
        holdout = self.dossier.picp_holdout
        return {
            "verdict": self.dossier.verdict.value,
            "held_out_cases": len(held),
            "not_comparable": len(held) - len(gaps),
            "within_tolerance": sum(g <= tolerance for g in gaps),
            "median_gap": float(np.median(gaps)) if gaps else None,
            "worst_gap": float(np.max(gaps)) if gaps else None,
            # ``None`` when too many calibration loads could not be compared.
            "band": (
                holdout.mean_half_width
                if holdout.mean_half_width < 0.5 * _NO_ANSWER
                else None
            ),
            "coverage_on_held_out": holdout.empirical_coverage,
            "answered_by_model": len(self.answered),
            "sent_to_solver": len(held) - len(self.answered),
            "wrongly_answered": len(self.wrongly_answered),
            "dossier_sha256": self.dossier.dossier_sha256,
        }


def assess(
    checks: Sequence[CaseCheck],
    *,
    metadata: Mapping[str, Any],
    tolerance: float,
    coverage: float,
    max_solver_share: float,
    economics: Mapping[str, float] | None = None,
) -> list[Assessed]:
    """A dossier for every quantity the model answered, on the splits of the test."""
    by_split = {s: [c for c in checks if c.split == s] for s in SPLITS}
    checked_balance = checks[0].min_det_f is not None
    held = by_split["holdout"]
    seen = [
        c.out_of_balance
        for c in (*by_split["calibration"], *by_split["validation"])
        if c.out_of_balance is not None and not c.rejected
    ]
    limit = max(_UNLIKE_CALIBRATION * max(seen), _IN_BALANCE) if seen else math.inf
    unlike = tuple(
        c.case_id
        for c in held
        if not c.rejected and c.out_of_balance is not None and c.out_of_balance > limit
    )
    studies = []
    for quantity in (q for q in QUANTITIES if q in checks[0].gaps):
        key, unit = QUANTITIES[quantity]

        def arrays(cases: Sequence[CaseCheck], key: str = key) -> dict[str, Any]:
            return {
                # The solver's value as a multiple of the model's: 1 is agreement.
                "y_true": [
                    1.0 + _NO_ANSWER
                    if c.rejected
                    else min(
                        c.solver[key] / max(c.model[key], 1.0e-300), 1.0 + _NO_ANSWER
                    )
                    for c in cases
                ],
                "y_pred": [1.0] * len(cases),
                "residuals": [c.out_of_balance or 0.0 for c in cases],
            }

        policy: dict[str, Any] = {
            "alpha": round(1.0 - coverage, 9),
            "normalize_residual": True,
            "tolerance": tolerance,
            "max_fallback_rate": max_solver_share,
            "max_width_inflation": None,
            "max_wrong_answer_rate": round(1.0 - coverage, 9),
            "require_physical_admissibility": checked_balance,
        }
        if not (checked_balance and by_split["validation"]):
            # Nothing to choose the weight of the force balance with.
            policy["lam"] = 0.0
        study: dict[str, Any] = {
            "metadata": {**metadata, "qoi_name": f"{quantity}_solver_over_model"}
            | {"unit": "ratio"},
            "policy": policy,
            "calibration": arrays(by_split["calibration"]),
            "holdout": {
                **arrays(held),
                "ood_flags": [c.rejected or c.case_id in unlike for c in held],
            },
            "cases": [
                {
                    "case_id": c.case_id,
                    "split": c.split,
                    "solver": c.solver.get(key),
                    "model": c.model[key],
                    "unit": unit,
                }
                for c in checks
            ],
        }
        if by_split["validation"]:
            study["validation"] = arrays(by_split["validation"])
        if checked_balance:
            study["admissibility"] = {
                "min_det_f": min(c.min_det_f for c in checks if c.min_det_f is not None)
            }
        if economics:
            study["economics"] = dict(economics)
        dossier = qualify_external_from_document(study)
        intervals = PhysicsInformedConformalCalibrator.predict_intervals(
            dossier.picp_calibration,
            study["holdout"]["y_pred"],
            study["holdout"]["residuals"],
            tolerance=tolerance,
            ood_flags=study["holdout"]["ood_flags"],
        )
        answered = [
            c
            for c, send in zip(held, intervals.escalate_to_fem, strict=True)
            if not send
        ]
        studies.append(
            Assessed(
                quantity=quantity,
                study=study,
                dossier=dossier,
                answered=tuple(c.case_id for c in answered),
                wrongly_answered=tuple(
                    c.case_id for c in answered if c.gaps[quantity] > tolerance
                ),
                unlike_calibration=unlike,
            )
        )
    return studies


__all__ = (
    "CASES_FILE",
    "LIMITS",
    "PRACTICE_FILE",
    "QUANTITIES",
    "SHARE_OF_PART",
    "SPLITS",
    "TEST_FILE",
    "TEST_SCHEMA",
    "Assessed",
    "CaseCheck",
    "ModelTest",
    "Predictions",
    "PredictionsError",
    "TestChangedError",
    "assess",
    "case_arrays",
    "compare",
    "load_keys",
    "draw_cases",
    "draw_practice",
    "material_document",
    "read_predictions",
    "read_test",
    "write_test",
)
