"""Teach a :class:`~piginot.serving.part_model_3d.PartModel3D` its part.

The family of a part is the part itself under smaller and larger loads, with the loads
turned and shifted against each other, and in other proportions. Members are drawn evenly
from it and solved, on a mesh as coarse as serves. As soon as there are enough of them, the
model starts the solves that are still to come, so the later ones cost a third.

At the end it is tried on members it has not seen: each is solved twice, from the undeformed
part and from the prediction, and both have to give the same answer.
"""

from __future__ import annotations

import dataclasses
import math
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Final

import numpy as np
import torch
from numpy.typing import NDArray

from piginot.training.parametric_3d_progress import (
    TrainingControl,
    TrainingProgressStore,
    TrainingStoppedAtTimeLimit,
    array_digest,
    binding_hash,
)

if TYPE_CHECKING:
    from piginot.fem.part_family_3d import PartFamily
    from piginot.serving.part_answers_3d import AnswerBands

FloatArray = NDArray[np.float64]

#: Of the members, the share that may fail before the family is given up.
_MAY_FAIL: Final = 0.25


@dataclass(slots=True)
class _Log:
    """What a run has behind it, kept so that a later call can go on from there."""

    store: TrainingProgressStore | None
    seconds: float = 0.0
    failed: list[int] = field(default_factory=list)
    tried: list[dict[str, Any]] = field(default_factory=list)

    @classmethod
    def resume(cls, store: TrainingProgressStore | None) -> _Log:
        kept = None if store is None else store.checkpoint()
        if kept is None:
            return cls(store)
        log = kept.meta["log"]
        return cls(store, log["seconds"], list(log["failed"]), list(log["tried"]))

    def keep(self) -> None:
        if self.store is not None:
            log = {
                "seconds": self.seconds,
                "failed": self.failed,
                "tried": self.tried,
            }
            self.store.save_checkpoint({"log": log}, {"kept": torch.ones(1)})


@dataclass(slots=True)
class _Solves:
    """Solves members one after the other, keeps each, and stops before time is up."""

    solver: Any
    control: TrainingControl
    log: _Log
    #: What to say when the time for one call has run out, from the members done so far.
    stopped: Callable[[int], TrainingStoppedAtTimeLimit]

    def solve(self, request: Any, model: Any | None) -> Any:
        """From the prediction of ``model``, or from the undeformed part."""
        from piginot.fem.starting_guess_3d import Start, solve_from_best_start

        if self.control.charge_solve is not None:
            self.control.charge_solve(1)
        if model is None:
            return self.solver.solve(request)
        guess = model.predict(request)
        return solve_from_best_start(
            self.solver,
            request,
            [Start("trained_model", guess.displacement_mm, guess.expected_error)],
        )

    def member(self, i: int, request: Any, model: Any | None) -> FloatArray | None:
        """Displacement of member ``i``, kept from an earlier call or solved now.

        ``None`` when it has no solution.
        """
        store, log = self.log.store, self.log
        moved = None if store is None else store.anchor(f"{i:03d}")
        if moved is not None or i in log.failed:
            return moved
        if not self.control.room_for_a_solve():
            raise self.stopped(i)
        began = time.monotonic()
        result = self.solve(request, model)
        self.control.timed_solve(began)
        log.seconds += time.monotonic() - began
        if result.converged:
            moved = np.asarray(result.nodal_displacement, dtype=np.float64)
            if store is not None:
                store.save_anchor(f"{i:03d}", moved)
        else:
            log.failed.append(i)
        log.keep()
        return moved


def recommended_solves(numbers: int) -> int:
    """Members to learn from, for a family with so many free numbers."""
    return max(16, 5 * numbers)


def _binding(
    base: Any, family: PartFamily, solves: int, held_out: int, seed: int
) -> str:
    """What a run has to share with an earlier one to go on from it."""
    return binding_hash(
        {
            "part_model": base.request_hash,
            "mesh": array_digest(base.mesh.nodes, base.mesh.cells),
            "material": repr(base.material),
            "family": family.document(),
            "solves": solves,
            "held_out": held_out,
            "seed": seed,
        }
    )


def solves_kept(
    base: Any,
    *,
    family: PartFamily,
    solves: int,
    held_out: int,
    seed: int,
    store_root: Path,
) -> int:
    """Solves that :func:`train_part_model` has behind it when it stopped half way."""
    store = TrainingProgressStore(
        store_root, _binding(base, family, solves, held_out, seed)
    )
    if not store.directory.is_dir():
        return 0
    log = _Log.resume(store)
    done = sum(store.anchor(f"{i:03d}") is not None for i in range(solves))
    return done + len(log.failed) + 2 * len(log.tried)


def train_part_model(
    base: Any,
    *,
    family: PartFamily | None = None,
    solves: int | None = None,
    held_out: int = 4,
    seed: int = 0,
    solver: Any = None,
    control: TrainingControl | None = None,
) -> Any:
    """Solve members of the family of ``base`` and learn from them.

    Returns a :class:`~piginot.serving.part_model_3d.PartModel3D` whose ``training`` says
    what it cost and how it did on the ``held_out`` members. With a ``control`` that has a
    deadline it stops before it, and the same call goes on from there.
    """
    from piginot.fem.backend_3d import TorchFemBackend3D
    from piginot.fem.part_family_3d import PartFamily, PartMembers
    from piginot.serving.part_model_3d import PartModel3D

    family = PartFamily() if family is None else family
    members = PartMembers(base, family, seed=seed)
    count = recommended_solves(members.numbers) if solves is None else solves
    if count < members.numbers + 4:
        raise ValueError(
            f"this family has {members.numbers} free numbers: {members.numbers + 4} "
            "solves are the least to learn from"
        )
    if held_out < 1:
        raise ValueError("held_out must be at least 1")
    control = TrainingControl() if control is None else control
    places = members.places(count + held_out)
    store = control.bind(_binding(base, family, count, held_out, seed))
    log = _Log.resume(store)
    requests: list[Any] = []
    fields: list[FloatArray] = []
    model: PartModel3D | None = None
    # As soon as there are twice as many examples as the trend has terms.
    refit = 2 * (members.numbers + 1)

    def stopped(done: int) -> TrainingStoppedAtTimeLimit:
        left = count + held_out - done
        return TrainingStoppedAtTimeLimit(
            f"{done} of {count + held_out} members of the part's family are solved and "
            f"kept. Call again with the same arguments to solve the other {left}.",
            {
                "anchors_done": min(done, count),
                "anchors_total": count,
                "held_out_done": max(done - count, 0),
                "held_out_total": held_out,
            },
        )

    run = _Solves(
        TorchFemBackend3D() if solver is None else solver, control, log, stopped
    )
    for i in range(count):
        request = members.member(places[i], f"part-family-{i:03d}")
        moved = run.member(i, request, model)
        if moved is not None:
            requests.append(request)
            fields.append(moved)
        if len(log.failed) > _MAY_FAIL * count:
            raise ValueError(
                f"{len(log.failed)} of the first {i + 1} members of the part's family "
                "could not be solved: the part gives way under these loads. Train with "
                "smaller loads (load_to)"
            )
        if len(fields) >= refit and i + 1 < count:
            model = PartModel3D.fit(base, requests, fields)
            refit = math.ceil(1.5 * refit)
    began = time.monotonic()
    model = PartModel3D.fit(base, requests, fields)
    log.seconds += time.monotonic() - began

    for j in range(len(log.tried), held_out):
        # Two solves each, one of them short.
        if not control.room_for_a_solve():
            raise stopped(count + j)
        request = members.member(places[count + j], f"part-family-held-out-{j:03d}")
        began = time.monotonic()
        cold = run.solve(request, None)
        control.timed_solve(began)
        log.tried.append(_compare(request, cold, run.solve(request, model), model))
        log.seconds += time.monotonic() - began
        log.keep()
    if store is not None:
        store.clear()
    return dataclasses.replace(
        model,
        training={
            "family": family.document(),
            "free_numbers": members.numbers,
            "solves": len(fields),
            "failed_solves": len(log.failed),
            "seed": seed,
            "seconds": log.seconds,
            "nodes": len(base.mesh.nodes),
            "material_model": base.material.model,
            "expected_error": float(np.median(model.regression.left_one_out())),
            **summary_of(log.tried),
        },
    )


def solves_to_calibrate(
    model: Any, base: Any, *, coverage: float, confidence: float
) -> tuple[int, int]:
    """Solves on the part's own mesh that :func:`calibrate_part_model` takes by default.

    Those that bring the model closer to that mesh, and those that it is tested on.
    """
    from piginot.bounds.conformal import fewest_cases

    closer = 0
    if len(base.mesh.nodes) != len(model.nodes):
        closer = max(8, model.regression.inputs.shape[1] + 4)
    return closer, fewest_cases(1.0 - coverage, confidence)


def _calibration_binding(
    model: Any, base: Any, closer: int, tests: int, seed: int
) -> str:
    return binding_hash(
        {
            "answers_of": model.sha256,
            "request": base.request_hash,
            "material": repr(base.material),
            "closer": closer,
            "tests": tests,
            "seed": seed,
        }
    )


def calibration_solves_kept(
    model: Any, base: Any, *, closer: int, tests: int, seed: int, store_root: Path
) -> int:
    """Solves that :func:`calibrate_part_model` has behind it when it stopped half way."""
    store = TrainingProgressStore(
        store_root, _calibration_binding(model, base, closer, tests, seed)
    )
    if not store.directory.is_dir():
        return 0
    return sum(store.anchor(f"{i:03d}") is not None for i in range(closer + tests))


def calibrate_part_model(
    model: Any,
    base: Any,
    *,
    coverage: float = 0.9,
    confidence: float = 0.95,
    share_of_part: float = 0.95,
    closer: int | None = None,
    tests: int | None = None,
    seed: int = 0,
    solver: Any = None,
    control: TrainingControl | None = None,
) -> tuple[Any, AnswerBands, dict[str, Any]]:
    """Measure how far the answers of a model are from the solver, on the part's own mesh.

    ``base`` is the part under the loads it was taught
    (:meth:`~piginot.serving.part_model_3d.PartModel3D.with_taught_loads`). First the
    model learns from ``closer`` members what the own mesh adds to the coarse one, then it
    is tried on ``tests`` others, drawn at random from the whole family. Returns the
    closer model, its bands, and the gap of every test load.
    """
    from piginot.bounds.conformal import confident_rank
    from piginot.fem.backend_3d import TorchFemBackend3D
    from piginot.fem.part_family_3d import PartFamily
    from piginot.serving.part_answers_3d import AnswerBands

    usual = solves_to_calibrate(model, base, coverage=coverage, confidence=confidence)
    closer = usual[0] if closer is None else closer
    tests = usual[1] if tests is None else tests
    confident_rank(tests, 1.0 - coverage, confidence)  # refuses too few
    # Answers are about the part as it is; other proportions have other meshes.
    family = dataclasses.replace(
        PartFamily(**model.training["family"]), proportions=0.0
    )
    members, places = _learn_and_test(base, family, closer, tests, seed)
    control = TrainingControl() if control is None else control
    store = control.bind(_calibration_binding(model, base, closer, tests, seed))
    log = _Log.resume(store)

    def stopped(done: int) -> TrainingStoppedAtTimeLimit:
        return TrainingStoppedAtTimeLimit(
            f"{done} of {closer + tests} loads are solved and kept. Call again with the "
            f"same arguments to solve the other {closer + tests - done}.",
            {
                "anchors_done": min(done, closer),
                "anchors_total": closer,
                "held_out_done": max(done - closer, 0),
                "held_out_total": tests,
            },
        )

    run = _Solves(
        TorchFemBackend3D() if solver is None else solver, control, log, stopped
    )
    solved: list[tuple[Any, FloatArray]] = []
    for i, place in enumerate(places):
        if i == closer and closer > 0:
            model = model.refined(base, *map(list, zip(*solved, strict=True)))
            solved = []
        request = members.member(place, f"part-answer-{i:03d}")
        moved = run.member(i, request, model)
        if moved is None:
            # Leaving it out would make the bands look better than they are.
            raise ValueError(
                "one of the loads it is tried on has no solution: the part gives way. "
                "Teach the solver smaller loads (load_to)"
            )
        solved.append((request, moved))
    bands, gaps = AnswerBands.measure(
        model,
        base,
        family,
        solved,
        coverage=coverage,
        confidence=confidence,
        share_of_part=share_of_part,
    )
    if store is not None:
        store.clear()
    return (
        model,
        bands,
        {
            "closer_solves": closer,
            "test_solves": tests,
            "seed": seed,
            "seconds": log.seconds,
            "gaps": [
                {"place": np.round(place, 4).tolist(), **gap}
                for place, gap in zip(places[closer:], gaps, strict=True)
            ],
        },
    )


def _learn_and_test(
    base: Any, family: PartFamily, learn: int, tests: int, seed: int
) -> tuple[Any, FloatArray]:
    """The members to learn from, spread evenly, then those to test on, drawn at random."""
    from piginot.fem.part_family_3d import PartMembers

    learned = PartMembers(base, family, seed=seed + 1)
    members = PartMembers(base, family)
    places = np.concatenate(
        (
            learned.places(learn),
            np.random.default_rng([seed, 2]).random((tests, members.numbers)),
        )
    )
    return members, places


#: The models that answer without a solve, which :func:`measure_methods` compares.
METHOD_MODELS: Final = ("interpolation", "reduced_order_model")


@dataclass(frozen=True, slots=True, eq=False)
class MethodTrial:
    """Models learned from the same solved loads, one of them tested on others."""

    models: Mapping[str, Any]
    #: How far each model was off on the loads it learned from, left out one at a time.
    development: Mapping[str, float]
    #: The model that this picked, its bands from the new loads, and its gap on each.
    picked: str
    bands: AnswerBands
    gaps: Sequence[Mapping[str, float]]
    #: What one answer of the picked model takes, with its checks.
    answer_seconds: float
    #: What a solve takes from the undeformed part, and from the prediction.
    solve_seconds: float
    warm_seconds: float
    #: Of all solves together.
    seconds: float


def _methods_binding(
    base: Any, family: PartFamily, train: int, tests: int, seed: int, taught: Any
) -> str:
    return binding_hash(
        {
            "methods_of": base.request_hash,
            "mesh": array_digest(base.mesh.nodes, base.mesh.cells),
            "material": repr(base.material),
            "family": family.document(),
            "train": train,
            "tests": tests,
            "seed": seed,
            "taught": None if taught is None else taught.sha256,
        }
    )


def method_solves_kept(
    base: Any,
    *,
    family: PartFamily,
    train: int,
    tests: int,
    seed: int,
    taught: Any,
    store_root: Path,
) -> int:
    """Solves that :func:`measure_methods` has behind it when it stopped half way."""
    store = TrainingProgressStore(
        store_root, _methods_binding(base, family, train, tests, seed, taught)
    )
    if not store.directory.is_dir():
        return 0
    return sum(store.anchor(f"{i:03d}") is not None for i in range(train + tests))


def measure_methods(
    base: Any,
    *,
    family: PartFamily,
    train: int,
    tests: int,
    tolerance: float = 0.05,
    coverage: float = 0.9,
    confidence: float = 0.95,
    share_of_part: float = 0.95,
    seed: int = 0,
    taught: Any = None,
    solver: Any = None,
    control: TrainingControl | None = None,
) -> MethodTrial:
    """Learn from loads, pick interpolation or a reduced-order model, and test the pick.

    ``base`` is the part under the loads the family is built around. Both learn from the
    same ``train`` members on the part's own mesh. Each is left one member out in turn to
    see how far it is off there, and that picks one (:func:`~piginot.verification.
    method_choice.pick_model`). Only then are ``tests`` other members solved, and the
    bands of the picked model measured on them. With a ``taught`` model the reduced-order
    model is that one, brought closer to the mesh of the part.
    """
    from piginot.bounds.conformal import confident_rank
    from piginot.fem.backend_3d import TorchFemBackend3D
    from piginot.serving.field_regression import FieldInterpolation
    from piginot.serving.part_answers_3d import (
        QUANTITIES,
        AnswerBands,
        PartAnswers3D,
        gaps_to_solver,
    )
    from piginot.serving.part_model_3d import PartModel3D
    from piginot.verification.method_choice import error_within, pick_model

    confident_rank(tests, 1.0 - coverage, confidence)  # refuses too few
    members, places = _learn_and_test(base, family, train, tests, seed)
    if train < members.numbers + 4:
        raise ValueError(
            f"this family has {members.numbers} free numbers: {members.numbers + 4} "
            "solves are the least to learn from"
        )
    control = TrainingControl() if control is None else control
    store = control.bind(_methods_binding(base, family, train, tests, seed, taught))
    log = _Log.resume(store)

    def stopped(done: int) -> TrainingStoppedAtTimeLimit:
        return TrainingStoppedAtTimeLimit(
            f"{done} of {train + tests} loads are solved and kept. Call again with the "
            f"same arguments to solve the other {train + tests - done}.",
            {
                "anchors_done": min(done, train),
                "anchors_total": train,
                "held_out_done": max(done - train, 0),
                "held_out_total": tests,
            },
        )

    run = _Solves(
        TorchFemBackend3D() if solver is None else solver, control, log, stopped
    )
    requests: list[Any] = []
    fields: list[FloatArray] = []

    def learned(skip: int | None) -> dict[str, Any]:
        """Both models from the training loads, without the one that is left out."""
        seen = [i for i in range(train) if i != skip]
        at, moved = [requests[i] for i in seen], [fields[i] for i in seen]
        return {
            "interpolation": PartModel3D.fit(
                base, at, moved, field_model=FieldInterpolation
            ),
            "reduced_order_model": _reduced(base, taught, at, moved),
        }

    models: dict[str, Any] = {}
    for i, place in enumerate(places):
        if i == train:
            models = learned(None)
        request = members.member(place, f"part-method-{i:03d}")
        # The first load is solved from the undeformed part: it says what that takes.
        guide = models.get("reduced_order_model", None if i == 0 else taught)
        fresh = store is None or store.anchor(f"{i:03d}") is None
        began = time.monotonic()
        moved = run.member(i, request, guide)
        if moved is None:
            # Leaving it out would make the bands look better than they are.
            raise ValueError(
                "one of the loads it is tried on has no solution: the part gives way. "
                "Ask about smaller loads (load_to)"
            )
        if fresh:
            log.tried.append(
                {
                    "member": i,
                    "seconds": time.monotonic() - began,
                    "cold": guide is None,
                }
            )
            log.keep()
        requests.append(request)
        fields.append(moved)

    # Only loads that were learned from: the new ones have to stay unseen by the pick.
    misses: dict[str, list[float]] = {name: [] for name in METHOD_MODELS}
    spent: dict[str, list[float]] = {name: [] for name in METHOD_MODELS}
    for left_out in range(train):
        for name, model in learned(left_out).items():
            began = time.perf_counter()
            [gap] = gaps_to_solver(
                model,
                base,
                [(requests[left_out], fields[left_out])],
                share_of_part=share_of_part,
            )
            # A prediction with its stresses, which is what an answer is.
            spent[name].append(time.perf_counter() - began)
            misses[name].append(max(gap[q] for q in QUANTITIES))
    development = {
        name: float(error_within(of, coverage)) for name, of in misses.items()
    }
    picked = pick_model(
        development,
        {name: float(np.median(of)) for name, of in spent.items()},
        tolerance=tolerance,
    )

    bands, gaps = AnswerBands.measure(
        models[picked],
        base,
        family,
        list(zip(requests[train:], fields[train:], strict=True)),
        coverage=coverage,
        confidence=confidence,
        share_of_part=share_of_part,
    )
    answers = PartAnswers3D(models[picked], bands, base)
    took = []
    for request in requests[train:]:
        began = time.perf_counter()
        answers.answer(request, tolerance=1.0)
        took.append(time.perf_counter() - began)

    cold = [t["seconds"] for t in log.tried if t["cold"]]
    warm = [t["seconds"] for t in log.tried if t["member"] >= train]
    warm_seconds = float(np.median(warm or cold))
    solve_seconds = float(np.median(cold or warm))
    seconds = log.seconds
    if store is not None:
        store.clear()
    return MethodTrial(
        models=models,
        development=development,
        picked=picked,
        bands=bands,
        gaps=gaps,
        answer_seconds=float(np.median(took)),
        solve_seconds=solve_seconds,
        warm_seconds=warm_seconds,
        seconds=seconds,
    )


def _reduced(
    base: Any,
    taught: Any,
    requests: Sequence[Any],
    fields: Sequence[FloatArray],
) -> Any:
    """The reduced-order model on the mesh of ``base``, from what there is already."""
    from piginot.serving.part_model_3d import PartModel3D

    if taught is None:
        return PartModel3D.fit(base, requests, fields)
    if len(base.mesh.nodes) != len(taught.nodes):
        return taught.refined(base, requests, fields)
    return taught


def _compare(request: Any, cold: Any, warm: Any, model: Any) -> dict[str, Any]:
    """One member the model has not seen, solved from the undeformed part and from it."""
    predicted = model.predict(request).displacement_mm
    there = np.asarray(cold.nodal_displacement)
    size = max(float(np.linalg.norm(there)), 1.0e-300)
    both = bool(cold.converged and warm.converged)
    return {
        "cold_converged": bool(cold.converged),
        "trained_converged": bool(warm.converged),
        "cold_iterations": int(cold.total_newton_iterations),
        "trained_iterations": int(warm.total_newton_iterations),
        "cold_seconds": float(cold.wall_time_s),
        "trained_seconds": float(warm.wall_time_s),
        "started_from": str(warm.start["from"]),
        "prediction_error": (
            float(np.linalg.norm(predicted - there)) / size if cold.converged else None
        ),
        "difference": (
            float(np.linalg.norm(warm.nodal_displacement - there)) / size
            if both
            else None
        ),
        "max_displacement_mm": float(cold.max_displacement_mm)
        if cold.converged
        else None,
    }


def summary_of(tried: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """What the members that were held out say about the model."""

    def median(key: str) -> float | None:
        values = [float(t[key]) for t in tried if t[key] is not None]
        return float(np.median(values)) if values else None

    differences = [float(t["difference"]) for t in tried if t["difference"] is not None]
    return {
        "held_out": [dict(t) for t in tried],
        "median_cold_iterations": median("cold_iterations"),
        "median_trained_iterations": median("trained_iterations"),
        "median_prediction_error": median("prediction_error"),
        "largest_difference": max(differences, default=None),
        #: Members that are solved from the undeformed part but not with the model.
        "convergence_lost": sum(
            bool(t["cold_converged"]) and not t["trained_converged"] for t in tried
        ),
    }


__all__ = (
    "METHOD_MODELS",
    "MethodTrial",
    "calibrate_part_model",
    "calibration_solves_kept",
    "measure_methods",
    "method_solves_kept",
    "recommended_solves",
    "solves_kept",
    "solves_to_calibrate",
    "summary_of",
    "train_part_model",
)
