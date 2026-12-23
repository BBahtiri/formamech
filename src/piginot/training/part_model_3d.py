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
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Final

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

FloatArray = NDArray[np.float64]

#: Loads of a part that can shift against each other. With more, they keep their shares.
_MOST_GROUPS: Final = 4
#: Of the members, the share that may fail before the family is given up.
_MAY_FAIL: Final = 0.25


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


def _groups(request: Any) -> list[list[int]]:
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

    def __init__(self, base: Any, family: PartFamily, *, seed: int = 0) -> None:
        """``base`` is a :class:`~piginot.fem.backend_3d.FemRequest3D` of the part."""
        self._base = base
        self._family = family
        groups = _groups(base)
        if not groups:
            raise ValueError("nothing loads or moves the part")
        loads = [np.asarray(bc.traction_mpa) for bc in base.traction_bcs]
        self._turns = 2 if family.turn_deg > 0.0 and any(map(np.any, loads)) else 0
        shifts = family.shift > 0.0 and 2 <= len(groups) <= _MOST_GROUPS
        self._groups = groups if shifts else []
        self._stretches = 3 if family.proportions > 0.0 else 0
        self._axes = np.zeros((2, 3))
        if self._turns:
            main = max(loads, key=lambda t: float(np.linalg.norm(t)))
            # Two directions square to the largest load, to turn it about.
            self._axes = np.linalg.svd(main.reshape(1, 3))[2][1:]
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

    def member(self, place: FloatArray, name: str) -> Any:
        """The request that solves one member."""
        base, family = self._base, self._family
        left = list(2.0 * np.asarray(place, dtype=np.float64) - 1.0)
        size = family.load_from + 0.5 * (left.pop(0) + 1.0) * (
            family.load_to - family.load_from
        )
        rotation = np.eye(3)
        if self._turns:
            about = math.radians(family.turn_deg) * (
                left.pop(0) * self._axes[0] + left.pop(0) * self._axes[1]
            )
            rotation = _rotation(about)
        factors = np.full(len(base.traction_bcs) + len(base.dirichlet_bcs), size)
        for group in self._groups[1:]:
            factors[group] *= 1.0 + family.shift * left.pop(0)
        stretch = 1.0 + family.proportions * np.asarray(left or [0.0, 0.0, 0.0])
        n_loads = len(base.traction_bcs)

        def scaled(values: Any, factor: float) -> tuple[float, ...]:
            return tuple((factor * np.asarray(values)).tolist())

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
                    traction_mpa=scaled(rotation @ np.asarray(bc.traction_mpa), f),
                )
                for bc, f in zip(base.traction_bcs, factors[:n_loads], strict=True)
            ),
            dirichlet_bcs=tuple(
                dataclasses.replace(bc, values_mm=scaled(bc.values_mm, f))
                for bc, f in zip(base.dirichlet_bcs, factors[n_loads:], strict=True)
            ),
        )


def _rotation(about: FloatArray) -> FloatArray:
    """The turn by ``|about|`` around the direction of ``about``."""
    from scipy.spatial.transform import (  # type: ignore[import-untyped]
        Rotation,
    )

    return np.asarray(Rotation.from_rotvec(about).as_matrix())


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
    from piginot.fem.starting_guess_3d import Start, solve_from_best_start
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
    inner = TorchFemBackend3D() if solver is None else solver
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

    def solve(request: Any, start: PartModel3D | None) -> Any:
        if control.charge_solve is not None:
            control.charge_solve(1)
        if start is None:
            return inner.solve(request)
        guess = start.predict(request)
        return solve_from_best_start(
            inner,
            request,
            [Start("trained_model", guess.displacement_mm, guess.expected_error)],
        )

    for i in range(count):
        request = members.member(places[i], f"part-family-{i:03d}")
        moved = None if store is None else store.anchor(f"{i:03d}")
        if moved is None and i not in log.failed:
            if not control.room_for_a_solve():
                raise stopped(i)
            began = time.monotonic()
            result = solve(request, model)
            control.timed_solve(began)
            log.seconds += time.monotonic() - began
            if result.converged:
                moved = np.asarray(result.nodal_displacement, dtype=np.float64)
                if store is not None:
                    store.save_anchor(f"{i:03d}", moved)
            else:
                log.failed.append(i)
            log.keep()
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
        cold = solve(request, None)
        control.timed_solve(began)
        log.tried.append(_compare(request, cold, solve(request, model), model))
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
    "PartFamily",
    "PartMembers",
    "recommended_solves",
    "solves_kept",
    "summary_of",
    "train_part_model",
)
