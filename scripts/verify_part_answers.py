"""How often answers from a model are within their error bands, and what the gate refuses.

Teaches the solver a bracket and measures the error bands as ``surrogate.teach_solver_3d``
and ``surrogate.calibrate_part_3d`` do. Then it solves loads of the same range that were
used for neither, and counts how many of the answers are within the bands. Last, it asks
for loads and parts of other kinds, none of which the model may answer. The case
``self_heating`` does the same for the map of ``surrogate.map_self_heating_3d``. A few
minutes for each case, the last one with ``--workers 4``; ``--only`` runs one of them.

    python -m scripts.verify_part_answers --out docs/assets/validation/part_answers_check.json

``--replay`` also keeps every load of the rubber bracket, for the page that replays the study
(``frontend/workbench/src/replay``)::

    python -m scripts.verify_part_answers --only rubber \
        --replay docs/assets/validation/part_answers_replay.json
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import time
from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from piginot.bounds.conformal import confident_rank
from piginot.fem.backend_3d import FemRequest3D, TorchFemBackend3D
from piginot.fem.loaded_part_3d import LoadedPart3D
from piginot.fem.part_family_3d import PartFamily
from piginot.fem.self_heating_3d import (
    CyclicLoadSpec,
    CyclicSelfHeatingResult,
    SelfHeatingThermal,
    solve_cyclic_self_heating_3d,
)
from piginot.serving.part_answers_3d import QUANTITIES, PartAnswers3D, quantities_of
from piginot.serving.self_heating_map_3d import (
    HEATING_QUANTITIES,
    HeatingRange,
    HeatingRun,
)
from piginot.serving.trained_start_3d import TrainedStartSolver
from piginot.stateful.viscoelastic import GeneralizedMaxwellConfig, MaxwellBranch
from piginot.training.part_model_3d import calibrate_part_model, train_part_model
from piginot.training.self_heating_map_3d import HeatingStudy, make_heating_map
from scripts.part_answers_replay import Kept, Tried, write_replay
from scripts.verify_trained_start import bracket_request

FloatArray = NDArray[np.float64]

COVERAGE, CONFIDENCE = 0.9, 0.95
TOLERANCE = 0.05
_REDRAWS = 2000


def _coverage(
    gap: FloatArray, kept: NDArray[np.bool_], band: float, tests: int
) -> dict[str, float]:
    """How often the gaps of one quantity are within its band."""
    # What other calibrations of the same size would have covered: bands from some of
    # these loads, tried on the rest of them.
    k = confident_rank(tests, 1.0 - COVERAGE, CONFIDENCE)
    rng = np.random.default_rng(1)
    redrawn = []
    for _ in range(_REDRAWS):
        tried, rest = np.split(rng.permutation(len(gap)), [tests])
        redrawn.append(float(np.mean(gap[rest] <= np.sort(gap[tried])[k - 1])))
    return {
        "band": band,
        "covered": float(np.mean(gap <= band)),
        "covered_of_those_answered": float(np.mean(gap[kept] <= band)),
        "median_gap": float(np.median(gap)),
        "largest_gap": float(np.max(gap)),
        "largest_gap_of_those_answered": float(np.max(gap[kept])),
        "redrawn_calibrations_mean": float(np.mean(redrawn)),
        "redrawn_calibrations_that_cover": float(
            np.mean(np.asarray(redrawn) >= COVERAGE)
        ),
    }


def _held_out(
    model: Any,
    base: FemRequest3D,
    answers: PartAnswers3D,
    count: int,
    keep: Kept | None = None,
) -> dict[str, Any]:
    """Loads drawn at random from the whole range, solved and answered."""
    solver = TrainedStartSolver(TorchFemBackend3D(), model)
    part = LoadedPart3D(base)
    places = np.random.default_rng(20261223).random((count, answers.members.numbers))
    gaps: dict[str, list[float]] = {name: [] for name in QUANTITIES}
    trusted, answer_s, solve_s = [], [], []
    for i, place in enumerate(places):
        request = answers.members.member(place, f"held-out-{i:03d}")
        solved = solver.solve(request)
        if not solved.converged:
            raise RuntimeError(f"held-out load {i} has no solution: {solved.reason}")
        there = part.under(request).state(np.asarray(solved.nodal_displacement))
        start = time.perf_counter()
        said = answers.answer(request, tolerance=TOLERANCE)
        answer_s.append(time.perf_counter() - start)
        solve_s.append(solved.wall_time_s)
        trusted.append(said.trusted)
        if keep is not None:
            keep.loads.append(
                Tried(request, said, there, answer_s[-1], solved.wall_time_s)
            )
        assert said.state is not None
        ours, true = quantities_of(said.state), quantities_of(there)
        for name in QUANTITIES:
            gaps[name].append(abs(true[name] - ours[name]) / ours[name])
    kept = np.asarray(trusted)
    found: dict[str, Any] = {
        "loads": count,
        "answered_by_model": int(kept.sum()),
        "seconds_per_answer": float(np.median(answer_s)),
        "seconds_per_solve_from_prediction": float(np.median(solve_s)),
        "quantities": {
            name: _coverage(
                np.asarray(gaps[name]),
                kept,
                answers.bands.quantities[name],
                answers.bands.test_loads,
            )
            for name in QUANTITIES
        },
    }
    return found


def _other_kinds(
    model: Any, base: FemRequest3D, answers: PartAnswers3D, keep: Kept | None = None
) -> dict[str, dict[str, int]]:
    """Loads and parts that are not of the family. The model may answer none of them."""
    members, rng = answers.members, np.random.default_rng(7)
    family = answers.bands.family

    def loads(**kinds: Callable[[], FemRequest3D]) -> dict[str, dict[str, int]]:
        said = {}
        for name, make in kinds.items():
            asked = [make() for _ in range(20)]
            found = [answers.answer(a, tolerance=TOLERANCE) for a in asked]
            said[name] = {
                "asked": len(found),
                "answered_by_model": sum(f.trusted for f in found),
            }
            if keep is not None:
                keep.others[name] = (asked[0], found[0])
        return said

    def turned() -> FemRequest3D:
        about = rng.uniform(0.0, 2.0 * np.pi)
        by = rng.uniform(family.turn_deg * 1.5, 90.0)
        return members.loaded(
            "turned", tilt_deg=(by * np.cos(about), by * np.sin(about))
        )

    said = loads(
        larger=lambda: members.loaded(
            "l", size=rng.uniform(1.01, 3.0) * family.load_to
        ),
        smaller=lambda: members.loaded(
            "s", size=rng.uniform(0.0, 0.99) * family.load_from
        ),
        turned_further=turned,
        pushed_back=lambda: members.loaded("b", size=-rng.uniform(0.2, 1.5)),
    )

    def changed(name: str, request: FemRequest3D) -> None:
        other = PartAnswers3D(model, answers.bands, request)
        asked = [
            dataclasses.replace(
                request,
                traction_bcs=tuple(
                    dataclasses.replace(
                        bc, traction_mpa=tuple(size * v for v in bc.traction_mpa)
                    )
                    for bc in request.traction_bcs
                ),
            )
            for size in rng.uniform(family.load_from, family.load_to, 20)
        ]
        found = [other.answer(a, tolerance=TOLERANCE) for a in asked]
        said[name] = {
            "asked": len(found),
            "answered_by_model": sum(f.trusted for f in found),
        }
        if keep is not None:
            keep.others[name] = (asked[0], found[0])

    nodes = np.asarray(base.mesh.nodes)
    thinner = nodes * np.asarray([1.0, 1.0, 0.9])
    push = base.traction_bcs[0]
    held = base.dirichlet_bcs[0]
    changed(
        "other_proportions",
        dataclasses.replace(
            base,
            mesh=dataclasses.replace(
                base.mesh, nodes=tuple(map(tuple, thinner.tolist()))
            ),
        ),
    )
    changed("other_mesh", bracket_request(3.0, 0.4, 2.5, size_mm=7.0))
    changed(
        "other_material",
        dataclasses.replace(base, material=bracket_request(4.0, 0.4, 2.5).material),
    )
    changed(
        "other_loaded_face",
        dataclasses.replace(
            base, traction_bcs=(dataclasses.replace(push, face_tags=("face-0002",)),)
        ),
    )
    changed(
        "other_support",
        dataclasses.replace(
            base, dirichlet_bcs=(dataclasses.replace(held, face_tags=("face-0001",)),)
        ),
    )
    return said


def _case(
    name: str, base: FemRequest3D, held_out: int, replay: Path | None = None
) -> dict[str, Any]:
    model = train_part_model(base, family=PartFamily(), held_out=2)
    model, bands, report = calibrate_part_model(
        model, base, coverage=COVERAGE, confidence=CONFIDENCE
    )
    answers = PartAnswers3D(model, bands, base)
    keep = None if replay is None else Kept()
    found = {
        "nodes": len(base.mesh.nodes),
        "coverage": COVERAGE,
        "confidence": CONFIDENCE,
        "training_solves": model.training["solves"],
        "calibration_solves": report["closer_solves"] + report["test_solves"],
        "held_out": _held_out(model, base, answers, held_out, keep),
        "other_kinds": _other_kinds(model, base, answers, keep),
    }
    if replay is not None and keep is not None:
        counts = found["other_kinds"]
        write_replay(replay, model, base, answers, report, keep, counts, TOLERANCE)
    print(name, json.dumps(found, indent=2), flush=True)
    return found


# -- the map of how warm a part gets ---------------------------------------------------------


def _heating_study() -> HeatingStudy:
    """The rubber bracket, stretched along its length again and again."""
    law = GeneralizedMaxwellConfig(
        equilibrium_modulus_mpa=3.0,
        poisson_ratio=0.4,
        branches=(MaxwellBranch(1.0, 0.5), MaxwellBranch(0.6, 4.0)),
        activation_temperature_k=0.0,
        reference_temperature_k=293.15,
    )
    return HeatingStudy(
        bracket_request(3.0, 0.4, 2.5).mesh,
        law,
        CyclicLoadSpec(cycles=2),
        SelfHeatingThermal(),
        HeatingRange(),
    )


def _follow(load: tuple[float, float]) -> CyclicSelfHeatingResult:
    study = _heating_study()
    strain, frequency = load
    result = solve_cyclic_self_heating_3d(
        study.mesh,
        study.law,
        dataclasses.replace(study.load, peak_strain=strain, frequency_hz=frequency),
        study.thermal,
    )
    if not result.converged:
        raise RuntimeError(f"no solution at {strain} and {frequency} Hz")
    return result


def _self_heating(held_out: int, workers: int) -> dict[str, Any]:
    study = _heating_study()
    drawn = np.random.default_rng(20261223).random((held_out, 2))
    used = [study.within.load_at(p) for p in study.places()]
    unseen = [study.within.load_at(p) for p in drawn]
    with ProcessPoolExecutor(workers) as pool:
        runs = dict(
            zip([*used, *unseen], pool.map(_follow, [*used, *unseen]), strict=True)
        )
    heating, _ = make_heating_map(
        study,
        {},
        coverage=COVERAGE,
        confidence=CONFIDENCE,
        solve=lambda _m, _l, load, _t: runs[load.peak_strain, load.frequency_hz],
    )
    mesh_id = study.mesh.mesh_id
    gaps: dict[str, list[float]] = {name: [] for name in HEATING_QUANTITIES}
    trusted, answer_s = [], []
    for load in unseen:
        start = time.perf_counter()
        said = heating.answer(mesh_id, *load, tolerance=TOLERANCE)
        answer_s.append(time.perf_counter() - start)
        trusted.append(said.trusted)
        assert said.run is not None
        true = HeatingRun.of(runs[load]).quantities
        for name, value in said.run.quantities.items():
            gaps[name].append(abs(true[name] - value) / value)
    kept = np.asarray(trusted)
    rng, at = np.random.default_rng(7), study.within
    inside = [at.load_at(p) for p in rng.random((20, 2))]
    others = {
        "larger": [(at.strain_to * rng.uniform(1.01, 3.0), f) for _, f in inside],
        "smaller": [(at.strain_from * rng.uniform(0.1, 0.99), f) for _, f in inside],
        "faster": [
            (e, at.frequency_to_hz * rng.uniform(1.01, 10.0)) for e, _ in inside
        ],
        "slower": [
            (e, at.frequency_from_hz * rng.uniform(0.1, 0.99)) for e, _ in inside
        ],
    }
    said_of_others = {
        name: [
            heating.answer(mesh_id, *load, tolerance=TOLERANCE).trusted
            for load in loads
        ]
        for name, loads in others.items()
    }
    finer = bracket_request(3.0, 0.4, 2.5, size_mm=7.0).mesh.mesh_id
    said_of_others["other_mesh"] = [
        heating.answer(finer, *load, tolerance=TOLERANCE).trusted for load in inside
    ]
    return {
        "nodes": len(study.mesh.nodes),
        "coverage": COVERAGE,
        "confidence": CONFIDENCE,
        "learned_runs": study.learned,
        "test_runs": study.tests,
        "held_out": {
            "loads": held_out,
            "answered_by_model": int(kept.sum()),
            "seconds_per_answer": float(np.median(answer_s)),
            "seconds_per_run": float(np.median([r.wall_time_s for r in runs.values()])),
            "quantities": {
                name: _coverage(
                    np.asarray(gaps[name]), kept, heating.quantities[name], study.tests
                )
                for name in HEATING_QUANTITIES
            },
        },
        "other_kinds": {
            name: {"asked": len(said), "answered_by_model": sum(said)}
            for name, said in said_of_others.items()
        },
    }


CASES: dict[str, Callable[[], FemRequest3D]] = {
    "rubber": lambda: bracket_request(3.0, 0.4, 2.5),
    "stiff_plastic": lambda: bracket_request(2400.0, 0.38, 100.0),
}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--only", choices=(*CASES, "self_heating"))
    parser.add_argument("--held-out", type=int, default=200)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--replay", type=Path)
    args = parser.parse_args()
    if args.replay is not None and args.only not in (None, "rubber"):
        parser.error("--replay keeps the loads of the rubber case")
    found = {
        name: _case(
            name, base(), args.held_out, args.replay if name == "rubber" else None
        )
        for name, base in CASES.items()
        if args.only in (None, name)
    }
    if args.only in (None, "self_heating"):
        found["self_heating"] = _self_heating(args.held_out, args.workers)
        print(json.dumps(found["self_heating"], indent=2), flush=True)
    if args.out is not None:
        args.out.write_text(json.dumps(found, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
