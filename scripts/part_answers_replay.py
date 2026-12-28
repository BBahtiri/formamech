"""Every load of the rubber bracket study, for the page that replays it.

:mod:`scripts.verify_part_answers` counts how often the model is within its bands. The page
in ``frontend/workbench/src/replay`` shows the same loads one by one, so this keeps what the
model said about each, what the solver found and the stress on the surface of both.
"""

from __future__ import annotations

import base64
import dataclasses
import json
import os
import platform
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Final

import numpy as np

from piginot.fem.backend_3d import FemRequest3D, TorchFemBackend3D
from piginot.fem.loaded_part_3d import DisplacedState, LoadedPart3D
from piginot.serving.part_answers_3d import PartAnswer, PartAnswers3D, quantities_of
from piginot.serving.trained_start_3d import TrainedStartSolver
from piginot.ui.workbench_3d.state_3d import surface_face_groups

REPLAY_SCHEMA: Final = "formamech.part-answers-replay-v1"
_DIGITS: Final = 6


@dataclass(frozen=True, slots=True)
class Tried:
    """One load of the study: what the model said and what the solver found."""

    request: FemRequest3D
    answer: PartAnswer
    solved: DisplacedState
    answer_s: float
    solve_s: float


@dataclass(slots=True)
class Kept:
    """What the study hands over for the replay."""

    loads: list[Tried] = field(default_factory=list)
    #: One load of each other kind, with what the model said about it.
    others: dict[str, tuple[FemRequest3D, PartAnswer]] = field(default_factory=dict)


def _round(value: float) -> float:
    return float(f"{value:.{_DIGITS}g}")


def _numbers(state: DisplacedState) -> dict[str, float]:
    return {name: _round(v) for name, v in quantities_of(state).items()}


class _Surface:
    """The corner nodes of the surface, which is what a picture of the part shows."""

    def __init__(self, base: FemRequest3D) -> None:
        mesh = base.mesh
        triangles = np.asarray(mesh.surface_triangles, dtype=np.int64)
        self.nodes, flat = np.unique(triangles, return_inverse=True)
        self.triangles = flat.reshape(triangles.shape)
        self.points = np.asarray(mesh.nodes, dtype=np.float64)[self.nodes]
        self.faces = {g["face_tag"]: g for g in surface_face_groups(mesh)}

    def places(self, request: FemRequest3D) -> dict[str, list[float]]:
        """The middles of the face that ``request`` holds and of the one it pushes."""
        return {
            name: [_round(v) for v in self.faces[bc.face_tags[0]]["centroid_mm"]]
            for name, bc in (
                ("held_mm", request.dirichlet_bcs[0]),
                ("pushed_mm", request.traction_bcs[0]),
            )
        }

    def pictures(self, states: list[DisplacedState]) -> dict[str, Any]:
        """Stress and movement of the surface in each of ``states``, packed.

        Stress as 16 bit of the largest of all, movement as 8 bit of the largest
        component. Fine enough to colour and bend a picture; the numbers shown beside
        it come from the whole part.
        """
        stress = [s.nodal_von_mises_mpa[self.nodes] for s in states]
        moved = [s.displacement_mm[self.nodes] for s in states]
        stress_max = max(float(np.max(s)) for s in stress) or 1.0
        moved_max = max(float(np.max(np.abs(m))) for m in moved) or 1.0
        data = b"".join(
            [
                *(
                    np.round(s / stress_max * 65535).astype("<u2").tobytes()
                    for s in stress
                ),
                *(np.round(m / moved_max * 127).astype("<i1").tobytes() for m in moved),
            ]
        )
        return {
            "states": len(states),
            "stress_max_mpa": _round(stress_max),
            "moved_max_mm": _round(moved_max),
            "data": base64.b64encode(data).decode("ascii"),
        }


def _asked(
    base: FemRequest3D, request: FemRequest3D, area_mm2: float
) -> dict[str, float]:
    """How large the load is, how far it is turned and what it comes to in newton."""
    own = np.asarray(base.traction_bcs[0].traction_mpa)
    pushed = np.asarray(request.traction_bcs[0].traction_mpa)
    size = float(np.linalg.norm(pushed) / np.linalg.norm(own))
    cosine = float(
        own @ pushed / max(np.linalg.norm(own) * np.linalg.norm(pushed), 1.0e-300)
    )
    return {
        "size": _round(size),
        "turned_deg": round(float(np.degrees(np.arccos(np.clip(cosine, -1, 1)))), 2),
        "force_n": _round(float(np.linalg.norm(pushed)) * area_mm2),
    }


def _revision() -> str:
    try:
        done = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
            cwd=Path(__file__).parent,
        )
    except (OSError, subprocess.CalledProcessError):
        return "unknown"
    return done.stdout.strip()


def write_replay(
    path: Path,
    model: Any,
    base: FemRequest3D,
    answers: PartAnswers3D,
    calibration: dict[str, Any],
    kept: Kept,
    counts: dict[str, dict[str, int]],
    tolerance: float,
) -> None:
    """Keep the loads of the study, and solve one of each other kind.

    ``counts`` is how often each other kind was asked and answered.
    """
    surface = _Surface(base)
    area = float(surface.faces[base.traction_bcs[0].face_tags[0]]["area_mm2"])
    bands = answers.bands

    def said(tried: Tried) -> dict[str, Any]:
        state = tried.answer.state
        (balance,) = (c.value for c in tried.answer.checks if c.name == "balance")
        assert state is not None and balance is not None
        return {
            **_asked(base, tried.request, area),
            "model": _numbers(state),
            "fem": _numbers(tried.solved),
            "doubts": list(tried.answer.doubts),
            "out_of_balance": _round(balance),
            "answer_s": _round(tried.answer_s),
            "solve_s": _round(tried.solve_s),
            "picture": surface.pictures([state, tried.solved]),
        }

    fallback = TrainedStartSolver(TorchFemBackend3D(), model)

    def solved(request: FemRequest3D) -> tuple[DisplacedState, float]:
        result = fallback.solve(request)
        if not result.converged:
            raise RuntimeError(f"{request.request_id} has no solution: {result.reason}")
        state = LoadedPart3D(request).state(np.asarray(result.nodal_displacement))
        return state, result.wall_time_s

    def other(request: FemRequest3D, answer: PartAnswer) -> dict[str, Any]:
        state, seconds = solved(request)
        same_mesh = request.mesh.mesh_id == base.mesh.mesh_id
        return {
            "doubts": list(answer.doubts),
            "fem": _numbers(state),
            "solve_s": _round(seconds),
            # Another mesh has other nodes than the picture.
            "picture": surface.pictures([state]) if same_mesh else None,
            "places": surface.places(request) if same_mesh else None,
        }

    # An answered load, pushed the other way.
    first = next(i for i, t in enumerate(kept.loads) if t.answer.trusted)
    request = kept.loads[first].request
    backwards = dataclasses.replace(
        request,
        request_id="reversed",
        traction_bcs=tuple(
            dataclasses.replace(
                bc,
                traction_mpa=(
                    -bc.traction_mpa[0],
                    -bc.traction_mpa[1],
                    -bc.traction_mpa[2],
                ),
            )
            for bc in request.traction_bcs
        ),
    )
    reversed_answer = answers.answer(backwards, tolerance=tolerance)
    if reversed_answer.trusted:
        raise RuntimeError("the model answered a load that is pushed back")

    document = {
        "schema": REPLAY_SCHEMA,
        "revision": _revision(),
        "machine": {"cpus": os.cpu_count(), "processor": platform.machine()},
        "tolerance": tolerance,
        "bands": {
            "coverage": bands.coverage,
            "confidence": bands.confidence,
            "test_loads": bands.test_loads,
            "out_of_balance": _round(bands.out_of_balance),
            "quantities": {k: _round(v) for k, v in bands.quantities.items()},
        },
        "family": {
            k: v
            for k, v in bands.family.document().items()
            if k in ("load_from", "load_to", "turn_deg")
        },
        "setup": {
            "training_solves": model.training["solves"],
            # Each load that checks the training is solved twice.
            "training_check_solves": 2 * len(model.training["held_out"]),
            "training_seconds": _round(model.training["seconds"]),
            "calibration_solves": calibration["closer_solves"]
            + calibration["test_solves"],
            "calibration_seconds": _round(calibration["seconds"]),
        },
        "surface": {
            "mesh_nodes": len(base.mesh.nodes),
            "nodes_mm": [[_round(v) for v in p] for p in surface.points.tolist()],
            "triangles": surface.triangles.tolist(),
            **surface.places(base),
        },
        "loads": [said(tried) for tried in kept.loads],
        "reversed": {"of": first, **other(backwards, reversed_answer)},
        "others": [
            {"kind": kind, **counts[kind], **other(request, answer)}
            for kind, (request, answer) in kept.others.items()
        ],
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(document, separators=(",", ":"), allow_nan=False) + "\n",
        encoding="utf-8",
    )
