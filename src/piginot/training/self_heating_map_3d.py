"""Make the map of how warm a part gets, from a few cyclic runs, and test it on others.

The runs are kept one by one, so a call that runs out of time goes on where it stopped
(:class:`~piginot.training.parametric_3d_progress.TrainingControl`).
"""

from __future__ import annotations

import dataclasses
import time
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import TYPE_CHECKING, Any, Final

import numpy as np
from numpy.typing import NDArray

from piginot.training.parametric_3d_progress import (
    TrainingControl,
    TrainingProgressStore,
    TrainingStoppedAtTimeLimit,
    binding_hash,
)

if TYPE_CHECKING:
    from piginot.fem.self_heating_3d import (
        CyclicLoadSpec,
        CyclicSelfHeatingResult,
        SelfHeatingThermal,
    )
    from piginot.geometry.mesh3d import CanonicalMesh3D
    from piginot.serving.self_heating_map_3d import HeatingRange, SelfHeatingMap3D
    from piginot.stateful.viscoelastic import GeneralizedMaxwellConfig

FloatArray = NDArray[np.float64]

#: Runs the map is learned from: the four corners of the range and points inside it.
LEARNED_RUNS: Final = 16


@dataclasses.dataclass(frozen=True, slots=True)
class HeatingStudy:
    """One part under cyclic loads that differ in amplitude and pace."""

    mesh: CanonicalMesh3D
    law: GeneralizedMaxwellConfig
    #: The run that is varied; its own peak strain and frequency do not matter.
    load: CyclicLoadSpec
    thermal: SelfHeatingThermal
    within: HeatingRange
    learned: int = LEARNED_RUNS
    tests: int = 29
    seed: int = 0

    def __post_init__(self) -> None:
        if self.learned < 8:
            raise ValueError("a map needs at least 8 runs to learn from")
        if self.thermal.ambient_temperature_k != self.thermal.initial_temperature_k:
            raise ValueError(
                "a map needs a part that starts at the temperature of its surroundings: "
                "set initial_temperature_k and ambient_temperature_k to the same value"
            )
        if self.thermal.heat_fraction == 0.0:
            raise ValueError(
                "no heat is released with heat_fraction 0, so there is no map"
            )
        # Refuses amplitudes that no run takes.
        for strain in (self.within.strain_from, self.within.strain_to):
            dataclasses.replace(self.load, peak_strain=strain)

    def places(self) -> FloatArray:
        """Where the runs are in the range: those to learn from, then the random tests."""
        from scipy.stats import qmc  # type: ignore[import-untyped]

        corners = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])
        inside = qmc.Halton(2, seed=self.seed).random(self.learned - len(corners))
        drawn = np.random.default_rng([self.seed, 2]).random((self.tests, 2))
        return np.concatenate((corners, inside, drawn))

    @property
    def binding(self) -> str:
        """What a call has to share with an earlier one to go on from it."""
        return binding_hash(
            {
                "self_heating_map": self.mesh.mesh_id,
                "law": repr(self.law),
                "load": repr(
                    dataclasses.replace(self.load, peak_strain=0.1, frequency_hz=1.0)
                ),
                "thermal": repr(self.thermal),
                "within": dataclasses.asdict(self.within),
                "learned": self.learned,
                "tests": self.tests,
                "seed": self.seed,
            }
        )

    def kept(self, store_root: Path) -> list[float]:
        """Seconds of each run that an earlier call has already made."""
        store = TrainingProgressStore(store_root, self.binding)
        if not store.directory.is_dir():
            return []
        found = (store.anchor(f"{i:03d}") for i in range(self.learned + self.tests))
        return [float(v[0]) for v in found if v is not None]


def make_heating_map(
    study: HeatingStudy,
    setup: Mapping[str, Any],
    *,
    coverage: float = 0.9,
    confidence: float = 0.95,
    share_of_part: float = 0.95,
    control: TrainingControl | None = None,
    solve: Callable[..., CyclicSelfHeatingResult] | None = None,
) -> tuple[SelfHeatingMap3D, dict[str, Any]]:
    """Run the study, learn the map from the first runs and test it on the others.

    ``setup`` is kept with the map: the arguments that describe the run in the project.
    """
    from piginot.bounds.conformal import confident_rank
    from piginot.fem.self_heating_3d import nodal_heat_capacity_j_per_k
    from piginot.serving.self_heating_map_3d import SelfHeatingMap3D

    confident_rank(study.tests, 1.0 - coverage, confidence)  # refuses too few
    control = TrainingControl() if control is None else control
    store = control.bind(study.binding)
    places = study.places()
    loads = [study.within.load_at(place) for place in places]
    runs, seconds = [], 0.0
    for i, (strain, frequency) in enumerate(loads):
        spent, run = _run(study, i, strain, frequency, control, solve)
        seconds += spent
        runs.append(run)
    n = study.learned
    learned = SelfHeatingMap3D.learn(
        study.mesh.mesh_id,
        setup,
        study.within,
        places[:n],
        runs[:n],
        heat_fraction=study.thermal.heat_fraction,
        node_capacity_j_per_k=nodal_heat_capacity_j_per_k(study.mesh, study.thermal),
    )
    tested, gaps = learned.tested(
        [(*load, run) for load, run in zip(loads[n:], runs[n:], strict=True)],
        coverage=coverage,
        confidence=confidence,
        share_of_part=share_of_part,
    )
    if store is not None:
        store.clear()
    return tested, {
        "learned_runs": n,
        "test_runs": study.tests,
        "seed": study.seed,
        "seconds": seconds,
        "gaps": gaps,
    }


def _run(
    study: HeatingStudy,
    i: int,
    strain: float,
    frequency: float,
    control: TrainingControl,
    solve: Callable[..., CyclicSelfHeatingResult] | None,
) -> tuple[float, Any]:
    """Run ``i``, kept from an earlier call or made now, and the seconds it took."""
    from piginot.fem.self_heating_3d import solve_cyclic_self_heating_3d
    from piginot.serving.self_heating_map_3d import HeatingRun

    kept = None if control.store is None else control.store.anchor(f"{i:03d}")
    if kept is not None:
        return float(kept[0]), HeatingRun.from_array(kept[1:])
    if not control.room_for_a_solve():
        raise TrainingStoppedAtTimeLimit(
            f"{i} of {study.learned + study.tests} runs are done and kept. Call again with "
            "the same arguments to go on.",
            {
                "anchors_done": min(i, study.learned),
                "anchors_total": study.learned,
                "held_out_done": max(i - study.learned, 0),
                "held_out_total": study.tests,
            },
        )
    if control.charge_solve is not None:
        control.charge_solve(study.load.cycles)
    began = time.monotonic()
    result = (solve_cyclic_self_heating_3d if solve is None else solve)(
        study.mesh,
        study.law,
        dataclasses.replace(study.load, peak_strain=strain, frequency_hz=frequency),
        study.thermal,
    )
    control.timed_solve(began)
    if not result.converged:
        # Leaving it out would make the bands look better than they are.
        why = "" if result.convergence is None else f" ({result.convergence.reason})"
        raise ValueError(
            f"the run with a peak strain of {strain:.3g} at {frequency:.3g} Hz has no "
            f"solution{why}. Make the range of the map smaller (strain_to)"
        )
    spent, run = time.monotonic() - began, HeatingRun.of(result)
    if control.store is not None:
        control.store.save_anchor(f"{i:03d}", np.concatenate(([spent], run.to_array())))
    return spent, run


__all__ = ("LEARNED_RUNS", "HeatingStudy", "make_heating_map")
