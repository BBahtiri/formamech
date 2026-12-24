"""How warm a viscoelastic part gets when it is loaded again and again.

``multiphysics.solve_cyclic_self_heating_3d`` follows one load through its cycles.
``surrogate.map_self_heating_3d`` makes a map of many such runs over peak strain and
frequency and measures how far it is from the solver, and
``surrogate.predict_self_heating_3d`` answers from the map at once, or asks the solver where
the error bands do not hold (:mod:`piginot.serving.self_heating_map_3d`).
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import time
import zipfile
from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Any, Final

import numpy as np

from piginot.harness.contracts import CapabilityDomain, CapabilitySpec, CostClass
from piginot.harness.convergence import NONLINEAR_SOLVE_OUTPUT
from piginot.harness.domains.banded_answers import (
    AnsweredBy,
    clear_unreadable_checks,
    estimates,
    later_checks,
    percent,
    trust_receipt,
)
from piginot.harness.domains.part_learning import (
    TIME_SHARE,
    in_words,
    progress_folder,
)
from piginot.harness.registry import CapabilityRegistry
from piginot.harness.session import HarnessContext

if TYPE_CHECKING:
    from piginot.bounds.rechecks import BandChecks
    from piginot.fem.self_heating_3d import (
        CyclicLoadSpec,
        CyclicSelfHeatingResult,
        SelfHeatingThermal,
    )
    from piginot.geometry.mesh3d import CanonicalMesh3D
    from piginot.serving.part_answers_3d import Check
    from piginot.serving.self_heating_map_3d import HeatingRun, SelfHeatingMap3D
    from piginot.stateful.viscoelastic import GeneralizedMaxwellConfig
    from piginot.training.self_heating_map_3d import HeatingStudy
    from piginot.ui.workbench_3d.state_3d import Workbench3DWorkspace

SOLVE_HEATING: Final = "multiphysics.solve_cyclic_self_heating_3d"
MAP_HEATING: Final = "surrogate.map_self_heating_3d"
PREDICT_HEATING: Final = "surrogate.predict_self_heating_3d"
MAP_REPORT_SCHEMA: Final = "formamech.self-heating-map-report-3d-v1"
HEATING_ANSWERS_SCHEMA: Final = "formamech.self-heating-answers-3d-v1"

#: Resolved argument that tells the ledger which map a call was answered with.
MAP_SHA256: Final = "heating_map_sha256"
#: What to do when later runs show that the bands promise too much.
MAP_AGAIN: Final = (
    f"Make the map again with {MAP_HEATING}, with another seed and twice the test_runs."
)

_TOLERANCE: Final = 0.05
_MOST_LOADS: Final = 200
_ANSWERS_FILE: Final = "answered_self_heating.json"
_FIELDS_FILE: Final = "answered_self_heating.npz"

_LIMITS: Final = (
    "The band compares the answer with a full run on the same mesh and with the same "
    "material numbers. It says nothing about the mesh, those numbers or a test in the lab.",
    "The coverage holds for loads drawn evenly from the map, on logarithmic scales, one "
    "quantity at a time. At its corners the answers are less good than in its middle.",
    "The rise is the one after the load cycles of the map. A part that is loaded for longer "
    "gets warmer, until as much heat leaves it as it makes.",
    "One part, one material, one way of loading and one number of cycles. A change of any "
    "of them needs a new map.",
)

#: What describes a cyclic run, but for how far and how often the part is loaded.
_SETUP_PROPERTIES: Final[Mapping[str, Any]] = {
    "axis": {"type": "string", "enum": ["x", "y", "z"], "default": "x"},
    "waveform": {
        "type": "string",
        "enum": ["pulsating", "reversed"],
        "default": "pulsating",
    },
    "cycles": {
        "type": "integer",
        "minimum": 1,
        "maximum": 12,
        "default": 2,
    },
    "steps_per_cycle": {
        "type": "integer",
        "minimum": 4,
        "maximum": 64,
        "default": 16,
    },
    "equilibrium_modulus_mpa": {
        "type": "number",
        "minimum": 0.05,
        "maximum": 10000.0,
        "default": 3.0,
    },
    "poisson_ratio": {
        "type": "number",
        "minimum": 0.0,
        "maximum": 0.49,
        "default": 0.4,
    },
    "stiffness_ratios": {
        "type": "array",
        "items": {"type": "number", "exclusiveMinimum": 0.0},
        "minItems": 1,
        "maxItems": 8,
        "default": [1.0, 0.6],
    },
    "relaxation_times_s": {
        "type": "array",
        "items": {"type": "number", "exclusiveMinimum": 0.0},
        "minItems": 1,
        "maxItems": 8,
        "default": [0.5, 4.0],
    },
    "activation_temperature_k": {
        "type": "number",
        "minimum": 0.0,
        "default": 0.0,
    },
    "reference_temperature_k": {
        "type": "number",
        "exclusiveMinimum": 0.0,
        "default": 293.15,
    },
    "conductivity_w_per_mm_k": {
        "type": "number",
        "exclusiveMinimum": 0.0,
        "default": 2.0e-4,
    },
    "density_t_per_mm3": {
        "type": "number",
        "exclusiveMinimum": 0.0,
        "default": 1.1e-9,
    },
    "specific_heat_mj_per_t_k": {
        "type": "number",
        "exclusiveMinimum": 0.0,
        "default": 1.8e9,
    },
    "convection_w_per_mm2_k": {
        "type": "number",
        "minimum": 0.0,
        "default": 1.0e-5,
    },
    "initial_temperature_k": {
        "type": "number",
        "exclusiveMinimum": 0.0,
        "default": 293.15,
    },
    "ambient_temperature_k": {
        "type": "number",
        "exclusiveMinimum": 0.0,
        "default": 293.15,
    },
    "heat_fraction": {
        "type": "number",
        "minimum": 0.0,
        "maximum": 1.0,
        "default": 1.0,
    },
}
_LOAD_PROPERTIES: Final[Mapping[str, Any]] = {
    "peak_strain": {
        "type": "number",
        "exclusiveMinimum": 0.0,
        "maximum": 0.3,
        "default": 0.05,
    },
    "frequency_hz": {
        "type": "number",
        "exclusiveMinimum": 0.0,
        "default": 1.0,
    },
}


# -- one run ---------------------------------------------------------------------------------


@dataclasses.dataclass(frozen=True, slots=True, eq=False)
class _Cyclic:
    """A cyclic run of the project's part, read from the arguments of a call."""

    ws: Workbench3DWorkspace
    mesh: CanonicalMesh3D
    law: GeneralizedMaxwellConfig
    load: CyclicLoadSpec
    thermal: SelfHeatingThermal

    @classmethod
    def of(cls, ctx: HarnessContext, args: Mapping[str, Any]) -> _Cyclic:
        ws, mesh = part_of(ctx, args)
        law, load, thermal = _run_from(args)
        return cls(ws, mesh, law, load, thermal)

    def solve(
        self, ctx: HarnessContext, *, closure_tolerance: float = 0.10
    ) -> CyclicSelfHeatingResult:
        from piginot.fem.self_heating_3d import solve_cyclic_self_heating_3d
        from piginot.stateful.energy_audit import EnergyAuditConfig

        # One FEM solve per resolved load cycle (each is `steps_per_cycle` increments).
        ctx.consume_fem_solves(self.load.cycles)
        return solve_cyclic_self_heating_3d(
            self.mesh,
            self.law,
            self.load,
            self.thermal,
            audit_config=EnergyAuditConfig(closure_tolerance=closure_tolerance),
        )


def part_of(
    ctx: HarnessContext, args: Mapping[str, Any]
) -> tuple[Workbench3DWorkspace, CanonicalMesh3D]:
    from piginot.ui.workbench_3d.state_3d import Workbench3DWorkspace

    folder = args.get("workspace_dir", ctx.state_kv.get("last_3d_workspace"))
    ws = Workbench3DWorkspace(ctx.resolve_path(str(folder or "study_3d")))
    mesh = ws.load_mesh()
    if mesh is None:
        raise FileNotFoundError(f"no 3D mesh in workspace {ws.root}")
    return ws, mesh


def _run_from(
    args: Mapping[str, Any],
) -> tuple[GeneralizedMaxwellConfig, CyclicLoadSpec, SelfHeatingThermal]:
    from piginot.fem.self_heating_3d import CyclicLoadSpec, SelfHeatingThermal
    from piginot.fem.thermo_mechanical_3d import ThermalMaterialSpec
    from piginot.stateful.viscoelastic import GeneralizedMaxwellConfig, MaxwellBranch

    given = {
        **{k: p["default"] for k, p in _SETUP_PROPERTIES.items()},
        **{k: p["default"] for k, p in _LOAD_PROPERTIES.items()},
        **args,
    }
    ratios = [float(v) for v in given["stiffness_ratios"]]
    times = [float(v) for v in given["relaxation_times_s"]]
    if len(ratios) != len(times) or not (1 <= len(ratios) <= 8):
        raise ValueError(
            "stiffness_ratios and relaxation_times_s must have the same length (1 to 8)"
        )
    law = GeneralizedMaxwellConfig(
        equilibrium_modulus_mpa=float(given["equilibrium_modulus_mpa"]),
        poisson_ratio=float(given["poisson_ratio"]),
        branches=tuple(MaxwellBranch(g, t) for g, t in zip(ratios, times, strict=True)),
        activation_temperature_k=float(given["activation_temperature_k"]),
        reference_temperature_k=float(given["reference_temperature_k"]),
    )
    load = CyclicLoadSpec(
        axis=str(given["axis"]),
        peak_strain=float(given["peak_strain"]),
        frequency_hz=float(given["frequency_hz"]),
        cycles=int(given["cycles"]),
        steps_per_cycle=int(given["steps_per_cycle"]),
        waveform=str(given["waveform"]),
    )
    thermal = SelfHeatingThermal(
        material=ThermalMaterialSpec(
            conductivity_w_per_mm_k=float(given["conductivity_w_per_mm_k"]),
            density_t_per_mm3=float(given["density_t_per_mm3"]),
            specific_heat_mj_per_t_k=float(given["specific_heat_mj_per_t_k"]),
            thermal_expansion_per_k=0.0,
        ),
        initial_temperature_k=float(given["initial_temperature_k"]),
        ambient_temperature_k=float(given["ambient_temperature_k"]),
        convection_w_per_mm2_k=float(given["convection_w_per_mm2_k"]),
        heat_fraction=float(given["heat_fraction"]),
    )
    return law, load, thermal


def _solve(ctx: HarnessContext, args: Mapping[str, Any]) -> Mapping[str, Any]:
    run = _Cyclic.of(ctx, args)
    ctx.check_dofs(len(run.mesh.nodes) * 3)
    ctx.check_mesh_3d(run.mesh)
    res = run.solve(ctx, closure_tolerance=float(args.get("closure_tolerance", 0.10)))
    # As for a static solve: fields are written for the whole load history or not at
    # all, so the last complete result stays in place.
    fields_npz: str | None = None
    if res.converged:
        fields_npz = _keep_fields(
            ctx,
            run.ws,
            "latest_self_heating_3d.npz",
            nodal_temperature_rise_k=res.nodal_temperature_k
            - run.thermal.initial_temperature_k,
            nodal_temperature_k=res.nodal_temperature_k,
            nodal_cycle_dissipation_mj_per_mm3=res.nodal_cycle_dissipation_mj_per_mm3,
            nodal_displacement=res.nodal_displacement,
        )
    doc = dict(res.document())
    ctx.set_receipt(str(doc["result_sha256"]))
    warnings: list[str] = []
    audit = res.ledger
    if not audit.closure_ok:
        warnings.append(
            f"The energy balance closes only to {audit.closure_error:.1%} of the "
            "dissipation (limit "
            f"{audit.config.closure_tolerance:.0%}): the time step is too coarse for the "
            "fastest relaxation time. Increase steps_per_cycle; the error falls in "
            "proportion to the step."
        )
    if not audit.second_law_ok:
        warnings.append("A step reported negative dissipation.")
    if audit.cycle_work_ok is False:
        warnings.append("The net work over the closed cycle is negative.")
    doc["fields_npz"] = fields_npz
    doc["warnings"] = warnings
    if res.convergence is not None and not res.converged:
        doc["reason"] = res.convergence.reason
    return doc


def _keep_fields(
    ctx: HarnessContext,
    ws: Workbench3DWorkspace,
    name: str,
    **fields: Any,
) -> str:
    ws.results_dir.mkdir(parents=True, exist_ok=True)
    path = ws.results_dir / name
    np.savez(path, **fields)
    ctx.record_artifact(path)
    return ctx.relative_path(path)


# -- the map ---------------------------------------------------------------------------------


@dataclasses.dataclass(frozen=True, slots=True, eq=False)
class _MapCall:
    ws: Workbench3DWorkspace
    study: HeatingStudy
    #: Arguments of the cyclic run that the map describes.
    setup: Mapping[str, Any]
    coverage: float
    confidence: float
    share_of_part: float
    #: Seconds of each run that an earlier call with the same arguments has made.
    kept: list[float]

    @classmethod
    def of(cls, ctx: HarnessContext, args: Mapping[str, Any]) -> _MapCall:
        from piginot.bounds.conformal import fewest_cases
        from piginot.serving.self_heating_map_3d import HeatingRange
        from piginot.training.self_heating_map_3d import LEARNED_RUNS, HeatingStudy

        run = _Cyclic.of(ctx, {k: v for k, v in args.items() if k in _OF_A_RUN})
        coverage = float(args.get("coverage", 0.9))
        confidence = float(args.get("confidence", 0.95))
        ends = {
            f.name: float(args.get(f.name, f.default))
            for f in dataclasses.fields(HeatingRange)
        }
        study = HeatingStudy(
            run.mesh,
            run.law,
            run.load,
            run.thermal,
            HeatingRange(**ends),
            learned=int(args.get("learned_runs", LEARNED_RUNS)),
            tests=int(args.get("test_runs", fewest_cases(1.0 - coverage, confidence))),
            seed=int(args.get("seed", 0)),
        )
        setup = {k: args.get(k, p["default"]) for k, p in _SETUP_PROPERTIES.items()}
        return cls(
            run.ws,
            study,
            setup,
            coverage,
            confidence,
            float(args.get("share_of_part", 0.95)),
            study.kept(progress_folder(ctx)),
        )

    @property
    def runs_to_go(self) -> int:
        return self.study.learned + self.study.tests - len(self.kept)

    @property
    def solves_to_go(self) -> int:
        return self.runs_to_go * self.study.load.cycles


_OF_A_RUN: Final = frozenset(("workspace_dir", *_SETUP_PROPERTIES))


def _map_solves(ctx: HarnessContext, args: Mapping[str, Any]) -> int:
    return _MapCall.of(ctx, args).solves_to_go


def _plan_map(ctx: HarnessContext, args: Mapping[str, Any]) -> dict[str, Any]:
    """What a dry run says: how many runs, and how long once one has been made."""
    call = _MapCall.of(ctx, args)
    each = float(np.mean(call.kept)) if call.kept else None
    return {
        "learned_runs": call.study.learned,
        "test_runs": call.study.tests,
        "runs_kept": len(call.kept),
        "cycles_per_run": call.study.load.cycles,
        "part_mesh_nodes": len(call.study.mesh.nodes),
        "coverage": call.coverage,
        "confidence": call.confidence,
        "estimated_seconds": None if each is None else each * call.runs_to_go,
        "one_run": f"{SOLVE_HEATING} with the same arguments takes as long as one run.",
    }


def _make_map(ctx: HarnessContext, args: Mapping[str, Any]) -> Mapping[str, Any]:
    from piginot.training.parametric_3d_progress import TrainingControl
    from piginot.training.self_heating_map_3d import make_heating_map

    deadline = time.monotonic() + TIME_SHARE * ctx.harness.seconds_per_call
    call = _MapCall.of(ctx, args)
    ctx.check_dofs(len(call.study.mesh.nodes) * 3)
    ctx.check_mesh_3d(call.study.mesh)
    ctx.require_fem_solves(call.solves_to_go)
    heating, report = make_heating_map(
        call.study,
        call.setup,
        coverage=call.coverage,
        confidence=call.confidence,
        share_of_part=call.share_of_part,
        control=TrainingControl(
            deadline=deadline,
            charge_solve=ctx.consume_fem_solves,
            store_root=progress_folder(ctx),
        ),
    )
    for path in heating.save(call.ws.heating_map_dir):
        ctx.record_artifact(path)
    clear_unreadable_checks(call.ws.heating_map_dir)
    ctx.state_kv["last_3d_workspace"] = ctx.relative_path(call.ws.root)
    ctx.set_receipt(heating.sha256)
    warnings = []
    if heating.widest > _TOLERANCE:
        warnings.append(
            f"The widest band, ±{percent(heating.widest)}, is wider than the "
            f"±{percent(_TOLERANCE)} that {PREDICT_HEATING} accepts unless told "
            "otherwise, so it will ask the solver. Make the map again with more runs to "
            "learn from (learned_runs) or for a narrower range."
        )
    return {
        "schema": MAP_REPORT_SCHEMA,
        "workspace_dir": ctx.relative_path(call.ws.root),
        "meaning": (
            f"On {heating.test_runs} runs that the map had not seen, its peak temperature "
            f"rise was within {percent(heating.quantities['peak_temperature_rise_k'])} of "
            f"the solver's. That holds for at least {heating.coverage:.0%} of the loads "
            f"in its range, with {heating.confidence:.0%} confidence."
        ),
        "warnings": warnings,
        "limits": list(_LIMITS),
        "map": heating.document(),
        "grid": heating.grid(),
        "report": report,
        "seconds_in_words": in_words(report["seconds"]),
    }


# -- answers from it -------------------------------------------------------------------------


def kept_map(
    ctx: HarnessContext, ws: Workbench3DWorkspace
) -> tuple[SelfHeatingMap3D, BandChecks | None, str]:
    """The heating map of the part, the later checks of its bands, and why it must not answer.

    The reason is empty when it may.
    """
    from piginot.serving.self_heating_map_3d import SelfHeatingMap3D

    try:
        heating = SelfHeatingMap3D.load(ws.heating_map_dir)
    except (ValueError, KeyError, TypeError, OSError, zipfile.BadZipFile) as exc:
        raise ValueError(
            f"the heating map of this part cannot be used: {exc}. Make it again with "
            f"{MAP_HEATING}"
        ) from exc
    if heating is None:
        raise FileNotFoundError(
            f"this part has no heating map yet. Make one with {MAP_HEATING}, or follow "
            f"a single load with {SOLVE_HEATING}"
        )
    ctx.record_resolved_argument(MAP_SHA256, heating.sha256)
    return heating, *later_checks(ctx, ws.heating_map_dir, heating.sha256)


def solved_run(
    ctx: HarnessContext,
    ws: Workbench3DWorkspace,
    mesh: CanonicalMesh3D,
    heating: SelfHeatingMap3D,
    peak_strain: float,
    frequency_hz: float,
) -> tuple[HeatingRun | None, dict[str, Any]]:
    """The run that the map describes, followed by the solver, or ``None`` if it stops."""
    from piginot.serving.self_heating_map_3d import HeatingRun

    law, cyclic, thermal = _run_from(
        {**heating.setup, "peak_strain": peak_strain, "frequency_hz": frequency_hz}
    )
    result = _Cyclic(ws, mesh, law, cyclic, thermal).solve(ctx)
    why = None if result.convergence is None else result.convergence.reason
    report = {
        "converged": bool(result.converged),
        "result_sha256": result.document()["result_sha256"],
        "reason": why,
    }
    return (HeatingRun.of(result) if result.converged else None), report


@dataclasses.dataclass(frozen=True, slots=True, eq=False)
class _Question:
    """Loads to ask about, with the map they are answered from."""

    ws: Workbench3DWorkspace
    mesh: CanonicalMesh3D
    heating: SelfHeatingMap3D
    #: What later runs say about the bands of the map, if any were made.
    checks: BandChecks | None
    #: Why the map must not answer, or empty.
    why_not: str
    mode: str
    tolerance: float
    allowed_rise_k: float | None
    loads: list[Mapping[str, Any]]

    @classmethod
    def of(cls, ctx: HarnessContext, args: Mapping[str, Any]) -> _Question:
        ws, mesh = part_of(ctx, args)
        heating, checks, why_not = kept_map(ctx, ws)
        allowed = args.get("allowed_rise_k")
        return cls(
            ws,
            mesh,
            heating,
            checks,
            why_not,
            str(args.get("mode", "certified")),
            float(args.get("tolerance", _TOLERANCE)),
            None if allowed is None else float(allowed),
            list(args["loads"]),
        )

    def judge(
        self, load: Mapping[str, Any]
    ) -> tuple[HeatingRun | None, tuple[Check, ...], list[str]]:
        """What the map says, what was checked, and why the solver should be asked."""
        if self.mode == "exact":
            return None, (), ["an exact solve was asked for"]
        said = self.heating.answer(
            self.mesh.mesh_id,
            float(load["peak_strain"]),
            float(load["frequency_hz"]),
            tolerance=self.tolerance,
        )
        why_not = [self.why_not] if self.why_not else []
        return said.run, said.checks, [*said.doubts, *why_not]

    @property
    def cycles(self) -> int:
        return int(self.heating.setup["cycles"])

    def solves(self) -> int:
        """That a call will spend at most."""
        if self.mode == "fast":
            return 0
        return self.cycles * sum(bool(self.judge(load)[2]) for load in self.loads)

    def settle(
        self, ctx: HarnessContext, i: int, load: Mapping[str, Any], deadline: float
    ) -> tuple[dict[str, Any], HeatingRun | None]:
        """The answer for one load, from the map, from the solver, or none."""
        from piginot.serving.self_heating_map_3d import HEATING_QUANTITIES

        said, checks, doubts = self.judge(load)
        by: AnsweredBy = "nobody"
        run: HeatingRun | None = None
        solved: dict[str, Any] | None = None
        if not doubts and said is not None:
            by, run = "model", said
        elif self.mode != "fast":
            if time.monotonic() > deadline:
                doubts.append("the time for one call ran out before its run")
            else:
                run, solved = self._solve(ctx, load)
                if run is None:
                    doubts.append(f"the run did not end: {solved['reason']}")
                else:
                    by = "solver"
        widths = self.heating.quantities if by == "model" else {}
        numbers = (
            None
            if run is None
            else estimates(run.quantities, HEATING_QUANTITIES, widths)
        )
        receipt = self._receipt(load, by, said, checks, solved, doubts)
        entry = {
            "name": str(load.get("name") or f"load {i + 1}"),
            "peak_strain": float(load["peak_strain"]),
            "frequency_hz": float(load["frequency_hz"]),
            "answered_by": by,
            "doubts": doubts,
            "quantities": numbers,
            "stays_cool_enough": self._allowed(numbers, float(load["frequency_hz"])),
            "trust_receipt": receipt,
            "verification_tier": receipt["verification_tier"],
        }
        return entry, run

    def _allowed(
        self, numbers: Mapping[str, Any] | None, frequency_hz: float
    ) -> dict[str, Any] | None:
        """Against the allowed temperature rise, at the top of the band."""
        if self.allowed_rise_k is None:
            return None
        strain = None
        at = self.heating.within
        if (
            self.mesh.mesh_id == self.heating.mesh_id
            and not self.why_not
            and self.heating.widest <= self.tolerance
            and not at.beyond(at.strain_from, frequency_hz)
        ):
            strain = self.heating.largest_strain(frequency_hz, self.allowed_rise_k)
        return {
            "passed": None
            if numbers is None
            else numbers["peak_temperature_rise_k"]["upper"] <= self.allowed_rise_k,
            "largest_strain": strain,
            "at_least": strain == at.strain_to,
        }

    def _solve(
        self, ctx: HarnessContext, load: Mapping[str, Any]
    ) -> tuple[HeatingRun | None, dict[str, Any]]:
        strain, frequency = float(load["peak_strain"]), float(load["frequency_hz"])
        return solved_run(ctx, self.ws, self.mesh, self.heating, strain, frequency)

    def _receipt(
        self,
        load: Mapping[str, Any],
        by: AnsweredBy,
        said: HeatingRun | None,
        checks: Sequence[Check],
        solved: Mapping[str, Any] | None,
        doubts: Sequence[str],
    ) -> dict[str, Any]:
        from piginot.contracts import canonical_json_bytes

        heating = self.heating
        what = {
            "mesh_id": self.mesh.mesh_id,
            "setup": dict(heating.setup),
            "peak_strain": float(load["peak_strain"]),
            "frequency_hz": float(load["frequency_hz"]),
        }
        off = None if said is None else heating.out_of_balance_of(said)
        return trust_receipt(
            by,
            mode=self.mode,
            model="heating_map",
            model_sha256=heating.sha256,
            mesh_id=self.mesh.mesh_id,
            request_hash=hashlib.sha256(canonical_json_bytes(what)).hexdigest(),
            admissibility=None if off is None else {"passed": True, "heat_gap": off},
            bands=None
            if not checks
            else {
                "coverage": heating.coverage,
                "share_of_part": heating.share_of_part,
                "confidence": heating.confidence,
                "test_loads": heating.test_runs,
                "half_widths": dict(heating.quantities),
                "field_half_widths": {"nodal_temperature_rise_k": heating.field_band},
            },
            checks=checks,
            solved=solved,
            doubts=doubts,
        )


def _predict_solves(ctx: HarnessContext, args: Mapping[str, Any]) -> int:
    return _Question.of(ctx, args).solves()


def _predict(ctx: HarnessContext, args: Mapping[str, Any]) -> Mapping[str, Any]:
    deadline = time.monotonic() + TIME_SHARE * ctx.harness.seconds_per_call
    asked = _Question.of(ctx, args)
    ctx.check_dofs(len(asked.mesh.nodes) * 3)
    ctx.require_fem_solves(asked.solves())
    entries = []
    fields: str | None = None
    start = float(asked.heating.setup["initial_temperature_k"])
    for i, load in enumerate(asked.loads):
        entry, run = asked.settle(ctx, i, load, deadline)
        entries.append(entry)
        if i == 0 and run is not None:
            fields = _keep_fields(
                ctx,
                asked.ws,
                _FIELDS_FILE,
                nodal_temperature_rise_k=run.nodal_rise_k,
                nodal_temperature_k=start + run.nodal_rise_k,
            )
    by = [e["answered_by"] for e in entries]
    counts = {
        "from_model": by.count("model"),
        "solved": by.count("solver"),
        "unanswered": by.count("nobody"),
    }
    result = {
        "schema": HEATING_ANSWERS_SCHEMA,
        "workspace_dir": ctx.relative_path(asked.ws.root),
        "mode": asked.mode,
        "tolerance": asked.tolerance,
        "allowed_rise_k": asked.allowed_rise_k,
        "map": asked.heating.document(),
        "band_checks": None if asked.checks is None else asked.checks.summary(),
        "loads": entries,
        "counts": counts,
        "fields_npz": fields,
        "meaning": _meaning(entries, counts, asked.allowed_rise_k),
        "warnings": [f"Every load is solved, because {asked.why_not}. {MAP_AGAIN}"]
        if asked.why_not
        else [],
        "limits": list(_LIMITS) if counts["from_model"] else [],
    }
    asked.ws.results_dir.mkdir(parents=True, exist_ok=True)
    kept = asked.ws.results_dir / _ANSWERS_FILE
    text = json.dumps(result, indent=2, sort_keys=True, allow_nan=False)
    kept.write_text(text + "\n", encoding="utf-8")
    ctx.record_artifact(kept)
    ctx.state_kv["last_3d_workspace"] = ctx.relative_path(asked.ws.root)
    ctx.set_receipt(entries[0]["trust_receipt"]["receipt_sha256"])
    return result


def _meaning(
    entries: Sequence[Mapping[str, Any]],
    counts: Mapping[str, int],
    allowed_rise_k: float | None,
) -> str:
    if len(entries) > 1:
        rest = f", {counts['unanswered']} without an answer"
        return (
            f"{len(entries)} loads: {counts['from_model']} answered by the map, "
            f"{counts['solved']} solved{rest if counts['unanswered'] else ''}."
        )
    one = entries[0]
    if one["quantities"] is None:
        return f"There is no answer for this load: {'; '.join(one['doubts'])}."
    peak = one["quantities"]["peak_temperature_rise_k"]
    gap = peak["upper"] - peak["value"]
    said = [
        f"Stretched by {percent(one['peak_strain'])} at {one['frequency_hz']:.3g} Hz, the "
        f"hottest point gets {peak['value']:.3g}{f' ± {gap:.1g}' if gap else ''} K warmer."
    ]
    if one["answered_by"] == "solver":
        said.append(f"It was solved because {'; '.join(one['doubts'])}.")
    cool = one["stays_cool_enough"]
    if cool is not None:
        said.append(
            f"That is {'within' if cool['passed'] else 'more than'} the "
            f"{allowed_rise_k:.3g} K allowed."
        )
        if cool["largest_strain"] is not None:
            more = "at least " if cool["at_least"] else ""
            said.append(
                f"At this frequency it stays below that up to a peak strain of "
                f"{more}{percent(cool['largest_strain'])}."
            )
    return " ".join(said)


def register_self_heating(reg: CapabilityRegistry) -> None:
    share = {"type": "number", "minimum": 0.5, "maximum": 0.99}
    reg.register(
        CapabilitySpec(
            name=SOLVE_HEATING,
            domain=CapabilityDomain.MULTIPHYSICS,
            summary="Cyclic loading of a viscoelastic part: dissipation heats it, heat shifts relaxation.",
            description=(
                "Drives a finite-strain generalized-Maxwell law through a cyclic displacement "
                "of the part (min face clamped, max face driven along one axis) and couples it "
                "to transient heat conduction with convection. Reports the hysteresis loop, the "
                "dissipation per cycle and per relaxation level, the temperature field, the "
                "adiabatic heating rate, and two energy balances: mechanical (work against stored "
                "energy plus dissipation, closed-cycle work) and thermal (heat released against "
                "stored heat plus convective loss)."
            ),
            input_schema={
                "type": "object",
                "properties": {
                    "workspace_dir": {"type": "string"},
                    **{k: _SETUP_PROPERTIES[k] for k in ("axis", "waveform")},
                    **_LOAD_PROPERTIES,
                    **{
                        k: v
                        for k, v in _SETUP_PROPERTIES.items()
                        if k not in ("axis", "waveform")
                    },
                    "closure_tolerance": {
                        "type": "number",
                        "minimum": 0.0,
                        "default": 0.10,
                    },
                },
                "additionalProperties": False,
            },
            output_schema=NONLINEAR_SOLVE_OUTPUT,
            cost_class=CostClass.SOLVER_ORACLE,
            default_fem_solves=2,
            tags=(
                "viscoelastic",
                "self-heating",
                "thermo-mechanical",
                "3d",
                "stateful",
            ),
            epistemic_scope=(
                "Numerical agreement with the discrete model: a generalized-Maxwell law with "
                "temperature-dependent relaxation, dissipation as the only heat source, one-step "
                "lagged coupling, no thermoelastic effect or thermal expansion. Energy closure is "
                "first order in the step. Not an experimental validation."
            ),
        ),
        _solve,
    )
    reg.register(
        CapabilitySpec(
            name=MAP_HEATING,
            domain=CapabilityDomain.SURROGATE,
            summary=(
                "Map how warm your part gets over how far and how often it is loaded, with "
                "an error band, so that single loads need no solve."
            ),
            description=(
                "Follows the part through its load cycles at a few peak strains and "
                "frequencies, as multiphysics.solve_cyclic_self_heating_3d does for one, and "
                "learns the peak temperature, the heat and the temperature field between "
                "them. Then it runs others, drawn at random, and turns the largest gaps into "
                "error bands that hold for the stated share of loads with the stated "
                "confidence. From then on surrogate.predict_self_heating_3d answers single "
                "loads at once. A call that would pass the time limit stops with "
                "TRAINING_STOPPED_AT_TIME_LIMIT and keeps its runs."
            ),
            input_schema={
                "type": "object",
                "properties": {
                    "workspace_dir": {"type": "string"},
                    "strain_from": {
                        "type": "number",
                        "title": "Smallest peak strain",
                        "exclusiveMinimum": 0.0,
                        "maximum": 0.3,
                        "default": 0.01,
                    },
                    "strain_to": {
                        "type": "number",
                        "title": "Largest peak strain",
                        "exclusiveMinimum": 0.0,
                        "maximum": 0.3,
                        "default": 0.1,
                    },
                    "frequency_from_hz": {
                        "type": "number",
                        "title": "Lowest frequency (Hz)",
                        "exclusiveMinimum": 0.0,
                        "default": 0.1,
                    },
                    "frequency_to_hz": {
                        "type": "number",
                        "title": "Highest frequency (Hz)",
                        "exclusiveMinimum": 0.0,
                        "default": 10.0,
                    },
                    **_SETUP_PROPERTIES,
                    "coverage": {
                        **share,
                        "title": "Share of loads the band holds for",
                        "default": 0.9,
                    },
                    "confidence": {
                        **share,
                        "title": "Confidence in that share",
                        "default": 0.95,
                    },
                    "share_of_part": {
                        "type": "number",
                        "title": "Share of the part the temperature field's band holds for",
                        "minimum": 0.5,
                        "maximum": 1.0,
                        "default": 0.95,
                    },
                    "learned_runs": {
                        "type": "integer",
                        "title": "Runs to learn from",
                        "minimum": 8,
                        "maximum": 200,
                        "default": 16,
                        "description": "More make the band narrower.",
                    },
                    "test_runs": {
                        "type": "integer",
                        "title": "Runs it is tested on",
                        "minimum": 5,
                        "maximum": 500,
                        "description": (
                            "Default: the fewest that give a band, 29 for 90 % of loads "
                            "with 95 % confidence, 11 for 80 % with 90 %."
                        ),
                    },
                    "seed": {"type": "integer", "minimum": 0, "default": 0},
                },
                "additionalProperties": False,
            },
            cost_class=CostClass.TRAINING_JOB,
            fem_solve_estimate=_map_solves,
            dry_run_details=_plan_map,
            epistemic_scope=(
                "Agreement with full runs on the same mesh and with the same material "
                "numbers. Not an experimental validation."
            ),
            tags=(
                "surrogate",
                "3d",
                "conformal",
                "self-heating",
                "viscoelastic",
                "map",
            ),
        ),
        _make_map,
    )
    reg.register(
        CapabilitySpec(
            name=PREDICT_HEATING,
            domain=CapabilityDomain.SURROGATE,
            summary=(
                "How warm your part gets at any peak strain and frequency, at once and with "
                "an error band, and how far it can be loaded without getting too warm."
            ),
            description=(
                "Answers up to 200 loads from the map of surrogate.map_self_heating_3d. An "
                "answer counts only when the part has the same mesh, the load is inside the "
                "range of the map, the predicted heat adds up as the band allows and the band is "
                "within tolerance. Every other load is run with FEM (mode "
                "certified) or left open (mode fast), and doubts says why. With "
                "allowed_rise_k, each load also gets the largest peak strain at its "
                "frequency that stays below that temperature rise."
            ),
            input_schema={
                "type": "object",
                "properties": {
                    "workspace_dir": {"type": "string"},
                    "loads": {
                        "type": "array",
                        "title": "Loads to ask about",
                        "minItems": 1,
                        "maxItems": _MOST_LOADS,
                        "items": {
                            "type": "object",
                            "properties": {
                                "name": {"type": "string"},
                                **_LOAD_PROPERTIES,
                            },
                            "required": ["peak_strain", "frequency_hz"],
                            "additionalProperties": False,
                        },
                    },
                    "allowed_rise_k": {
                        "type": "number",
                        "title": "Allowed temperature rise (K)",
                        "exclusiveMinimum": 0.0,
                    },
                    "mode": {
                        "type": "string",
                        "enum": ["fast", "certified", "exact"],
                        "default": "certified",
                        "description": (
                            "Fast never solves. Certified solves where the bands do not "
                            "hold. Exact solves every load."
                        ),
                    },
                    "tolerance": {
                        "type": "number",
                        "title": "Widest error band that is accepted (share of the value)",
                        "exclusiveMinimum": 0.0,
                        "maximum": 1.0,
                        "default": _TOLERANCE,
                    },
                },
                "required": ["loads"],
                "additionalProperties": False,
            },
            cost_class=CostClass.SURROGATE,
            fem_solve_estimate=_predict_solves,
            epistemic_scope=(
                "From the map: within the stated band of a full run on the same mesh for the "
                "stated share of loads. Solved: a full run. Neither is an experimental "
                "validation."
            ),
            tags=("surrogate", "3d", "conformal", "self-heating", "what-if", "part"),
        ),
        _predict,
    )


__all__ = (
    "HEATING_ANSWERS_SCHEMA",
    "MAP_HEATING",
    "MAP_REPORT_SCHEMA",
    "PREDICT_HEATING",
    "SOLVE_HEATING",
    "register_self_heating",
)
