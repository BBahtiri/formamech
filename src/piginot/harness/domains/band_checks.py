"""Check with new solves whether the error bands of quick answers still hold.

``surrogate.recheck_bands_3d`` solves loads that the bands were not measured on and counts
how many answers were outside of their band. Half of them are drawn from what the project
has asked before, half from the range the bands promise something about. Every check is kept
beside the bands and named in the ledger entry of its call, so the counts of many calls add
up. When they speak against the bands, quick answers stop until new bands are measured
(:mod:`piginot.bounds.rechecks`).
"""

from __future__ import annotations

import dataclasses
import math
import time
from collections.abc import Mapping
from pathlib import Path
from typing import TYPE_CHECKING, Any, Final, Protocol

import numpy as np

from piginot.harness.contracts import CapabilityDomain, CapabilitySpec, CostClass
from piginot.harness.domains.banded_answers import (
    BAND_CHECKS,
    CHECKS_CHANGED,
    percent,
)
from piginot.harness.domains.part_answers import (
    ANSWERS_SHA256,
    CALIBRATE_PART,
    MEASURE_AGAIN,
    PREDICT_PART,
    asked_loads,
    face_areas,
    forces_of,
    kept_answers,
    solved_load,
)
from piginot.harness.domains.part_inputs import PART_MATERIAL_PROPERTIES
from piginot.harness.domains.part_learning import TIME_SHARE, own_part
from piginot.harness.domains.self_heating import (
    MAP_AGAIN,
    MAP_HEATING,
    MAP_SHA256,
    PREDICT_HEATING,
    kept_map,
    part_of,
    solved_run,
)
from piginot.harness.registry import CapabilityRegistry
from piginot.harness.session import HarnessContext

if TYPE_CHECKING:
    from piginot.bounds.rechecks import BandChecks, CaseSource
    from piginot.geometry.mesh3d import CanonicalMesh3D
    from piginot.serving.part_answers_3d import PartAnswers3D
    from piginot.serving.self_heating_map_3d import SelfHeatingMap3D
    from piginot.ui.workbench_3d.state_3d import Workbench3DWorkspace

RECHECK_BANDS: Final = "surrogate.recheck_bands_3d"
RECHECK_SCHEMA: Final = "formamech.band-recheck-3d-v1"

_CHECKS: Final = 10
_MOST_CHECKS: Final = 200

_LIMITS: Final = (
    "The solves are made on the same mesh as the answers. They say nothing about the mesh, "
    "the material model or a test in the lab.",
    "Loads from the range are what the bands promise something about. The loads you asked "
    "are counted apart, because the promise is for the whole range and not for a corner of "
    "it that you use most.",
)

Case = dict[str, Any]


class _Answers(Protocol):
    """Quick answers of one kind, with bands that can be checked."""

    @property
    def ws(self) -> Workbench3DWorkspace: ...
    @property
    def folder(self) -> Path: ...
    @property
    def bands_sha256(self) -> str: ...
    @property
    def coverage(self) -> float: ...
    @property
    def half_widths(self) -> dict[str, float]: ...
    @property
    def solves_per_case(self) -> int: ...
    @property
    def seconds_per_case(self) -> float | None: ...
    @property
    def nodes(self) -> int: ...
    @property
    def again(self) -> str:
        """What to do when the bands do not hold."""
        ...

    def from_range(self, rng: np.random.Generator) -> Case: ...
    def asked(self, ctx: HarnessContext) -> dict[str, Case]:
        """Every load that these bands gave an answer for, by a key of its own."""
        ...

    def gaps(self, ctx: HarnessContext, case: Case) -> dict[str, float] | None:
        """How far the answer is from a solve, or ``None`` when the solver finds none."""
        ...


@dataclasses.dataclass(frozen=True, slots=True, eq=False)
class _OtherLoads:
    """What other loads do to the part."""

    ws: Workbench3DWorkspace
    answers: PartAnswers3D
    areas: dict[str, float]
    again: str = MEASURE_AGAIN
    solves_per_case: int = 1

    @classmethod
    def of(cls, ctx: HarnessContext, args: Mapping[str, Any]) -> _OtherLoads:
        ws, own, _ = own_part(ctx, args)
        answers, _, why_not = kept_answers(ctx, ws, own)
        if answers is None:
            raise FileNotFoundError(
                f"there are no error bands to check: {why_not}. Measure them with "
                f"{CALIBRATE_PART}"
            )
        _countable(why_not, MEASURE_AGAIN)
        return cls(ws, answers, face_areas(ws))

    @property
    def folder(self) -> Path:
        return self.ws.part_answers_dir

    @property
    def bands_sha256(self) -> str:
        return self.answers.bands.sha256

    @property
    def coverage(self) -> float:
        return self.answers.bands.coverage

    @property
    def half_widths(self) -> dict[str, float]:
        return self.answers.bands.half_widths

    @property
    def seconds_per_case(self) -> float | None:
        return float(self.answers.model.training["on_part_mesh"]["trained_seconds"])

    @property
    def nodes(self) -> int:
        return len(self.answers.base.mesh.nodes)

    def from_range(self, rng: np.random.Generator) -> Case:
        place = rng.random(self.answers.members.numbers)
        request = self.answers.members.member(place, "band-check")
        return {"forces_n": forces_of(self.areas, request)}

    def asked(self, ctx: HarnessContext) -> dict[str, Case]:
        return {
            str(load["trust_receipt"]["artifact_digests"]["request_hash"]): {
                "forces_n": load["forces_n"]
            }
            for entry, result in ctx.earlier_results(PREDICT_PART)
            if _with(entry, ANSWERS_SHA256, self.bands_sha256)
            for load in result["loads"]
            if load["answered_by"] == "model"
        }

    def gaps(self, ctx: HarnessContext, case: Case) -> dict[str, float] | None:
        request = asked_loads(self.ws, self.answers.members, [case])[0].request
        solved, _ = solved_load(ctx, request, self.answers.model)
        return None if solved is None else self.answers.gaps(request, solved)


@dataclasses.dataclass(frozen=True, slots=True, eq=False)
class _SelfHeating:
    """How warm the part gets under repeated loads."""

    ws: Workbench3DWorkspace
    mesh: CanonicalMesh3D
    heating: SelfHeatingMap3D
    again: str = MAP_AGAIN
    #: No run of this map says how long the next one takes.
    seconds_per_case: float | None = None

    @classmethod
    def of(cls, ctx: HarnessContext, args: Mapping[str, Any]) -> _SelfHeating:
        ws, mesh = part_of(ctx, args)
        heating, _, why_not = kept_map(ctx, ws)
        _countable(why_not, MAP_AGAIN)
        if heating.mesh_id != mesh.mesh_id:
            raise FileNotFoundError(
                "there are no error bands to check: the mesh of the part has changed "
                f"since its heating map. Make it again with {MAP_HEATING}"
            )
        return cls(ws, mesh, heating)

    @property
    def folder(self) -> Path:
        return self.ws.heating_map_dir

    @property
    def bands_sha256(self) -> str:
        return self.heating.sha256

    @property
    def coverage(self) -> float:
        return self.heating.coverage

    @property
    def half_widths(self) -> dict[str, float]:
        return self.heating.half_widths

    @property
    def solves_per_case(self) -> int:
        return int(self.heating.setup["cycles"])

    @property
    def nodes(self) -> int:
        return len(self.mesh.nodes)

    def from_range(self, rng: np.random.Generator) -> Case:
        strain, frequency = self.heating.within.load_at(rng.random(2))
        return {"peak_strain": strain, "frequency_hz": frequency}

    def asked(self, ctx: HarnessContext) -> dict[str, Case]:
        return {
            str(load["trust_receipt"]["artifact_digests"]["request_hash"]): {
                k: float(load[k]) for k in ("peak_strain", "frequency_hz")
            }
            for entry, result in ctx.earlier_results(PREDICT_HEATING)
            if _with(entry, MAP_SHA256, self.bands_sha256)
            for load in result["loads"]
            if load["answered_by"] == "model"
        }

    def gaps(self, ctx: HarnessContext, case: Case) -> dict[str, float] | None:
        load = (case["peak_strain"], case["frequency_hz"])
        run, _ = solved_run(ctx, self.ws, self.mesh, self.heating, *load)
        return None if run is None else self.heating.gaps(*load, run)


def _countable(why_not: str, again: str) -> None:
    """Bands that no longer hold can be checked further. Lost counts cannot be added to."""
    if why_not == CHECKS_CHANGED:
        raise ValueError(f"{why_not}, so nothing can be added to them. {again}")


def _with(entry: Mapping[str, Any], name: str, sha256: str) -> bool:
    return (entry.get("resolved_arguments") or {}).get(name) == sha256


_KINDS: Final[Mapping[str, type[_OtherLoads] | type[_SelfHeating]]] = {
    "other_loads": _OtherLoads,
    "self_heating": _SelfHeating,
}


@dataclasses.dataclass(frozen=True, slots=True, eq=False)
class _Plan:
    """Which loads a call solves. The same project and arguments give the same ones."""

    answers: _Answers
    so_far: BandChecks
    cases: list[tuple[CaseSource, str, Case]]
    #: Loads that were asked, answered by the model and not checked yet.
    asked_left: int

    @classmethod
    def of(cls, ctx: HarnessContext, args: Mapping[str, Any]) -> _Plan:
        from piginot.bounds.rechecks import BandChecks, CaseSource

        answers = _KINDS[str(args.get("bands_of", "other_loads"))].of(ctx, args)
        so_far = BandChecks.go_on(
            answers.folder,
            bands_sha256=answers.bands_sha256,
            coverage=answers.coverage,
            half_widths=answers.half_widths,
        )
        wanted = int(args.get("checks", _CHECKS))
        which = str(args.get("loads_from", "both"))
        done = {c.key for c in so_far.of(CaseSource.ASKED)}
        asked = {} if which == "range" else answers.asked(ctx)
        left = sorted(set(asked) - done)
        take = min(len(left), wanted if which == "asked" else math.ceil(wanted / 2))
        if which == "asked" and not left:
            raise ValueError(
                "no load that you asked is left to check. Ask some first, or set "
                "loads_from to range"
            )
        # From the hash of the bands, so that nobody picks the loads.
        words = [int(answers.bands_sha256[i : i + 8], 16) for i in range(0, 64, 8)]
        pick = np.random.default_rng([*words, 1, len(done)])
        keys = [left[i] for i in pick.permutation(len(left))[:take]]
        cases = [(CaseSource.ASKED, key, asked[key]) for key in keys]
        if which != "asked":
            drawn = len(so_far.of(CaseSource.RANGE))
            for i in range(wanted - take):
                rng = np.random.default_rng([*words, 0, drawn + i])
                cases.append((CaseSource.RANGE, "", answers.from_range(rng)))
        return cls(answers, so_far, cases, len(left))

    @property
    def solves(self) -> int:
        return len(self.cases) * self.answers.solves_per_case


def _solves_to_go(ctx: HarnessContext, args: Mapping[str, Any]) -> int:
    return _Plan.of(ctx, args).solves


def _plan_check(ctx: HarnessContext, args: Mapping[str, Any]) -> dict[str, Any]:
    """What a dry run says: how many loads of each kind, and how long that takes."""
    from piginot.bounds.rechecks import CaseSource

    plan = _Plan.of(ctx, args)
    each = plan.answers.seconds_per_case
    sources = [source for source, _, _ in plan.cases]
    return {
        "from_asked": sources.count(CaseSource.ASKED),
        "from_range": sources.count(CaseSource.RANGE),
        "asked_left": plan.asked_left,
        "solves": plan.solves,
        "part_mesh_nodes": plan.answers.nodes,
        "estimated_seconds": None if each is None else each * len(plan.cases),
        "so_far": plan.so_far.summary(),
    }


def _recheck(ctx: HarnessContext, args: Mapping[str, Any]) -> Mapping[str, Any]:
    from piginot import __version__
    from piginot.bounds.rechecks import CheckedCase

    began = time.monotonic()
    budget = TIME_SHARE * ctx.harness.seconds_per_call
    plan = _Plan.of(ctx, args)
    answers, checks = plan.answers, plan.so_far
    ctx.check_dofs(answers.nodes * 3)
    ctx.require_fem_solves(plan.solves)
    longest = 0.0
    fresh: list[CheckedCase] = []
    for source, key, case in plan.cases:
        started = time.monotonic()
        if fresh and started - began + longest > budget:
            break
        gaps = answers.gaps(ctx, case)
        # No solution where the model gave one is as wrong as an answer can be.
        found = {
            band: gaps[band] if gaps and math.isfinite(gaps[band]) else None
            for band in checks.half_widths
        }
        one = CheckedCase(source, case, found, __version__, key)
        fresh.append(one)
        checks = checks.with_case(one)
        # Kept one by one: a solve that was paid for counts, whatever comes after it.
        path = checks.save(answers.folder)
        longest = max(longest, time.monotonic() - started)
    ctx.record_artifact(path)
    summary = checks.summary()
    # In the hash chain itself, so that a check cannot be taken back.
    ctx.record_resolved_argument(BAND_CHECKS, {**summary, "sha256": checks.sha256})
    ctx.state_kv["last_3d_workspace"] = ctx.relative_path(answers.ws.root)
    ctx.set_receipt(checks.sha256)
    left = len(plan.cases) - len(fresh)
    warnings = []
    if left:
        warnings.append(
            f"The time for one call ran out with {left} loads to go. The others are "
            "counted. Call again for more."
        )
    if checks.broken:
        warnings.append(
            f"Quick answers of this kind are off: every load is solved. {answers.again}"
        )
    return {
        "schema": RECHECK_SCHEMA,
        "workspace_dir": ctx.relative_path(answers.ws.root),
        "bands_of": str(args.get("bands_of", "other_loads")),
        "meaning": _meaning(checks),
        "warnings": warnings,
        "limits": list(_LIMITS),
        "checks": summary,
        "bands": sorted(
            checks.by_band(), key=lambda b: list(IN_WORDS).index(b["band"])
        ),
        "new_cases": [
            {
                **one.document(),
                "outside": [b for b in checks.half_widths if checks.is_outside(one, b)],
            }
            for one in fresh
        ],
        "earlier_bands": [dict(e) for e in checks.earlier],
        "record_path": ctx.relative_path(path),
        "seconds": time.monotonic() - began,
    }


#: The bands in words, for a sentence.
IN_WORDS: Final[Mapping[str, str]] = {
    "max_displacement_mm": "the largest displacement",
    "peak_von_mises_mpa": "the peak stress at the nodes",
    "quadrature_peak_von_mises_mpa": "the peak stress at the Gauss points",
    "von_mises_mpa": "the stress over the part",
    "displacement_mm": "the displacement over the part",
    "peak_temperature_rise_k": "the peak temperature rise",
    "total_dissipation_mj": "the dissipated energy",
    "adiabatic_rise_per_cycle_k_max": "the rise per cycle without heat loss",
    "nodal_rise_k": "the temperature over the part",
}


def _bands(count: int) -> str:
    return "band" if count == 1 else "bands"


def _meaning(checks: BandChecks) -> str:
    from piginot.bounds.rechecks import BandStatus, CaseSource

    allowed = percent(checks.alpha)
    count = len(checks.cases)
    out = sum(checks.summary()["outside"].values())
    said = (
        f"{count} load{'s were' if count != 1 else ' was'} solved after the bands were "
        "measured, "
    )
    said += (
        "and every answer was within its bands."
        if not out
        else f"and {out} of the answers {'were' if out != 1 else 'was'} outside of a band."
    )
    if checks.status is BandStatus.BROKEN:
        order = list(IN_WORDS)
        (band, source), *_ = sorted(checks.broken, key=lambda b: order.index(b[0]))
        others = len({b for b, _ in checks.broken}) - 1
        too = f", and {others} other {_bands(others)} did no better" if others else ""
        return (
            f"The error bands no longer hold: {IN_WORDS[band]} was outside for "
            f"{checks.outside(band, source)} of {len(checks.of(source))} loads "
            f"{'you asked' if source is CaseSource.ASKED else 'from the range'}{too}. "
            f"Each band allows {allowed} of them."
        )
    if checks.status is BandStatus.CONFIRMED:
        return (
            f"The error bands hold. {said} Those from the range alone confirm that at "
            f"least {checks.coverage:.0%} of loads are within each band."
        )
    more = checks.more_to_confirm
    return (
        f"{said} Each band allows {allowed} of the loads outside, so nothing speaks "
        f"against them. {more} more {'load' if more == 1 else 'loads'} from the range, all "
        "within, would confirm them anew."
    )


def register_band_checks(reg: CapabilityRegistry) -> None:
    reg.register(
        CapabilitySpec(
            name=RECHECK_BANDS,
            domain=CapabilityDomain.SURROGATE,
            summary=(
                "Check with new solves whether the error bands of your quick answers still "
                "hold."
            ),
            description=(
                "After surrogate.calibrate_part_3d or surrogate.map_self_heating_3d. Solves "
                "loads that the bands were not measured on, half of them drawn from the "
                "loads this project asked and the model answered, and counts the answers "
                "outside of their band. The counts of all calls add up, and it can be "
                "called as often as you like. When too many are outside, quick answers "
                "stop and every load is solved until new bands are measured. The counts "
                "are kept in the ledger and shown in the credibility table."
            ),
            input_schema={
                "type": "object",
                "properties": {
                    "workspace_dir": {"type": "string"},
                    "bands_of": {
                        "type": "string",
                        "title": "Which answers",
                        "enum": list(_KINDS),
                        "default": "other_loads",
                        "description": (
                            "What other loads do to the part, or how warm it gets under "
                            "repeated loads. One load of the second kind takes as many "
                            "solves as the map has cycles."
                        ),
                    },
                    "checks": {
                        "type": "integer",
                        "title": "Loads to solve",
                        "minimum": 1,
                        "maximum": _MOST_CHECKS,
                        "default": _CHECKS,
                    },
                    "loads_from": {
                        "type": "string",
                        "title": "Where the loads come from",
                        "enum": ["both", "asked", "range"],
                        "default": "both",
                        "description": (
                            "Asked: at random from what the model answered in this "
                            "project. Range: at random from all loads that the bands were "
                            "measured for."
                        ),
                    },
                    **PART_MATERIAL_PROPERTIES,
                },
                "additionalProperties": False,
            },
            cost_class=CostClass.SOLVER_ORACLE,
            # Every call checks other loads.
            idempotent=False,
            fem_solve_estimate=_solves_to_go,
            dry_run_details=_plan_check,
            epistemic_scope=(
                "Agreement of the quick answers with exact solves on the same mesh. Not an "
                "experimental validation."
            ),
            tags=(
                "surrogate",
                "3d",
                "conformal",
                "bands",
                "coverage",
                "monitor",
                "part",
            ),
        ),
        _recheck,
    )


__all__ = ("IN_WORDS", "RECHECK_BANDS", "RECHECK_SCHEMA", "register_band_checks")
