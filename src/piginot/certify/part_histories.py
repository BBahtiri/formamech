"""What the solved life and breaking load of a part say about a requirement.

``multiphysics.solve_fatigue_life_3d`` and ``multiphysics.solve_phase_field_fracture_3d`` save
their answer beside the part. Read here, it closes a window of a requirement contract the way
a part check does: only while it belongs to the part and the brief as they are now, and only
for as far as it was solved. A solve that ended early still proves that the part lasts that
long, and nothing beyond it.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Final

from piginot.certify.load_cycles import MOST_COUNTED
from piginot.certify.material_presets import FRACTURE_PRESETS, MATERIAL_PRESETS

#: What is added to a result after its receipt was made, and what differs between two runs.
_BESIDE_THE_RECEIPT: Final = frozenset(
    {"wall_time_s", "receipt_sha256", "workspace_dir", "states", "close_up"}
)


def history_receipt(document: Mapping[str, Any]) -> str:
    """Hash of a result without what differs between two runs of the same inputs."""
    kept = {k: v for k, v in document.items() if k not in _BESIDE_THE_RECEIPT}
    text = json.dumps(kept, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


@dataclass(frozen=True, slots=True)
class SolvedIn:
    """Where the value of a quantity comes from."""

    #: Name of the file in the results folder of the part, without its ending.
    result: str
    capability: str
    called: str


SOLVED_IN: Final[Mapping[str, SolvedIn]] = {
    "cycles_to_break": SolvedIn(
        "fatigue_life", "multiphysics.solve_fatigue_life_3d", "fatigue life"
    ),
    "breaking_load_factor": SolvedIn(
        "breaking_load", "multiphysics.solve_phase_field_fracture_3d", "breaking load"
    ),
}


#: Names of the preset materials that yield before they break.
_YIELD_FIRST: Final = frozenset(
    str(v["name"]).lower()
    for k, v in MATERIAL_PRESETS.items()
    if k not in FRACTURE_PRESETS
)


class NoAnswer(ValueError):
    """The saved result does not say how large the quantity is for this part and brief."""

    def __init__(self, why: str, *, solved_again_helps: bool = True) -> None:
        super().__init__(why)
        self.solved_again_helps = solved_again_helps


@dataclass(frozen=True, slots=True)
class Solved:
    """A value from a saved result. ``at_least``: the solve ended before the part did."""

    value: float
    at_least: bool = False


def solved_value(
    qoi: str, result: Mapping[str, Any] | None, brief_doc: Mapping[str, Any]
) -> Solved:
    """The value of a quantity of :data:`SOLVED_IN`, or :class:`NoAnswer` with the reason."""
    called = SOLVED_IN[qoi].called
    material = str((brief_doc.get("material") or {}).get("name", "")).strip().lower()
    if qoi == "breaking_load_factor" and material in _YIELD_FIRST:
        raise _not_verified()
    if result is None:
        raise NoAnswer(f"the {called} of this part was not solved yet")
    try:
        untouched = result.get("receipt_sha256") == history_receipt(result)
    except ValueError:  # a number that is none
        untouched = False
    if not untouched:
        raise NoAnswer(f"the saved {called} does not match its receipt (it was edited)")
    solved_for = result.get("design_brief_sha256")
    if solved_for is None:
        raise NoAnswer(
            f"the {called} was solved with another material than that of the brief"
        )
    if solved_for != brief_doc.get("brief_sha256"):
        raise NoAnswer(f"the part or its brief changed after the {called} was solved")
    findings = result.get("findings") or {}
    settings = result.get("settings") or {}
    if qoi == "breaking_load_factor":
        return _breaking_load(findings, settings)
    return _life(findings, settings, brief_doc.get("load_cycles"))


def _not_verified() -> NoAnswer:
    return NoAnswer(
        "the breaking load of a metal that yields first comes from a model that is not "
        "verified yet, so it proves no requirement",
        solved_again_helps=False,
    )


def _breaking_load(findings: Mapping[str, Any], settings: Mapping[str, Any]) -> Solved:
    if settings.get("crack_model") == "ductile":
        raise _not_verified()
    factor = findings.get("highest_load_factor")
    if factor is None:
        raise NoAnswer("the solve of the breaking load ended before its first answer")
    return Solved(float(factor), at_least=not findings.get("highest_load_known"))


def _life(
    findings: Mapping[str, Any],
    settings: Mapping[str, Any],
    planned: Mapping[str, Any] | None,
) -> Solved:
    factor = float(settings.get("load_factor", 1.0))
    if not math.isclose(factor, 1.0):
        raise NoAnswer(
            f"the fatigue life was solved for {factor:.3g} times the load of the brief"
        )
    if planned is not None:
        wanted = planned["sn_curve"]
        same = math.isclose(
            float(settings.get("load_ratio", 0.0)),
            float(planned.get("load_ratio", 0.0)),
            abs_tol=1.0e-9,
        ) and all(
            settings.get(name) is None
            or math.isclose(float(settings[name]), float(wanted.get(name, 0.0)))
            for name in (
                "ultimate_tensile_mpa",
                "fatigue_strength_coeff_mpa",
                "fatigue_strength_exp",
                "endurance_limit_mpa",
            )
        )
        if not same:
            raise NoAnswer(
                "the fatigue life was solved for other load cycles or another S-N curve "
                "than those of the brief"
            )
    if findings.get("never_breaks"):
        return Solved(math.inf)
    if (count := findings.get("cycles_to_break")) is not None:
        return Solved(min(float(count), MOST_COUNTED))
    reached = [
        float(findings[name])
        for name in ("cycles_solved", "cycles_until_crack")
        if findings.get(name) is not None
    ]
    if not reached:
        raise NoAnswer("the solve of the fatigue life ended before its first answer")
    return Solved(min(max(reached), MOST_COUNTED), at_least=True)


__all__ = (
    "SOLVED_IN",
    "NoAnswer",
    "Solved",
    "SolvedIn",
    "history_receipt",
    "solved_value",
)
