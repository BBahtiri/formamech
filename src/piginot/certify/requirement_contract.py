"""Requirement contracts: what a 3D part must achieve, and the receipts that prove it.

A person states what the part has to do as measurable windows on quantities of
interest: "stiffness along the load between 180 and 220 N/mm", "largest displacement
at most 0.5 mm, including the held-out loads", "mass at most 120 g". Each window names
the evidence that has to prove it. The contract is saved beside the design brief, and
an agent may only close the task once the receipts in the workspace prove every window.

Whether a contract is satisfied is a pure function of the contract, the current
design brief and the saved part-check report (``certify.check_part_3d``). Nothing here
solves anything. The report's receipt is recomputed, so an edited report proves
nothing. The life and the breaking load of the part come from their own solves
(:mod:`piginot.certify.part_histories`), under the same rules.

Evidence levels (all numerical; a contract cannot ask for experimental validation,
which is a separate axis that ``validate.experimental_vv10`` earns):

``FEM``
    The value of the exact FEM solve of the part under the briefed loads.
``FEM_HELD_OUT``
    Every scenario of the check (the briefed load, the load turned up and the load
    direction turned) must lie in the window.
``CERTIFIED_BOUND``
    The whole Tier 1.25 Prager-Synge interval must lie in the window. Only quantities
    derived from the strain energy (stiffness along the load) have one. When the
    interval crosses a limit, the requirement is unproven, not met.

A contract is bound to the load case it was written for (supports, loads and how often
they come, material and safety factor target, without face tags), so a design can change
shape and still be held to the same contract, but changing the load to make a window pass
reopens it.
"""

from __future__ import annotations

import hashlib
import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from enum import StrEnum
from typing import Any, Final

from piginot.certify.load_cycles import MOST_COUNTED, LoadCycles, in_cycles
from piginot.certify.material_presets import CRACK_GROWTH_EXPONENT
from piginot.certify.part_histories import SOLVED_IN, NoAnswer, solved_value
from piginot.certify.sharp_corners import SMALLEST_REAL_RADIUS_MM, radius_needed_mm
from piginot.contracts.canonical import canonical_json_bytes

REQUIREMENT_CONTRACT_SCHEMA: Final = "formamech.requirement-contract-v1"
CONTRACT_EVALUATION_SCHEMA: Final = "formamech.requirement-contract-evaluation-v1"
CONTRACT_CLOSURE_SCHEMA: Final = "formamech.requirement-contract-closure-v1"
CONTRACT_FILENAME: Final = "requirement_contract_3d.json"
CLOSURE_FILENAME: Final = "contract_closure.json"
PART_CHECK_SCHEMA_ID: Final = "formamech.part-check-3d-v1"
MAX_REQUIREMENTS: Final = 24

CONTRACT_SCOPE: Final = (
    "A requirement contract closes on numerical evidence only: exact FEM of the "
    "discrete model of the part under the stated brief, the held-out loads of the "
    "check and, where asked, the Tier 1.25 strain-energy interval of that model. "
    "Closing it is not an experimental validation, not a regulatory certificate and "
    "not a fatigue or buckling assessment."
)

#: The same, where a window is on the life or the breaking load of the part.
_SCOPE_OF_HISTORIES: Final = (
    "A requirement contract closes on numerical evidence only: exact FEM of the "
    "discrete model of the part under the stated brief, the held-out loads of the "
    "check and, where asked, the Tier 1.25 strain-energy interval of that model. Load "
    "cycles are counted by the S-N curve of smooth test bars and an upper bound of crack "
    "growth in tests. Tests of the same part differ by a factor of two and more, and a "
    "rough, welded or corroded surface lasts much less. Closing it is not an experimental "
    "validation, not a regulatory certificate and not a buckling assessment."
)

# The solve's own strain energy may sit this far (relative) outside the certified
# interval and still count as inside it: the check solves a hyperelastic model whose
# small-strain energy differs from the linear one of the certificate by about this much.
_ENERGY_CONSISTENCY_RTOL: Final = 1.0e-3
_RIGOROUS_REGIMES: Final = frozenset(
    {"EXACT_LINEAR_ELLIPTIC", "NONLINEAR_KANTOROVICH_CERTIFIED"}
)
_HELD_OUT_SCENARIOS: Final = ("nominal", "overload", "direction_shift")
_SCENARIO_LABEL: Final = {
    "nominal": "the briefed load",
    "overload": "the load turned up",
    "direction_shift": "the load direction turned",
}
_ID_RE: Final = re.compile(r"^[a-z0-9][a-z0-9_-]{0,47}$")


class ContractError(ValueError):
    """A contract that cannot be written as given."""


class ContractNotSatisfiedError(RuntimeError):
    """Closing was refused because the receipts do not prove every requirement."""

    def __init__(self, evaluation: Mapping[str, Any]) -> None:
        self.evaluation = dict(evaluation)
        open_rows = [
            r for r in self.evaluation.get("requirements", []) if r["status"] != "MET"
        ]
        lines = [f"{r['id']} {r['status']}: {r['reason']}" for r in open_rows]
        super().__init__(
            "The contract cannot be closed: "
            + (
                "; ".join(lines)
                if lines
                else str(
                    self.evaluation.get("blocking_reason") or "it is not satisfied"
                )
            )
        )
        steps: list[str] = []
        actions: list[str] = []
        blocking = self.evaluation.get("blocking_reason")
        if blocking:
            steps.append(str(blocking))
            actions.append("cad.set_requirement_contract_3d")
        for r in open_rows:
            step = str(r.get("next_step") or "")
            if step and step not in steps:
                steps.append(step)
            for cap in r.get("next_capabilities", []):
                if cap not in actions:
                    actions.append(str(cap))
        self.recovery_hint = " ".join(steps) or "Run certify.evaluate_contract_3d."
        self.next_actions: tuple[str, ...] = tuple(
            actions or ["certify.evaluate_contract_3d"]
        )


class OpenContractError(RuntimeError):
    """The session cannot complete while the requirement contract it set is open."""

    def __init__(self, workspace: str) -> None:
        self.workspace = workspace
        super().__init__(
            f"The requirement contract of '{workspace}' is still open. Call "
            "certify.close_contract_3d, which refuses until the receipts prove every "
            "requirement, or abort the session."
        )


class Evidence(StrEnum):
    """What has to prove a window."""

    FEM = "FEM"
    FEM_HELD_OUT = "FEM_HELD_OUT"
    CERTIFIED_BOUND = "CERTIFIED_BOUND"


EVIDENCE_LABEL: Final[dict[Evidence, str]] = {
    Evidence.FEM: "exact FEM under the briefed load",
    Evidence.FEM_HELD_OUT: "exact FEM, also under the held-out loads",
    Evidence.CERTIFIED_BOUND: "the whole Tier 1.25 certified interval",
}


@dataclass(frozen=True, slots=True)
class QoiSpec:
    """A quantity a contract can put a window on, and where its value comes from."""

    key: str
    label: str
    unit: str
    evidence: tuple[Evidence, ...]
    definition: str
    short_id: str

    def document(self) -> dict[str, Any]:
        return {
            "key": self.key,
            "short_id": self.short_id,
            "label": self.label,
            "unit": self.unit,
            "evidence": [e.value for e in self.evidence],
            "definition": self.definition,
        }


_CYCLES: Final = "load cycles"
_TIMES: Final = "times the load"

QOIS: Final[dict[str, QoiSpec]] = {
    q.key: q
    for q in (
        QoiSpec(
            "safety_factor",
            "Safety factor",
            "",
            (Evidence.FEM, Evidence.FEM_HELD_OUT),
            "Allowable von Mises stress over the peak stress of the check, which it "
            "follows onto finer meshes until it holds. Inner corners drawn without a "
            "radius have none; for them the radius they need is compared with that of the "
            "real part.",
            "safety-factor",
        ),
        QoiSpec(
            "peak_von_mises_mpa",
            "Peak von Mises stress",
            "MPa",
            (Evidence.FEM, Evidence.FEM_HELD_OUT),
            "Largest nodal von Mises stress of the FEM solution on the finest mesh the "
            "check solved, without edges of supports where it rises without end.",
            "stress",
        ),
        QoiSpec(
            "max_displacement_mm",
            "Largest displacement",
            "mm",
            (Evidence.FEM, Evidence.FEM_HELD_OUT),
            "Largest nodal displacement magnitude of the FEM solution.",
            "displacement",
        ),
        QoiSpec(
            "stiffness_n_per_mm",
            "Stiffness along the load",
            "N/mm",
            (Evidence.FEM, Evidence.FEM_HELD_OUT, Evidence.CERTIFIED_BOUND),
            "|F|^2 / (2 U): the resultant load over the load-weighted mean "
            "displacement along it, from the strain energy U. For one force on one "
            "face it is the force over the face's mean deflection along the force.",
            "stiffness",
        ),
        QoiSpec(
            "mass_g",
            "Mass",
            "g",
            (Evidence.FEM,),
            "Mass of the checked mesh from its volume and the brief's density.",
            "mass",
        ),
        QoiSpec(
            "cycles_until_crack",
            "Load cycles until a crack starts",
            _CYCLES,
            (Evidence.FEM, Evidence.FEM_HELD_OUT),
            "How often the load may come before the S-N curve of the material says that a "
            "crack starts at the peak stress of the check.",
            "life-to-crack",
        ),
        QoiSpec(
            "cycles_to_break",
            "Load cycles until the part breaks",
            _CYCLES,
            (Evidence.FEM,),
            "Load cycles until a crack starts and then grows until the part breaks, from "
            "the solve of its fatigue life.",
            "life",
        ),
        QoiSpec(
            "breaking_load_factor",
            "Breaking load",
            _TIMES,
            (Evidence.FEM,),
            "The most the part carries before it breaks, over the load of the brief. All "
            "loads grow together, slowly, and a crack is followed through the part.",
            "breaking-load",
        ),
    )
}


def _finite(value: object, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ContractError(f"{label} must be a number")
    num = float(value)
    if not math.isfinite(num):
        raise ContractError(f"{label} must be finite")
    return num


def _sha256_doc(doc: object) -> str:
    return hashlib.sha256(canonical_json_bytes(doc)).hexdigest()


def _fmt(value: float) -> str:
    """Four significant digits, without an exponent between 1e-4 and 1e6 (25000, not 2.5e+04)."""
    return f"{float(f'{value:.4g}'):g}"


def _cycles_fmt(count: float) -> str:
    return in_cycles(count, digits=4)


def _said(value: float, unit: str) -> str:
    """A value with its unit, and load cycles as people say them."""
    if unit == _CYCLES:
        return f"{_cycles_fmt(value)} {unit}"
    return f"{_fmt(value)} {unit}" if unit else _fmt(value)


def _known(value: float) -> float | None:
    """A value for a JSON document. None: there is no end to it."""
    return value if math.isfinite(value) else None


@dataclass(frozen=True, slots=True)
class Requirement:
    """One window on one quantity, and the evidence that has to prove it."""

    id: str
    qoi: str
    min: float | None = None
    max: float | None = None
    evidence: Evidence = Evidence.FEM
    note: str = ""

    def __post_init__(self) -> None:
        if not isinstance(self.id, str) or not _ID_RE.match(self.id):
            raise ContractError(
                f"requirement id {self.id!r} must be 1-48 lowercase letters, digits, '-' or '_'"
            )
        spec = QOIS.get(self.qoi)
        if spec is None:
            raise ContractError(f"unknown quantity {self.qoi!r}; one of {sorted(QOIS)}")
        lo = None if self.min is None else _finite(self.min, f"{self.id}.min")
        hi = None if self.max is None else _finite(self.max, f"{self.id}.max")
        if lo is None and hi is None:
            raise ContractError(f"requirement {self.id!r} needs a min, a max or both")
        if lo is not None and hi is not None and not lo < hi:
            raise ContractError(f"requirement {self.id!r}: min must be below max")
        if spec.unit == _CYCLES and max(lo or 0.0, hi or 0.0) > MOST_COUNTED:
            raise ContractError(
                f"requirement {self.id!r}: load cycles are counted up to 1,000 billion"
            )
        object.__setattr__(self, "min", lo)
        object.__setattr__(self, "max", hi)
        if self.evidence not in spec.evidence:
            raise ContractError(
                f"{spec.label} cannot be proven by {self.evidence.value}; "
                f"use one of {[e.value for e in spec.evidence]}"
            )
        if not isinstance(self.note, str) or len(self.note) > 500:
            raise ContractError(
                f"note of {self.id!r} must be text of at most 500 characters"
            )

    @property
    def spec(self) -> QoiSpec:
        return QOIS[self.qoi]

    def window_text(self) -> str:
        unit = self.spec.unit
        if self.min is not None and self.max is not None:
            least = _cycles_fmt(self.min) if unit == _CYCLES else _fmt(self.min)
            return f"{least} to {_said(self.max, unit)}"
        if self.min is not None:
            return f"at least {_said(self.min, unit)}"
        return f"at most {_said(self.max or 0.0, unit)}"

    def document(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "qoi": self.qoi,
            "min": self.min,
            "max": self.max,
            "evidence": self.evidence.value,
            "note": self.note,
        }

    @classmethod
    def from_document(cls, doc: Mapping[str, Any]) -> Requirement:
        if not isinstance(doc, Mapping):
            raise ContractError("each requirement must be an object")
        extra = sorted(set(doc) - {"id", "qoi", "min", "max", "evidence", "note"})
        if extra:
            raise ContractError(
                f"unknown requirement field(s): {', '.join(extra)}" + _claim_hint(extra)
            )
        raw_evidence = str(doc.get("evidence", Evidence.FEM.value)).upper()
        try:
            evidence = Evidence(raw_evidence)
        except ValueError as exc:
            raise ContractError(
                f"unknown evidence {raw_evidence!r}; one of {[e.value for e in Evidence]}"
                + _claim_hint([raw_evidence])
            ) from exc
        qoi = str(doc.get("qoi", ""))
        rid = doc.get("id")
        spec = QOIS.get(qoi)
        return cls(
            id=str(rid) if rid is not None else (spec.short_id if spec else qoi[:48]),
            qoi=qoi,
            min=doc.get("min"),
            max=doc.get("max"),
            evidence=evidence,
            note=str(doc.get("note", "")),
        )


def number_requirement_ids(rows: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Rows with an ``id`` each: the quantity's short id, numbered when it repeats."""
    used: dict[str, int] = {}
    taken = {str(r["id"]) for r in rows if r.get("id") is not None}
    out: list[dict[str, Any]] = []
    for r in rows:
        row = dict(r)
        if row.get("id") is None:
            spec = QOIS.get(str(row.get("qoi", "")))
            base = spec.short_id if spec else "req"
            n = used.get(base, 0)
            rid = base
            while rid in taken:
                n += 1
                rid = f"{base}-{n + 1}" if n else base
            used[base] = n
            taken.add(rid)
            row["id"] = rid
        out.append(row)
    return out


def _claim_hint(words: Sequence[str]) -> str:
    joined = " ".join(words).lower()
    if any(k in joined for k in ("experiment", "valid", "claim", "vv10", "physical")):
        return (
            ". A contract closes on numerical evidence only: experimental validation "
            "is a separate axis that validate.experimental_vv10 earns, and claim levels "
            "are computed by the checks, never requested"
        )
    return ""


def load_case_digest(brief_doc: Mapping[str, Any]) -> str:
    """SHA-256 of what a brief asks of the part, without face tags or geometry.

    Supports (clamped, or the directions a support holds), the loads (forces and
    pressures) and how often they come, the material and the safety factor target. A new
    shape under the same load case keeps the digest; a lighter load or a softer material
    changes it.
    """
    supports: list[list[Any]] = []
    loads: list[list[Any]] = []
    for face in brief_doc.get("faces", []) or []:
        role = str(face.get("role"))
        if role in ("clamped", "supported"):
            supports.append([role, list(face.get("fixed") or [])])
        elif role == "loaded":
            force = face.get("force_n")
            loads.append(
                [
                    "force" if force is not None else "pressure",
                    [float(v) for v in force]
                    if force is not None
                    else float(face.get("pressure_mpa") or 0.0),
                ]
            )
    supports.sort(key=lambda s: (s[0], s[1]))
    loads.sort(key=lambda s: (s[0], str(s[1])))
    cycles = brief_doc.get("load_cycles")
    return _sha256_doc(
        {
            "supports": supports,
            "loads": loads,
            "material": dict(brief_doc.get("material") or {}),
            "safety_factor_target": float(brief_doc.get("safety_factor_target", 1.5)),
            **({} if cycles is None else {"load_cycles": dict(cycles)}),
        }
    )


@dataclass(frozen=True, slots=True)
class RequirementContract:
    """What the part must achieve under its brief, written once and closed with receipts."""

    requirements: tuple[Requirement, ...]
    load_case_sha256: str
    title: str = ""
    statement: str = ""
    revision: int = 1
    supersedes: str | None = None
    change_reason: str = ""

    def __post_init__(self) -> None:
        if not self.requirements:
            raise ContractError("a contract needs at least one requirement")
        if len(self.requirements) > MAX_REQUIREMENTS:
            raise ContractError(
                f"a contract holds at most {MAX_REQUIREMENTS} requirements"
            )
        ids = [r.id for r in self.requirements]
        dupes = sorted({i for i in ids if ids.count(i) > 1})
        if dupes:
            raise ContractError(f"requirement id used twice: {', '.join(dupes)}")
        if not re.fullmatch(r"[0-9a-f]{64}", self.load_case_sha256):
            raise ContractError("load_case_sha256 must be a SHA-256 hex digest")
        if len(self.title) > 200 or len(self.statement) > 4000:
            raise ContractError(
                "title is at most 200 and statement at most 4000 characters"
            )
        if self.revision < 1:
            raise ContractError("revision starts at 1")
        if self.revision > 1 and (
            not self.supersedes or not self.change_reason.strip()
        ):
            raise ContractError(
                "a replaced contract records the contract it supersedes and why it changed"
            )

    def document(self) -> dict[str, Any]:
        doc: dict[str, Any] = {
            "schema": REQUIREMENT_CONTRACT_SCHEMA,
            "title": self.title,
            "statement": self.statement,
            "load_case_sha256": self.load_case_sha256,
            "revision": self.revision,
            "supersedes": self.supersedes,
            "change_reason": self.change_reason,
            "requirements": [r.document() for r in self.requirements],
            "claim_ceiling": "numerical evidence only (no experimental validation)",
        }
        return doc

    @property
    def contract_sha256(self) -> str:
        return _sha256_doc(self.document())

    def signed_document(self) -> dict[str, Any]:
        return {**self.document(), "contract_sha256": self.contract_sha256}

    @classmethod
    def from_document(cls, doc: Mapping[str, Any]) -> RequirementContract:
        if doc.get("schema") not in (None, REQUIREMENT_CONTRACT_SCHEMA):
            raise ContractError(f"unexpected contract schema {doc.get('schema')!r}")
        raw = doc.get("requirements")
        if not isinstance(raw, Sequence) or isinstance(raw, (str, bytes)):
            raise ContractError("requirements must be a list")
        contract = cls(
            requirements=tuple(Requirement.from_document(r) for r in raw),
            load_case_sha256=str(doc.get("load_case_sha256", "")),
            title=str(doc.get("title", "")),
            statement=str(doc.get("statement", "")),
            revision=int(doc.get("revision", 1)),
            supersedes=None
            if doc.get("supersedes") is None
            else str(doc["supersedes"]),
            change_reason=str(doc.get("change_reason", "")),
        )
        recorded = doc.get("contract_sha256")
        if recorded is not None and recorded != contract.contract_sha256:
            raise ContractError(
                "requirement_contract_3d.json does not match its contract_sha256; it was "
                "edited outside FormaMech. Set the contract again."
            )
        return contract


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class _Values:
    """What the report says about one quantity: per-scenario points or one interval."""

    points: tuple[tuple[str, float], ...] = ()
    interval: tuple[float, float] | None = None
    problem: str | None = None  # why there is no value
    problem_status: str = "MISSING"
    next_step: str = ""
    next_capabilities: tuple[str, ...] = ()
    #: By how much a peak stress may still rise on finer meshes, relative to its value,
    #: and what the points are then.
    may_rise: float = 0.0
    after_rise: tuple[tuple[str, float], ...] = ()
    #: The solve ended before the part did, so the value is the least that it can be.
    at_least: bool = False
    #: Why values inside the window prove nothing yet, and what to do about it.
    unproven: tuple[str, str, tuple[str, ...]] | None = None


def _scenarios(report: Mapping[str, Any]) -> dict[str, Mapping[str, Any]]:
    return {
        str(s.get("name")): s
        for s in report.get("scenarios", []) or []
        if isinstance(s, Mapping)
    }


def _net_force(report: Mapping[str, Any]) -> float:
    part = report.get("part") or {}
    vec = part.get("net_force_n") or [0.0, 0.0, 0.0]
    return math.sqrt(sum(float(v) ** 2 for v in vec))


def _scenario_value(qoi: str, s: Mapping[str, Any], f_net: float) -> float | None:
    if qoi == "stiffness_n_per_mm":
        energy = s.get("total_strain_energy_mj")
        if not isinstance(energy, (int, float)) or not energy > 0.0:
            return None
        force = f_net * float(s.get("load_factor", 1.0))
        return force * force / (2.0 * float(energy))
    if qoi == "cycles_until_crack" and s.get("never_cracks"):
        return math.inf
    raw = s.get(qoi)
    return float(raw) if isinstance(raw, (int, float)) and math.isfinite(raw) else None


def scenario_values(
    qoi: str, report: Mapping[str, Any]
) -> tuple[tuple[str, float], ...]:
    """A quantity of every converged solve of a part check, by the name of its scenario."""
    f_net = _net_force(report)
    if qoi == "stiffness_n_per_mm" and f_net <= 1.0e-12:
        return ()
    out = []
    for name, scenario in _scenarios(report).items():
        value = _scenario_value(qoi, scenario, f_net)
        if scenario.get("converged", False) and value is not None:
            out.append((name, value))
    return tuple(out)


_RECHECK: Final = ("certify.check_part_3d",)
_REMESH: Final = ("cad.import_3d", "cad.generate_sample_3d", "certify.check_part_3d")


def _solved_values(
    req: Requirement,
    results: Mapping[str, Mapping[str, Any]],
    brief_doc: Mapping[str, Any] | None,
) -> _Values:
    """The value of a quantity that has a solve of its own."""
    solved_in = SOLVED_IN[req.qoi]
    try:
        solved = solved_value(req.qoi, results.get(solved_in.result), brief_doc or {})
    except NoAnswer as exc:
        again = exc.solved_again_helps
        return _Values(
            problem=str(exc),
            problem_status="MISSING" if again else "UNPROVEN",
            next_step=(
                f"Run {solved_in.capability} on the current part and brief."
                if again
                else "Put the window on the safety factor or the peak stress instead."
            ),
            next_capabilities=(
                (solved_in.capability,)
                if again
                else ("cad.set_requirement_contract_3d",)
            ),
        )
    return _Values(points=(("nominal", solved.value),), at_least=solved.at_least)


def _values(req: Requirement, report: Mapping[str, Any]) -> _Values:
    scen = _scenarios(report)
    if req.qoi == "mass_g":
        mass = (report.get("part") or {}).get("mass_g")
        if not isinstance(mass, (int, float)):
            return _Values(problem="the report has no mass", next_capabilities=_RECHECK)
        return _Values(points=(("mesh", float(mass)),))

    f_net = _net_force(report)
    if req.qoi == "stiffness_n_per_mm" and f_net <= 1.0e-12:
        return _Values(
            problem=(
                "the briefed loads cancel (net force zero), so there is no stiffness "
                "along the load"
            ),
            problem_status="UNPROVEN",
            next_step="State a load with a net force, or drop the stiffness window.",
            next_capabilities=("cad.set_design_brief_3d",),
        )

    if req.evidence is Evidence.CERTIFIED_BOUND:
        return _certified_stiffness(report, f_net)

    names = (
        _HELD_OUT_SCENARIOS if req.evidence is Evidence.FEM_HELD_OUT else ("nominal",)
    )
    missing = [n for n in names if n not in scen]
    if missing:
        return _Values(
            problem=(
                "the last check did not run the held-out loads"
                if "nominal" not in missing
                else "the report has no solve under the briefed load"
            ),
            next_step="Run certify.check_part_3d with held_out true.",
            next_capabilities=_RECHECK,
        )
    cycles = _load_cycles(report)
    if req.qoi == "cycles_until_crack" and cycles is None:
        return _Values(
            problem="the brief does not say how often the load comes",
            next_step=(
                "State load_cycles in the brief: how many, and how low the load goes "
                "between them. Then run certify.check_part_3d."
            ),
            next_capabilities=("cad.set_design_brief_3d", "certify.check_part_3d"),
        )
    points: list[tuple[str, float]] = []
    for n in names:
        s = scen[n]
        if not s.get("converged", False):
            return _Values(
                problem=f"the solve under {_SCENARIO_LABEL[n]} did not converge",
                next_step="Fix the brief or the mesh and run certify.check_part_3d again.",
                next_capabilities=_RECHECK,
            )
        v = _scenario_value(req.qoi, s, f_net)
        if v is None:
            return _Values(
                problem=f"the report has no {req.spec.label.lower()} under {_SCENARIO_LABEL[n]}",
                next_capabilities=_RECHECK,
            )
        points.append((n, v))
    if req.qoi not in _FROM_PEAK_STRESS:
        return _Values(points=tuple(points))
    study = report.get("peak_stress")
    study = study if isinstance(study, Mapping) else {}
    may_rise = float(study.get("may_still_rise_by") or 0.0)
    return _Values(
        points=tuple(points),
        may_rise=may_rise,
        after_rise=tuple(
            (n, _after_rise(req.qoi, v, 1.0 + may_rise, scen[n], cycles))
            for n, v in points
        ),
        unproven=_no_peak(req, report, study),
    )


#: Quantities that rest on the highest stress of the part.
_FROM_PEAK_STRESS: Final = (
    "safety_factor",
    "peak_von_mises_mpa",
    "cycles_until_crack",
)


def _load_cycles(report: Mapping[str, Any]) -> LoadCycles | None:
    """The load cycles a part check was made for."""
    stated = (report.get("requirement") or {}).get("load_cycles")
    return LoadCycles.of(stated, "") if isinstance(stated, Mapping) else None


def _after_rise(
    qoi: str,
    value: float,
    more: float,
    scenario: Mapping[str, Any],
    cycles: LoadCycles | None,
) -> float:
    """What a value becomes when the peak stress it rests on gets ``more`` times as high."""
    if qoi == "safety_factor":
        return value / more
    peak = scenario.get("stress_for_sf_mpa")
    pin = scenario.get("pin_hole") or {}
    if qoi == "cycles_until_crack" and pin.get("sets_the_count"):
        # A crack grows with the third power of the stress, not by the S-N curve.
        return float(value / more**CRACK_GROWTH_EXPONENT)
    if qoi == "cycles_until_crack" and cycles is not None and peak is not None:
        return cycles.until_a_crack(float(peak) * more)
    return value * more


def _no_peak(
    req: Requirement, report: Mapping[str, Any], study: Mapping[str, Any]
) -> tuple[str, str, tuple[str, ...]] | None:
    """Why a part check gives no peak stress to rely on for this window, if it does not."""
    if study.get("status") not in ("HOLDS", "STILL_CHANGES"):
        why = study.get("stopped")
        return (
            "the peak stress was not followed onto finer meshes"
            + (f" ({why})" if why else ""),
            "Run certify.check_part_3d with peak_check auto. Where its finer meshes are too "
            "large, mesh the part coarser or allow more (--max-dofs).",
            _RECHECK,
        )
    limits = report.get("requirement") or {}
    if req.qoi == "safety_factor":
        limit = limits.get("limit_mpa", limits.get("allowable_von_mises_mpa", 0.0))
        most = float(limit) / (req.min or math.inf)
    elif req.qoi == "cycles_until_crack":
        cycles = _load_cycles(report)
        if cycles is None or req.min is None:
            return None
        most = replace(cycles, planned=max(req.min, 1.0)).bearable_mpa
    else:
        most = req.max if req.max is not None else math.inf
    if not 0.0 < most < math.inf:
        return None
    assumed = float(limits.get("corner_radius_mm", SMALLEST_REAL_RADIUS_MM))
    held_out = req.evidence is Evidence.FEM_HELD_OUT
    for corner in report.get("sharp_corners") or ():
        stress = corner["stress_mpa"]
        needs = radius_needed_mm(
            angle_deg=float(corner["angle_deg"]),
            stress_mpa=max(stress.values()) if held_out else stress["nominal"],
            element_size_mm=float(corner["element_size_mm"]),
            allowed_mpa=most,
        )
        if needs > assumed:
            return (
                f"the inner corner between {' and '.join(corner['faces'])} is drawn "
                f"without a radius. It needs about {_fmt(needs)} mm for this window, and "
                f"{_fmt(assumed)} mm is assumed",
                "Draw the radius of the real part, import it again and run "
                "certify.check_part_3d, or state the smallest radius it has "
                "(corner_radius_mm).",
                _REMESH,
            )
    return None


def _violation_text(static: Mapping[str, Any]) -> str:
    parts = []
    for key, label in (
        ("relative_neumann_violation", "traction mismatch on free and loaded faces"),
        ("relative_equilibrium_violation", "interior equilibrium residual"),
    ):
        v = static.get(key)
        if isinstance(v, (int, float)) and not isinstance(v, bool):
            parts.append(f"{label} {_fmt(100.0 * float(v))}%")
    return f" ({', '.join(parts)})" if parts else ""


def _certified_stiffness(report: Mapping[str, Any], f_net: float) -> _Values:
    tier = report.get("tier1_25")
    bound = tier.get("bound") if isinstance(tier, Mapping) else None
    if not isinstance(bound, Mapping):
        return _Values(
            problem="the last check has no Tier 1.25 certificate",
            next_step="Run certify.check_part_3d; the certificate runs on every converged check.",
            next_capabilities=_RECHECK,
        )
    regime = str(bound.get("bound_regime"))
    if regime not in _RIGOROUS_REGIMES:
        return _Values(
            problem=f"the certificate is a {regime} estimate, not a bound",
            problem_status="UNPROVEN",
            next_step="Ask for FEM evidence instead, or reduce the load into the linear range.",
            next_capabilities=("cad.set_requirement_contract_3d",),
        )
    static = tier.get("static_admissibility") if isinstance(tier, Mapping) else None
    if isinstance(static, Mapping) and static.get("admissible") is False:
        dual = tier.get("dual_stress") if isinstance(tier, Mapping) else None
        note = dual.get("note") if isinstance(dual, Mapping) else None
        return _Values(
            problem=(
                "the energy interval is an estimate, not a bound: the recovered stress "
                "is not in equilibrium with the loads"
                + _violation_text(static)
                + "; a finer mesh does not change this"
                + (f"; a balanced stress was not built: {note}" if note else "")
            ),
            problem_status="UNPROVEN",
            next_step="Ask for FEM evidence on this window instead.",
            next_capabilities=("cad.set_requirement_contract_3d",),
        )
    if not bound.get("admissibility_passed", False):
        return _Values(
            problem=(
                "the certificate's admissibility audit failed, so its energy interval "
                "is an estimate, not a bound"
            ),
            problem_status="UNPROVEN",
            next_step="Ask for FEM evidence on this window instead.",
            next_capabilities=("cad.set_requirement_contract_3d",),
        )
    lo = bound.get("qoi_lower_ball")
    hi = bound.get("qoi_upper_ball")
    nominal = _scenarios(report).get("nominal") or {}
    # The interval belongs to the solve on the mesh of the part. The nominal scenario may
    # come from a finer one. Older reports know only one mesh.
    u_solve = tier.get("solved_energy_mj") if isinstance(tier, Mapping) else None
    if u_solve is None:
        u_solve = nominal.get("total_strain_energy_mj")
    if not all(isinstance(v, (int, float)) for v in (lo, hi, u_solve)):
        return _Values(
            problem="the certificate has no energy interval", next_capabilities=_RECHECK
        )
    lo_f, hi_f, u_f = float(lo), float(hi), float(u_solve)  # type: ignore[arg-type]
    if not 0.0 < lo_f <= hi_f:
        return _Values(
            problem="the certified energy interval is empty or not positive",
            problem_status="UNPROVEN",
            next_capabilities=_RECHECK,
        )
    if not (
        lo_f * (1.0 - _ENERGY_CONSISTENCY_RTOL)
        <= u_f
        <= hi_f * (1.0 + _ENERGY_CONSISTENCY_RTOL)
    ):
        return _Values(
            problem=(
                f"the certified energy interval [{_fmt(lo_f)}, {_fmt(hi_f)}] mJ does not "
                f"contain the solve's own strain energy {_fmt(u_f)} mJ, so it does not "
                "bound this solve"
            ),
            problem_status="UNPROVEN",
            next_step="Ask for FEM evidence on this window instead.",
            next_capabilities=("cad.set_requirement_contract_3d",),
        )
    k_lo = f_net * f_net / (2.0 * hi_f)
    k_hi = f_net * f_net / (2.0 * lo_f)
    return _Values(interval=(k_lo, k_hi))


def _judge(req: Requirement, vals: _Values) -> dict[str, Any]:
    spec = req.spec
    row: dict[str, Any] = {
        "id": req.id,
        "qoi": req.qoi,
        "label": spec.label,
        "unit": spec.unit,
        "min": req.min,
        "max": req.max,
        "window": req.window_text(),
        "evidence": req.evidence.value,
        "evidence_label": EVIDENCE_LABEL[req.evidence],
        "note": req.note,
        "value": None,
        "interval": None,
        "scenarios": [],
        "status": "MISSING",
        "reason": "",
        "next_step": "",
        "next_capabilities": [],
    }
    if vals.problem is not None:
        row["status"] = vals.problem_status
        row["reason"] = vals.problem
        row["next_step"] = vals.next_step or "Run certify.check_part_3d."
        row["next_capabilities"] = list(vals.next_capabilities or _RECHECK)
        return row

    def inside(v: float) -> bool:
        return (req.min is None or v >= req.min) and (req.max is None or v <= req.max)

    unit = f" {spec.unit}" if spec.unit else ""
    if vals.interval is not None:
        lo, hi = vals.interval
        row["interval"] = [lo, hi]
        row["value"] = None
        if inside(lo) and inside(hi):
            row["status"] = "MET"
            row["reason"] = (
                f"the certified interval [{_fmt(lo)}, {_fmt(hi)}]{unit} lies inside "
                f"{req.window_text()}"
            )
        elif (req.min is not None and hi < req.min) or (
            req.max is not None and lo > req.max
        ):
            row["status"] = "VIOLATED"
            row["reason"] = (
                f"the certified interval [{_fmt(lo)}, {_fmt(hi)}]{unit} lies outside "
                f"{req.window_text()}"
            )
        else:
            limits = [v for v in (req.min, req.max) if v is not None and lo < v < hi]
            row["status"] = "UNPROVEN"
            row["reason"] = (
                f"the certified interval [{_fmt(lo)}, {_fmt(hi)}]{unit} straddles the "
                f"limit {_fmt(limits[0]) if limits else ''}{unit}"
            )
            row["next_step"] = (
                "A finer mesh narrows the interval: remesh with a smaller "
                "mesh_size_mm and run certify.check_part_3d again. Do not loosen the window."
            )
            row["next_capabilities"] = list(_REMESH)
        if row["status"] == "VIOLATED":
            _redesign(row, req.qoi)
        return row

    row["scenarios"] = [
        {"name": n, "value": _known(v), "inside": inside(v)} for n, v in vals.points
    ]
    first = vals.points[0][1]
    row["value"] = _known(first)
    if vals.at_least and not (req.max is None and inside(first)):
        above = req.max is not None and first > req.max
        row["status"] = "VIOLATED" if above else "UNPROVEN"
        row["reason"] = (
            f"the solve ended at {_said(first, spec.unit)}, before the part did"
            + (f", which is outside {req.window_text()}" if above else "")
        )
        if above:
            _redesign(row, req.qoi)
            return row
        solved_in = SOLVED_IN[req.qoi]
        row["next_step"] = (
            f"Run {solved_in.capability} again with a higher limit on nodes and time. "
            f"{req.window_text().capitalize()} is asked for."
        )
        row["next_capabilities"] = [solved_in.capability]
        return row
    outside = [(n, v) for n, v in vals.points if not inside(v)]
    if not outside and vals.unproven is not None:
        row["status"] = "UNPROVEN"
        row["reason"], row["next_step"], capabilities = vals.unproven
        row["next_capabilities"] = list(capabilities)
        return row
    if not outside and vals.may_rise > 0.0:
        for (name, v), (_, risen) in zip(vals.points, vals.after_rise, strict=True):
            if inside(risen):
                continue
            row["status"] = "UNPROVEN"
            row["reason"] = (
                f"{_said(v, spec.unit)} under {_SCENARIO_LABEL[name]} lies inside "
                f"{req.window_text()}, but the peak stress may still rise by "
                f"{_fmt(100.0 * vals.may_rise)}% on finer meshes, "
                f"to {_said(risen, spec.unit)}"
            )
            row["next_step"] = (
                "Change the design so that it keeps more margin, or let the check go on "
                "to finer meshes with a higher limit on degrees of freedom and time."
            )
            row["next_capabilities"] = list(_REDESIGN)
            return row
    if not outside:
        row["status"] = "MET"
        if len(vals.points) > 1:
            lo = min(v for _, v in vals.points)
            hi = max(v for _, v in vals.points)
            least = _cycles_fmt(lo) if spec.unit == _CYCLES else _fmt(lo)
            row["reason"] = (
                f"every scenario lies inside {req.window_text()} "
                f"({least} to {_said(hi, spec.unit)})"
            )
        else:
            row["reason"] = (
                ("at least " if vals.at_least else "")
                + f"{_said(first, spec.unit)}, where {req.window_text()} is asked for"
                if req.qoi in SOLVED_IN
                else f"{_said(first, spec.unit)} lies inside {req.window_text()}"
            )
        return row
    row["status"] = "VIOLATED"
    worst_name, worst = outside[0]
    where = _SCENARIO_LABEL.get(worst_name, "the checked mesh")
    row["reason"] = (
        f"{_said(worst, spec.unit)} under {where} is outside {req.window_text()}"
    )
    _redesign(row, req.qoi)
    return row


_REDESIGN: Final = (
    "design.reshape_part_3d",
    "design.rank_candidates_3d",
    "certify.check_part_3d",
)
_LIGHTER: Final = ("design.lighten_part_3d", *_REDESIGN)
#: What changes the part so that a quantity fits its window.
_REMEDY: Final = {
    "mass_g": (
        "design.lighten_part_3d takes material out where the loads need the least, and "
        "design.reshape_part_3d makes walls thinner that are stronger than they have to be"
    ),
    "max_displacement_mm": (
        "design.reshape_part_3d with higher aims makes the part stronger and stiffer"
    ),
    "stiffness_n_per_mm": (
        "design.reshape_part_3d with higher aims makes the part stronger and stiffer"
    ),
}


def _redesign(row: dict[str, Any], qoi: str) -> None:
    """The next step for a part that cannot meet a window as it is."""
    remedy = _REMEDY.get(
        qoi, "design.reshape_part_3d moves its faces until it is strong enough"
    )
    row["next_step"] = (
        f"Change the design: {remedy}. design.rank_candidates_3d compares it with other "
        "parts. Only the person may change the window."
    )
    row["next_capabilities"] = list(_LIGHTER if qoi == "mass_g" else _REDESIGN)


def verify_part_check_receipt(report: Mapping[str, Any]) -> bool:
    """Whether a saved part-check report still matches its own receipt."""
    from piginot.certify.part_check import part_check_receipt

    recorded = report.get("receipt_sha256")
    return isinstance(recorded, str) and recorded == part_check_receipt(report)


def evaluate_contract(
    contract: RequirementContract,
    *,
    brief_doc: Mapping[str, Any] | None,
    report: Mapping[str, Any] | None,
    report_path: str | None = None,
    results: Mapping[str, Mapping[str, Any]] | None = None,
) -> dict[str, Any]:
    """Judge every requirement against the current brief and the saved part check.

    ``brief_doc`` is the workspace's current ``design_brief_3d.json``, ``report`` its
    ``part_check.json`` and ``results`` the solved histories that the contract asks for,
    by the names of :data:`piginot.certify.part_histories.SOLVED_IN`. The result is a
    plain document with a status per requirement (MET, VIOLATED, UNPROVEN or MISSING), the
    reason, and the next step.
    """
    blocking: str | None = None
    brief_sha = None if brief_doc is None else str(brief_doc.get("brief_sha256", ""))
    geometry_id = None if brief_doc is None else str(brief_doc.get("geometry_id", ""))
    if brief_doc is None:
        blocking = (
            "There is no design brief for the current part, so the load case the "
            "contract was written for cannot be checked."
        )
    elif load_case_digest(brief_doc) != contract.load_case_sha256:
        blocking = (
            "The supports, loads, load cycles, material or safety factor target of the "
            "brief changed "
            "after the contract was written. The person has to confirm the contract "
            "against the new load case (cad.set_requirement_contract_3d with replace and "
            "a reason)."
        )

    report_problem: str | None = None
    receipt: str | None = None
    if report is None:
        report_problem = "there is no part check for this workspace yet"
    elif report.get("schema") != PART_CHECK_SCHEMA_ID:
        report_problem = "the saved report cannot be read as a part check"
    elif not verify_part_check_receipt(report):
        report_problem = "part_check.json does not match its receipt (it was edited)"
    else:
        receipt = str(report["receipt_sha256"])
        prov = report.get("provenance") or {}
        if brief_sha and str(prov.get("brief_sha256", "")) != brief_sha:
            report_problem = "the brief changed after the last check"
        elif (
            geometry_id
            and str((report.get("part") or {}).get("mesh_id", "")) != geometry_id
        ):
            report_problem = "the part or its mesh changed after the last check"
        elif report.get("verdict") == "REFUSED":
            reasons = "; ".join(str(r) for r in report.get("reasons", []) or [])
            report_problem = "the last check was refused" + (
                f": {reasons}" if reasons else ""
            )

    rows: list[dict[str, Any]] = []
    results = results or {}
    for req in contract.requirements:
        if req.qoi in SOLVED_IN:
            vals = _solved_values(req, results, brief_doc)
        elif report_problem is not None:
            vals = _Values(
                problem=report_problem,
                next_step="Run certify.check_part_3d on the current part and brief.",
                next_capabilities=_RECHECK,
            )
        else:
            assert report is not None
            vals = _values(req, report)
        rows.append(_judge(req, vals))

    counts = {
        s: sum(1 for r in rows if r["status"] == s)
        for s in ("MET", "VIOLATED", "UNPROVEN", "MISSING")
    }
    if blocking is None and counts["MET"] == len(rows):
        status = "SATISFIED"
    elif counts["VIOLATED"]:
        status = "VIOLATED"
    else:
        status = "OPEN"
    asked = {r.qoi for r in contract.requirements}
    used = {SOLVED_IN[qoi].result for qoi in asked & set(SOLVED_IN)}
    # Only a contract that asks for them names them, so other receipts stay as they are.
    receipts = {
        name: str(results[name].get("receipt_sha256"))
        for name in sorted(used & set(results))
    }
    doc: dict[str, Any] = {
        "schema": CONTRACT_EVALUATION_SCHEMA,
        "status": status,
        "contract_sha256": contract.contract_sha256,
        "contract_revision": contract.revision,
        "title": contract.title,
        "blocking_reason": blocking,
        "counts": counts,
        "requirements": rows,
        "evidence": {
            "part_check_receipt_sha256": receipt,
            "part_check_path": report_path,
            "verdict": None if report is None else report.get("verdict"),
            "verification_tier": None
            if report is None
            else (report.get("claim") or {}).get("verification_tier"),
            "brief_sha256": brief_sha,
            "geometry_id": geometry_id,
            **({"result_receipts": receipts} if used else {}),
        },
        "claim": {
            "numerical_only": True,
            "experimental_validation_tier": "UNVALIDATED",
            "scope": (
                _SCOPE_OF_HISTORIES
                if asked & {"cycles_until_crack", *SOLVED_IN}
                else CONTRACT_SCOPE
            ),
        },
    }
    doc["evaluation_sha256"] = _sha256_doc(doc)
    return doc


def closure_document(
    contract: RequirementContract, evaluation: Mapping[str, Any]
) -> dict[str, Any]:
    """The signed record that closes a satisfied contract; refuses any other.

    Raises :class:`ContractNotSatisfiedError` unless every requirement is MET under the
    load case the contract was written for.
    """
    if (
        evaluation.get("status") != "SATISFIED"
        or evaluation.get("contract_sha256") != contract.contract_sha256
    ):
        raise ContractNotSatisfiedError(evaluation)
    evidence = dict(evaluation.get("evidence") or {})
    doc: dict[str, Any] = {
        "schema": CONTRACT_CLOSURE_SCHEMA,
        "status": "CLOSED",
        "contract": contract.signed_document(),
        "evaluation_sha256": evaluation["evaluation_sha256"],
        "part_check_receipt_sha256": evidence.get("part_check_receipt_sha256"),
        "brief_sha256": evidence.get("brief_sha256"),
        "geometry_id": evidence.get("geometry_id"),
        "verification_tier": evidence.get("verification_tier"),
        **(
            {"result_receipts": evidence["result_receipts"]}
            if "result_receipts" in evidence
            else {}
        ),
        "requirements": [
            {
                k: r[k]
                for k in (
                    "id",
                    "qoi",
                    "window",
                    "evidence",
                    "value",
                    "interval",
                    "reason",
                )
            }
            for r in evaluation.get("requirements", [])
        ],
        "claim": dict(evaluation.get("claim") or {}),
    }
    doc["closure_sha256"] = _sha256_doc(doc)
    return doc


def verify_closure_document(doc: Mapping[str, Any]) -> tuple[bool, tuple[str, ...]]:
    """Recompute a closure record's digest and the digest of the contract inside it."""
    errors: list[str] = []
    if doc.get("schema") != CONTRACT_CLOSURE_SCHEMA:
        errors.append(f"unexpected schema {doc.get('schema')!r}")
    body = {k: v for k, v in doc.items() if k != "closure_sha256"}
    if doc.get("closure_sha256") != _sha256_doc(body):
        errors.append("closure_sha256 does not match the record")
    contract = doc.get("contract")
    if isinstance(contract, Mapping):
        try:
            RequirementContract.from_document(contract)
        except ContractError as exc:
            errors.append(str(exc))
    else:
        errors.append("the record has no contract")
    return (not errors, tuple(errors))


def qoi_catalog() -> list[dict[str, Any]]:
    """The quantities a contract can hold, with their units and allowed evidence."""
    return [q.document() for q in QOIS.values()]


__all__ = (
    "CLOSURE_FILENAME",
    "CONTRACT_CLOSURE_SCHEMA",
    "CONTRACT_EVALUATION_SCHEMA",
    "CONTRACT_FILENAME",
    "CONTRACT_SCOPE",
    "EVIDENCE_LABEL",
    "QOIS",
    "REQUIREMENT_CONTRACT_SCHEMA",
    "ContractError",
    "ContractNotSatisfiedError",
    "Evidence",
    "OpenContractError",
    "QoiSpec",
    "Requirement",
    "RequirementContract",
    "closure_document",
    "evaluate_contract",
    "load_case_digest",
    "number_requirement_ids",
    "qoi_catalog",
    "scenario_values",
    "verify_closure_document",
    "verify_part_check_receipt",
)
