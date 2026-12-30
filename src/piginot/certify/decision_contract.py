"""Pool-level decision contracts and fail-closed status judgment.

A :class:`DecisionContract` specifies a finite pool of candidate geometries, a
pool-level objective (``find_best``, ``find_any_above_threshold``, or
``lightest_feasible``), feasibility requirements, and multi-fidelity budgets.
Status judgment is a pure, deterministic function of the contract, converged
high-fidelity results, and optional lower-fidelity estimates:

- Non-converged high-fidelity solves never count as feasible and never prove
  infeasibility.
- Marginal uncertainty bands never resolve a ``find_best`` decision; only
  converged verification or trusted certified bounds (``is_certified_bound=True``)
  can rule out remaining candidates.
- All outputs are numerical verification only (ASME V&V 10 epistemic axis
  ``experimental_validation_tier="UNVALIDATED"``).
"""

from __future__ import annotations

import hashlib
import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from enum import StrEnum
from pathlib import PurePosixPath, PureWindowsPath
from types import MappingProxyType
from typing import Any, Final

from piginot.certify.requirement_contract import QOIS
from piginot.contracts.canonical import canonical_json_bytes
from piginot.contracts.errors import ContractValidationError

DECISION_CONTRACT_SCHEMA: Final = "formamech.decision-contract-v1"
DECISION_REPORT_SCHEMA: Final = "formamech.decision-report-v1"
DECISION_CONTRACT_FILENAME: Final = "decision_contract_3d.json"
DECISION_REPORT_RELPATH: Final = "results_3d/decision_report_3d.json"
DECISION_BENCHMARK_RELPATH: Final = "results_3d/decision_benchmark_3d.json"
MAX_DECISION_CANDIDATES: Final = 10_000
MAX_DECISION_REQUIREMENTS: Final = 24

DECISION_SCOPE: Final[str] = (
    "Decision contracts close on numerical verification evidence only against the "
    "discrete models of the candidate pool. They do not establish physical "
    "experimental validation (experimental_validation_tier remains UNVALIDATED; "
    "physical validation is earned separately via validate.experimental_vv10). "
    "Marginal uncertainty bands are not simultaneous post-selection proofs and "
    "never resolve a decision on their own."
)

_ID_RE: Final = re.compile(r"^[a-z0-9][a-z0-9_-]{0,47}\Z")
_CANDIDATE_ID_RE: Final = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.\-/]{0,127}\Z")
_SHA256_RE: Final = re.compile(r"^[0-9a-f]{64}\Z")
_DRIVE_RE: Final = re.compile(r"^[A-Za-z]:")
_BOUND_TOL: Final = 1.0e-9
_SIZE_QOIS: Final = frozenset({"mass_g", "volume_cm3"})

_EMPTY_STR_MAP: Final[Mapping[str, str]] = MappingProxyType({})
_EMPTY_COST_MAP: Final[Mapping[FidelityTier, float]] = MappingProxyType({})
_EMPTY_ANY_MAP: Final[Mapping[str, Any]] = MappingProxyType({})
_EMPTY_ESTIMATES: Final[Mapping[str, FidelityEstimate]] = MappingProxyType({})


class DecisionContractError(ValueError):
    """A decision contract, estimate, or result violates schema invariants."""


class DecisionObjective(StrEnum):
    """Pool-level decision objective."""

    FIND_BEST = "find_best"
    FIND_ANY_ABOVE_THRESHOLD = "find_any_above_threshold"
    LIGHTEST_FEASIBLE = "lightest_feasible"


class ObjectiveSense(StrEnum):
    """Optimization direction for an objective quantity of interest."""

    MAXIMIZE = "maximize"
    MINIMIZE = "minimize"


class FidelityTier(StrEnum):
    """Fidelity tier of a candidate evaluation."""

    MODEL_SURROGATE = "model_surrogate"
    MID_FIDELITY_FEM = "mid_fidelity_fem"
    HIGH_FIDELITY_FEM = "high_fidelity_fem"
    PHYSICAL_TEST = "physical_test"


class EvidenceSource(StrEnum):
    """Origin of a high-fidelity result."""

    WORKSPACE_RECEIPTS = "workspace_receipts"
    EXTERNAL_TABLE = "external_table"
    MIXED = "mixed"
    NONE = "none"


class DecisionStatus(StrEnum):
    """Outcome of judging a pool-level decision contract."""

    RESOLVED = "RESOLVED"
    UNRESOLVED = "UNRESOLVED"
    INFEASIBLE = "INFEASIBLE"
    REFUSED = "REFUSED"


@dataclass(frozen=True, slots=True)
class DecisionQoiSpec:
    """Metadata for a quantity of interest supported by decision contracts."""

    key: str
    label: str
    unit: str
    default_sense: ObjectiveSense
    definition: str

    def document(self) -> dict[str, Any]:
        """Return a JSON-serializable representation."""
        return {
            "key": self.key,
            "label": self.label,
            "unit": self.unit,
            "default_sense": self.default_sense.value,
            "definition": self.definition,
        }


_DEFAULT_SENSE_BY_QOI: Final[dict[str, ObjectiveSense]] = {
    "safety_factor": ObjectiveSense.MAXIMIZE,
    "peak_von_mises_mpa": ObjectiveSense.MINIMIZE,
    "max_displacement_mm": ObjectiveSense.MINIMIZE,
    "stiffness_n_per_mm": ObjectiveSense.MAXIMIZE,
    "mass_g": ObjectiveSense.MINIMIZE,
    "cycles_until_crack": ObjectiveSense.MAXIMIZE,
    "cycles_to_break": ObjectiveSense.MAXIMIZE,
    "breaking_load_factor": ObjectiveSense.MAXIMIZE,
    "breaking_load_n": ObjectiveSense.MAXIMIZE,
    "volume_cm3": ObjectiveSense.MINIMIZE,
}


def _build_decision_qois() -> dict[str, DecisionQoiSpec]:
    catalog: dict[str, DecisionQoiSpec] = {}
    for key, spec in QOIS.items():
        sense = _DEFAULT_SENSE_BY_QOI.get(key)
        if sense is None:
            raise DecisionContractError(
                f"no default objective sense configured for QoI {key!r}"
            )
        catalog[key] = DecisionQoiSpec(
            key=spec.key,
            label=spec.label,
            unit=spec.unit,
            default_sense=sense,
            definition=spec.definition,
        )
    catalog["breaking_load_n"] = DecisionQoiSpec(
        key="breaking_load_n",
        label="Breaking load (force)",
        unit="N",
        default_sense=ObjectiveSense.MAXIMIZE,
        definition="Maximum applied resultant force carried before failure.",
    )
    catalog["volume_cm3"] = DecisionQoiSpec(
        key="volume_cm3",
        label="Volume",
        unit="cm^3",
        default_sense=ObjectiveSense.MINIMIZE,
        definition="Solid volume of the candidate geometry in cubic centimetres.",
    )
    return catalog


DECISION_QOIS: Final[dict[str, DecisionQoiSpec]] = _build_decision_qois()


def _finite(value: object, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise DecisionContractError(f"{label} must be a number")
    num = float(value)
    if not math.isfinite(num):
        raise DecisionContractError(f"{label} must be finite")
    return num


def _positive_finite(value: object, label: str) -> float:
    num = _finite(value, label)
    if not num > 0.0:
        raise DecisionContractError(f"{label} must be strictly positive")
    return num


def _non_negative_finite(value: object, label: str) -> float:
    num = _finite(value, label)
    if num < 0.0:
        raise DecisionContractError(f"{label} must be non-negative")
    return num


def _strict_int(value: object, label: str, *, minimum: int = 0) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise DecisionContractError(f"{label} must be an integer")
    if value < minimum:
        raise DecisionContractError(f"{label} must be >= {minimum}")
    return value


def _validate_relative_path(path: str, label: str) -> str:
    if not isinstance(path, str) or not path:
        raise DecisionContractError(f"{label} must be a non-empty string")
    if "\x00" in path:
        raise DecisionContractError(f"{label} must not contain NUL bytes")
    if path.startswith(("/", "\\")) or _DRIVE_RE.match(path):
        raise DecisionContractError(f"{label} must be a relative path")
    if PurePosixPath(path).is_absolute() or PureWindowsPath(path).is_absolute():
        raise DecisionContractError(f"{label} must be a relative path")
    if ".." in re.split(r"[/\\]", path):
        raise DecisionContractError(f"{label} must not contain '..' path segments")
    return path


def _sha256_doc(doc: object) -> str:
    return hashlib.sha256(canonical_json_bytes(doc)).hexdigest()


def _check_extra_keys(
    doc: Mapping[str, Any], allowed: frozenset[str], label: str
) -> None:
    extra = sorted(set(doc) - allowed)
    if extra:
        raise DecisionContractError(f"unknown {label} field(s): {', '.join(extra)}")


@dataclass(frozen=True, slots=True)
class DecisionRequirement:
    """A numerical feasibility window on one quantity of interest."""

    id: str
    qoi: str
    min: float | None = None
    max: float | None = None
    note: str = ""

    def __post_init__(self) -> None:
        if not isinstance(self.id, str) or not _ID_RE.fullmatch(self.id):
            raise DecisionContractError(
                f"requirement id {self.id!r} must match {_ID_RE.pattern}"
            )
        if self.qoi not in DECISION_QOIS:
            raise DecisionContractError(
                f"unknown quantity {self.qoi!r}; one of {sorted(DECISION_QOIS)}"
            )
        lo = None if self.min is None else _finite(self.min, f"{self.id}.min")
        hi = None if self.max is None else _finite(self.max, f"{self.id}.max")
        if lo is None and hi is None:
            raise DecisionContractError(
                f"requirement {self.id!r} needs a min, a max, or both"
            )
        if lo is not None and hi is not None and not lo < hi:
            raise DecisionContractError(f"requirement {self.id!r}: min must be < max")
        if not isinstance(self.note, str) or len(self.note) > 500:
            raise DecisionContractError(
                f"note of {self.id!r} must be text of at most 500 characters"
            )
        object.__setattr__(self, "min", lo)
        object.__setattr__(self, "max", hi)

    def is_satisfied(self, value: float) -> bool:
        """Return whether ``value`` lies inside the requirement window."""
        if math.isnan(value):
            return False
        if self.min is not None and value < self.min:
            return False
        if self.max is not None and value > self.max:
            return False
        return True

    def interval_can_satisfy(self, low: float, high: float) -> bool:
        """Return whether ``[low, high]`` intersects the requirement window."""
        if math.isnan(low) or math.isnan(high) or low > high:
            return False
        return (self.min is None or high >= self.min) and (
            self.max is None or low <= self.max
        )

    def interval_guarantees(self, low: float, high: float) -> bool:
        """Return whether every value in ``[low, high]`` satisfies the window."""
        if math.isnan(low) or math.isnan(high) or low > high:
            return False
        return (self.min is None or low >= self.min) and (
            self.max is None or high <= self.max
        )

    def signed_margin(self, value: float) -> float:
        """Return normalized signed margin (>0 inside, 0 on boundary, <0 outside)."""
        lo = self.min
        hi = self.max
        if lo is not None and hi is not None:
            return min(value - lo, hi - value) / (0.5 * (hi - lo))
        if lo is not None:
            return (value - lo) / max(abs(lo), 1.0)
        assert hi is not None
        return (hi - value) / max(abs(hi), 1.0)

    def optimistic_margin(self, low: float, high: float) -> float:
        """Return the maximum ``signed_margin(v)`` for ``v`` in ``[low, high]``."""
        if math.isnan(low) or math.isnan(high) or low > high:
            raise DecisionContractError("interval requires finite low <= high")
        lo = self.min
        hi = self.max
        if lo is not None and hi is not None:
            midpoint = 0.5 * (lo + hi)
            best_v = min(max(midpoint, low), high)
            return self.signed_margin(best_v)
        if lo is not None:
            return self.signed_margin(high)
        return self.signed_margin(low)

    def document(self) -> dict[str, Any]:
        """Return a JSON-serializable representation."""
        return {
            "id": self.id,
            "qoi": self.qoi,
            "min": self.min,
            "max": self.max,
            "note": self.note,
        }

    @classmethod
    def from_document(cls, doc: Mapping[str, Any]) -> DecisionRequirement:
        """Construct and validate a requirement from a parsed JSON mapping."""
        if not isinstance(doc, Mapping):
            raise DecisionContractError("each requirement must be an object")
        _check_extra_keys(
            doc, frozenset({"id", "qoi", "min", "max", "note"}), "requirement"
        )
        rid = doc.get("id")
        if not isinstance(rid, str):
            raise DecisionContractError("requirement id must be a string")
        qoi = doc.get("qoi")
        if not isinstance(qoi, str):
            raise DecisionContractError("requirement qoi must be a string")
        note = doc.get("note", "")
        if not isinstance(note, str):
            raise DecisionContractError("requirement note must be a string")
        return cls(
            id=rid,
            qoi=qoi,
            min=doc.get("min"),
            max=doc.get("max"),
            note=note,
        )


def number_decision_requirement_ids(
    raw: Sequence[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    """Return copies of requirement mappings with unique ``req-N`` IDs filled in."""
    taken = {str(r["id"]) for r in raw if r.get("id") is not None}
    counter = 1
    out: list[dict[str, Any]] = []
    for item in raw:
        row = dict(item)
        if row.get("id") is None:
            while f"req-{counter}" in taken:
                counter += 1
            rid = f"req-{counter}"
            taken.add(rid)
            row["id"] = rid
            counter += 1
        out.append(row)
    return out


@dataclass(frozen=True, slots=True)
class CandidateSpec:
    """Identity, known geometric size metrics, and optional artifact for a candidate."""

    candidate_id: str
    mass_g: float | None = None
    volume_cm3: float | None = None
    artifact_path: str | None = None
    metadata: Mapping[str, str] = field(default_factory=lambda: _EMPTY_STR_MAP)

    def __post_init__(self) -> None:
        if not isinstance(self.candidate_id, str) or not _CANDIDATE_ID_RE.fullmatch(
            self.candidate_id
        ):
            raise DecisionContractError(
                f"candidate_id {self.candidate_id!r} must match "
                f"{_CANDIDATE_ID_RE.pattern}"
            )
        if ".." in self.candidate_id.split("/"):
            raise DecisionContractError(
                f"candidate_id {self.candidate_id!r} must not contain '..' segments"
            )
        mass = (
            None
            if self.mass_g is None
            else _positive_finite(self.mass_g, f"{self.candidate_id}.mass_g")
        )
        vol = (
            None
            if self.volume_cm3 is None
            else _positive_finite(self.volume_cm3, f"{self.candidate_id}.volume_cm3")
        )
        art = (
            None
            if self.artifact_path is None
            else _validate_relative_path(
                self.artifact_path, f"{self.candidate_id}.artifact_path"
            )
        )
        if not isinstance(self.metadata, Mapping):
            raise DecisionContractError(
                f"{self.candidate_id}.metadata must be a string mapping"
            )
        clean_meta: dict[str, str] = {}
        for k in sorted(self.metadata):
            v = self.metadata[k]
            if not isinstance(k, str) or not isinstance(v, str):
                raise DecisionContractError(
                    f"{self.candidate_id}.metadata entries must be str -> str"
                )
            clean_meta[k] = v
        object.__setattr__(self, "mass_g", mass)
        object.__setattr__(self, "volume_cm3", vol)
        object.__setattr__(self, "artifact_path", art)
        object.__setattr__(self, "metadata", MappingProxyType(clean_meta))

    def size_metric(self, qoi: str) -> float | None:
        """Return ``mass_g`` or ``volume_cm3`` if requested and known."""
        if qoi == "mass_g":
            return self.mass_g
        if qoi == "volume_cm3":
            return self.volume_cm3
        return None

    def document(self) -> dict[str, Any]:
        """Return a JSON-serializable representation."""
        return {
            "candidate_id": self.candidate_id,
            "mass_g": self.mass_g,
            "volume_cm3": self.volume_cm3,
            "artifact_path": self.artifact_path,
            "metadata": dict(self.metadata),
        }

    @classmethod
    def from_document(cls, doc: Mapping[str, Any]) -> CandidateSpec:
        """Construct and validate a candidate spec from a parsed JSON mapping."""
        if not isinstance(doc, Mapping):
            raise DecisionContractError("each candidate must be an object")
        _check_extra_keys(
            doc,
            frozenset(
                {"candidate_id", "mass_g", "volume_cm3", "artifact_path", "metadata"}
            ),
            "candidate",
        )
        cid = doc.get("candidate_id")
        if not isinstance(cid, str):
            raise DecisionContractError("candidate_id must be a string")
        raw_meta = doc.get("metadata", {})
        if not isinstance(raw_meta, Mapping):
            raise DecisionContractError("candidate metadata must be an object")
        return cls(
            candidate_id=cid,
            mass_g=doc.get("mass_g"),
            volume_cm3=doc.get("volume_cm3"),
            artifact_path=doc.get("artifact_path"),
            metadata=raw_meta,
        )


@dataclass(frozen=True, slots=True)
class DecisionBudget:
    """Evaluation and wall-clock budget across fidelity tiers."""

    max_high_fidelity_solves: int
    max_mid_fidelity_solves: int | None = None
    max_screening_evals: int | None = None
    max_wall_seconds: float | None = None
    max_physical_tests: int = 0
    unit_costs_seconds: Mapping[FidelityTier, float] = field(
        default_factory=lambda: _EMPTY_COST_MAP
    )

    def __post_init__(self) -> None:
        max_hf = _strict_int(
            self.max_high_fidelity_solves, "max_high_fidelity_solves", minimum=1
        )
        max_mid = (
            None
            if self.max_mid_fidelity_solves is None
            else _strict_int(
                self.max_mid_fidelity_solves, "max_mid_fidelity_solves", minimum=0
            )
        )
        max_scr = (
            None
            if self.max_screening_evals is None
            else _strict_int(self.max_screening_evals, "max_screening_evals", minimum=0)
        )
        max_wall = (
            None
            if self.max_wall_seconds is None
            else _positive_finite(self.max_wall_seconds, "max_wall_seconds")
        )
        max_phys = _strict_int(self.max_physical_tests, "max_physical_tests", minimum=0)
        if not isinstance(self.unit_costs_seconds, Mapping):
            raise DecisionContractError("unit_costs_seconds must be a mapping")
        clean_costs: dict[FidelityTier, float] = {}
        for tier in sorted(
            self.unit_costs_seconds,
            key=lambda t: t.value if isinstance(t, FidelityTier) else str(t),
        ):
            if not isinstance(tier, FidelityTier):
                raise DecisionContractError(
                    f"unit_costs_seconds key must be a FidelityTier, got {tier!r}"
                )
            clean_costs[tier] = _non_negative_finite(
                self.unit_costs_seconds[tier], f"unit_costs_seconds[{tier.value}]"
            )
        object.__setattr__(self, "max_high_fidelity_solves", max_hf)
        object.__setattr__(self, "max_mid_fidelity_solves", max_mid)
        object.__setattr__(self, "max_screening_evals", max_scr)
        object.__setattr__(self, "max_wall_seconds", max_wall)
        object.__setattr__(self, "max_physical_tests", max_phys)
        object.__setattr__(self, "unit_costs_seconds", MappingProxyType(clean_costs))

    def cost_for(self, tier: FidelityTier) -> float | None:
        """Return configured unit cost in seconds for ``tier``, if specified."""
        return self.unit_costs_seconds.get(tier)

    def document(self) -> dict[str, Any]:
        """Return a JSON-serializable representation."""
        return {
            "max_high_fidelity_solves": self.max_high_fidelity_solves,
            "max_mid_fidelity_solves": self.max_mid_fidelity_solves,
            "max_screening_evals": self.max_screening_evals,
            "max_wall_seconds": self.max_wall_seconds,
            "max_physical_tests": self.max_physical_tests,
            "unit_costs_seconds": {
                tier.value: cost for tier, cost in self.unit_costs_seconds.items()
            },
        }

    @classmethod
    def from_document(cls, doc: Mapping[str, Any]) -> DecisionBudget:
        """Construct and validate a budget from a parsed JSON mapping."""
        if not isinstance(doc, Mapping):
            raise DecisionContractError("budget must be an object")
        _check_extra_keys(
            doc,
            frozenset(
                {
                    "max_high_fidelity_solves",
                    "max_mid_fidelity_solves",
                    "max_screening_evals",
                    "max_wall_seconds",
                    "max_physical_tests",
                    "unit_costs_seconds",
                }
            ),
            "budget",
        )
        raw_costs = doc.get("unit_costs_seconds", {})
        if not isinstance(raw_costs, Mapping):
            raise DecisionContractError("unit_costs_seconds must be an object")
        parsed_costs: dict[FidelityTier, float] = {}
        for k, v in raw_costs.items():
            if not isinstance(k, str):
                raise DecisionContractError("unit_costs_seconds keys must be strings")
            try:
                tier = FidelityTier(k)
            except ValueError as exc:
                raise DecisionContractError(f"unknown FidelityTier {k!r}") from exc
            parsed_costs[tier] = _non_negative_finite(v, f"unit_costs_seconds[{k}]")
        return cls(
            max_high_fidelity_solves=doc.get("max_high_fidelity_solves"),  # type: ignore[arg-type]
            max_mid_fidelity_solves=doc.get("max_mid_fidelity_solves"),
            max_screening_evals=doc.get("max_screening_evals"),
            max_wall_seconds=doc.get("max_wall_seconds"),
            max_physical_tests=doc.get("max_physical_tests", 0),
            unit_costs_seconds=parsed_costs,
        )


@dataclass(frozen=True, slots=True)
class DecisionContract:
    """Pool-level engineering decision contract hashed via RFC 8785 JCS."""

    candidates: tuple[CandidateSpec, ...]
    objective: DecisionObjective
    objective_qoi: str
    budget: DecisionBudget
    requirements: tuple[DecisionRequirement, ...] = ()
    objective_sense: ObjectiveSense | None = None
    screened_qoi: str | None = None
    load_case_sha256: str | None = None
    title: str = ""
    statement: str = ""
    revision: int = 1
    supersedes: str | None = None
    change_reason: str = ""

    def __post_init__(self) -> None:
        if not isinstance(self.candidates, Sequence) or isinstance(
            self.candidates, (str, bytes)
        ):
            raise DecisionContractError("candidates must be a sequence")
        cands = tuple(self.candidates)
        if not cands or len(cands) > MAX_DECISION_CANDIDATES:
            raise DecisionContractError(
                f"a decision contract needs between 1 and {MAX_DECISION_CANDIDATES} candidates"
            )
        seen_cids: set[str] = set()
        dup_cids: set[str] = set()
        for cand in cands:
            if not isinstance(cand, CandidateSpec):
                raise DecisionContractError("every candidate must be a CandidateSpec")
            if cand.candidate_id in seen_cids:
                dup_cids.add(cand.candidate_id)
            seen_cids.add(cand.candidate_id)
        if dup_cids:
            raise DecisionContractError(
                f"duplicate candidate_id(s): {', '.join(sorted(dup_cids))}"
            )
        object.__setattr__(self, "candidates", cands)

        if not isinstance(self.objective, DecisionObjective):
            raise DecisionContractError("objective must be a DecisionObjective")
        if self.objective_qoi not in DECISION_QOIS:
            raise DecisionContractError(
                f"unknown objective_qoi {self.objective_qoi!r}; one of {sorted(DECISION_QOIS)}"
            )
        if not isinstance(self.budget, DecisionBudget):
            raise DecisionContractError("budget must be a DecisionBudget")

        if not isinstance(self.requirements, Sequence) or isinstance(
            self.requirements, (str, bytes)
        ):
            raise DecisionContractError("requirements must be a sequence")
        reqs = tuple(self.requirements)
        if len(reqs) > MAX_DECISION_REQUIREMENTS:
            raise DecisionContractError(
                f"a decision contract holds at most {MAX_DECISION_REQUIREMENTS} requirements"
            )
        seen_rids: set[str] = set()
        dup_rids: set[str] = set()
        for req in reqs:
            if not isinstance(req, DecisionRequirement):
                raise DecisionContractError(
                    "every requirement must be a DecisionRequirement"
                )
            if req.id in seen_rids:
                dup_rids.add(req.id)
            seen_rids.add(req.id)
        if dup_rids:
            raise DecisionContractError(
                f"duplicate requirement id(s): {', '.join(sorted(dup_rids))}"
            )
        object.__setattr__(self, "requirements", reqs)

        sense = (
            DECISION_QOIS[self.objective_qoi].default_sense
            if self.objective_sense is None
            else self.objective_sense
        )
        if not isinstance(sense, ObjectiveSense):
            raise DecisionContractError("objective_sense must be an ObjectiveSense")
        object.__setattr__(self, "objective_sense", sense)

        if self.objective is DecisionObjective.FIND_ANY_ABOVE_THRESHOLD and not reqs:
            raise DecisionContractError(
                "find_any_above_threshold requires at least one requirement"
            )
        if self.objective is DecisionObjective.LIGHTEST_FEASIBLE:
            if not reqs:
                raise DecisionContractError(
                    "lightest_feasible requires at least one requirement"
                )
            if self.objective_qoi not in _SIZE_QOIS:
                raise DecisionContractError(
                    f"lightest_feasible requires objective_qoi in {sorted(_SIZE_QOIS)}"
                )
            if sense is not ObjectiveSense.MINIMIZE:
                raise DecisionContractError(
                    "lightest_feasible requires objective_sense=MINIMIZE"
                )
            missing_size = [
                c.candidate_id
                for c in cands
                if c.size_metric(self.objective_qoi) is None
            ]
            if missing_size:
                raise DecisionContractError(
                    f"lightest_feasible requires {self.objective_qoi} on every candidate; "
                    f"missing on {', '.join(missing_size[:5])}"
                )

        screened = (
            (
                self.objective_qoi
                if self.objective is DecisionObjective.FIND_BEST
                else reqs[0].qoi
            )
            if self.screened_qoi is None
            else self.screened_qoi
        )
        if screened not in DECISION_QOIS:
            raise DecisionContractError(
                f"unknown screened_qoi {screened!r}; one of {sorted(DECISION_QOIS)}"
            )
        object.__setattr__(self, "screened_qoi", screened)

        if self.load_case_sha256 is not None and (
            not isinstance(self.load_case_sha256, str)
            or not _SHA256_RE.fullmatch(self.load_case_sha256)
        ):
            raise DecisionContractError(
                "load_case_sha256 must be a lowercase 64-hex SHA-256 digest"
            )
        if not isinstance(self.title, str) or len(self.title) > 200:
            raise DecisionContractError("title must be text of at most 200 characters")
        if not isinstance(self.statement, str) or len(self.statement) > 4000:
            raise DecisionContractError(
                "statement must be text of at most 4000 characters"
            )
        if not isinstance(self.change_reason, str) or len(self.change_reason) > 1000:
            raise DecisionContractError(
                "change_reason must be text of at most 1000 characters"
            )

        rev = _strict_int(self.revision, "revision", minimum=1)
        object.__setattr__(self, "revision", rev)
        if self.supersedes is not None and (
            not isinstance(self.supersedes, str)
            or not _SHA256_RE.fullmatch(self.supersedes)
        ):
            raise DecisionContractError(
                "supersedes must be a lowercase 64-hex SHA-256 digest"
            )
        if rev > 1:
            if not self.supersedes:
                raise DecisionContractError(
                    "revision > 1 requires supersedes SHA-256 digest"
                )
            if not self.change_reason.strip():
                raise DecisionContractError(
                    "revision > 1 requires a non-empty change_reason"
                )

    def candidate_map(self) -> dict[str, CandidateSpec]:
        """Return a mapping from ``candidate_id`` to :class:`CandidateSpec`."""
        return {c.candidate_id: c for c in self.candidates}

    def document(self) -> dict[str, Any]:
        """Return the unsigned canonical JSON-serializable contract document."""
        assert self.objective_sense is not None
        assert self.screened_qoi is not None
        return {
            "schema": DECISION_CONTRACT_SCHEMA,
            "title": self.title,
            "statement": self.statement,
            "objective": self.objective.value,
            "objective_qoi": self.objective_qoi,
            "objective_sense": self.objective_sense.value,
            "screened_qoi": self.screened_qoi,
            "load_case_sha256": self.load_case_sha256,
            "revision": self.revision,
            "supersedes": self.supersedes,
            "change_reason": self.change_reason,
            "budget": self.budget.document(),
            "requirements": [r.document() for r in self.requirements],
            "candidates": [c.document() for c in self.candidates],
            "numerical_only": True,
            "experimental_validation_tier": "UNVALIDATED",
            "scope": DECISION_SCOPE,
        }

    @property
    def contract_sha256(self) -> str:
        """SHA-256 hex digest of the canonical contract document."""
        return _sha256_doc(self.document())

    def signed_document(self) -> dict[str, Any]:
        """Return the contract document with ``contract_sha256`` attached."""
        return {**self.document(), "contract_sha256": self.contract_sha256}

    @classmethod
    def from_document(cls, doc: Mapping[str, Any]) -> DecisionContract:
        """Parse and verify a contract document, checking schema and hash."""
        if not isinstance(doc, Mapping):
            raise DecisionContractError("contract document must be an object")
        if doc.get("schema") != DECISION_CONTRACT_SCHEMA:
            raise DecisionContractError(
                f"unexpected decision contract schema {doc.get('schema')!r}; "
                f"expected {DECISION_CONTRACT_SCHEMA!r}"
            )
        _check_extra_keys(
            doc,
            frozenset(
                {
                    "schema",
                    "title",
                    "statement",
                    "objective",
                    "objective_qoi",
                    "objective_sense",
                    "screened_qoi",
                    "load_case_sha256",
                    "revision",
                    "supersedes",
                    "change_reason",
                    "budget",
                    "requirements",
                    "candidates",
                    "numerical_only",
                    "experimental_validation_tier",
                    "scope",
                    "contract_sha256",
                }
            ),
            "decision contract",
        )
        if "numerical_only" in doc and doc["numerical_only"] is not True:
            raise DecisionContractError("numerical_only must be True")
        if (
            "experimental_validation_tier" in doc
            and doc["experimental_validation_tier"] != "UNVALIDATED"
        ):
            raise DecisionContractError(
                "experimental_validation_tier must be 'UNVALIDATED'"
            )
        if "scope" in doc and doc["scope"] != DECISION_SCOPE:
            raise DecisionContractError("decision contract scope does not match")

        raw_obj = doc.get("objective")
        if not isinstance(raw_obj, str):
            raise DecisionContractError("objective must be a string")
        try:
            objective = DecisionObjective(raw_obj)
        except ValueError as exc:
            raise DecisionContractError(f"unknown objective {raw_obj!r}") from exc

        raw_sense = doc.get("objective_sense")
        sense: ObjectiveSense | None = None
        if raw_sense is not None:
            if not isinstance(raw_sense, str):
                raise DecisionContractError("objective_sense must be a string")
            try:
                sense = ObjectiveSense(raw_sense)
            except ValueError as exc:
                raise DecisionContractError(
                    f"unknown objective_sense {raw_sense!r}"
                ) from exc

        raw_cands = doc.get("candidates")
        if not isinstance(raw_cands, Sequence) or isinstance(raw_cands, (str, bytes)):
            raise DecisionContractError("candidates must be a list")
        raw_reqs = doc.get("requirements", [])
        if not isinstance(raw_reqs, Sequence) or isinstance(raw_reqs, (str, bytes)):
            raise DecisionContractError("requirements must be a list")
        raw_budget = doc.get("budget")
        if not isinstance(raw_budget, Mapping):
            raise DecisionContractError("budget must be an object")

        obj_qoi = doc.get("objective_qoi")
        if not isinstance(obj_qoi, str):
            raise DecisionContractError("objective_qoi must be a string")

        contract = cls(
            candidates=tuple(CandidateSpec.from_document(c) for c in raw_cands),
            objective=objective,
            objective_qoi=obj_qoi,
            budget=DecisionBudget.from_document(raw_budget),
            requirements=tuple(DecisionRequirement.from_document(r) for r in raw_reqs),
            objective_sense=sense,
            screened_qoi=doc.get("screened_qoi"),
            load_case_sha256=doc.get("load_case_sha256"),
            title=doc.get("title", ""),
            statement=doc.get("statement", ""),
            revision=doc.get("revision", 1),
            supersedes=doc.get("supersedes"),
            change_reason=doc.get("change_reason", ""),
        )
        recorded = doc.get("contract_sha256")
        if recorded is not None and recorded != contract.contract_sha256:
            raise DecisionContractError(
                "decision contract does not match its contract_sha256"
            )
        return contract


@dataclass(frozen=True, slots=True)
class QoiInterval:
    """Point estimate with optional lower/upper uncertainty interval."""

    value: float
    low: float | None = None
    high: float | None = None
    is_certified_bound: bool = False
    marginal_coverage: float | None = None

    def __post_init__(self) -> None:
        val = _finite(self.value, "QoiInterval.value")
        lo = None if self.low is None else _finite(self.low, "QoiInterval.low")
        hi = None if self.high is None else _finite(self.high, "QoiInterval.high")
        if not isinstance(self.is_certified_bound, bool):
            raise DecisionContractError("is_certified_bound must be a bool")
        mc = (
            None
            if self.marginal_coverage is None
            else _finite(self.marginal_coverage, "marginal_coverage")
        )
        if mc is not None and not (0.0 < mc <= 1.0):
            raise DecisionContractError("marginal_coverage must satisfy 0 < p <= 1")
        if lo is not None and lo > val + _BOUND_TOL:
            raise DecisionContractError("QoiInterval requires low <= value")
        if hi is not None and val > hi + _BOUND_TOL:
            raise DecisionContractError("QoiInterval requires value <= high")
        if lo is not None and hi is not None and lo > hi + _BOUND_TOL:
            raise DecisionContractError("QoiInterval requires low <= high")
        object.__setattr__(self, "value", val)
        object.__setattr__(self, "low", lo)
        object.__setattr__(self, "high", hi)
        object.__setattr__(self, "marginal_coverage", mc)

    def document(self) -> dict[str, Any]:
        """Return a JSON-serializable representation."""
        return {
            "value": self.value,
            "low": self.low,
            "high": self.high,
            "is_certified_bound": self.is_certified_bound,
            "marginal_coverage": self.marginal_coverage,
        }

    @classmethod
    def from_document(cls, doc: Mapping[str, Any]) -> QoiInterval:
        """Construct and validate a QoI interval from a parsed JSON mapping."""
        if not isinstance(doc, Mapping):
            raise DecisionContractError("QoI interval must be an object")
        _check_extra_keys(
            doc,
            frozenset(
                {"value", "low", "high", "is_certified_bound", "marginal_coverage"}
            ),
            "QoI interval",
        )
        return cls(
            value=doc.get("value"),  # type: ignore[arg-type]
            low=doc.get("low"),
            high=doc.get("high"),
            is_certified_bound=doc.get("is_certified_bound", False),
            marginal_coverage=doc.get("marginal_coverage"),
        )


@dataclass(frozen=True, slots=True)
class FidelityEstimate:
    """Lower-fidelity estimate of one or more QoIs for a single candidate."""

    candidate_id: str
    tier: FidelityTier
    qoi_estimates: Mapping[str, QoiInterval]
    trusted: bool = True
    doubts: tuple[str, ...] = ()
    elapsed_seconds: float = 0.0
    extra: Mapping[str, Any] = field(default_factory=lambda: _EMPTY_ANY_MAP)

    def __post_init__(self) -> None:
        if not isinstance(self.candidate_id, str) or not self.candidate_id:
            raise DecisionContractError("candidate_id must be a non-empty string")
        if not isinstance(self.tier, FidelityTier):
            raise DecisionContractError("tier must be a FidelityTier")
        if not isinstance(self.qoi_estimates, Mapping):
            raise DecisionContractError("qoi_estimates must be a mapping")
        clean_est: dict[str, QoiInterval] = {}
        for k in sorted(self.qoi_estimates):
            iv = self.qoi_estimates[k]
            if not isinstance(k, str) or not isinstance(iv, QoiInterval):
                raise DecisionContractError("qoi_estimates must map str -> QoiInterval")
            clean_est[k] = iv
        if not isinstance(self.trusted, bool):
            raise DecisionContractError("trusted must be a bool")
        if not isinstance(self.doubts, Sequence) or isinstance(
            self.doubts, (str, bytes)
        ):
            raise DecisionContractError("doubts must be a sequence of strings")
        doubts_tuple = tuple(self.doubts)
        if not all(isinstance(d, str) for d in doubts_tuple):
            raise DecisionContractError("doubts entries must be strings")
        elapsed = _non_negative_finite(self.elapsed_seconds, "elapsed_seconds")
        if not isinstance(self.extra, Mapping):
            raise DecisionContractError("extra must be a mapping")
        for k in self.extra:
            if not isinstance(k, str):
                raise DecisionContractError("extra keys must be strings")
        clean_extra = {k: self.extra[k] for k in sorted(self.extra)}
        object.__setattr__(self, "qoi_estimates", MappingProxyType(clean_est))
        object.__setattr__(self, "doubts", doubts_tuple)
        object.__setattr__(self, "elapsed_seconds", elapsed)
        object.__setattr__(self, "extra", MappingProxyType(clean_extra))

    @classmethod
    def scalar(
        cls,
        candidate_id: str,
        tier: FidelityTier,
        qoi: str,
        value: float,
        *,
        low: float | None = None,
        high: float | None = None,
        trusted: bool = True,
        doubts: Sequence[str] = (),
        is_certified_bound: bool = False,
        marginal_coverage: float | None = None,
        elapsed_seconds: float = 0.0,
        extra: Mapping[str, Any] | None = None,
    ) -> FidelityEstimate:
        """Convenience constructor for a single-QoI estimate."""
        return cls(
            candidate_id=candidate_id,
            tier=tier,
            qoi_estimates={
                qoi: QoiInterval(
                    value=value,
                    low=low,
                    high=high,
                    is_certified_bound=is_certified_bound,
                    marginal_coverage=marginal_coverage,
                )
            },
            trusted=trusted,
            doubts=tuple(doubts),
            elapsed_seconds=elapsed_seconds,
            extra={} if extra is None else extra,
        )

    def interval_for(self, qoi: str) -> QoiInterval | None:
        """Return the :class:`QoiInterval` for ``qoi``, if present."""
        return self.qoi_estimates.get(qoi)

    def document(self) -> dict[str, Any]:
        """Return a JSON-serializable representation."""
        return {
            "candidate_id": self.candidate_id,
            "tier": self.tier.value,
            "qoi_estimates": {k: v.document() for k, v in self.qoi_estimates.items()},
            "trusted": self.trusted,
            "doubts": list(self.doubts),
            "elapsed_seconds": self.elapsed_seconds,
            "extra": dict(self.extra),
        }

    @classmethod
    def from_document(cls, doc: Mapping[str, Any]) -> FidelityEstimate:
        """Construct and validate a fidelity estimate from a parsed JSON mapping."""
        if not isinstance(doc, Mapping):
            raise DecisionContractError("fidelity estimate must be an object")
        _check_extra_keys(
            doc,
            frozenset(
                {
                    "candidate_id",
                    "tier",
                    "qoi_estimates",
                    "trusted",
                    "doubts",
                    "elapsed_seconds",
                    "extra",
                }
            ),
            "fidelity estimate",
        )
        raw_tier = doc.get("tier")
        if not isinstance(raw_tier, str):
            raise DecisionContractError("tier must be a string")
        try:
            tier = FidelityTier(raw_tier)
        except ValueError as exc:
            raise DecisionContractError(f"unknown FidelityTier {raw_tier!r}") from exc
        raw_qois = doc.get("qoi_estimates")
        if not isinstance(raw_qois, Mapping):
            raise DecisionContractError("qoi_estimates must be an object")
        parsed_qois = {k: QoiInterval.from_document(v) for k, v in raw_qois.items()}
        raw_doubts = doc.get("doubts", ())
        if not isinstance(raw_doubts, Sequence) or isinstance(raw_doubts, (str, bytes)):
            raise DecisionContractError("doubts must be a sequence of strings")
        return cls(
            candidate_id=doc.get("candidate_id"),  # type: ignore[arg-type]
            tier=tier,
            qoi_estimates=parsed_qois,
            trusted=doc.get("trusted", True),
            doubts=tuple(raw_doubts),
            elapsed_seconds=doc.get("elapsed_seconds", 0.0),
            extra=doc.get("extra", {}),
        )


@dataclass(frozen=True, slots=True)
class HighFidelityResult:
    """Result of a high-fidelity evaluation for one candidate."""

    candidate_id: str
    qoi_values: Mapping[str, float]
    converged: bool = True
    elapsed_seconds: float = 0.0
    receipt_sha256: str | None = None
    evidence_source: EvidenceSource = EvidenceSource.EXTERNAL_TABLE
    artifact_path: str | None = None
    failure_reason: str = ""

    def __post_init__(self) -> None:
        if not isinstance(self.candidate_id, str) or not self.candidate_id:
            raise DecisionContractError("candidate_id must be a non-empty string")
        if not isinstance(self.qoi_values, Mapping):
            raise DecisionContractError("qoi_values must be a mapping")
        clean_qois: dict[str, float] = {}
        for k in sorted(self.qoi_values):
            if not isinstance(k, str):
                raise DecisionContractError("qoi_values keys must be strings")
            clean_qois[k] = _finite(self.qoi_values[k], f"qoi_values[{k}]")
        if not isinstance(self.converged, bool):
            raise DecisionContractError("converged must be a bool")
        elapsed = _non_negative_finite(self.elapsed_seconds, "elapsed_seconds")
        if self.receipt_sha256 is not None and not isinstance(self.receipt_sha256, str):
            raise DecisionContractError("receipt_sha256 must be a string or None")
        if not isinstance(self.evidence_source, EvidenceSource):
            raise DecisionContractError("evidence_source must be an EvidenceSource")
        art = (
            None
            if self.artifact_path is None
            else _validate_relative_path(self.artifact_path, "artifact_path")
        )
        if not isinstance(self.failure_reason, str):
            raise DecisionContractError("failure_reason must be a string")
        object.__setattr__(self, "qoi_values", MappingProxyType(clean_qois))
        object.__setattr__(self, "elapsed_seconds", elapsed)
        object.__setattr__(self, "artifact_path", art)

    def document(self) -> dict[str, Any]:
        """Return a JSON-serializable representation."""
        return {
            "candidate_id": self.candidate_id,
            "qoi_values": dict(self.qoi_values),
            "converged": self.converged,
            "elapsed_seconds": self.elapsed_seconds,
            "receipt_sha256": self.receipt_sha256,
            "evidence_source": self.evidence_source.value,
            "artifact_path": self.artifact_path,
            "failure_reason": self.failure_reason,
        }

    @classmethod
    def from_document(cls, doc: Mapping[str, Any]) -> HighFidelityResult:
        """Construct and validate a high-fidelity result from a parsed JSON mapping."""
        if not isinstance(doc, Mapping):
            raise DecisionContractError("high-fidelity result must be an object")
        _check_extra_keys(
            doc,
            frozenset(
                {
                    "candidate_id",
                    "qoi_values",
                    "converged",
                    "elapsed_seconds",
                    "receipt_sha256",
                    "evidence_source",
                    "artifact_path",
                    "failure_reason",
                }
            ),
            "high-fidelity result",
        )
        raw_src = doc.get("evidence_source", EvidenceSource.EXTERNAL_TABLE.value)
        if not isinstance(raw_src, str):
            raise DecisionContractError("evidence_source must be a string")
        try:
            source = EvidenceSource(raw_src)
        except ValueError as exc:
            raise DecisionContractError(f"unknown EvidenceSource {raw_src!r}") from exc
        return cls(
            candidate_id=doc.get("candidate_id"),  # type: ignore[arg-type]
            qoi_values=doc.get("qoi_values", {}),
            converged=doc.get("converged", True),
            elapsed_seconds=doc.get("elapsed_seconds", 0.0),
            receipt_sha256=doc.get("receipt_sha256"),
            evidence_source=source,
            artifact_path=doc.get("artifact_path"),
            failure_reason=doc.get("failure_reason", ""),
        )


@dataclass(frozen=True, slots=True)
class UnresolvedAlternative:
    """Candidate that remains able to overturn the current decision status."""

    candidate_id: str
    reason: str
    model_value: float | None = None
    model_low: float | None = None
    model_high: float | None = None
    mid_fidelity_value: float | None = None
    mass_g: float | None = None
    volume_cm3: float | None = None

    def document(self) -> dict[str, Any]:
        """Return a JSON-serializable representation."""
        return {
            "candidate_id": self.candidate_id,
            "reason": self.reason,
            "model_value": self.model_value,
            "model_low": self.model_low,
            "model_high": self.model_high,
            "mid_fidelity_value": self.mid_fidelity_value,
            "mass_g": self.mass_g,
            "volume_cm3": self.volume_cm3,
        }


@dataclass(frozen=True, slots=True)
class StatusJudgment:
    """Deterministic outcome of evaluating stopping rules against current evidence."""

    status: DecisionStatus
    best_verified_id: str | None
    best_verified_value: float | None
    unresolved_alternatives: tuple[UnresolvedAlternative, ...]
    unverified_outside_band_count: int
    verified_feasible_ids: tuple[str, ...]
    verified_infeasible_ids: tuple[str, ...]
    non_converged_ids: tuple[str, ...]
    explanation: str


def _classify_candidate_requirements(
    contract: DecisionContract,
    candidate: CandidateSpec,
    result: HighFidelityResult,
) -> tuple[list[str], list[str]]:
    """Return ``(violated_reasons, missing_reasons)`` for a converged result."""
    violated: list[str] = []
    missing: list[str] = []
    for req in contract.requirements:
        value = result.qoi_values.get(req.qoi)
        if value is None:
            value = candidate.size_metric(req.qoi)
        if value is None:
            missing.append(f"{req.id}: missing required quantity {req.qoi!r}")
        elif not req.is_satisfied(value):
            violated.append(
                f"{req.id}: {req.qoi}={value:g} violates bounds [{req.min}, {req.max}]"
            )
    return violated, missing


def check_candidate_feasibility(
    contract: DecisionContract,
    candidate: CandidateSpec,
    result: HighFidelityResult,
) -> tuple[bool, tuple[str, ...]]:
    """Check whether a high-fidelity result satisfies every contract requirement."""
    if not result.converged:
        return (
            False,
            (result.failure_reason or "high-fidelity solve did not converge",),
        )
    violated, missing = _classify_candidate_requirements(contract, candidate, result)
    reasons = (*violated, *missing)
    return (not reasons, reasons)


def _is_better(value: float, incumbent: float, sense: ObjectiveSense) -> bool:
    if sense is ObjectiveSense.MAXIMIZE:
        return value > incumbent
    return value < incumbent


def _effective_interval_bounds(
    iv: QoiInterval,
) -> tuple[float | None, float | None]:
    eff_low = iv.low
    if eff_low is not None:
        eff_low = min(eff_low, iv.value)
        if iv.high is not None:
            eff_low = min(eff_low, iv.high)
    eff_high = iv.high
    if eff_high is not None:
        eff_high = max(eff_high, iv.value)
        if iv.low is not None:
            eff_high = max(eff_high, iv.low)
    return eff_low, eff_high


def _interval_rules_out_req(req: DecisionRequirement, iv: QoiInterval) -> bool:
    eff_low, eff_high = _effective_interval_bounds(iv)
    if req.min is not None and eff_high is not None and eff_high < req.min:
        return True
    if req.max is not None and eff_low is not None and eff_low > req.max:
        return True
    return False


def _interval_rules_out_objective(
    sense: ObjectiveSense, best_value: float, iv: QoiInterval
) -> bool:
    eff_low, eff_high = _effective_interval_bounds(iv)
    if sense is ObjectiveSense.MAXIMIZE:
        return eff_high is not None and eff_high < best_value
    return eff_low is not None and eff_low > best_value


def _estimate_exclusion_kind(
    contract: DecisionContract,
    estimates: Sequence[FidelityEstimate | None],
    *,
    best_value: float | None,
    check_objective: bool,
) -> str:
    """Return ``'certified'``, ``'marginal'``, or ``'none'`` for an unverified candidate."""
    assert contract.objective_sense is not None
    marginal_ruled_out = False
    for est in estimates:
        if est is None or not est.trusted:
            continue
        for req in contract.requirements:
            iv = est.interval_for(req.qoi)
            if iv is not None and _interval_rules_out_req(req, iv):
                if iv.is_certified_bound:
                    return "certified"
                marginal_ruled_out = True
        if check_objective and best_value is not None:
            obj_iv = est.interval_for(contract.objective_qoi)
            if obj_iv is not None and _interval_rules_out_objective(
                contract.objective_sense, best_value, obj_iv
            ):
                if obj_iv.is_certified_bound:
                    return "certified"
                marginal_ruled_out = True
    return "marginal" if marginal_ruled_out else "none"


def _make_unresolved(
    contract: DecisionContract,
    cand: CandidateSpec,
    reason: str,
    model_est: FidelityEstimate | None,
    mid_est: FidelityEstimate | None,
) -> UnresolvedAlternative:
    assert contract.screened_qoi is not None
    model_iv = (
        model_est.interval_for(contract.screened_qoi) if model_est is not None else None
    )
    mid_iv = (
        mid_est.interval_for(contract.screened_qoi) if mid_est is not None else None
    )
    return UnresolvedAlternative(
        candidate_id=cand.candidate_id,
        reason=reason,
        model_value=model_iv.value if model_iv is not None else None,
        model_low=model_iv.low if model_iv is not None else None,
        model_high=model_iv.high if model_iv is not None else None,
        mid_fidelity_value=mid_iv.value if mid_iv is not None else None,
        mass_g=cand.mass_g,
        volume_cm3=cand.volume_cm3,
    )


def _objective_value(
    contract: DecisionContract, cand: CandidateSpec, result: HighFidelityResult
) -> float | None:
    value = result.qoi_values.get(contract.objective_qoi)
    if value is None:
        return cand.size_metric(contract.objective_qoi)
    return value


def judge_decision_status(
    contract: DecisionContract,
    verified: Mapping[str, HighFidelityResult],
    model_estimates: Mapping[str, FidelityEstimate] = _EMPTY_ESTIMATES,
    mid_estimates: Mapping[str, FidelityEstimate] = _EMPTY_ESTIMATES,
) -> StatusJudgment:
    """Apply fail-closed stopping rules to judge the current decision status."""
    assert contract.objective_sense is not None
    sense = contract.objective_sense

    for key, res_item in verified.items():
        if res_item.candidate_id != key:
            raise DecisionContractError(
                f"verified[{key!r}] has mismatched candidate_id "
                f"{res_item.candidate_id!r}"
            )
    for key, est_item in model_estimates.items():
        if est_item.candidate_id != key:
            raise DecisionContractError(
                f"model_estimates[{key!r}] has mismatched candidate_id "
                f"{est_item.candidate_id!r}"
            )
    for key, est_item in mid_estimates.items():
        if est_item.candidate_id != key:
            raise DecisionContractError(
                f"mid_estimates[{key!r}] has mismatched candidate_id "
                f"{est_item.candidate_id!r}"
            )

    feasible_ids: list[str] = []
    infeasible_ids: list[str] = []
    non_converged_ids: list[str] = []
    missing_obj_ids: list[str] = []
    missing_req_reasons: dict[str, str] = {}
    best_id: str | None = None
    best_value: float | None = None

    for cand in contract.candidates:
        cid = cand.candidate_id
        res = verified.get(cid)
        if res is None:
            continue
        if not res.converged:
            non_converged_ids.append(cid)
            continue
        violated, missing = _classify_candidate_requirements(contract, cand, res)
        if violated:
            infeasible_ids.append(cid)
            continue
        if missing:
            missing_req_reasons[cid] = "; ".join(missing)
            continue
        obj_val = _objective_value(contract, cand, res)
        if (
            contract.objective
            in (DecisionObjective.FIND_BEST, DecisionObjective.LIGHTEST_FEASIBLE)
            and obj_val is None
        ):
            missing_obj_ids.append(cid)
            continue
        feasible_ids.append(cid)
        if best_id is None:
            best_id = cid
            best_value = obj_val
        elif (
            obj_val is not None
            and best_value is not None
            and _is_better(obj_val, best_value, sense)
        ):
            best_id = cid
            best_value = obj_val

    all_converged_verified = (
        len(feasible_ids) + len(infeasible_ids) == len(contract.candidates)
        and not non_converged_ids
        and not missing_obj_ids
        and not missing_req_reasons
    )
    verified_set = set(feasible_ids) | set(infeasible_ids)
    non_converged_set = set(non_converged_ids)
    missing_obj_set = set(missing_obj_ids)

    if not feasible_ids:
        if all_converged_verified:
            return StatusJudgment(
                status=DecisionStatus.INFEASIBLE,
                best_verified_id=None,
                best_verified_value=None,
                unresolved_alternatives=(),
                unverified_outside_band_count=0,
                verified_feasible_ids=(),
                verified_infeasible_ids=tuple(infeasible_ids),
                non_converged_ids=(),
                explanation=(
                    f"All {len(contract.candidates)} candidates were converged-verified "
                    "and none satisfied all requirements."
                ),
            )
        unresolved: list[UnresolvedAlternative] = []
        outside_band = 0
        for cand in contract.candidates:
            cid = cand.candidate_id
            if cid in verified_set:
                continue
            model_est = model_estimates.get(cid)
            mid_est = mid_estimates.get(cid)
            if cid in non_converged_set:
                reason = (
                    verified[cid].failure_reason
                    or "high-fidelity solve did not converge"
                )
                unresolved.append(
                    _make_unresolved(contract, cand, reason, model_est, mid_est)
                )
            elif cid in missing_req_reasons:
                unresolved.append(
                    _make_unresolved(
                        contract,
                        cand,
                        missing_req_reasons[cid],
                        model_est,
                        mid_est,
                    )
                )
            elif cid in missing_obj_set:
                unresolved.append(
                    _make_unresolved(
                        contract,
                        cand,
                        f"missing objective_qoi {contract.objective_qoi!r}",
                        model_est,
                        mid_est,
                    )
                )
            else:
                kind = _estimate_exclusion_kind(
                    contract,
                    (mid_est, model_est),
                    best_value=None,
                    check_objective=False,
                )
                if kind == "marginal":
                    outside_band += 1
                else:
                    reason = (
                        "lower-fidelity estimate is untrusted"
                        if (
                            (mid_est is not None and not mid_est.trusted)
                            or (model_est is not None and not model_est.trusted)
                        )
                        else "not yet converged-verified"
                    )
                    unresolved.append(
                        _make_unresolved(contract, cand, reason, model_est, mid_est)
                    )
        explanation = "No converged verified feasible candidate yet"
        if non_converged_ids:
            explanation += (
                f"; {len(non_converged_ids)} non-converged solve(s) remain unresolved"
            )
        if missing_req_reasons:
            explanation += (
                f"; {len(missing_req_reasons)} solve(s) missing required QoI value(s)"
            )
        if outside_band:
            explanation += f"; {outside_band} unverified candidate(s) lie outside marginal bands only"
        return StatusJudgment(
            status=DecisionStatus.UNRESOLVED,
            best_verified_id=None,
            best_verified_value=None,
            unresolved_alternatives=tuple(unresolved),
            unverified_outside_band_count=outside_band,
            verified_feasible_ids=(),
            verified_infeasible_ids=tuple(infeasible_ids),
            non_converged_ids=tuple(non_converged_ids),
            explanation=explanation + ".",
        )

    # At least one converged verified feasible candidate exists.
    if contract.objective is DecisionObjective.FIND_ANY_ABOVE_THRESHOLD:
        return StatusJudgment(
            status=DecisionStatus.RESOLVED,
            best_verified_id=best_id,
            best_verified_value=best_value,
            unresolved_alternatives=(),
            unverified_outside_band_count=0,
            verified_feasible_ids=tuple(feasible_ids),
            verified_infeasible_ids=tuple(infeasible_ids),
            non_converged_ids=tuple(non_converged_ids),
            explanation=(
                f"Converged verified candidate {best_id!r} satisfies all requirements."
            ),
        )

    if contract.objective is DecisionObjective.LIGHTEST_FEASIBLE:
        assert best_value is not None
        unresolved = []
        for cand in contract.candidates:
            cid = cand.candidate_id
            if cid in verified_set:
                continue
            cand_size = cand.size_metric(contract.objective_qoi)
            assert cand_size is not None
            if cand_size >= best_value:
                continue
            model_est = model_estimates.get(cid)
            mid_est = mid_estimates.get(cid)
            if cid in non_converged_set:
                reason = (
                    verified[cid].failure_reason
                    or "strictly lighter candidate solve did not converge"
                )
            elif cid in missing_req_reasons:
                reason = missing_req_reasons[cid]
            elif cid in missing_obj_set:
                reason = f"missing objective_qoi {contract.objective_qoi!r}"
            else:
                reason = (
                    f"strictly lighter ({contract.objective_qoi}={cand_size:g} < "
                    f"{best_value:g}) and not yet converged-verified infeasible"
                )
            unresolved.append(
                _make_unresolved(contract, cand, reason, model_est, mid_est)
            )
        if not unresolved:
            return StatusJudgment(
                status=DecisionStatus.RESOLVED,
                best_verified_id=best_id,
                best_verified_value=best_value,
                unresolved_alternatives=(),
                unverified_outside_band_count=0,
                verified_feasible_ids=tuple(feasible_ids),
                verified_infeasible_ids=tuple(infeasible_ids),
                non_converged_ids=tuple(non_converged_ids),
                explanation=(
                    f"Candidate {best_id!r} ({contract.objective_qoi}={best_value:g}) "
                    "is verified feasible and every strictly lighter candidate is "
                    "converged-verified infeasible."
                ),
            )
        return StatusJudgment(
            status=DecisionStatus.UNRESOLVED,
            best_verified_id=best_id,
            best_verified_value=best_value,
            unresolved_alternatives=tuple(unresolved),
            unverified_outside_band_count=0,
            verified_feasible_ids=tuple(feasible_ids),
            verified_infeasible_ids=tuple(infeasible_ids),
            non_converged_ids=tuple(non_converged_ids),
            explanation=(
                f"{len(unresolved)} strictly lighter candidate(s) remain unverified, "
                "non-converged, or missing required values compared with "
                f"{best_id!r} ({contract.objective_qoi}={best_value:g})."
            ),
        )

    # FIND_BEST with >= 1 converged verified feasible candidate.
    unresolved = []
    outside_band = 0
    for cand in contract.candidates:
        cid = cand.candidate_id
        if cid in verified_set:
            continue
        model_est = model_estimates.get(cid)
        mid_est = mid_estimates.get(cid)
        if cid in non_converged_set:
            reason = (
                verified[cid].failure_reason or "high-fidelity solve did not converge"
            )
            unresolved.append(
                _make_unresolved(contract, cand, reason, model_est, mid_est)
            )
            continue
        if cid in missing_req_reasons:
            unresolved.append(
                _make_unresolved(
                    contract,
                    cand,
                    missing_req_reasons[cid],
                    model_est,
                    mid_est,
                )
            )
            continue
        if cid in missing_obj_set:
            unresolved.append(
                _make_unresolved(
                    contract,
                    cand,
                    f"missing objective_qoi {contract.objective_qoi!r}",
                    model_est,
                    mid_est,
                )
            )
            continue
        kind = _estimate_exclusion_kind(
            contract,
            (mid_est, model_est),
            best_value=best_value,
            check_objective=True,
        )
        if kind == "certified":
            continue
        if kind == "marginal":
            outside_band += 1
            continue
        reason = (
            "lower-fidelity estimate is untrusted"
            if (
                (mid_est is not None and not mid_est.trusted)
                or (model_est is not None and not model_est.trusted)
            )
            else "could still satisfy requirements and beat the best verified candidate"
        )
        unresolved.append(_make_unresolved(contract, cand, reason, model_est, mid_est))

    if not unresolved and outside_band == 0:
        return StatusJudgment(
            status=DecisionStatus.RESOLVED,
            best_verified_id=best_id,
            best_verified_value=best_value,
            unresolved_alternatives=(),
            unverified_outside_band_count=0,
            verified_feasible_ids=tuple(feasible_ids),
            verified_infeasible_ids=tuple(infeasible_ids),
            non_converged_ids=tuple(non_converged_ids),
            explanation=(
                f"Candidate {best_id!r} ({contract.objective_qoi}={best_value:g}) is "
                "verified feasible and every remaining candidate is verified or ruled "
                "out by trusted certified bounds."
            ),
        )
    parts: list[str] = []
    if unresolved:
        parts.append(f"{len(unresolved)} unresolved alternative(s)")
    if outside_band:
        parts.append(
            f"{outside_band} unverified candidate(s) outside marginal bands only "
            "(not a certified proof)"
        )
    return StatusJudgment(
        status=DecisionStatus.UNRESOLVED,
        best_verified_id=best_id,
        best_verified_value=best_value,
        unresolved_alternatives=tuple(unresolved),
        unverified_outside_band_count=outside_band,
        verified_feasible_ids=tuple(feasible_ids),
        verified_infeasible_ids=tuple(infeasible_ids),
        non_converged_ids=tuple(non_converged_ids),
        explanation=(
            f"Best verified candidate is {best_id!r}, but "
            + " and ".join(parts)
            + " remain."
        ),
    )


def verify_decision_report(doc: Mapping[str, Any]) -> tuple[bool, tuple[str, ...]]:
    """Verify report schema, ``receipt_sha256``, and embedded ``DecisionContract``."""
    if not isinstance(doc, Mapping):
        return (False, ("report must be a mapping",))
    errors: list[str] = []
    if doc.get("schema") != DECISION_REPORT_SCHEMA:
        errors.append(
            f"unexpected report schema {doc.get('schema')!r}; "
            f"expected {DECISION_REPORT_SCHEMA!r}"
        )
    receipt = doc.get("receipt_sha256")
    if not isinstance(receipt, str) or not _SHA256_RE.fullmatch(receipt):
        errors.append("receipt_sha256 must be a lowercase 64-hex SHA-256 digest")
    else:
        unsigned = {k: v for k, v in doc.items() if k != "receipt_sha256"}
        try:
            expected = _sha256_doc(unsigned)
        except (ContractValidationError, TypeError, ValueError) as exc:
            errors.append(f"failed to canonicalize report for hashing: {exc}")
        else:
            if receipt != expected:
                errors.append(
                    f"receipt_sha256 mismatch: expected {expected}, got {receipt}"
                )
    contract_doc = doc.get("contract")
    if not isinstance(contract_doc, Mapping):
        errors.append("embedded contract must be an object")
    else:
        embedded_sha = contract_doc.get("contract_sha256")
        if not isinstance(embedded_sha, str) or not _SHA256_RE.fullmatch(embedded_sha):
            errors.append(
                "embedded contract.contract_sha256 must be a lowercase 64-hex "
                "SHA-256 digest"
            )
        try:
            parsed_contract = DecisionContract.from_document(contract_doc)
        except DecisionContractError as exc:
            errors.append(f"invalid embedded contract: {exc}")
        else:
            if doc.get("contract_sha256") != parsed_contract.contract_sha256:
                errors.append(
                    "top-level contract_sha256 does not match embedded contract"
                )
    claim = doc.get("claim")
    if not isinstance(claim, Mapping):
        errors.append("claim must be an object")
    else:
        if claim.get("numerical_only") is not True:
            errors.append("claim.numerical_only must be True")
        if claim.get("experimental_validation_tier") != "UNVALIDATED":
            errors.append("claim.experimental_validation_tier must be 'UNVALIDATED'")
        scope = claim.get("scope")
        if not isinstance(scope, str) or not scope.strip():
            errors.append("claim.scope must be a non-empty string")
    return (not errors, tuple(errors))


__all__ = [
    "DECISION_BENCHMARK_RELPATH",
    "DECISION_CONTRACT_FILENAME",
    "DECISION_CONTRACT_SCHEMA",
    "DECISION_QOIS",
    "DECISION_REPORT_RELPATH",
    "DECISION_REPORT_SCHEMA",
    "DECISION_SCOPE",
    "MAX_DECISION_CANDIDATES",
    "MAX_DECISION_REQUIREMENTS",
    "CandidateSpec",
    "DecisionBudget",
    "DecisionContract",
    "DecisionContractError",
    "DecisionObjective",
    "DecisionQoiSpec",
    "DecisionRequirement",
    "DecisionStatus",
    "EvidenceSource",
    "FidelityEstimate",
    "FidelityTier",
    "HighFidelityResult",
    "ObjectiveSense",
    "QoiInterval",
    "StatusJudgment",
    "UnresolvedAlternative",
    "check_candidate_feasibility",
    "judge_decision_status",
    "number_decision_requirement_ids",
    "verify_decision_report",
]
