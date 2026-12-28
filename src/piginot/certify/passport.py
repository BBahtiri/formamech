"""Unified ASME V&V 10 / V&V 40 / EU AI Act JSON-LD Credibility Passport (W0.2).

Consolidates FormaMech's verification evidence into a single, self-contained,
RFC 8785 canonical JSON-LD document embedded inside every ``.fmb`` v2.0 bundle
at ``passport.jsonld``:

* **ASME V&V 40 / VVUQ 40.1:2026 Risk Matrix:** Explicit Context of Use (COU),
  ``ModelInfluence`` x ``DecisionConsequence`` -> ``ModelRiskTier``.
* **Orthogonal Epistemic Posture:** Preserves the byte-frozen numerical ceiling
  (:class:`~piginot.verification.status.ClaimLevel` <= ``HOLDOUT_VERIFIED``),
  per-inference :class:`~piginot.certify.receipt.VerificationTier`, and
  :class:`~piginot.validation.contracts.ExperimentalValidationTier`.
* **Anti-Overclaim Guardrails:** Enforces ``regulatory_certification_claimed = False``
  and refuses any attempt to claim physical experimental validation on synthetic
  or simulation-only datasets.
* **Self-Contained Human & Browser Audit:** Renders clean Markdown dossiers and
  zero-dependency interactive HTML Credibility Cards with live browser-side
  ``SubtleCrypto`` SHA-256 verification and a 1-byte tamper simulator.

Package isolation: Python stdlib + :mod:`piginot.contracts` + zero-dependency
epistemic enums only (safe for base ``formamech`` and ``[verify-lite]``).
"""

from __future__ import annotations

import hashlib
import html
import json
import math
from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import UTC, datetime
from enum import StrEnum
from pathlib import Path
from typing import Any, Final

from piginot.certify.credibility_table import IN_WORDS, Status, table_errors
from piginot.certify.receipt import VerificationTier
from piginot.contracts.canonical import canonical_json_bytes, strict_json_loads
from piginot.contracts.jsonld import FORMAMECH_LD_DOMAIN
from piginot.contracts.state_machine import ALLOWED_CLAIM_LEVELS
from piginot.validation.contracts import ExperimentalValidationTier

CREDIBILITY_PASSPORT_SCHEMA: Final = "formamech.credibility-passport-v1"
CREDIBILITY_PASSPORT_JSONLD_CONTEXT: Final = (
    f"{FORMAMECH_LD_DOMAIN}credibility-passport/v1"
)
CREDIBILITY_PASSPORT_TYPE: Final = "FormaMechCredibilityPassport"
NON_REGULATORY_DISCLAIMER: Final = (
    "FormaMech Credibility Passports provide auditable, standards-aligned "
    "verification and validation evidence only and never constitute regulatory "
    "certification or authority sign-off (FDA, EASA, FAA, ISO 26262)."
)


class ModelInfluence(StrEnum):
    """ASME V&V 40 model influence on the engineering/clinical decision."""

    LOW = "LOW"
    MEDIUM = "MEDIUM"
    HIGH = "HIGH"


class DecisionConsequence(StrEnum):
    """ASME V&V 40 severity of an erroneous decision."""

    LOW = "LOW"
    MEDIUM = "MEDIUM"
    HIGH = "HIGH"


class ModelRiskTier(StrEnum):
    """Derived ASME V&V 40 / VVUQ 40.1:2026 model risk tier."""

    LOW = "LOW"
    MEDIUM = "MEDIUM"
    HIGH = "HIGH"


_RISK_MATRIX: Final[dict[tuple[ModelInfluence, DecisionConsequence], ModelRiskTier]] = {
    (ModelInfluence.LOW, DecisionConsequence.LOW): ModelRiskTier.LOW,
    (ModelInfluence.LOW, DecisionConsequence.MEDIUM): ModelRiskTier.LOW,
    (ModelInfluence.LOW, DecisionConsequence.HIGH): ModelRiskTier.MEDIUM,
    (ModelInfluence.MEDIUM, DecisionConsequence.LOW): ModelRiskTier.LOW,
    (ModelInfluence.MEDIUM, DecisionConsequence.MEDIUM): ModelRiskTier.MEDIUM,
    (ModelInfluence.MEDIUM, DecisionConsequence.HIGH): ModelRiskTier.HIGH,
    (ModelInfluence.HIGH, DecisionConsequence.LOW): ModelRiskTier.MEDIUM,
    (ModelInfluence.HIGH, DecisionConsequence.MEDIUM): ModelRiskTier.HIGH,
    (ModelInfluence.HIGH, DecisionConsequence.HIGH): ModelRiskTier.HIGH,
}


def compute_model_risk_tier(
    influence: ModelInfluence | str, consequence: DecisionConsequence | str
) -> ModelRiskTier:
    """Evaluate the canonical ASME V&V 40 3x3 risk matrix."""
    return _RISK_MATRIX[(ModelInfluence(influence), DecisionConsequence(consequence))]


def _require_nonempty(value: str, label: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{label} must be non-empty text")
    return value


def _require_finite(value: float, label: str, *, nonnegative: bool = False) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{label} must be numeric")
    fval = float(value)
    if not math.isfinite(fval):
        raise ValueError(f"{label} must be finite")
    if nonnegative and fval < 0.0:
        raise ValueError(f"{label} must be nonnegative")
    return fval


@dataclass(frozen=True, slots=True)
class ContextOfUseSpec:
    """Explicit ASME V&V 40 Context of Use (COU) and risk classification."""

    intended_use: str
    question_of_interest: str
    operational_envelope: str
    model_influence: ModelInfluence = ModelInfluence.MEDIUM
    decision_consequence: DecisionConsequence = DecisionConsequence.MEDIUM

    def __post_init__(self) -> None:
        _require_nonempty(self.intended_use, "intended_use")
        _require_nonempty(self.question_of_interest, "question_of_interest")
        _require_nonempty(self.operational_envelope, "operational_envelope")
        object.__setattr__(
            self, "model_influence", ModelInfluence(self.model_influence)
        )
        object.__setattr__(
            self, "decision_consequence", DecisionConsequence(self.decision_consequence)
        )

    @property
    def risk_tier(self) -> ModelRiskTier:
        return compute_model_risk_tier(self.model_influence, self.decision_consequence)

    def document(self) -> dict[str, Any]:
        return {
            "intended_use": self.intended_use,
            "question_of_interest": self.question_of_interest,
            "operational_envelope": self.operational_envelope,
            "model_influence": self.model_influence.value,
            "decision_consequence": self.decision_consequence.value,
            "risk_tier": self.risk_tier.value,
        }


@dataclass(frozen=True, slots=True)
class AsmeVv10Evidence:
    """Orthogonal ASME V&V 10 physical validation budget record."""

    dataset_name: str
    dataset_source: str
    dataset_license_tier: str
    unit: str
    u_num: float
    u_input: float
    u_exp: float
    comparison_error_e: float
    blind_holdout_count: int
    is_synthetic_only: bool
    passed: bool

    def __post_init__(self) -> None:
        _require_nonempty(self.dataset_name, "dataset_name")
        _require_nonempty(self.dataset_source, "dataset_source")
        _require_nonempty(self.dataset_license_tier, "dataset_license_tier")
        _require_nonempty(self.unit, "unit")
        _require_finite(self.u_num, "u_num", nonnegative=True)
        _require_finite(self.u_input, "u_input", nonnegative=True)
        _require_finite(self.u_exp, "u_exp", nonnegative=True)
        _require_finite(self.comparison_error_e, "comparison_error_e", nonnegative=True)
        if type(self.blind_holdout_count) is not int or self.blind_holdout_count < 0:
            raise ValueError("blind_holdout_count must be an integer >= 0")

    @property
    def u_val(self) -> float:
        return math.hypot(self.u_num, self.u_input, self.u_exp)

    def document(self) -> dict[str, Any]:
        return {
            "dataset_name": self.dataset_name,
            "dataset_source": self.dataset_source,
            "dataset_license_tier": self.dataset_license_tier,
            "unit": self.unit,
            "u_num": float(self.u_num),
            "u_input": float(self.u_input),
            "u_exp": float(self.u_exp),
            "u_val": float(self.u_val),
            "comparison_error_e": float(self.comparison_error_e),
            "blind_holdout_count": self.blind_holdout_count,
            "is_synthetic_only": self.is_synthetic_only,
            "passed": self.passed,
        }


@dataclass(frozen=True, slots=True)
class ConformalEvidence:
    """Distribution-free conformal uncertainty summary (PI-CP / NFCP / Split-CP)."""

    method: str
    alpha: float
    empirical_coverage: float
    mean_interval_width: float
    unit: str
    simultaneous_field_coverage: bool = False
    ood_refusal_rate: float | None = None
    beta_binomial_passed: bool = True

    def __post_init__(self) -> None:
        _require_nonempty(self.method, "method")
        _require_nonempty(self.unit, "unit")
        a = _require_finite(self.alpha, "alpha")
        if not (0.0 < a < 1.0):
            raise ValueError("alpha must lie strictly in (0, 1)")
        cov = _require_finite(self.empirical_coverage, "empirical_coverage")
        if not (0.0 <= cov <= 1.0):
            raise ValueError("empirical_coverage must lie in [0, 1]")
        _require_finite(
            self.mean_interval_width, "mean_interval_width", nonnegative=True
        )
        if self.ood_refusal_rate is not None:
            r = _require_finite(self.ood_refusal_rate, "ood_refusal_rate")
            if not (0.0 <= r <= 1.0):
                raise ValueError("ood_refusal_rate must lie in [0, 1]")

    def document(self) -> dict[str, Any]:
        return {
            "method": self.method,
            "alpha": float(self.alpha),
            "target_coverage": float(1.0 - self.alpha),
            "empirical_coverage": float(self.empirical_coverage),
            "mean_interval_width": float(self.mean_interval_width),
            "unit": self.unit,
            "simultaneous_field_coverage": self.simultaneous_field_coverage,
            "ood_refusal_rate": (
                None if self.ood_refusal_rate is None else float(self.ood_refusal_rate)
            ),
            "beta_binomial_passed": self.beta_binomial_passed,
        }


@dataclass(frozen=True, slots=True)
class DeterministicCreEvidence:
    """Tier 1.25 deterministic Prager-Synge / CRE ball-arithmetic bound summary."""

    bound_regime: str
    arithmetic_mode: str
    qoi_name: str
    unit: str
    hypercircle_eta_upper: float
    qoi_lower: float
    qoi_upper: float
    passed_tolerance: bool
    kantorovich_h_upper: float | None = None

    def __post_init__(self) -> None:
        _require_nonempty(self.bound_regime, "bound_regime")
        _require_nonempty(self.arithmetic_mode, "arithmetic_mode")
        _require_nonempty(self.qoi_name, "qoi_name")
        _require_nonempty(self.unit, "unit")
        _require_finite(
            self.hypercircle_eta_upper, "hypercircle_eta_upper", nonnegative=True
        )
        lo = _require_finite(self.qoi_lower, "qoi_lower")
        hi = _require_finite(self.qoi_upper, "qoi_upper")
        if lo > hi:
            raise ValueError("qoi_lower must be <= qoi_upper")
        if self.kantorovich_h_upper is not None:
            _require_finite(
                self.kantorovich_h_upper, "kantorovich_h_upper", nonnegative=True
            )

    def document(self) -> dict[str, Any]:
        return {
            "bound_regime": self.bound_regime,
            "arithmetic_mode": self.arithmetic_mode,
            "qoi_name": self.qoi_name,
            "unit": self.unit,
            "hypercircle_eta_upper": float(self.hypercircle_eta_upper),
            "qoi_lower": float(self.qoi_lower),
            "qoi_upper": float(self.qoi_upper),
            "passed_tolerance": self.passed_tolerance,
            "kantorovich_h_upper": (
                None
                if self.kantorovich_h_upper is None
                else float(self.kantorovich_h_upper)
            ),
        }


@dataclass(frozen=True, slots=True)
class CredibilityPassport:
    """Canonical RFC 8785 JSON-LD Credibility Passport for a FormaMech artifact."""

    passport_id: str
    artifact_name: str
    artifact_version: str
    context_of_use: ContextOfUseSpec
    numerical_claim_level: str
    verification_tier: VerificationTier
    experimental_validation_tier: ExperimentalValidationTier
    limitations: tuple[str, ...]
    provenance_digests: Mapping[str, str] = field(default_factory=dict)
    asme_vv10: AsmeVv10Evidence | None = None
    conformal: ConformalEvidence | None = None
    deterministic_cre: DeterministicCreEvidence | None = None
    compliance_standards: tuple[str, ...] = (
        "ASME-VV10",
        "ASME-VV40",
        "ASME-VVUQ-40.1:2026",
        "EU-2024-1689-Annex-IV",
        "draft-SAE-ARP6983-ED324-non-certified-alignment",
    )
    created_utc: str = field(
        default_factory=lambda: datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
    )
    metadata: Mapping[str, str] = field(default_factory=dict)

    def __post_init__(self) -> None:
        _require_nonempty(self.passport_id, "passport_id")
        _require_nonempty(self.artifact_name, "artifact_name")
        _require_nonempty(self.artifact_version, "artifact_version")
        _require_nonempty(self.created_utc, "created_utc")
        if self.numerical_claim_level not in ALLOWED_CLAIM_LEVELS:
            raise ValueError(
                f"illegal numerical_claim_level {self.numerical_claim_level!r}; "
                f"allowed: {sorted(ALLOWED_CLAIM_LEVELS)}"
            )
        object.__setattr__(
            self, "verification_tier", VerificationTier(self.verification_tier)
        )
        object.__setattr__(
            self,
            "experimental_validation_tier",
            ExperimentalValidationTier(self.experimental_validation_tier),
        )
        if not self.limitations or any(
            not isinstance(item, str) or not item.strip() for item in self.limitations
        ):
            raise ValueError(
                "limitations must contain at least one non-empty statement"
            )

        # Hard ASME V&V 10 epistemic guardrail against synthetic overclaiming
        if (
            self.experimental_validation_tier
            is not ExperimentalValidationTier.UNVALIDATED
        ):
            if self.asme_vv10 is None:
                raise ValueError(
                    "non-UNVALIDATED experimental_validation_tier requires attached asme_vv10 evidence"
                )
            if self.asme_vv10.is_synthetic_only:
                raise ValueError(
                    "synthetic or simulation-only evidence cannot earn experimental validation "
                    "(must remain ExperimentalValidationTier.UNVALIDATED)"
                )
            if (
                self.experimental_validation_tier
                is ExperimentalValidationTier.HOLDOUT_EXPERIMENTALLY_VALIDATED
                and (
                    self.asme_vv10.blind_holdout_count < 1 or not self.asme_vv10.passed
                )
            ):
                raise ValueError(
                    "HOLDOUT_EXPERIMENTALLY_VALIDATED requires >= 1 blind physical holdout "
                    "and asme_vv10.passed == True"
                )

    def unsigned_document(self) -> dict[str, Any]:
        return {
            "@context": CREDIBILITY_PASSPORT_JSONLD_CONTEXT,
            "@type": CREDIBILITY_PASSPORT_TYPE,
            "schema": CREDIBILITY_PASSPORT_SCHEMA,
            "passport_id": self.passport_id,
            "artifact_name": self.artifact_name,
            "artifact_version": self.artifact_version,
            "created_utc": self.created_utc,
            "regulatory_certification_claimed": False,
            "non_regulatory_disclaimer": NON_REGULATORY_DISCLAIMER,
            "context_of_use": self.context_of_use.document(),
            "epistemic_posture": {
                "numerical_claim_level": self.numerical_claim_level,
                "verification_tier": self.verification_tier.value,
                "experimental_validation_tier": self.experimental_validation_tier.value,
                "numerical_and_experimental_orthogonal": True,
            },
            "evidence": {
                "asme_vv10": None
                if self.asme_vv10 is None
                else self.asme_vv10.document(),
                "conformal": None
                if self.conformal is None
                else self.conformal.document(),
                "deterministic_cre": (
                    None
                    if self.deterministic_cre is None
                    else self.deterministic_cre.document()
                ),
            },
            "provenance_digests": {
                str(k): str(v) for k, v in sorted(self.provenance_digests.items())
            },
            "compliance_standards": list(self.compliance_standards),
            "limitations": list(self.limitations),
            "metadata": {str(k): str(v) for k, v in sorted(self.metadata.items())},
        }

    @property
    def passport_sha256(self) -> str:
        return hashlib.sha256(
            canonical_json_bytes(self.unsigned_document())
        ).hexdigest()

    def document(self) -> dict[str, Any]:
        doc = self.unsigned_document()
        doc["passport_sha256"] = self.passport_sha256
        return doc

    def canonical_bytes(self) -> bytes:
        return canonical_json_bytes(self.document())


def with_credibility_table(
    document: Mapping[str, Any], table: Mapping[str, Any]
) -> dict[str, Any]:
    """The same passport with the evidence by factor of ASME V&V 40, and its new digest.

    A passport without the table has no key for it, so earlier passports keep theirs.
    """
    unsigned = {k: v for k, v in document.items() if k != "passport_sha256"}
    unsigned["credibility_table"] = dict(table)
    digest = hashlib.sha256(canonical_json_bytes(unsigned)).hexdigest()
    return {**unsigned, "passport_sha256": digest}


def verify_credibility_passport_document(
    document: Mapping[str, Any],
) -> tuple[bool, tuple[str, ...]]:
    """Verify RFC 8785 digest, epistemic invariants, and risk consistency fail-closed."""
    errors: list[str] = []
    if document.get("schema") != CREDIBILITY_PASSPORT_SCHEMA:
        errors.append(f"unexpected passport schema {document.get('schema')!r}")
    if document.get("@context") != CREDIBILITY_PASSPORT_JSONLD_CONTEXT:
        errors.append("missing or unexpected JSON-LD @context")
    if document.get("@type") != CREDIBILITY_PASSPORT_TYPE:
        errors.append("missing or unexpected JSON-LD @type")
    if document.get("regulatory_certification_claimed") is not False:
        errors.append(
            "regulatory_certification_claimed must be strictly False (epistemic ceiling)"
        )

    recorded_sha = document.get("passport_sha256")
    if not isinstance(recorded_sha, str) or len(recorded_sha) != 64:
        errors.append("missing or malformed 64-hex passport_sha256")
    else:
        unsigned = {k: v for k, v in document.items() if k != "passport_sha256"}
        computed_sha = hashlib.sha256(canonical_json_bytes(unsigned)).hexdigest()
        if computed_sha != recorded_sha:
            errors.append(
                f"passport_sha256 mismatch (tampered): expected {computed_sha}, got {recorded_sha}"
            )

    cou = document.get("context_of_use")
    if not isinstance(cou, Mapping):
        errors.append("missing context_of_use object")
    else:
        try:
            expected_risk = compute_model_risk_tier(
                str(cou.get("model_influence", "")),
                str(cou.get("decision_consequence", "")),
            )
            if cou.get("risk_tier") != expected_risk.value:
                errors.append(
                    f"ASME V&V 40 risk_tier mismatch: expected {expected_risk.value}, "
                    f"got {cou.get('risk_tier')!r}"
                )
        except Exception as exc:  # noqa: BLE001
            errors.append(f"invalid context_of_use risk classification: {exc}")

    posture = document.get("epistemic_posture")
    evidence = document.get("evidence")
    if "credibility_table" in document:
        table = document["credibility_table"]
        tier = (
            posture.get("experimental_validation_tier")
            if isinstance(posture, Mapping)
            else None
        )
        errors.extend(
            table_errors(
                table if isinstance(table, Mapping) else {},
                tested=tier
                == ExperimentalValidationTier.HOLDOUT_EXPERIMENTALLY_VALIDATED,
            )
        )
    if not isinstance(posture, Mapping):
        errors.append("missing epistemic_posture object")
    else:
        claim = posture.get("numerical_claim_level")
        if claim not in ALLOWED_CLAIM_LEVELS:
            errors.append(f"illegal numerical_claim_level {claim!r}")
        try:
            VerificationTier(str(posture.get("verification_tier", "")))
        except ValueError:
            errors.append(
                f"illegal verification_tier {posture.get('verification_tier')!r}"
            )
        try:
            exp_tier = ExperimentalValidationTier(
                str(posture.get("experimental_validation_tier", ""))
            )
        except ValueError:
            errors.append(
                f"illegal experimental_validation_tier {posture.get('experimental_validation_tier')!r}"
            )
            exp_tier = None

        vv10 = evidence.get("asme_vv10") if isinstance(evidence, Mapping) else None
        if (
            exp_tier is not None
            and exp_tier is not ExperimentalValidationTier.UNVALIDATED
        ):
            if not isinstance(vv10, Mapping):
                errors.append(
                    "non-UNVALIDATED experimental tier without asme_vv10 evidence"
                )
            else:
                if vv10.get("is_synthetic_only") is not False:
                    errors.append(
                        "synthetic-only dataset illegally escalated above UNVALIDATED"
                    )
                if (
                    exp_tier
                    is ExperimentalValidationTier.HOLDOUT_EXPERIMENTALLY_VALIDATED
                ):
                    if int(vv10.get("blind_holdout_count", 0)) < 1 or not bool(
                        vv10.get("passed", False)
                    ):
                        errors.append(
                            "HOLDOUT_EXPERIMENTALLY_VALIDATED requires passed blind physical holdouts"
                        )
        if isinstance(vv10, Mapping):
            try:
                expected_u_val = math.hypot(
                    float(vv10["u_num"]),
                    float(vv10["u_input"]),
                    float(vv10["u_exp"]),
                )
                recorded_u_val = float(vv10["u_val"])
                if not math.isclose(
                    expected_u_val, recorded_u_val, rel_tol=1.0e-9, abs_tol=1.0e-12
                ):
                    errors.append(
                        f"ASME V&V 10 u_val inconsistent with sqrt(u_num^2+u_input^2+u_exp^2): "
                        f"expected {expected_u_val}, got {recorded_u_val}"
                    )
            except Exception as exc:  # noqa: BLE001
                errors.append(f"malformed asme_vv10 uncertainty budget: {exc}")

    limitations = document.get("limitations")
    if not isinstance(limitations, list) or not limitations:
        errors.append("passport must include non-empty limitations list")

    return (not errors, tuple(errors))


def load_passport_from_path(path: Path | str) -> dict[str, Any]:
    """Load a Credibility Passport JSON-LD from a file OR from inside an ``.fmb`` bundle."""
    target = Path(path)
    if target.is_file() and target.suffix.lower() in (".json", ".jsonld"):
        parsed = strict_json_loads(target.read_bytes())
        if not isinstance(parsed, dict):
            raise ValueError("Credibility Passport JSON must be an object")
        return dict(parsed)

    from piginot.bundle.compat import verify_any_bundle
    from piginot.bundle.fmb_v2 import FMB_PASSPORT_PATH

    _, contents = verify_any_bundle(target)
    if FMB_PASSPORT_PATH not in contents:
        raise FileNotFoundError(f"bundle {target} does not contain {FMB_PASSPORT_PATH}")
    parsed = strict_json_loads(contents[FMB_PASSPORT_PATH])
    if not isinstance(parsed, dict):
        raise ValueError("embedded passport.jsonld must be a JSON object")
    return dict(parsed)


def render_passport_markdown(document: Mapping[str, Any]) -> str:
    """Render a human-auditable ASME V&V 10/40 Markdown Credibility Dossier."""
    ok, errors = verify_credibility_passport_document(document)
    posture = document.get("epistemic_posture", {})
    cou = document.get("context_of_use", {})
    evidence = document.get("evidence", {})
    vv10 = evidence.get("asme_vv10") if isinstance(evidence, Mapping) else None
    conf = evidence.get("conformal") if isinstance(evidence, Mapping) else None
    cre = evidence.get("deterministic_cre") if isinstance(evidence, Mapping) else None

    lines = [
        f"# FormaMech Credibility Passport — `{document.get('artifact_name', 'unknown')}`",
        "",
        f"- **Verification Status:** `{'PASS' if ok else 'FAIL (TAMPERED / INVALID)'}`",
        f"- **Passport ID:** `{document.get('passport_id', '')}`",
        f"- **Artifact Version:** `{document.get('artifact_version', '')}`",
        f"- **Passport SHA-256 (RFC 8785):** `{document.get('passport_sha256', '')}`",
        f"- **ASME V&V 40 Risk Tier:** `{cou.get('risk_tier', 'UNKNOWN')}` "
        f"(Influence `{cou.get('model_influence', '?')}` x Consequence `{cou.get('decision_consequence', '?')}`)",
        f"- **Numerical Claim Level:** `{posture.get('numerical_claim_level', 'NOT_VERIFIED')}`",
        f"- **Verification Tier:** `{posture.get('verification_tier', 'UNKNOWN')}`",
        f"- **Experimental Validation Tier (ASME V&V 10):** `{posture.get('experimental_validation_tier', 'UNVALIDATED')}`",
        f"- **Regulatory Certification Claimed:** `{document.get('regulatory_certification_claimed')}`",
        "",
        "## Context of Use",
        f"- **Intended Use:** {cou.get('intended_use', '')}",
        f"- **Question of Interest:** {cou.get('question_of_interest', '')}",
        f"- **Operational Envelope:** {cou.get('operational_envelope', '')}",
        "",
    ]
    if errors:
        lines.append("## Verification Failures")
        lines.extend(f"- {err}" for err in errors)
        lines.append("")
    if isinstance(vv10, Mapping):
        lines.extend(
            [
                "## ASME V&V 10 Physical Validation Budget",
                f"- **Dataset:** {vv10.get('dataset_name')} ({vv10.get('dataset_license_tier')})",
                f"- **Source:** {vv10.get('dataset_source')}",
                f"- **Blind Physical Holdouts:** `{vv10.get('blind_holdout_count')}` (Synthetic-Only: `{vv10.get('is_synthetic_only')}`)",
                f"- **Comparison Error `E`:** `{vv10.get('comparison_error_e'):.4g} {vv10.get('unit')}` vs. `u_val = {vv10.get('u_val'):.4g} {vv10.get('unit')}` (`PASS={vv10.get('passed')}`)",
                "",
            ]
        )
    if isinstance(conf, Mapping):
        lines.extend(
            [
                "## Conformal Uncertainty Quantification",
                f"- **Method:** `{conf.get('method')}` (Simultaneous Field Coverage: `{conf.get('simultaneous_field_coverage')}`)",
                f"- **Coverage:** `{100.0 * float(conf.get('empirical_coverage', 0.0)):.2f}%` vs. target `{100.0 * float(conf.get('target_coverage', 0.0)):.1f}%`",
                f"- **Mean Interval Width:** `{conf.get('mean_interval_width'):.4g} {conf.get('unit')}`",
                "",
            ]
        )
    if isinstance(cre, Mapping):
        lines.extend(
            [
                "## Tier 1.25 Deterministic Prager-Synge CRE Certificate",
                f"- **Bound Regime:** `{cre.get('bound_regime')}` ({cre.get('arithmetic_mode')})",
                f"- **QoI Enclosure (`{cre.get('qoi_name')}`):** `[{cre.get('qoi_lower'):.5g}, {cre.get('qoi_upper'):.5g}] {cre.get('unit')}` (eta_PS <= `{cre.get('hypercircle_eta_upper'):.4g}`)",
                "",
            ]
        )
    table = document.get("credibility_table")
    if ok and isinstance(table, Mapping):
        # What does not verify is not shown as evidence; the failures above say why.
        lines.extend(_table_markdown(table))
    lines.append("## Explicit Limitations")
    for lim in document.get("limitations", ()):
        lines.append(f"- {lim}")
    lines.append("")
    lines.append(
        f"> {document.get('non_regulatory_disclaimer', NON_REGULATORY_DISCLAIMER)}"
    )
    return "\n".join(lines) + "\n"


def _in_script(text: str) -> str:
    """``text`` as a JavaScript string that cannot end the script element it is in."""
    return json.dumps(text).replace("<", "\\u003c")


def _in_words(code: object) -> str:
    return str(code).lower().replace("_", " ")


def _table_markdown(table: Mapping[str, Any]) -> list[str]:
    def cell(text: object) -> str:
        return str(text).replace("|", "\\|").replace("\n", " ")

    claims = table["claims"]
    names = [f"Statement {i}" for i in range(1, len(claims) + 1)]
    lines = [f"## Credibility Factors ({table['standard']})", "", table["reading"], ""]
    lines.extend(
        f"- **{name}:** {c['text']} Result: {_in_words(c['result'])}."
        for name, c in zip(names, claims, strict=True)
    )
    lines.extend(
        [
            "",
            f"| Factor | {' | '.join(names)} | Evidence | Next |",
            f"|{'---|' * (len(claims) + 3)}",
        ]
    )
    for row in table["factors"]:
        said = [IN_WORDS[Status(row["status"][c["id"]])] for c in claims]
        found = " ".join(e["text"] for e in row["evidence"])
        then = row["next"]["text"] if row["next"] else ""
        lines.append(f"| {' | '.join(map(cell, (row['name'], *said, found, then)))} |")
    return [*lines, "", table["scope"], ""]


def _table_html(table: Mapping[str, Any]) -> str:
    esc = html.escape
    claims = table["claims"]
    numbered = "".join(
        f"<li>{esc(str(c['text']))} Result: {esc(_in_words(c['result']))}.</li>"
        for c in claims
    )
    heads = "".join(
        f'<th scope="col">Statement {i}</th>' for i in range(1, len(claims) + 1)
    )
    rows = []
    for row in table["factors"]:
        cells = "".join(
            f'<td class="s-{Status(row["status"][c["id"]]).value.lower()}">'
            f"{esc(IN_WORDS[Status(row['status'][c['id']])])}</td>"
            for c in claims
        )
        found = "".join(f"<p>{esc(str(e['text']))}</p>" for e in row["evidence"])
        then = (
            f'<p class="next">Next: {esc(str(row["next"]["text"]))}</p>'
            if row["next"]
            else ""
        )
        rows.append(
            f'<tr><th scope="row">{esc(str(row["name"]))}<small>{esc(str(row["asks"]))}'
            f"</small></th>{cells}<td>{found}{then}</td></tr>"
        )
    return f"""<div class="card wide">
    <h3>Credibility factors, {esc(str(table["standard"]))}</h3>
    <p>{esc(str(table["reading"]))}</p>
    <ol>{numbered}</ol>
    <table><thead><tr><th scope="col">Factor</th>{heads}<th scope="col">Evidence</th></tr></thead>
    <tbody>{"".join(rows)}</tbody></table>
    <p class="footer">{esc(str(table["scope"]))}</p>
  </div>"""


def render_passport_html(
    document: Mapping[str, Any], *, include_tamper_simulator: bool = True
) -> str:
    """Render a zero-dependency interactive dark-mode HTML Credibility Passport Card.

    Includes an embedded browser-side ``SubtleCrypto`` SHA-256 verifier and an
    optional 1-byte tamper simulator button so end users can inspect and test
    proof-carrying verification offline in under 30 seconds.
    """
    ok, errors = verify_credibility_passport_document(document)
    posture = document.get("epistemic_posture", {})
    cou = document.get("context_of_use", {})
    evidence = document.get("evidence", {})
    vv10 = evidence.get("asme_vv10") if isinstance(evidence, Mapping) else None
    conf = evidence.get("conformal") if isinstance(evidence, Mapping) else None
    cre = evidence.get("deterministic_cre") if isinstance(evidence, Mapping) else None

    unsigned = {k: v for k, v in document.items() if k != "passport_sha256"}
    canonical_unsigned_str = canonical_json_bytes(unsigned).decode("utf-8")
    recorded_sha = str(document.get("passport_sha256", ""))
    esc = html.escape

    status_color = "#10b981" if ok else "#ef4444"
    status_label = (
        "VERIFIED · INTEGRITY INTACT" if ok else "REFUSED · INVALID OR TAMPERED"
    )
    exp_tier = str(posture.get("experimental_validation_tier", "UNVALIDATED"))
    exp_color = (
        "#10b981" if exp_tier == "HOLDOUT_EXPERIMENTALLY_VALIDATED" else "#f59e0b"
    )

    evidence_cards: list[str] = []
    if isinstance(vv10, Mapping):
        evidence_cards.append(
            f"""<div class="card"><h3>ASME V&amp;V 10 Physical Validation</h3>
            <p class="kv"><span>Dataset</span><strong>{esc(str(vv10.get("dataset_name")))}</strong></p>
            <p class="kv"><span>License Tier</span><code>{esc(str(vv10.get("dataset_license_tier")))}</code></p>
            <p class="kv"><span>Blind Physical Holdouts</span><strong>{esc(str(vv10.get("blind_holdout_count")))}</strong></p>
            <p class="kv"><span>Comparison Error E</span><strong>{float(vv10.get("comparison_error_e", 0.0)):.4g} {esc(str(vv10.get("unit")))}</strong></p>
            <p class="kv"><span>Budget u_val (2*u_val)</span><strong>{float(vv10.get("u_val", 0.0)):.4g} ({2.0 * float(vv10.get("u_val", 0.0)):.4g}) {esc(str(vv10.get("unit")))}</strong></p>
            </div>"""
        )
    if isinstance(conf, Mapping):
        evidence_cards.append(
            f"""<div class="card"><h3>Conformal Uncertainty</h3>
            <p class="kv"><span>Method</span><code>{esc(str(conf.get("method")))}</code></p>
            <p class="kv"><span>Empirical vs Target</span><strong>{100.0 * float(conf.get("empirical_coverage", 0.0)):.2f}% / {100.0 * float(conf.get("target_coverage", 0.0)):.1f}%</strong></p>
            <p class="kv"><span>Mean Width</span><strong>{float(conf.get("mean_interval_width", 0.0)):.4g} {esc(str(conf.get("unit")))}</strong></p>
            <p class="kv"><span>Simultaneous Field</span><code>{esc(str(conf.get("simultaneous_field_coverage")))}</code></p>
            </div>"""
        )
    if isinstance(cre, Mapping):
        evidence_cards.append(
            f"""<div class="card"><h3>Tier 1.25 Prager-Synge CRE</h3>
            <p class="kv"><span>Bound Regime</span><code>{esc(str(cre.get("bound_regime")))}</code></p>
            <p class="kv"><span>Arithmetic</span><code>{esc(str(cre.get("arithmetic_mode")))}</code></p>
            <p class="kv"><span>QoI Enclosure</span><strong>[{float(cre.get("qoi_lower", 0.0)):.5g}, {float(cre.get("qoi_upper", 0.0)):.5g}] {esc(str(cre.get("unit")))}</strong></p>
            <p class="kv"><span>Hypercircle Radius</span><strong>&lt;= {float(cre.get("hypercircle_eta_upper", 0.0)):.4g}</strong></p>
            </div>"""
        )

    tamper_controls = ""
    if include_tamper_simulator:
        tamper_controls = """
        <div class="controls">
          <button id="btn-verify" onclick="runVerify(false)">Re-Verify SHA-256 in Browser</button>
          <button id="btn-tamper" class="danger" onclick="runVerify(true)">Simulate 1-Byte Tamper (Fail-Closed)</button>
          <span id="live-status" class="pill">Ready for browser SubtleCrypto verification</span>
        </div>"""

    table = document.get("credibility_table")
    # What does not verify is not shown as evidence; the errors above say why.
    table_card = _table_html(table) if ok and isinstance(table, Mapping) else ""

    lim_items = "".join(
        f"<li>{esc(str(item))}</li>" for item in document.get("limitations", ())
    )
    err_block = ""
    if errors:
        err_li = "".join(f"<li>{esc(e)}</li>" for e in errors)
        err_block = (
            f'<div class="card err"><h3>Verification Errors</h3><ul>{err_li}</ul></div>'
        )

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>FormaMech Credibility Passport — {esc(str(document.get("artifact_name", "")))}</title>
<style>
  :root {{ --bg:#0b1020; --panel:#121a30; --border:#243152; --text:#e5ecf6; --muted:#93a4c4; --accent:#38bdf8; }}
  body {{ margin:0; font-family:Inter,system-ui,-apple-system,sans-serif; background:var(--bg); color:var(--text); padding:24px; line-height:1.5; }}
  .wrap {{ max-width:980px; margin:0 auto; }}
  .hero {{ background:linear-gradient(135deg,#131d38,#0f172a); border:1px solid var(--border); border-radius:14px; padding:22px 26px; margin-bottom:18px; }}
  .badge {{ display:inline-block; padding:4px 12px; border-radius:999px; font-weight:700; font-size:12px; letter-spacing:0.04em; background:{status_color}22; color:{status_color}; border:1px solid {status_color}; }}
  .grid {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(270px,1fr)); gap:14px; margin-bottom:16px; }}
  .card {{ background:var(--panel); border:1px solid var(--border); border-radius:12px; padding:16px 18px; }}
  .card.err {{ border-color:#ef4444; background:#2b1218; }}
  h1 {{ margin:10px 0 6px; font-size:24px; }}
  h3 {{ margin:0 0 10px; font-size:14px; text-transform:uppercase; letter-spacing:0.06em; color:var(--accent); }}
  .kv {{ display:flex; justify-content:space-between; gap:12px; margin:6px 0; font-size:13px; border-bottom:1px solid #1e2944; padding-bottom:4px; }}
  .kv span {{ color:var(--muted); }}
  code {{ font-family:ui-monospace,SFMono-Regular,Menlo,monospace; font-size:12px; color:#cbd5f5; word-break:break-all; }}
  .controls {{ display:flex; flex-wrap:wrap; align-items:center; gap:10px; margin:14px 0 18px; }}
  button {{ background:#1d4ed8; color:#fff; border:none; border-radius:8px; padding:9px 14px; font-weight:600; cursor:pointer; }}
  button.danger {{ background:#b91c1c; }}
  .pill {{ font-size:12px; color:var(--muted); padding:6px 10px; border-radius:8px; border:1px solid var(--border); background:#0f1629; }}
  .footer {{ font-size:12px; color:var(--muted); margin-top:16px; }}
  .wide {{ margin-bottom:16px; font-size:13px; overflow-x:auto; }}
  .wide table {{ width:100%; border-collapse:collapse; }}
  .wide th, .wide td {{ text-align:left; vertical-align:top; padding:8px 10px 8px 0; border-top:1px solid var(--border); }}
  .wide th small {{ display:block; font-weight:400; color:var(--muted); }}
  .wide td p {{ margin:0 0 6px; }}
  .wide .next {{ color:var(--muted); }}
  .s-shown {{ color:#10b981; }} .s-partly {{ color:#f59e0b; }} .s-against {{ color:#ef4444; }} .s-none {{ color:var(--muted); }}
</style>
</head>
<body>
<div class="wrap">
  <div class="hero">
    <span id="hero-badge" class="badge">{status_label}</span>
    <h1>{esc(str(document.get("artifact_name", "Unknown Artifact")))} <small style="color:var(--muted)">v{esc(str(document.get("artifact_version", "")))}</small></h1>
    <p style="margin:4px 0;color:var(--muted)">Passport ID: <code>{esc(str(document.get("passport_id", "")))}</code> · RFC 8785 SHA-256: <code>{esc(recorded_sha)}</code></p>
    {tamper_controls}
  </div>
  {err_block}
  <div class="grid">
    <div class="card">
      <h3>Orthogonal Epistemic Posture</h3>
      <p class="kv"><span>Numerical Claim Level</span><code>{esc(str(posture.get("numerical_claim_level")))}</code></p>
      <p class="kv"><span>Verification Tier</span><code>{esc(str(posture.get("verification_tier")))}</code></p>
      <p class="kv"><span>Experimental V&amp;V 10</span><strong style="color:{exp_color}">{esc(exp_tier)}</strong></p>
      <p class="kv"><span>Regulatory Certified</span><code>False (Evidence Only)</code></p>
    </div>
    <div class="card">
      <h3>ASME V&amp;V 40 Context of Use</h3>
      <p class="kv"><span>Risk Tier</span><strong>{esc(str(cou.get("risk_tier")))}</strong></p>
      <p class="kv"><span>Influence / Consequence</span><code>{esc(str(cou.get("model_influence")))} / {esc(str(cou.get("decision_consequence")))}</code></p>
      <p style="font-size:12px;color:var(--muted);margin:8px 0 0">{esc(str(cou.get("intended_use")))}</p>
    </div>
    {"".join(evidence_cards)}
  </div>
  {table_card}
  <div class="card">
    <h3>Explicit Limitations &amp; Trust Boundaries</h3>
    <ul style="margin:0;padding-left:18px;font-size:13px">{lim_items}</ul>
  </div>
  <p class="footer">{esc(str(document.get("non_regulatory_disclaimer", NON_REGULATORY_DISCLAIMER)))}</p>
</div>
<script>
const CANONICAL_UNSIGNED = {_in_script(canonical_unsigned_str)};
const RECORDED_SHA256 = {_in_script(recorded_sha)};
async function sha256Hex(text) {{
  const data = new TextEncoder().encode(text);
  const hash = await crypto.subtle.digest("SHA-256", data);
  return Array.from(new Uint8Array(hash)).map(b => b.toString(16).padStart(2, "0")).join("");
}}
async function runVerify(tamper) {{
  const payload = tamper ? CANONICAL_UNSIGNED.replace("false", "true") : CANONICAL_UNSIGNED;
  const computed = await sha256Hex(payload);
  const match = computed === RECORDED_SHA256;
  const badge = document.getElementById("hero-badge");
  const pill = document.getElementById("live-status");
  if (match) {{
    badge.textContent = "VERIFIED · BROWSER SHA-256 MATCH";
    badge.style.color = "#10b981";
    badge.style.borderColor = "#10b981";
    pill.textContent = "PASS: SubtleCrypto SHA-256 matched " + computed.slice(0, 16) + "...";
  }} else {{
    badge.textContent = "REFUSED · 1-BYTE TAMPER DETECTED";
    badge.style.color = "#ef4444";
    badge.style.borderColor = "#ef4444";
    pill.textContent = "FAIL-CLOSED: computed " + computed.slice(0, 16) + "... != recorded " + RECORDED_SHA256.slice(0, 16) + "...";
  }}
}}
</script>
</body>
</html>
"""


__all__ = (
    "CREDIBILITY_PASSPORT_JSONLD_CONTEXT",
    "CREDIBILITY_PASSPORT_SCHEMA",
    "CREDIBILITY_PASSPORT_TYPE",
    "NON_REGULATORY_DISCLAIMER",
    "AsmeVv10Evidence",
    "ConformalEvidence",
    "ContextOfUseSpec",
    "CredibilityPassport",
    "DecisionConsequence",
    "DeterministicCreEvidence",
    "ModelInfluence",
    "ModelRiskTier",
    "compute_model_risk_tier",
    "load_passport_from_path",
    "render_passport_html",
    "render_passport_markdown",
    "verify_credibility_passport_document",
    "with_credibility_table",
)
