"""Model-agnostic External Surrogate Qualification & 6-Layer Epistemic Dossiers.

Enables qualifying *any* PyTorch, NVIDIA PhysicsNeMo, Transolver, or NumPy
surrogate using FormaMech's Physics-Informed Conformal Prediction (PI-CP),
honest amortized break-even economics (``N*``), RFC 8785 SHA-256 provenance,
and an explicit 6-layer epistemic assurance contract aligned with ASME V&V 10,
draft SAE ARP6983 / EUROCAE ED-324, and emerging ASME VVUQ 70 workflows without
claiming regulatory certification.
"""

from __future__ import annotations

import hashlib
import json
import math
import platform
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Final

import numpy as np

from piginot import __version__
from piginot.bounds.picp import (
    FloatArray,
    PhysicsInformedConformalCalibrator,
    PicpCalibrationRecord,
    PicpEvaluationReport,
    PicpLambdaTrial,
    PicpMode,
)
from piginot.contracts.canonical import canonical_json_bytes, strict_json_loads
from piginot.qualify.manifest import (
    QualificationCheckResult,
    QualificationIntegrityError,
    QualificationVerdict,
)
from piginot.verification.amortization import (
    AmortizationSummary,
    amortized_break_even_queries,
)
from piginot.verification.status import CheckStatus, ClaimLevel

EXTERNAL_QUALIFICATION_SCHEMA: Final = "formamech.external-qualification-dossier-v1"
VVUQ70_NON_CERTIFICATION_STATEMENT: Final = (
    "FormaMech emits hash-pinned qualification evidence aligned with ASME V&V 10, "
    "ASME V&V 40, draft SAE ARP6983 / EUROCAE ED-324 (non-certified alignment), "
    "and emerging ASME VVUQ 70 practices. It does NOT constitute regulatory "
    "certification or authority sign-off (FDA, EASA, FAA, ISO 26262). "
    "Finite-sample PI-CP coverage is a marginal statistical guarantee under "
    "exchangeability, not a worst-case deterministic proof."
)


def _sha256_doc(doc: object) -> str:
    return hashlib.sha256(canonical_json_bytes(doc)).hexdigest()


def _nonempty(val: str, label: str) -> str:
    if not isinstance(val, str) or not val.strip():
        raise ValueError(f"{label} must be non-empty text")
    return val.strip()


def _opt_nonneg(val: float | None, label: str) -> float | None:
    if val is None:
        return None
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise TypeError(f"{label} must be a real number or None")
    num = float(val)
    if not math.isfinite(num) or num < 0.0:
        raise ValueError(f"{label} must be finite and non-negative, got {val!r}")
    return num


@dataclass(frozen=True, slots=True)
class ExternalSurrogateMetadata:
    """Provenance metadata identifying an external or FormaMech surrogate under audit."""

    model_name: str
    framework: str = "external-pytorch"
    qoi_name: str = "field"
    unit: str = "unitless"
    model_sha256: str | None = None
    dataset_sha256: str | None = None
    mesh_sha256: str | None = None
    git_commit: str | None = None
    reference_solver: str = "external-reference-fem"
    hardware_spec: str | None = None
    is_physical_experiment: bool = False

    def __post_init__(self) -> None:
        _nonempty(self.model_name, "model_name")
        _nonempty(self.framework, "framework")
        _nonempty(self.qoi_name, "qoi_name")
        _nonempty(self.unit, "unit")
        _nonempty(self.reference_solver, "reference_solver")
        if type(self.is_physical_experiment) is not bool:
            raise TypeError("is_physical_experiment must be a boolean")

    def document(self) -> dict[str, Any]:
        hw = (
            self.hardware_spec
            if self.hardware_spec is not None
            else f"{platform.system()} {platform.machine()} / Python {platform.python_version()}"
        )
        return {
            "model_name": self.model_name,
            "framework": self.framework,
            "qoi_name": self.qoi_name,
            "unit": self.unit,
            "model_sha256": self.model_sha256,
            "dataset_sha256": self.dataset_sha256,
            "mesh_sha256": self.mesh_sha256,
            "git_commit": self.git_commit,
            "reference_solver": self.reference_solver,
            "hardware_spec": hw,
            "is_physical_experiment": self.is_physical_experiment,
        }


@dataclass(frozen=True, slots=True)
class PhysicalAdmissibilityEvidence:
    """Caller-supplied physical admissibility measurements checked fail-closed."""

    min_det_f: float | None = None
    max_dirichlet_error: float | None = None
    nonnegative_dissipation: bool | None = None
    zero_interpenetration: bool | None = None
    dirichlet_tolerance: float = 1.0e-6

    def __post_init__(self) -> None:
        if self.min_det_f is not None and not math.isfinite(float(self.min_det_f)):
            raise ValueError("min_det_f must be finite when supplied")
        _opt_nonneg(self.max_dirichlet_error, "max_dirichlet_error")
        if (
            not math.isfinite(float(self.dirichlet_tolerance))
            or float(self.dirichlet_tolerance) <= 0.0
        ):
            raise ValueError("dirichlet_tolerance must be finite and positive")

    @property
    def has_any_evidence(self) -> bool:
        return any(
            v is not None
            for v in (
                self.min_det_f,
                self.max_dirichlet_error,
                self.nonnegative_dissipation,
                self.zero_interpenetration,
            )
        )

    @property
    def passed(self) -> bool | None:
        if not self.has_any_evidence:
            return None
        if self.min_det_f is not None and float(self.min_det_f) <= 0.0:
            return False
        if self.max_dirichlet_error is not None and float(
            self.max_dirichlet_error
        ) > float(self.dirichlet_tolerance):
            return False
        if self.nonnegative_dissipation is False:
            return False
        if self.zero_interpenetration is False:
            return False
        return True

    def document(self) -> dict[str, Any]:
        return {
            "assessed": self.has_any_evidence,
            "passed": self.passed,
            "min_det_f": None if self.min_det_f is None else float(self.min_det_f),
            "max_dirichlet_error": (
                None
                if self.max_dirichlet_error is None
                else float(self.max_dirichlet_error)
            ),
            "dirichlet_tolerance": float(self.dirichlet_tolerance),
            "nonnegative_dissipation": self.nonnegative_dissipation,
            "zero_interpenetration": self.zero_interpenetration,
        }


@dataclass(frozen=True, slots=True)
class ExternalQualificationPolicy:
    """Declarative fail-closed thresholds for PI-CP external surrogate qualification."""

    alpha: float = 0.10
    lam: float | None = None
    mode: PicpMode = PicpMode.POINTWISE
    normalize_residual: bool = False
    candidate_lambdas: tuple[float, ...] = (0.0, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0)
    acceptance_level: float = 0.05
    tolerance: float | None = None
    max_fallback_rate: float | None = None
    max_mean_rel_error: float | None = None
    min_width_cv: float | None = None
    max_width_inflation: float | None = 1.08
    require_positive_residual_correlation: bool = False
    require_physical_admissibility: bool = False
    #: Largest share of the answered holdout cases (those not sent to the solver) that
    #: may be further off than ``tolerance``. ``None`` does not check it.
    max_wrong_answer_rate: float | None = None

    def __post_init__(self) -> None:
        if not math.isfinite(self.alpha) or not (0.0 < self.alpha < 1.0):
            raise ValueError("alpha must lie strictly in (0, 1)")
        if self.lam is not None and (not math.isfinite(self.lam) or self.lam < 0.0):
            raise ValueError("lam must be finite and non-negative when set")
        if not math.isfinite(self.acceptance_level) or not (
            0.0 < self.acceptance_level < 1.0
        ):
            raise ValueError("acceptance_level must lie strictly in (0, 1)")
        if self.tolerance is not None and (
            not math.isfinite(self.tolerance) or self.tolerance <= 0.0
        ):
            raise ValueError("tolerance must be finite and positive when set")
        if self.max_fallback_rate is not None and (
            not math.isfinite(self.max_fallback_rate)
            or not (0.0 <= self.max_fallback_rate <= 1.0)
        ):
            raise ValueError("max_fallback_rate must lie in [0, 1]")
        if self.max_wrong_answer_rate is not None:
            if not (0.0 <= self.max_wrong_answer_rate <= 1.0):
                raise ValueError("max_wrong_answer_rate must lie in [0, 1]")
            if self.tolerance is None:
                raise ValueError("max_wrong_answer_rate needs a tolerance")
        _opt_nonneg(self.max_mean_rel_error, "max_mean_rel_error")
        _opt_nonneg(self.min_width_cv, "min_width_cv")
        if self.max_width_inflation is not None and (
            not math.isfinite(self.max_width_inflation)
            or self.max_width_inflation <= 0.0
        ):
            raise ValueError("max_width_inflation must be finite and positive")

    def document(self) -> dict[str, Any]:
        return {
            "alpha": float(self.alpha),
            "lam": None if self.lam is None else float(self.lam),
            "mode": self.mode.value,
            "normalize_residual": self.normalize_residual,
            "candidate_lambdas": [float(v) for v in self.candidate_lambdas],
            "acceptance_level": float(self.acceptance_level),
            "tolerance": None if self.tolerance is None else float(self.tolerance),
            "max_fallback_rate": (
                None
                if self.max_fallback_rate is None
                else float(self.max_fallback_rate)
            ),
            "max_mean_rel_error": (
                None
                if self.max_mean_rel_error is None
                else float(self.max_mean_rel_error)
            ),
            "min_width_cv": (
                None if self.min_width_cv is None else float(self.min_width_cv)
            ),
            "max_width_inflation": (
                None
                if self.max_width_inflation is None
                else float(self.max_width_inflation)
            ),
            "require_positive_residual_correlation": (
                self.require_positive_residual_correlation
            ),
            "require_physical_admissibility": self.require_physical_admissibility,
            # Written only when set, so that other dossiers keep their hashes.
            **(
                {}
                if self.max_wrong_answer_rate is None
                else {"max_wrong_answer_rate": float(self.max_wrong_answer_rate)}
            ),
        }


@dataclass(frozen=True, slots=True)
class ExternalQualificationDossier:
    """Hash-pinned, audit-ready PI-CP qualification dossier with 6 assurance layers."""

    created_utc: str
    formamech_version: str
    verdict: QualificationVerdict
    granted_claim_level: ClaimLevel
    metadata: ExternalSurrogateMetadata
    policy: ExternalQualificationPolicy
    picp_calibration: PicpCalibrationRecord
    picp_holdout: PicpEvaluationReport
    lambda_search_trials: tuple[PicpLambdaTrial, ...]
    checks: tuple[QualificationCheckResult, ...]
    epistemic_assurance: Mapping[str, Any]
    amortization: AmortizationSummary | None
    dossier_sha256: str

    @property
    def qualified(self) -> bool:
        return self.verdict is QualificationVerdict.QUALIFIED

    def unsigned_document(self) -> dict[str, Any]:
        return {
            "schema": EXTERNAL_QUALIFICATION_SCHEMA,
            "created_utc": self.created_utc,
            "formamech_version": self.formamech_version,
            "verdict": self.verdict.value,
            "granted_claim_level": self.granted_claim_level.value,
            "metadata": self.metadata.document(),
            "policy": self.policy.document(),
            "picp_calibration": self.picp_calibration.document(),
            "picp_holdout": self.picp_holdout.document(),
            "lambda_search_trials": [t.document() for t in self.lambda_search_trials],
            "checks": [c.document() for c in self.checks],
            "epistemic_assurance": dict(self.epistemic_assurance),
            "amortization": (
                None if self.amortization is None else self.amortization.document()
            ),
        }

    def document(self) -> dict[str, Any]:
        doc = self.unsigned_document()
        doc["dossier_sha256"] = self.dossier_sha256
        return doc

    def save(self, output_dir: Path | str) -> tuple[Path, Path]:
        """Write deterministic JSON and Markdown dossiers into ``output_dir``."""
        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)
        json_path = out / "external-qualification-dossier.json"
        md_path = out / "external-qualification-dossier.md"
        json_path.write_text(
            json.dumps(self.document(), indent=2, sort_keys=True, allow_nan=False)
            + "\n",
            encoding="utf-8",
        )
        md_path.write_text(
            render_external_dossier_markdown(self),
            encoding="utf-8",
        )
        return json_path, md_path


def verify_external_dossier_document(doc: Mapping[str, Any]) -> None:
    """Verify schema, embedded PI-CP calibration hash, and top-level RFC 8785 SHA-256."""
    if doc.get("schema") != EXTERNAL_QUALIFICATION_SCHEMA:
        raise QualificationIntegrityError(
            f"unexpected external dossier schema {doc.get('schema')!r}; "
            f"expected {EXTERNAL_QUALIFICATION_SCHEMA!r}"
        )
    if "dossier_sha256" not in doc or not isinstance(doc["dossier_sha256"], str):
        raise QualificationIntegrityError("missing dossier_sha256 field")
    cal_doc = doc.get("picp_calibration")
    if not isinstance(cal_doc, Mapping):
        raise QualificationIntegrityError("missing picp_calibration mapping")
    try:
        PicpCalibrationRecord.from_document(cal_doc)
    except (KeyError, TypeError, ValueError) as exc:
        raise QualificationIntegrityError(
            f"embedded PI-CP calibration integrity check failed: {exc}"
        ) from exc
    unsigned = {k: v for k, v in doc.items() if k != "dossier_sha256"}
    expected = _sha256_doc(unsigned)
    if doc["dossier_sha256"] != expected:
        raise QualificationIntegrityError(
            f"external qualification dossier SHA-256 mismatch: "
            f"recorded {doc['dossier_sha256']!r} != computed {expected!r}"
        )


def _build_epistemic_assurance_layers(
    *,
    metadata: ExternalSurrogateMetadata,
    verdict: QualificationVerdict,
    granted_claim: ClaimLevel,
    holdout: PicpEvaluationReport,
    admissibility: PhysicalAdmissibilityEvidence,
) -> dict[str, Any]:
    return {
        "standards_alignment": [
            "ASME-VV10",
            "ASME-VV40",
            "ASME-VVUQ70-DRAFT",
            "SAE-ARP6983-ED324-DRAFT",
        ],
        "1_numerical_verification": {
            "reference_solver": metadata.reference_solver,
            "granted_claim_level": granted_claim.value,
            "numerical_verification_only": not metadata.is_physical_experiment,
            "passed": verdict is QualificationVerdict.QUALIFIED,
        },
        "2_experimental_validation": {
            "is_physical_experiment": metadata.is_physical_experiment,
            "experimental_validation_tier": (
                "UNVALIDATED"
                if not metadata.is_physical_experiment
                else "REQUIRES_VV10_DISCREPANCY_BUDGET"
            ),
            "note": (
                "Numerical agreement with a reference solver never establishes physical "
                "experimental validation; run validate.experimental_vv10 on blind "
                "physical holdouts with quantified experimental uncertainty."
            ),
        },
        "3_statistical_coverage": {
            "method": "PI-CP (PDE-residual-weighted split conformal prediction)",
            "nominal_coverage": float(holdout.nominal_coverage),
            "empirical_coverage": float(holdout.empirical_coverage),
            "arp6983_ed324_upper_coverage": float(holdout.as6983_upper_coverage),
            "as6983_upper_coverage": float(holdout.as6983_upper_coverage),
            "beta_binomial_passed": holdout.beta_binomial_passed,
            "requires_exchangeability": True,
            "not_worst_case_deterministic_bound": True,
            "ood_flagged_count": holdout.ood_count,
            "exchangeability_warning": holdout.exchangeability_warning,
        },
        "4_physical_admissibility": admissibility.document(),
        "5_formal_mathematical_guarantees": {
            "has_formal_worst_case_bound": False,
            "note": (
                "No deterministic worst-case functional bound or formal forward-"
                "invariance proof is asserted by statistical PI-CP alone."
            ),
        },
        "6_regulatory_certification": {
            "certified": False,
            "statement": VVUQ70_NON_CERTIFICATION_STATEMENT,
        },
    }


def qualify_external_surrogate(
    *,
    metadata: ExternalSurrogateMetadata,
    y_cal_true: Sequence[Any] | FloatArray,
    y_cal_pred: Sequence[Any] | FloatArray,
    r_cal: Sequence[Any] | FloatArray,
    y_holdout_true: Sequence[Any] | FloatArray,
    y_holdout_pred: Sequence[Any] | FloatArray,
    r_holdout: Sequence[Any] | FloatArray,
    y_val_true: Sequence[Any] | FloatArray | None = None,
    y_val_pred: Sequence[Any] | FloatArray | None = None,
    r_val: Sequence[Any] | FloatArray | None = None,
    holdout_ood_flags: Sequence[bool] | None = None,
    policy: ExternalQualificationPolicy | None = None,
    admissibility: PhysicalAdmissibilityEvidence | None = None,
    training_wall_seconds: float | None = None,
    fem_seconds: float | None = None,
    inference_seconds: float | None = None,
    dof_count: int | None = None,
    created_utc: str | None = None,
) -> ExternalQualificationDossier:
    """Qualify any external surrogate via PI-CP and emit a hash-pinned 6-layer dossier."""
    pol = ExternalQualificationPolicy() if policy is None else policy
    adm = PhysicalAdmissibilityEvidence() if admissibility is None else admissibility

    calibrator = PhysicsInformedConformalCalibrator(
        alpha=pol.alpha,
        lam=1.0 if pol.lam is None else pol.lam,
        mode=pol.mode,
        normalize_residual=pol.normalize_residual,
    )

    trials: tuple[PicpLambdaTrial, ...] = ()
    has_val = y_val_true is not None and y_val_pred is not None and r_val is not None
    if pol.lam is None and has_val:
        assert y_val_true is not None
        assert y_val_pred is not None
        assert r_val is not None
        cal_record, trials = calibrator.tune_lambda(
            y_cal_true,
            y_cal_pred,
            r_cal,
            y_val_true,
            y_val_pred,
            r_val,
            qoi_name=metadata.qoi_name,
            unit=metadata.unit,
            alpha=pol.alpha,
            mode=pol.mode,
            candidate_lambdas=pol.candidate_lambdas,
            max_width_inflation=(
                1.08 if pol.max_width_inflation is None else pol.max_width_inflation
            ),
            normalize_residual=pol.normalize_residual,
        )
    else:
        cal_record = calibrator.fit_calibration(
            y_cal_true,
            y_cal_pred,
            r_cal,
            qoi_name=metadata.qoi_name,
            unit=metadata.unit,
            alpha=pol.alpha,
            lam=1.0 if pol.lam is None else pol.lam,
            mode=pol.mode,
            normalize_residual=pol.normalize_residual,
        )

    holdout_report = calibrator.evaluate_holdout(
        cal_record,
        y_holdout_true,
        y_holdout_pred,
        r_holdout,
        tolerance=pol.tolerance,
        ood_flags=holdout_ood_flags,
        acceptance_level=pol.acceptance_level,
    )

    checks: list[QualificationCheckResult] = [
        QualificationCheckResult(
            check_id="picp.beta_binomial_coverage",
            family_id="statistical_coverage",
            status=(
                CheckStatus.PASS
                if holdout_report.beta_binomial_passed
                else CheckStatus.FAIL
            ),
            detail=(
                f"covered {holdout_report.covered_count}/{holdout_report.total_count} "
                f"({holdout_report.empirical_coverage:.3%}) vs beta-binomial min "
                f"{holdout_report.beta_binomial_min_count} at alpha={pol.alpha:.3g}"
            ),
            measured={
                "covered_count": holdout_report.covered_count,
                "total_count": holdout_report.total_count,
                "min_required": holdout_report.beta_binomial_min_count,
                "empirical_coverage": holdout_report.empirical_coverage,
            },
        )
    ]

    if pol.max_fallback_rate is not None:
        fb_ok = holdout_report.fallback_rate <= pol.max_fallback_rate + 1.0e-12
        checks.append(
            QualificationCheckResult(
                check_id="picp.fallback_rate_budget",
                family_id="fail_closed_guard",
                status=CheckStatus.PASS if fb_ok else CheckStatus.FAIL,
                detail=(
                    f"FEM fallback rate {holdout_report.fallback_rate:.3%} "
                    f"<= budget {pol.max_fallback_rate:.3%}"
                    if fb_ok
                    else f"FEM fallback rate {holdout_report.fallback_rate:.3%} "
                    f"exceeds budget {pol.max_fallback_rate:.3%}"
                ),
                measured={
                    "fallback_rate": holdout_report.fallback_rate,
                    "max_fallback_rate": pol.max_fallback_rate,
                },
            )
        )

    if pol.max_wrong_answer_rate is not None:
        intervals = calibrator.predict_intervals(
            cal_record,
            y_holdout_pred,
            r_holdout,
            tolerance=pol.tolerance,
            ood_flags=holdout_ood_flags,
        )
        assert pol.tolerance is not None
        error = np.abs(
            np.asarray(y_holdout_true, dtype=np.float64)
            - np.asarray(y_holdout_pred, dtype=np.float64)
        )
        off = error > pol.tolerance
        if off.ndim > 1:
            off = np.any(off, axis=1)
        answered = np.logical_not(intervals.escalate_to_fem)
        n_answered = int(np.sum(answered))
        n_wrong = int(np.sum(np.logical_and(answered, off)))
        rate = n_wrong / n_answered if n_answered else 0.0
        wrong_ok = rate <= pol.max_wrong_answer_rate + 1.0e-12
        checks.append(
            QualificationCheckResult(
                check_id="picp.wrong_answer_rate",
                family_id="fail_closed_guard",
                status=CheckStatus.PASS if wrong_ok else CheckStatus.FAIL,
                detail=(
                    f"{n_wrong} of {n_answered} answered holdout cases were off by more "
                    f"than the tolerance, at most {pol.max_wrong_answer_rate:.3%} allowed"
                ),
                measured={
                    "answered_count": n_answered,
                    "wrong_count": n_wrong,
                    "max_wrong_answer_rate": pol.max_wrong_answer_rate,
                },
            )
        )

    if pol.max_mean_rel_error is not None:
        mre = holdout_report.physical_error_summary.mean_rel_error
        mre_ok = mre <= pol.max_mean_rel_error + 1.0e-12
        checks.append(
            QualificationCheckResult(
                check_id="picp.mean_rel_error_budget",
                family_id="numerical_accuracy",
                status=CheckStatus.PASS if mre_ok else CheckStatus.FAIL,
                detail=(
                    f"mean rel error {mre:.4g} vs max {pol.max_mean_rel_error:.4g}"
                ),
                measured={
                    "mean_rel_error": mre,
                    "max_mean_rel_error": pol.max_mean_rel_error,
                },
            )
        )

    if pol.min_width_cv is not None:
        cv_ok = holdout_report.interval_width_cv >= pol.min_width_cv - 1.0e-12
        checks.append(
            QualificationCheckResult(
                check_id="picp.spatial_adaptivity_cv",
                family_id="statistical_coverage",
                status=CheckStatus.PASS if cv_ok else CheckStatus.FAIL,
                detail=(
                    f"interval width CV {holdout_report.interval_width_cv:.4f} "
                    f"vs min {pol.min_width_cv:.4f}"
                ),
                measured={
                    "interval_width_cv": holdout_report.interval_width_cv,
                    "min_width_cv": pol.min_width_cv,
                },
            )
        )

    if pol.max_width_inflation is not None:
        inf_ok = (
            holdout_report.mean_width_ratio_vs_split_cp
            <= pol.max_width_inflation + 1.0e-12
        )
        checks.append(
            QualificationCheckResult(
                check_id="picp.width_inflation_budget",
                family_id="statistical_coverage",
                status=CheckStatus.PASS if inf_ok else CheckStatus.FAIL,
                detail=(
                    f"mean width ratio vs split-CP "
                    f"{holdout_report.mean_width_ratio_vs_split_cp:.4f} "
                    f"vs max {pol.max_width_inflation:.4f}"
                ),
                measured={
                    "mean_width_ratio_vs_split_cp": (
                        holdout_report.mean_width_ratio_vs_split_cp
                    ),
                    "max_width_inflation": pol.max_width_inflation,
                },
            )
        )

    if pol.require_positive_residual_correlation:
        corr_ok = holdout_report.spearman_residual_error > 0.0
        checks.append(
            QualificationCheckResult(
                check_id="picp.residual_error_correlation",
                family_id="statistical_coverage",
                status=CheckStatus.PASS if corr_ok else CheckStatus.FAIL,
                detail=(
                    f"holdout Spearman(R(x), |err|) = "
                    f"{holdout_report.spearman_residual_error:.4f} (requires > 0)"
                ),
                measured={
                    "spearman_residual_error": holdout_report.spearman_residual_error
                },
            )
        )

    if adm.has_any_evidence or pol.require_physical_admissibility:
        adm_ok = adm.passed is True
        checks.append(
            QualificationCheckResult(
                check_id="physics.admissibility_invariants",
                family_id="physical_admissibility",
                status=CheckStatus.PASS if adm_ok else CheckStatus.FAIL,
                detail=(
                    "declared physical admissibility invariants passed"
                    if adm_ok
                    else (
                        "physical admissibility required but no evidence supplied"
                        if not adm.has_any_evidence
                        else "one or more physical admissibility invariants failed"
                    )
                ),
                measured=adm.document(),
            )
        )

    all_passed = all(c.status is CheckStatus.PASS for c in checks)
    verdict = (
        QualificationVerdict.QUALIFIED
        if all_passed
        else QualificationVerdict.NOT_QUALIFIED
    )
    granted_claim = (
        ClaimLevel.HOLDOUT_VERIFIED if all_passed else ClaimLevel.NOT_VERIFIED
    )

    amort: AmortizationSummary | None = None
    if fem_seconds is not None and inference_seconds is not None:
        amort = amortized_break_even_queries(
            training_wall_seconds=training_wall_seconds,
            calibration_cases=cal_record.calibration_n,
            fem_seconds=fem_seconds,
            inference_seconds=inference_seconds,
            dof_count=dof_count,
            # The holdout's escalation rate: those queries are re-solved with FEM.
            fem_fallback_rate=holdout_report.fallback_rate,
        )

    epistemic = _build_epistemic_assurance_layers(
        metadata=metadata,
        verdict=verdict,
        granted_claim=granted_claim,
        holdout=holdout_report,
        admissibility=adm,
    )
    ts = (
        datetime.now(tz=UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
        if created_utc is None
        else created_utc
    )
    unsigned = {
        "schema": EXTERNAL_QUALIFICATION_SCHEMA,
        "created_utc": ts,
        "formamech_version": __version__,
        "verdict": verdict.value,
        "granted_claim_level": granted_claim.value,
        "metadata": metadata.document(),
        "policy": pol.document(),
        "picp_calibration": cal_record.document(),
        "picp_holdout": holdout_report.document(),
        "lambda_search_trials": [t.document() for t in trials],
        "checks": [c.document() for c in checks],
        "epistemic_assurance": epistemic,
        "amortization": None if amort is None else amort.document(),
    }
    return ExternalQualificationDossier(
        created_utc=ts,
        formamech_version=__version__,
        verdict=verdict,
        granted_claim_level=granted_claim,
        metadata=metadata,
        policy=pol,
        picp_calibration=cal_record,
        picp_holdout=holdout_report,
        lambda_search_trials=trials,
        checks=tuple(checks),
        epistemic_assurance=epistemic,
        amortization=amort,
        dossier_sha256=_sha256_doc(unsigned),
    )


def qualify_external_from_document(
    doc: Mapping[str, Any],
) -> ExternalQualificationDossier:
    """Parse a JSON qualification request document and run :func:`qualify_external_surrogate`."""
    meta_raw = doc.get("metadata")
    cal_raw = doc.get("calibration")
    ho_raw = doc.get("holdout")
    if not isinstance(meta_raw, Mapping):
        raise ValueError("input document requires a 'metadata' object")
    if not isinstance(cal_raw, Mapping) or not isinstance(ho_raw, Mapping):
        raise ValueError("input document requires 'calibration' and 'holdout' objects")

    metadata = ExternalSurrogateMetadata(
        model_name=str(meta_raw["model_name"]),
        framework=str(meta_raw.get("framework", "external-pytorch")),
        qoi_name=str(meta_raw.get("qoi_name", "field")),
        unit=str(meta_raw.get("unit", "unitless")),
        model_sha256=(
            None
            if meta_raw.get("model_sha256") is None
            else str(meta_raw["model_sha256"])
        ),
        dataset_sha256=(
            None
            if meta_raw.get("dataset_sha256") is None
            else str(meta_raw["dataset_sha256"])
        ),
        mesh_sha256=(
            None
            if meta_raw.get("mesh_sha256") is None
            else str(meta_raw["mesh_sha256"])
        ),
        git_commit=(
            None if meta_raw.get("git_commit") is None else str(meta_raw["git_commit"])
        ),
        reference_solver=str(
            meta_raw.get("reference_solver", "external-reference-fem")
        ),
        hardware_spec=(
            None
            if meta_raw.get("hardware_spec") is None
            else str(meta_raw["hardware_spec"])
        ),
        is_physical_experiment=bool(meta_raw.get("is_physical_experiment", False)),
    )

    pol_raw = doc.get("policy") or {}
    if not isinstance(pol_raw, Mapping):
        raise ValueError("'policy' must be a JSON object when provided")
    cand_raw = pol_raw.get("candidate_lambdas")
    cand_lams = (
        tuple(float(v) for v in cand_raw)
        if isinstance(cand_raw, Sequence) and not isinstance(cand_raw, str)
        else (0.0, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0)
    )
    policy = ExternalQualificationPolicy(
        alpha=float(pol_raw.get("alpha", 0.10)),
        lam=None if pol_raw.get("lam") is None else float(pol_raw["lam"]),
        mode=PicpMode(str(pol_raw.get("mode", "pointwise"))),
        normalize_residual=bool(pol_raw.get("normalize_residual", False)),
        candidate_lambdas=cand_lams,
        acceptance_level=float(pol_raw.get("acceptance_level", 0.05)),
        tolerance=(
            None if pol_raw.get("tolerance") is None else float(pol_raw["tolerance"])
        ),
        max_fallback_rate=(
            None
            if pol_raw.get("max_fallback_rate") is None
            else float(pol_raw["max_fallback_rate"])
        ),
        max_mean_rel_error=(
            None
            if pol_raw.get("max_mean_rel_error") is None
            else float(pol_raw["max_mean_rel_error"])
        ),
        min_width_cv=(
            None
            if pol_raw.get("min_width_cv") is None
            else float(pol_raw["min_width_cv"])
        ),
        max_width_inflation=(
            None
            if "max_width_inflation" in pol_raw
            and pol_raw["max_width_inflation"] is None
            else float(pol_raw.get("max_width_inflation", 1.08))
        ),
        require_positive_residual_correlation=bool(
            pol_raw.get("require_positive_residual_correlation", False)
        ),
        require_physical_admissibility=bool(
            pol_raw.get("require_physical_admissibility", False)
        ),
        max_wrong_answer_rate=(
            None
            if pol_raw.get("max_wrong_answer_rate") is None
            else float(pol_raw["max_wrong_answer_rate"])
        ),
    )

    adm_raw = doc.get("admissibility") or {}
    if not isinstance(adm_raw, Mapping):
        raise ValueError("'admissibility' must be a JSON object when provided")
    admissibility = PhysicalAdmissibilityEvidence(
        min_det_f=(
            None if adm_raw.get("min_det_f") is None else float(adm_raw["min_det_f"])
        ),
        max_dirichlet_error=(
            None
            if adm_raw.get("max_dirichlet_error") is None
            else float(adm_raw["max_dirichlet_error"])
        ),
        nonnegative_dissipation=adm_raw.get("nonnegative_dissipation"),
        zero_interpenetration=adm_raw.get("zero_interpenetration"),
        dirichlet_tolerance=float(adm_raw.get("dirichlet_tolerance", 1.0e-6)),
    )

    val_raw = doc.get("validation")
    if val_raw is not None and not isinstance(val_raw, Mapping):
        raise ValueError("'validation' must be a JSON object when provided")

    econ_raw = doc.get("economics") or {}
    if not isinstance(econ_raw, Mapping):
        raise ValueError("'economics' must be a JSON object when provided")

    return qualify_external_surrogate(
        metadata=metadata,
        y_cal_true=cal_raw["y_true"],
        y_cal_pred=cal_raw["y_pred"],
        r_cal=cal_raw["residuals"],
        y_holdout_true=ho_raw["y_true"],
        y_holdout_pred=ho_raw["y_pred"],
        r_holdout=ho_raw["residuals"],
        y_val_true=None if val_raw is None else val_raw["y_true"],
        y_val_pred=None if val_raw is None else val_raw["y_pred"],
        r_val=None if val_raw is None else val_raw["residuals"],
        holdout_ood_flags=ho_raw.get("ood_flags"),
        policy=policy,
        admissibility=admissibility,
        training_wall_seconds=(
            None
            if econ_raw.get("training_wall_seconds") is None
            else float(econ_raw["training_wall_seconds"])
        ),
        fem_seconds=(
            None
            if econ_raw.get("fem_seconds") is None
            else float(econ_raw["fem_seconds"])
        ),
        inference_seconds=(
            None
            if econ_raw.get("inference_seconds") is None
            else float(econ_raw["inference_seconds"])
        ),
        dof_count=(
            None if econ_raw.get("dof_count") is None else int(econ_raw["dof_count"])
        ),
    )


def load_external_dossier(path: Path | str) -> dict[str, Any]:
    """Load and SHA-256-verify a persisted external qualification dossier JSON file."""
    raw = strict_json_loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(raw, Mapping):
        raise QualificationIntegrityError("external dossier must be a JSON object")
    verify_external_dossier_document(raw)
    return dict(raw)


def render_external_dossier_markdown(dossier: ExternalQualificationDossier) -> str:
    """Render an audit-ready Markdown PI-CP & 6-layer epistemic qualification dossier."""
    ho = dossier.picp_holdout
    cal = dossier.picp_calibration
    meta = dossier.metadata.document()
    lines: list[str] = [
        "# FormaMech External Surrogate Qualification Dossier (PI-CP)",
        "",
        f"- **Verdict:** `{dossier.verdict.value}`",
        f"- **Granted Claim Level:** `{dossier.granted_claim_level.value}`",
        f"- **Model:** `{meta['model_name']}` (`{meta['framework']}`)",
        f"- **QoI:** `{meta['qoi_name']}` (`{meta['unit']}`)",
        f"- **Reference Solver:** `{meta['reference_solver']}`",
        f"- **Dossier SHA-256:** `{dossier.dossier_sha256}`",
        f"- **PI-CP Calibration SHA-256:** `{cal.calibration_sha256}`",
        f"- **Created (UTC):** `{dossier.created_utc}`",
        "",
        "## PI-CP Calibration & Blind Holdout Summary",
        "",
        f"- **Mode:** `{cal.mode.value}` | **Nominal coverage:** `{cal.nominal_coverage:.1%}` (`alpha = {cal.alpha:.3g}`)",
        f"- **Residual weight `lambda`:** `{cal.lam:.4g}` (residual scale `{cal.residual_scale:.4g}`)",
        f"- **Holdout empirical coverage:** `{ho.empirical_coverage:.2%}` ({ho.covered_count}/{ho.total_count}, beta-binomial min `{ho.beta_binomial_min_count}` -> `{'PASS' if ho.beta_binomial_passed else 'FAIL'}`)",
        f"- **Draft SAE ARP6983 / ED-324 one-sided upper coverage:** `{ho.as6983_upper_coverage:.2%}`",
        f"- **Spatial adaptivity (`width_cv`):** `{ho.interval_width_cv:.4f}` | **Mean width ratio vs. split-CP:** `{ho.mean_width_ratio_vs_split_cp:.4f}`",
        f"- **Residual-error Spearman correlation:** `{ho.spearman_residual_error:.4f}`",
        f"- **FEM fallback rate:** `{ho.fallback_rate:.2%}` ({ho.fallback_count}/{ho.total_count}; OOD flagged: `{ho.ood_count}`)",
        "",
        "## Qualification Gate Checks",
        "",
        "| Check ID | Family | Status | Detail |",
        "| :--- | :--- | :---: | :--- |",
    ]
    for chk in dossier.checks:
        lines.append(
            f"| `{chk.check_id}` | `{chk.family_id}` | `{chk.status.value}` | {chk.detail} |"
        )

    if dossier.amortization is not None:
        a = dossier.amortization
        lines.extend(
            [
                "",
                "## Honest Break-Even Amortization (`N*`)",
                "",
                f"- **Online speedup:** `{a.online_speedup:.2f}x` (FEM `{a.fem_seconds:.4g}s` vs. Inference `{a.inference_seconds:.4g}s`)",
                f"- **Sent back to FEM:** `{100.0 * a.fem_fallback_rate:.1f}%` of holdout queries, each paying the prediction and one FEM solve",
                f"- **Calibration-only `N*_cal`:** `{a.calibration_only_break_even_queries:.2f}` queries"
                if a.calibration_only_break_even_queries is not None
                else "- **Calibration-only `N*_cal`:** never (the fallback rate leaves no saving per query)",
                f"- **Full amortized `N*`:** `{a.break_even_queries:.2f}` queries"
                if a.break_even_queries is not None
                else (
                    "- **Full amortized `N*`:** never (the fallback rate leaves no saving per query)"
                    if not a.breaks_even
                    else "- **Full amortized `N*`:** `N/A` (training wall time not supplied)"
                ),
            ]
        )

    ep = dossier.epistemic_assurance
    lines.extend(
        [
            "",
            "## Six Orthogonal Epistemic Assurance Layers",
            "",
            f"1. **Numerical Verification:** `claim_level = {ep['1_numerical_verification']['granted_claim_level']}`, `numerical_verification_only = {ep['1_numerical_verification']['numerical_verification_only']}`",
            f"2. **Experimental Validation:** `is_physical_experiment = {ep['2_experimental_validation']['is_physical_experiment']}`, `tier = {ep['2_experimental_validation']['experimental_validation_tier']}`",
            f"3. **Statistical Coverage:** marginal PI-CP (`requires_exchangeability = True`, `not_worst_case_deterministic_bound = True`, `exchangeability_warning = {ep['3_statistical_coverage']['exchangeability_warning']}`)",
            f"4. **Physical Admissibility:** `assessed = {ep['4_physical_admissibility']['assessed']}`, `passed = {ep['4_physical_admissibility']['passed']}`",
            "5. **Formal Mathematical Guarantees:** `has_formal_worst_case_bound = False`",
            f"6. **Regulatory Certification:** `certified = False` — {VVUQ70_NON_CERTIFICATION_STATEMENT}",
            "",
        ]
    )
    return "\n".join(lines)


__all__ = (
    "EXTERNAL_QUALIFICATION_SCHEMA",
    "VVUQ70_NON_CERTIFICATION_STATEMENT",
    "ExternalQualificationDossier",
    "ExternalQualificationPolicy",
    "ExternalSurrogateMetadata",
    "PhysicalAdmissibilityEvidence",
    "load_external_dossier",
    "qualify_external_from_document",
    "qualify_external_surrogate",
    "render_external_dossier_markdown",
    "verify_external_dossier_document",
)
