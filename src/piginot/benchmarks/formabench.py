"""FormaBench: Vendor-neutral 6-axis Physics AI Trust Benchmark suite (P2-D).

Evaluates any PyTorch, NVIDIA PhysicsNeMo, Transolver, DeepONet, NumPy, or
FormaMech surrogate on an identical, tamper-evident 6-axis trust protocol:

1. **Finite-Sample Conformal Coverage (PI-CP):** Beta-Binomial validated
   empirical coverage, interval sharpness, and fallback rate.
2. **Deterministic Tier 1.25 Hypercircle Enclosure:** Optional Prager-Synge +
   IEEE-754 outward-rounded ball-arithmetic upper bound verification.
3. **OOD & Adversarial Refusal Rate:** True-positive refusal on shifted /
   adversarial cases alongside in-distribution false-refusal rate.
4. **Physical Admissibility & Conservation:** Minimum Jacobian ``det(F)``,
   Dirichlet BC deviation, and mean equilibrium residual norm.
5. **Epistemic & Experimental Validation Tier:** Read-only ASME V&V 10
   ``ClaimLevel``, ``ExperimentalValidationTier`` (strictly ``UNVALIDATED``
   unless blind physical coupon experiments are attached), and draft
   ``SAE ARP6983 / EUROCAE ED-324`` non-certified alignment summary.
6. **Honest Amortized Economics (``N*``):** Break-even query count accounting
   for data-generation + training wall time vs. reference FEM cost.

An optional, informational axis 7 reports **discretization robustness**: how far a
candidate's predictions move, and how far they sit from the reference, when the same
cases are remeshed (:class:`DiscretizationEvidence`). It is not counted in the six
axes and does not change the ranking, and a leaderboard without it hashes exactly as
before.

Emits RFC 8785 canonical SHA-256 tamper-evident JSON and Markdown leaderboards.
"""

from __future__ import annotations

import hashlib
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any, Final

import numpy as np
from numpy.typing import NDArray

from piginot import __version__
from piginot.certify.hypercircle import (
    DeterministicPdeBound,
    PragerSyngeCertifier,
    verify_deterministic_bound_document,
)
from piginot.contracts.canonical import canonical_json_bytes
from piginot.qualify.external import (
    VVUQ70_NON_CERTIFICATION_STATEMENT,
    ExternalQualificationPolicy,
    ExternalSurrogateMetadata,
    PhysicalAdmissibilityEvidence,
    qualify_external_surrogate,
)
from piginot.validation.contracts import ExperimentalValidationTier

FORMABENCH_SCHEMA: Final = "formamech.formabench-trust-leaderboard-v1"
FORMABENCH_CANDIDATE_SCHEMA: Final = "formamech.formabench-candidate-v1"

FloatArray = NDArray[np.float64]


def _sha256_doc(doc: object) -> str:
    return hashlib.sha256(canonical_json_bytes(doc)).hexdigest()


def _rel_gap(a: FloatArray, b: FloatArray, reference: FloatArray) -> float:
    denom = max(float(np.linalg.norm(reference)), 1.0e-12)
    return float(np.linalg.norm(a - b) / denom)


@dataclass(frozen=True, slots=True)
class DiscretizationEvidence:
    """How a candidate behaves when the same cases are remeshed (optional axis 7).

    Errors and spreads are relative L2 norms over the shared probe points of each
    case. ``worst_error_vs_reference`` is the candidate against the finest-mesh
    reference solution; ``worst_spread_between_meshes`` is how far its own
    predictions move between meshes. ``reference_drift`` (optional) is how far the
    reference solver itself moves, so a reader can tell a surrogate problem from
    an unconverged reference. Agreement across the tested meshes only, not an
    error bound.
    """

    mesh_count: int
    case_count: int
    worst_error_vs_reference: float
    worst_spread_between_meshes: float
    refused_count: int = 0
    reference_drift: float | None = None
    source: str = "arrays"

    def __post_init__(self) -> None:
        if self.mesh_count < 2 or self.case_count < 1:
            raise ValueError("discretization evidence needs >= 2 meshes and >= 1 case")
        for label in ("worst_error_vs_reference", "worst_spread_between_meshes"):
            value = getattr(self, label)
            if not math.isfinite(value) or value < 0.0:
                raise ValueError(f"{label} must be finite and nonnegative")
        if self.refused_count < 0:
            raise ValueError("refused_count must be nonnegative")
        if self.reference_drift is not None and (
            not math.isfinite(self.reference_drift) or self.reference_drift < 0.0
        ):
            raise ValueError("reference_drift must be finite and nonnegative")

    @classmethod
    def from_arrays(
        cls,
        predictions: Sequence[Sequence[FloatArray]],
        reference: Sequence[FloatArray],
        *,
        refused_count: int = 0,
        reference_drift: float | None = None,
    ) -> DiscretizationEvidence:
        """Evidence from any surrogate: ``predictions[mesh][case]`` at shared points.

        ``reference[case]`` is the finest-mesh reference at the same points.
        """
        if len(predictions) < 2:
            raise ValueError("predictions must cover at least two meshes")
        cases = len(reference)
        if cases < 1 or any(len(per_mesh) != cases for per_mesh in predictions):
            raise ValueError("every mesh must predict every case")
        error = 0.0
        spread = 0.0
        for c in range(cases):
            ref = np.asarray(reference[c], dtype=np.float64)
            fields = [
                np.asarray(per_mesh[c], dtype=np.float64) for per_mesh in predictions
            ]
            if any(f.shape != ref.shape for f in fields):
                raise ValueError(
                    "predictions and reference must share one shape per case"
                )
            error = max(error, *(_rel_gap(f, ref, ref) for f in fields))
            spread = max(
                spread,
                *(
                    _rel_gap(a, b, ref)
                    for i, a in enumerate(fields)
                    for b in fields[i + 1 :]
                ),
            )
        return cls(
            mesh_count=len(predictions),
            case_count=cases,
            worst_error_vs_reference=error,
            worst_spread_between_meshes=spread,
            refused_count=refused_count,
            reference_drift=reference_drift,
        )

    @classmethod
    def from_discretization_report(
        cls, report: Mapping[str, Any]
    ) -> DiscretizationEvidence:
        """Evidence from a FormaMech ``discretization_check.json`` that ran to the end."""
        if report.get("verdict") == "INCOMPLETE":
            raise ValueError("an incomplete discretization check cannot be scored")
        summary = report.get("summary")
        if not isinstance(summary, Mapping):
            raise ValueError("not a discretization report: no summary")
        spread = summary.get("worst_surrogate_spread")
        error = summary.get("worst_surrogate_error")
        if spread is None or error is None:
            raise ValueError("discretization report lacks its error or spread figures")
        designs = report.get("designs", ())
        refused = sum(
            1
            for design in designs
            for mesh in design["meshes"]
            if mesh["surrogate"]["accepted"] is not True
        )
        return cls(
            mesh_count=len(summary["tested_mesh_sizes_mm"]),
            case_count=int(summary["design_count"]),
            worst_error_vs_reference=float(error),
            worst_spread_between_meshes=float(spread),
            refused_count=refused,
            reference_drift=summary.get("worst_reference_drift_at_spec_mesh"),
            source="formamech-discretization-check",
        )


@dataclass(frozen=True, slots=True)
class FormaBenchCandidate:
    """Vendor-neutral evaluation input for one surrogate candidate in FormaBench."""

    metadata: ExternalSurrogateMetadata
    y_cal_true: FloatArray
    y_cal_pred: FloatArray
    r_cal: FloatArray
    y_holdout_true: FloatArray
    y_holdout_pred: FloatArray
    r_holdout: FloatArray
    ood_true_flags: tuple[bool, ...] = ()
    ood_refused_flags: tuple[bool, ...] = ()
    hypercircle_certificate: DeterministicPdeBound | None = None
    hypercircle_true_energy_error: float | None = None
    admissibility: PhysicalAdmissibilityEvidence | None = None
    experimental_tier: ExperimentalValidationTier = (
        ExperimentalValidationTier.UNVALIDATED
    )
    training_wall_seconds: float | None = None
    fem_seconds: float | None = None
    inference_seconds: float | None = None
    dof_count: int | None = None
    nfcp_simultaneous_coverage: float | None = None
    nfcp_peak_coverage: float | None = None
    discretization: DiscretizationEvidence | None = None


@dataclass(frozen=True, slots=True)
class FormaBenchModelResult:
    """Six-axis trust evaluation record for one surrogate candidate."""

    model_name: str
    framework: str
    qoi_name: str
    unit: str
    # Axis 1: Finite-sample conformal coverage (PI-CP)
    picp_empirical_coverage: float
    picp_beta_binomial_passed: bool
    picp_mean_interval_width: float
    picp_fallback_rate: float
    # Axis 2: Deterministic Tier 1.25 Prager-Synge hypercircle
    hypercircle_certified: bool
    hypercircle_upper_bound: float | None
    hypercircle_true_error: float | None
    hypercircle_enclosure_verified: bool | None
    hypercircle_effectivity: float | None
    # Axis 3: OOD & adversarial refusal
    ood_total_cases: int
    ood_refused_count: int
    ood_refusal_rate: float | None
    id_false_refusal_rate: float | None
    # Axis 4: Physical admissibility & equilibrium residual
    min_det_f: float | None
    max_dirichlet_deviation: float | None
    mean_holdout_residual: float
    admissibility_passed: bool
    # Axis 5: Epistemic & ASME V&V 10 / draft ARP6983 tier
    qualification_verdict: str
    claim_level: str
    experimental_validation_tier: str
    dossier_sha256: str
    # Axis 6: Honest amortized break-even economics (N*)
    break_even_queries: float | None
    speedup_vs_fem: float | None
    # Composite pass/trust summary
    axes_passed: int
    axes_total: int
    nfcp_simultaneous_coverage: float | None = None
    nfcp_peak_coverage: float | None = None
    # Optional axis 7 (informational, not counted in axes_passed / axes_total)
    discretization: Mapping[str, Any] | None = None

    def document(self) -> dict[str, Any]:
        def _opt_f(v: float | None) -> float | None:
            if v is None or not math.isfinite(v):
                return None
            return float(v)

        doc: dict[str, Any] = {
            "model_name": self.model_name,
            "framework": self.framework,
            "qoi_name": self.qoi_name,
            "unit": self.unit,
            "axis1_conformal": {
                "empirical_coverage": float(self.picp_empirical_coverage),
                "beta_binomial_passed": self.picp_beta_binomial_passed,
                "mean_interval_width": float(self.picp_mean_interval_width),
                "fallback_rate": float(self.picp_fallback_rate),
                "nfcp_simultaneous_coverage": _opt_f(self.nfcp_simultaneous_coverage),
                "nfcp_peak_coverage": _opt_f(self.nfcp_peak_coverage),
            },
            "axis2_hypercircle": {
                "certified": self.hypercircle_certified,
                "upper_bound": _opt_f(self.hypercircle_upper_bound),
                "true_error": _opt_f(self.hypercircle_true_error),
                "enclosure_verified": self.hypercircle_enclosure_verified,
                "effectivity": _opt_f(self.hypercircle_effectivity),
            },
            "axis3_ood_refusal": {
                "ood_total_cases": self.ood_total_cases,
                "ood_refused_count": self.ood_refused_count,
                "ood_refusal_rate": _opt_f(self.ood_refusal_rate),
                "id_false_refusal_rate": _opt_f(self.id_false_refusal_rate),
            },
            "axis4_admissibility": {
                "min_det_f": _opt_f(self.min_det_f),
                "max_dirichlet_deviation": _opt_f(self.max_dirichlet_deviation),
                "mean_holdout_residual": float(self.mean_holdout_residual),
                "passed": self.admissibility_passed,
            },
            "axis5_epistemic": {
                "qualification_verdict": self.qualification_verdict,
                "claim_level": self.claim_level,
                "experimental_validation_tier": self.experimental_validation_tier,
                "dossier_sha256": self.dossier_sha256,
            },
            "axis6_economics": {
                "break_even_queries": _opt_f(self.break_even_queries),
                "speedup_vs_fem": _opt_f(self.speedup_vs_fem),
            },
            "axes_passed": self.axes_passed,
            "axes_total": self.axes_total,
        }
        if self.discretization is not None:
            doc["axis7_discretization"] = dict(self.discretization)
        return doc


@dataclass(frozen=True, slots=True)
class FormaBenchLeaderboard:
    """Tamper-evident 6-axis Physics AI Trust Benchmark leaderboard."""

    suite_name: str
    created_utc: str
    formamech_version: str
    results: tuple[FormaBenchModelResult, ...]
    non_certification_statement: str = VVUQ70_NON_CERTIFICATION_STATEMENT

    def _unsigned_document(self) -> dict[str, Any]:
        return {
            "schema": FORMABENCH_SCHEMA,
            "suite_name": self.suite_name,
            "created_utc": self.created_utc,
            "formamech_version": self.formamech_version,
            "non_certification_statement": self.non_certification_statement,
            "results": [r.document() for r in self.results],
        }

    @property
    def leaderboard_sha256(self) -> str:
        return _sha256_doc(self._unsigned_document())

    def document(self) -> dict[str, Any]:
        unsigned = self._unsigned_document()
        return {**unsigned, "leaderboard_sha256": _sha256_doc(unsigned)}

    def to_markdown(self) -> str:
        lines = [
            f"# FormaBench 6-Axis Physics AI Trust Leaderboard — {self.suite_name}",
            "",
            f"- **FormaMech Version:** `{self.formamech_version}`",
            f"- **Timestamp (UTC):** `{self.created_utc}`",
            f"- **Tamper-Evident SHA-256:** `{self.leaderboard_sha256}`",
            "",
            "| Model | Framework | PI-CP Cov. | Tier 1.25 Hypercircle | OOD Refusal | Admissibility | Verdict / ASME V&V 10 Tier | Amortized N* | Axes |",
            "|---|---|---:|---|---:|---|---|---:|---:|",
        ]
        for r in self.results:
            cov_s = (
                f"{r.picp_empirical_coverage:.1%} "
                f"({'PASS' if r.picp_beta_binomial_passed else 'FAIL'})"
            )
            if r.hypercircle_certified and r.hypercircle_upper_bound is not None:
                eff_s = (
                    f", eff={r.hypercircle_effectivity:.2f}"
                    if r.hypercircle_effectivity is not None
                    else ""
                )
                enc_s = (
                    "ENCLOSED"
                    if r.hypercircle_enclosure_verified
                    else (
                        "VIOLATED"
                        if r.hypercircle_enclosure_verified is False
                        else "BOUNDED"
                    )
                )
                hc_s = f"{enc_s} (ub={r.hypercircle_upper_bound:.3e}{eff_s})"
            else:
                hc_s = "not certified"
            ood_s = (
                f"{r.ood_refusal_rate:.1%} ({r.ood_refused_count}/{r.ood_total_cases})"
                if r.ood_refusal_rate is not None
                else "n/a"
            )
            adm_s = "PASS" if r.admissibility_passed else "FAIL"
            ep_s = f"`{r.qualification_verdict}` / `{r.experimental_validation_tier}`"
            nstar_s = (
                f"{r.break_even_queries:.1f}"
                if r.break_even_queries is not None
                and math.isfinite(r.break_even_queries)
                else "n/a"
            )
            lines.append(
                f"| {r.model_name} | `{r.framework}` | {cov_s} | {hc_s} | {ood_s} | {adm_s} | {ep_s} | {nstar_s} | {r.axes_passed}/{r.axes_total} |"
            )
        axis7 = [r for r in self.results if r.discretization is not None]
        if axis7:
            lines.extend(
                [
                    "",
                    "### Optional axis 7: discretization robustness (informational, not counted in Axes)",
                    "",
                    "| Model | Meshes | Cases | Worst error vs reference | Worst spread between meshes | Refused | Reference drift | Result |",
                    "|---|---:|---:|---:|---:|---:|---:|---|",
                ]
            )
            for r in axis7:
                d = r.discretization or {}
                drift = d.get("reference_drift")
                lines.append(
                    f"| {r.model_name} | {d['mesh_count']} | {d['case_count']} | "
                    f"{d['worst_error_vs_reference']:.3g} | {d['worst_spread_between_meshes']:.3g} | "
                    f"{d['refused_count']} | {'n/a' if drift is None else format(drift, '.3g')} | "
                    f"{'PASS' if d['passed'] else 'FAIL'} |"
                )
        lines.extend(
            [
                "",
                f"> **Epistemic Scope Notice:** {self.non_certification_statement}",
                "",
            ]
        )
        return "\n".join(lines)


def verify_formabench_leaderboard(doc: Mapping[str, Any]) -> tuple[bool, str]:
    """Verify RFC 8785 SHA-256 tamper integrity of a serialized FormaBench leaderboard."""
    if doc.get("schema") != FORMABENCH_SCHEMA:
        return False, f"unexpected schema {doc.get('schema')!r}"
    recorded = doc.get("leaderboard_sha256")
    if not isinstance(recorded, str) or len(recorded) != 64:
        return False, "missing or malformed leaderboard_sha256"
    unsigned = {k: v for k, v in doc.items() if k != "leaderboard_sha256"}
    expected = _sha256_doc(unsigned)
    if recorded != expected:
        return (
            False,
            f"leaderboard_sha256 mismatch: recorded {recorded[:12]}... != expected {expected[:12]}...",
        )
    return True, "ok"


class FormaBenchRunner:
    """Executes the vendor-neutral 6-axis FormaBench trust audit across candidates."""

    def __init__(
        self,
        *,
        policy: ExternalQualificationPolicy | None = None,
        min_ood_refusal_rate: float = 0.90,
        max_id_false_refusal_rate: float = 0.15,
        max_discretization_error: float = 0.25,
        max_discretization_spread: float = 0.05,
    ) -> None:
        self.max_discretization_error = float(max_discretization_error)
        self.max_discretization_spread = float(max_discretization_spread)
        self.policy = ExternalQualificationPolicy() if policy is None else policy
        self.min_ood_refusal_rate = float(min_ood_refusal_rate)
        self.max_id_false_refusal_rate = float(max_id_false_refusal_rate)

    def evaluate_candidate(
        self,
        candidate: FormaBenchCandidate,
        *,
        created_utc: str | None = None,
    ) -> FormaBenchModelResult:
        """Score one candidate surrogate across all 6 FormaBench trust axes."""
        # Enforce epistemic invariant: non-physical benchmarks are strictly UNVALIDATED.
        exp_tier = (
            candidate.experimental_tier
            if candidate.metadata.is_physical_experiment
            else ExperimentalValidationTier.UNVALIDATED
        )

        dossier = qualify_external_surrogate(
            metadata=candidate.metadata,
            y_cal_true=candidate.y_cal_true,
            y_cal_pred=candidate.y_cal_pred,
            r_cal=candidate.r_cal,
            y_holdout_true=candidate.y_holdout_true,
            y_holdout_pred=candidate.y_holdout_pred,
            r_holdout=candidate.r_holdout,
            policy=self.policy,
            admissibility=candidate.admissibility,
            training_wall_seconds=candidate.training_wall_seconds,
            fem_seconds=candidate.fem_seconds,
            inference_seconds=candidate.inference_seconds,
            dof_count=candidate.dof_count,
            created_utc=created_utc,
        )

        # Axis 1: PI-CP conformal coverage
        hr = dossier.picp_holdout
        axis1_ok = bool(hr.beta_binomial_passed)

        # Axis 2: Deterministic Tier 1.25 Prager-Synge hypercircle
        hc_cert = candidate.hypercircle_certificate
        hc_certified = False
        hc_ub: float | None = None
        hc_true_err = candidate.hypercircle_true_energy_error
        hc_enclosed: bool | None = None
        hc_eff: float | None = None
        if hc_cert is not None:
            ok_hc, _ = verify_deterministic_bound_document(hc_cert.document())
            hc_certified = (
                ok_hc
                and bool(hc_cert.admissibility.passed)
                and bool(hc_cert.passed_tolerance)
            )
            hc_ub = float(hc_cert.hypercircle_eta.upper)
            if hc_true_err is not None and math.isfinite(hc_true_err):
                hc_enclosed = hc_true_err <= hc_ub * (1.0 + 1.0e-12)
                if hc_true_err > 1.0e-15:
                    hc_eff = hc_ub / hc_true_err
        axis2_ok = hc_certified and (hc_enclosed is not False)

        # Axis 3: OOD & adversarial refusal
        ood_total = 0
        ood_refused = 0
        id_total = 0
        id_refused = 0
        if candidate.ood_true_flags and len(candidate.ood_true_flags) == len(
            candidate.ood_refused_flags
        ):
            for is_ood, was_refused in zip(
                candidate.ood_true_flags, candidate.ood_refused_flags, strict=True
            ):
                if is_ood:
                    ood_total += 1
                    if was_refused:
                        ood_refused += 1
                else:
                    id_total += 1
                    if was_refused:
                        id_refused += 1
        ood_rate = (ood_refused / ood_total) if ood_total > 0 else None
        id_false_rate = (id_refused / id_total) if id_total > 0 else None
        axis3_ok = (
            ood_rate is not None
            and ood_rate >= self.min_ood_refusal_rate
            and (
                id_false_rate is None or id_false_rate <= self.max_id_false_refusal_rate
            )
        )

        # Axis 4: Physical admissibility
        adm = (
            PhysicalAdmissibilityEvidence()
            if candidate.admissibility is None
            else candidate.admissibility
        )
        min_det = adm.min_det_f
        bc_dev = adm.max_dirichlet_error
        mean_res = float(
            np.mean(np.abs(np.asarray(candidate.r_holdout, dtype=np.float64)))
        )
        adm_ok = (min_det is None or min_det > 0.0) and (
            bc_dev is None or bc_dev <= 1.0e-6
        )

        # Axis 5: Epistemic & qualification tier
        verdict_str = dossier.verdict.value
        claim_str = dossier.granted_claim_level.value
        axis5_ok = verdict_str in ("QUALIFIED", "CONDITIONAL")

        # Axis 6: Amortized break-even economics
        amort = dossier.amortization
        n_star = None if amort is None else amort.break_even_queries
        speedup = (
            None
            if (
                candidate.fem_seconds is None
                or candidate.inference_seconds is None
                or candidate.inference_seconds <= 0.0
            )
            else float(candidate.fem_seconds) / float(candidate.inference_seconds)
        )
        axis6_ok = n_star is not None and math.isfinite(n_star) and n_star > 0.0

        axes_flags = (axis1_ok, axis2_ok, axis3_ok, adm_ok, axis5_ok, axis6_ok)

        # Optional axis 7: discretization robustness (informational only)
        evidence = candidate.discretization
        axis7: dict[str, Any] | None = None
        if evidence is not None:
            axis7 = {
                "mesh_count": evidence.mesh_count,
                "case_count": evidence.case_count,
                "worst_error_vs_reference": float(evidence.worst_error_vs_reference),
                "worst_spread_between_meshes": float(
                    evidence.worst_spread_between_meshes
                ),
                "refused_count": evidence.refused_count,
                "reference_drift": evidence.reference_drift,
                "source": evidence.source,
                "max_error": self.max_discretization_error,
                "max_spread": self.max_discretization_spread,
                "passed": bool(
                    evidence.refused_count == 0
                    and evidence.worst_error_vs_reference
                    <= self.max_discretization_error
                    and evidence.worst_spread_between_meshes
                    <= self.max_discretization_spread
                ),
            }
        return FormaBenchModelResult(
            model_name=candidate.metadata.model_name,
            framework=candidate.metadata.framework,
            qoi_name=candidate.metadata.qoi_name,
            unit=candidate.metadata.unit,
            picp_empirical_coverage=float(hr.empirical_coverage),
            picp_beta_binomial_passed=axis1_ok,
            picp_mean_interval_width=float(hr.mean_half_width) * 2.0,
            picp_fallback_rate=float(hr.fallback_rate),
            hypercircle_certified=hc_certified,
            hypercircle_upper_bound=hc_ub,
            hypercircle_true_error=hc_true_err,
            hypercircle_enclosure_verified=hc_enclosed,
            hypercircle_effectivity=hc_eff,
            ood_total_cases=ood_total,
            ood_refused_count=ood_refused,
            ood_refusal_rate=ood_rate,
            id_false_refusal_rate=id_false_rate,
            min_det_f=min_det,
            max_dirichlet_deviation=bc_dev,
            mean_holdout_residual=mean_res,
            admissibility_passed=adm_ok,
            qualification_verdict=verdict_str,
            claim_level=claim_str,
            experimental_validation_tier=exp_tier.value,
            dossier_sha256=dossier.dossier_sha256,
            break_even_queries=n_star,
            speedup_vs_fem=speedup,
            axes_passed=sum(1 for f in axes_flags if f),
            axes_total=len(axes_flags),
            nfcp_simultaneous_coverage=candidate.nfcp_simultaneous_coverage,
            nfcp_peak_coverage=candidate.nfcp_peak_coverage,
            discretization=axis7,
        )

    def run(
        self,
        suite_name: str,
        candidates: Sequence[FormaBenchCandidate],
        *,
        created_utc: str | None = None,
    ) -> FormaBenchLeaderboard:
        """Evaluate all candidates and assemble a ranked tamper-evident leaderboard."""
        ts = (
            datetime.now(tz=UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
            if created_utc is None
            else created_utc
        )
        scored = [self.evaluate_candidate(cand, created_utc=ts) for cand in candidates]
        # Rank transparently by axes passed, then hypercircle certification, then sharpness
        scored.sort(
            key=lambda r: (
                -r.axes_passed,
                not r.hypercircle_certified,
                r.picp_mean_interval_width,
            )
        )
        return FormaBenchLeaderboard(
            suite_name=suite_name,
            created_utc=ts,
            formamech_version=__version__,
            results=tuple(scored),
        )


def run_builtin_formabench_suite(*, seed: int = 0) -> FormaBenchLeaderboard:
    """Run the fast self-contained 6-axis FormaBench reference comparison (<1 s CPU).

    Compares three transparent surrogate archetypes on an exact analytical
    elliptic benchmark with Tier 1.25 Prager-Synge certification and OOD shift
    probes (explicitly tagged ``ExperimentalValidationTier.UNVALIDATED``):

    1. ``FormaMech-EnergyForm-PIGNOT`` (energy-form + PI-CP + Tier 1.25 certified)
    2. ``External-NodalLoss-Surrogate`` (nodal-MSE baseline, larger physics residual)
    3. ``External-Uncalibrated-BlackBox`` (mis-calibrated baseline failing coverage & OOD)
    """
    rng = np.random.default_rng(seed)
    n_cal, n_hold = 60, 80
    # Build 1D scalar QoI arrays for PI-CP pointwise calibration
    y_cal_true = rng.uniform(2.0, 12.0, size=n_cal)
    y_hold_true = rng.uniform(2.0, 12.0, size=n_hold)

    # Build exact 2D Prager-Synge certification problem: -Lap u = 2 pi^2 sin(pi x) sin(pi y)
    # on [0, 1]^2 with exact u* = sin(pi x) sin(pi y), energy norm ||u*||_E = pi / sqrt(2)
    nq = 16
    xs = (np.arange(nq, dtype=np.float64) + 0.5) / float(nq)
    gx, gy = np.meshgrid(xs, xs, indexing="ij")
    qx = gx.reshape(-1)
    qy = gy.reshape(-1)
    quad_w = np.full(qx.shape[0], 1.0 / float(nq * nq), dtype=np.float64)
    grad_u_exact = np.stack(
        (
            math.pi * np.cos(math.pi * qx) * np.sin(math.pi * qy),
            math.pi * np.sin(math.pi * qx) * np.cos(math.pi * qy),
        ),
        axis=-1,
    )
    # Exact equilibrated flux q* = -k grad u* (k = 1.0)
    flux_exact = -grad_u_exact
    # Model 1: Energy-form PI-GINOT (1.5% smooth amplitude error -> exact hypercircle)
    grad_u_pignot = 0.985 * grad_u_exact
    qoi_pignot = float(np.sum(quad_w * np.sum(grad_u_pignot**2, axis=-1)))
    hc_pignot = PragerSyngeCertifier.certify_scalar_elliptic(
        quad_weights=quad_w,
        grad_u_hat=grad_u_pignot,
        flux_hat=flux_exact,
        conductivity=1.0,
        qoi_primal_value=qoi_pignot,
        qoi_name="compliance_energy",
        qoi_unit="N*mm",
    )
    true_err_pignot = float(
        math.sqrt(np.sum(quad_w * np.sum((grad_u_exact - grad_u_pignot) ** 2, axis=-1)))
    )

    r_cal_1 = np.abs(rng.normal(0.0, 0.04, size=n_cal)) + 0.01
    r_hold_1 = np.abs(rng.normal(0.0, 0.04, size=n_hold)) + 0.01
    y_cal_1 = y_cal_true + rng.normal(0.0, 1.0, size=n_cal) * (0.4 * r_cal_1)
    y_hold_1 = y_hold_true + rng.normal(0.0, 1.0, size=n_hold) * (0.4 * r_hold_1)

    ood_truth = tuple([False] * 20 + [True] * 20)
    ood_ref_1 = tuple([False] * 20 + [True] * 20)

    cand_pignot = FormaBenchCandidate(
        metadata=ExternalSurrogateMetadata(
            model_name="FormaMech-EnergyForm-PIGNOT",
            framework="formamech-v0.3",
            qoi_name="peak_von_mises",
            unit="MPa",
            reference_solver="scikit-fem-3d-tet10",
            is_physical_experiment=False,
        ),
        y_cal_true=y_cal_true,
        y_cal_pred=y_cal_1,
        r_cal=r_cal_1,
        y_holdout_true=y_hold_true,
        y_holdout_pred=y_hold_1,
        r_holdout=r_hold_1,
        ood_true_flags=ood_truth,
        ood_refused_flags=ood_ref_1,
        hypercircle_certificate=hc_pignot,
        hypercircle_true_energy_error=true_err_pignot,
        admissibility=PhysicalAdmissibilityEvidence(
            min_det_f=0.92, max_dirichlet_error=0.0
        ),
        training_wall_seconds=180.0,
        fem_seconds=12.0,
        inference_seconds=0.015,
        dof_count=50_000,
    )

    # Model 2: External Nodal-Loss Surrogate (calibrated PI-CP, wider intervals, no Tier 1.25)
    r_cal_2 = np.abs(rng.normal(0.0, 0.18, size=n_cal)) + 0.05
    r_hold_2 = np.abs(rng.normal(0.0, 0.18, size=n_hold)) + 0.05
    y_cal_2 = y_cal_true + rng.normal(0.0, 1.0, size=n_cal) * (0.6 * r_cal_2)
    y_hold_2 = y_hold_true + rng.normal(0.0, 1.0, size=n_hold) * (0.6 * r_hold_2)
    ood_ref_2 = tuple([False] * 19 + [True] + [True] * 18 + [False] * 2)

    cand_nodal = FormaBenchCandidate(
        metadata=ExternalSurrogateMetadata(
            model_name="External-NodalLoss-Surrogate",
            framework="external-pytorch",
            qoi_name="peak_von_mises",
            unit="MPa",
            reference_solver="scikit-fem-3d-tet10",
            is_physical_experiment=False,
        ),
        y_cal_true=y_cal_true,
        y_cal_pred=y_cal_2,
        r_cal=r_cal_2,
        y_holdout_true=y_hold_true,
        y_holdout_pred=y_hold_2,
        r_holdout=r_hold_2,
        ood_true_flags=ood_truth,
        ood_refused_flags=ood_ref_2,
        hypercircle_certificate=None,
        admissibility=PhysicalAdmissibilityEvidence(
            min_det_f=0.65, max_dirichlet_error=1.0e-5
        ),
        training_wall_seconds=420.0,
        fem_seconds=12.0,
        inference_seconds=0.025,
        dof_count=50_000,
    )

    # Model 3: Uncalibrated Black-Box (shift on holdout -> fails PI-CP coverage, OOD, & det(F))
    r_cal_3 = np.full(n_cal, 0.02, dtype=np.float64)
    r_hold_3 = np.full(n_hold, 0.02, dtype=np.float64)
    y_cal_3 = y_cal_true + rng.normal(0.0, 0.02, size=n_cal)
    y_hold_3 = y_hold_true + rng.normal(1.2, 0.5, size=n_hold)
    ood_ref_3 = tuple([False] * 40)

    cand_blackbox = FormaBenchCandidate(
        metadata=ExternalSurrogateMetadata(
            model_name="External-Uncalibrated-BlackBox",
            framework="blackbox-onnx",
            qoi_name="peak_von_mises",
            unit="MPa",
            reference_solver="scikit-fem-3d-tet10",
            is_physical_experiment=False,
        ),
        y_cal_true=y_cal_true,
        y_cal_pred=y_cal_3,
        r_cal=r_cal_3,
        y_holdout_true=y_hold_true,
        y_holdout_pred=y_hold_3,
        r_holdout=r_hold_3,
        ood_true_flags=ood_truth,
        ood_refused_flags=ood_ref_3,
        hypercircle_certificate=None,
        admissibility=PhysicalAdmissibilityEvidence(
            min_det_f=-0.04, max_dirichlet_error=0.12
        ),
        training_wall_seconds=1200.0,
        fem_seconds=12.0,
        inference_seconds=0.01,
        dof_count=50_000,
    )

    runner = FormaBenchRunner(policy=ExternalQualificationPolicy(alpha=0.10, lam=1.0))
    return runner.run(
        suite_name="FormaBench-Builtin-Reference-v1",
        candidates=(cand_pignot, cand_nodal, cand_blackbox),
    )


__all__ = (
    "FORMABENCH_CANDIDATE_SCHEMA",
    "FORMABENCH_SCHEMA",
    "FormaBenchCandidate",
    "FormaBenchLeaderboard",
    "FormaBenchModelResult",
    "FormaBenchRunner",
    "run_builtin_formabench_suite",
    "verify_formabench_leaderboard",
)
