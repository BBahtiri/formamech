"""Unified Continuous Precision Dial (L0 / L1 / L2) for FormaMech 2.0 (W2.3).

Unifies instant certified neural serving, preconditioned exact FEM solving, and
immutable continual shadow-buffer logging behind a single API:

* **L0 (`L0_INSTANT_CERTIFIED`):** Instant surrogate + whole-domain NFCP bounds
  (and optional CRE check). Automatically escalates fail-closed to ``L1`` when
  an OOD flag triggers, uncertainty exceeds tolerance, or ``risk_tier="HIGH"``.
* **L1 (`L1_PRECONDITIONED_EXACT`):** Warm-started nonlinear 3D FEM / HINTS-PCG
  exact solve reaching ``< 1e-10`` discrete parity, paired with Tier 1.25 CRE.
* **L2 (`L2_ADAPTIVE_CONTINUAL`):** Executes ``L1`` exact verification and logs
  a hash-chained correction entry into :class:`ShadowCorrectionBuffer` for
  ADR-204 frozen-holdout-gated promotion into a new ``.fmb`` v2.0 archive.
"""

from __future__ import annotations

import hashlib
import time
from collections.abc import Callable
from dataclasses import dataclass
from enum import StrEnum
from typing import Any, Final

import numpy as np
from numpy.typing import NDArray

from piginot.bounds.nfcp import (
    NfcpFieldPrediction,
    NormalizedFunctionalConformalCalibrator,
)
from piginot.certify.hypercircle_3d_bridge import (
    Cre3DCertificationResult,
    certify_3d_elasticity_cre,
)
from piginot.contracts.canonical import canonical_json_bytes
from piginot.fem.backend_3d import FemRequest3D, FemResult3D, TorchFemBackend3D
from piginot.serving.shadow_buffer import ShadowCorrectionBuffer

FloatArray = NDArray[np.float64]
PRECISION_DIAL_SCHEMA: Final = "formamech.precision-dial-v1"


class DialLevel(StrEnum):
    """Continuous Precision Dial operating levels."""

    L0_INSTANT_CERTIFIED = "L0_INSTANT_CERTIFIED"
    L1_PRECONDITIONED_EXACT = "L1_PRECONDITIONED_EXACT"
    L2_ADAPTIVE_CONTINUAL = "L2_ADAPTIVE_CONTINUAL"


@dataclass(frozen=True, slots=True)
class PrecisionDialConfig:
    """Escalation, tolerance, and shadow-logging policy for :class:`PrecisionDialEngine`."""

    auto_escalate_on_ood: bool = True
    auto_escalate_on_high_risk: bool = True
    max_nfcp_half_width_mpa: float | None = None
    fem_solver_tolerance: float = 1.0e-10
    parent_manifest_sha256: str = "0" * 64
    # Build a stress in exact balance with the loads for the L0 energy interval, so
    # it is a bound. It costs one linear FEM solve; without it the L0 interval is an
    # estimate and its certificate does not pass.
    l0_balanced_stress: bool = True


@dataclass(frozen=True, slots=True)
class PrecisionDialResult:
    """Auditable response emitted by one Precision Dial evaluation."""

    dial_requested: DialLevel
    dial_executed: DialLevel
    escalated: bool
    escalation_reason: str
    nodal_displacement: FloatArray
    nodal_von_mises_mpa: FloatArray
    peak_von_mises_mpa: float
    nfcp_prediction: NfcpFieldPrediction | None
    cre_result: Cre3DCertificationResult | None
    fem_result: FemResult3D | None
    shadow_entry_sha256: str | None
    wall_ms: float

    @property
    def receipt_sha256(self) -> str:
        return hashlib.sha256(canonical_json_bytes(self.document())).hexdigest()

    def document(self) -> dict[str, Any]:
        return {
            "schema": PRECISION_DIAL_SCHEMA,
            "dial_requested": self.dial_requested.value,
            "dial_executed": self.dial_executed.value,
            "escalated": self.escalated,
            "escalation_reason": self.escalation_reason,
            "peak_von_mises_mpa": float(self.peak_von_mises_mpa),
            "nfcp": (
                None
                if self.nfcp_prediction is None
                else {
                    "verdict": self.nfcp_prediction.verdict,
                    "escalate_to_fem": self.nfcp_prediction.escalate_to_fem,
                    "peak_pred": float(self.nfcp_prediction.peak_pred),
                    "peak_upper_bound": float(self.nfcp_prediction.peak_upper_bound),
                    "max_half_width": float(self.nfcp_prediction.max_half_width),
                    "mean_half_width": float(self.nfcp_prediction.mean_half_width),
                    "reason": self.nfcp_prediction.reason,
                }
            ),
            "cre": None
            if self.cre_result is None
            else self.cre_result.bound.document(),
            "cre_dual_stress": None
            if self.cre_result is None
            else self.cre_result.dual_stress_document(),
            "fem_converged": None
            if self.fem_result is None
            else self.fem_result.converged,
            "fem_result_hash": None
            if self.fem_result is None
            else self.fem_result.result_hash,
            "shadow_entry_sha256": self.shadow_entry_sha256,
            "wall_ms": float(self.wall_ms),
        }


class PrecisionDialEngine:
    """Executes L0 / L1 / L2 queries over a 3D surrogate + exact FEM backend."""

    def __init__(
        self,
        *,
        surrogate_fn: Callable[[FemRequest3D], tuple[FloatArray, FloatArray]],
        nfcp_calibrator: NormalizedFunctionalConformalCalibrator | None = None,
        shadow_buffer: ShadowCorrectionBuffer | None = None,
        config: PrecisionDialConfig | None = None,
    ) -> None:
        self.surrogate_fn = surrogate_fn
        self.nfcp_calibrator = nfcp_calibrator
        self.shadow_buffer = shadow_buffer
        self.config = PrecisionDialConfig() if config is None else config
        self._fem_backend = TorchFemBackend3D()

    def evaluate(
        self,
        request: FemRequest3D,
        *,
        dial: DialLevel = DialLevel.L0_INSTANT_CERTIFIED,
        youngs_modulus_mpa: float,
        poisson_ratio: float,
        ood_flagged: bool = False,
        risk_tier: str = "MEDIUM",
        local_scale: FloatArray | None = None,
    ) -> PrecisionDialResult:
        """Serve a 3D physics request at the requested Precision Dial level."""
        t0 = time.perf_counter()
        u_surr, vm_surr = self.surrogate_fn(request)
        u_surr = np.asarray(u_surr, dtype=np.float64)
        vm_surr = np.asarray(vm_surr, dtype=np.float64)

        nfcp_pred: NfcpFieldPrediction | None = None
        if self.nfcp_calibrator is not None:
            nfcp_pred = self.nfcp_calibrator.predict(
                vm_surr, local_scale, ood_flagged=ood_flagged
            )

        executed = dial
        escalated = False
        reason = "Served at requested Precision Dial level."

        if dial is DialLevel.L0_INSTANT_CERTIFIED:
            if ood_flagged and self.config.auto_escalate_on_ood:
                executed = DialLevel.L1_PRECONDITIONED_EXACT
                escalated = True
                reason = "Fail-closed auto-escalation L0 -> L1: query flagged OOD."
            elif risk_tier.upper() == "HIGH" and self.config.auto_escalate_on_high_risk:
                executed = DialLevel.L1_PRECONDITIONED_EXACT
                escalated = True
                reason = "Auto-escalation L0 -> L1: ASME V&V 40 HIGH risk tier."
            elif nfcp_pred is not None and (
                nfcp_pred.escalate_to_fem
                or (
                    self.config.max_nfcp_half_width_mpa is not None
                    and nfcp_pred.max_half_width > self.config.max_nfcp_half_width_mpa
                )
            ):
                executed = DialLevel.L1_PRECONDITIONED_EXACT
                escalated = True
                reason = "Auto-escalation L0 -> L1: NFCP uncertainty band exceeded tolerance."

        if executed is DialLevel.L0_INSTANT_CERTIFIED:
            cre = certify_3d_elasticity_cre(
                request.mesh,
                u_surr,
                youngs_modulus_mpa=youngs_modulus_mpa,
                poisson_ratio=poisson_ratio,
                traction_bcs=request.traction_bcs,
                dirichlet_bcs=request.dirichlet_bcs,
                equilibrate=self.config.l0_balanced_stress,
            )
            return PrecisionDialResult(
                dial_requested=dial,
                dial_executed=DialLevel.L0_INSTANT_CERTIFIED,
                escalated=False,
                escalation_reason=reason,
                nodal_displacement=u_surr,
                nodal_von_mises_mpa=vm_surr,
                peak_von_mises_mpa=float(np.max(vm_surr)),
                nfcp_prediction=nfcp_pred,
                cre_result=cre,
                fem_result=None,
                shadow_entry_sha256=None,
                wall_ms=(time.perf_counter() - t0) * 1000.0,
            )

        # L1 or L2: warm-started exact 3D FEM solve using L0 surrogate displacement
        exact_req = FemRequest3D(
            request_id=request.request_id,
            mesh=request.mesh,
            material=request.material,
            dirichlet_bcs=request.dirichlet_bcs,
            traction_bcs=request.traction_bcs,
            load_steps=request.load_steps,
            solver_tolerance=max(
                self.config.fem_solver_tolerance, 1.0e-12 * max(youngs_modulus_mpa, 1.0)
            ),
            max_newton_iterations=request.max_newton_iterations,
            linear_solver=request.linear_solver,
        )
        fem_res = self._fem_backend.solve(exact_req, initial_displacement=u_surr)
        if not fem_res.converged:
            # Cold fallback if OOD warm-start was far from equilibrium
            fem_res = self._fem_backend.solve(exact_req)
        cre_l1 = certify_3d_elasticity_cre(
            request.mesh,
            fem_res.nodal_displacement,
            youngs_modulus_mpa=youngs_modulus_mpa,
            poisson_ratio=poisson_ratio,
            traction_bcs=request.traction_bcs,
            dirichlet_bcs=request.dirichlet_bcs,
        )

        shadow_sha: str | None = None
        if (
            executed is DialLevel.L2_ADAPTIVE_CONTINUAL
            and self.shadow_buffer is not None
        ):
            corr_norm = float(np.linalg.norm(fem_res.nodal_displacement - u_surr))
            l0_est = (
                float(nfcp_pred.max_half_width)
                if nfcp_pred is not None
                else float(np.linalg.norm(fem_res.nodal_von_mises_mpa - vm_surr))
            )
            entry = self.shadow_buffer.append(
                parent_manifest_sha256=self.config.parent_manifest_sha256,
                request_digest=exact_req.request_hash,
                l0_error_estimate=l0_est,
                l1_relative_residual=float(fem_res.final_residual_norm),
                correction_l2_norm=corr_norm,
            )
            shadow_sha = entry.entry_sha256

        return PrecisionDialResult(
            dial_requested=dial,
            dial_executed=executed,
            escalated=escalated,
            escalation_reason=reason,
            nodal_displacement=fem_res.nodal_displacement,
            nodal_von_mises_mpa=fem_res.nodal_von_mises_mpa,
            peak_von_mises_mpa=float(fem_res.peak_von_mises_mpa),
            nfcp_prediction=nfcp_pred,
            cre_result=cre_l1,
            fem_result=fem_res,
            shadow_entry_sha256=shadow_sha,
            wall_ms=(time.perf_counter() - t0) * 1000.0,
        )


__all__ = (
    "PRECISION_DIAL_SCHEMA",
    "DialLevel",
    "PrecisionDialConfig",
    "PrecisionDialEngine",
    "PrecisionDialResult",
)
