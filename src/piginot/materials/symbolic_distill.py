"""Sparse polyconvex symbolic distillation from PANN to S25 energy formulas (W2.4).

Distills any trained :class:`~piginot.materials.neural_polyconvex.PolyconvexNeuralMaterial`
into a compact, human-auditable S25 whitelist :class:`~piginot.contracts.energy_formula.EnergyFormula`
(built-in ``yeoh`` or ``mooney_rivlin``) verified against multiaxial deformation
probes (uniaxial, equibiaxial, pure shear, and volumetric dilation) and admitted
through :func:`piginot.materials.admit`.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import Any, Final

import numpy as np
import torch
from numpy.typing import NDArray
from scipy.optimize import nnls  # type: ignore[import-untyped]

from piginot.contracts import CanonicalQuantity, MaterialSpec, Unit
from piginot.contracts.canonical import canonical_json_bytes
from piginot.materials.admission import admit
from piginot.materials.neural_polyconvex import PolyconvexNeuralMaterial

FloatArray = NDArray[np.float64]
SYMBOLIC_DISTILL_SCHEMA: Final = "formamech.symbolic-distill-v1"


@dataclass(frozen=True, slots=True)
class SymbolicDistillationResult:
    """Verified S25 symbolic formula distilled from a black-box neural PANN."""

    model_family: str  # "yeoh"
    material_spec: MaterialSpec
    parameters_mpa: dict[str, float]
    probe_r2: float
    probe_rmse_mpa: float
    admission_passed: bool
    receipt_sha256: str

    def document(self) -> dict[str, Any]:
        return {
            "schema": SYMBOLIC_DISTILL_SCHEMA,
            "model_family": self.model_family,
            "parameters_mpa": {k: float(v) for k, v in self.parameters_mpa.items()},
            "probe_r2": float(self.probe_r2),
            "probe_rmse_mpa": float(self.probe_rmse_mpa),
            "admission_passed": self.admission_passed,
            "receipt_sha256": self.receipt_sha256,
        }


def _multiaxial_probe_tensors() -> torch.Tensor:
    """Generate 48 finite-strain 3x3 F tensors across uniaxial, biaxial, shear & volumetric paths."""
    f_list: list[FloatArray] = []
    # Uniaxial stretches
    for lam in np.linspace(0.75, 1.55, 16):
        inv_s = 1.0 / np.sqrt(lam)
        f_list.append(np.diag([lam, inv_s, inv_s]))
    # Equibiaxial stretches
    for lam in np.linspace(0.85, 1.35, 12):
        f_list.append(np.diag([lam, lam, 1.0 / (lam * lam)]))
    # Simple shear
    for gam in np.linspace(-0.45, 0.45, 10):
        f = np.eye(3)
        f[0, 1] = gam
        f_list.append(f)
    # Volumetric dilation/compression
    for alpha in np.linspace(0.92, 1.10, 10):
        f_list.append(np.diag([alpha, alpha, alpha]))
    return torch.tensor(np.stack(f_list, axis=0), dtype=torch.float64)


def distill_pann_to_symbolic_yeoh(
    pann: PolyconvexNeuralMaterial,
    *,
    name: str = "distilled-hyperelastic",
) -> SymbolicDistillationResult:
    """Distill a trained :class:`PolyconvexNeuralMaterial` into the best admitted S25 law (Yeoh or Mooney-Rivlin)."""
    from piginot.physics import first_piola

    f_probes = _multiaxial_probe_tensors()
    p_target = pann.first_piola(f_probes).detach().cpu().numpy().reshape(-1)

    f_np = f_probes.detach().cpu().numpy()
    c_mat = np.einsum("nji,njk->nik", f_np, f_np)
    i1 = c_mat[:, 0, 0] + c_mat[:, 1, 1] + c_mat[:, 2, 2]
    tr_c2 = np.einsum("nij,nij->n", c_mat, c_mat)
    i2 = 0.5 * (i1 * i1 - tr_c2)
    j = np.linalg.det(f_np)
    finv_t = np.linalg.inv(f_np).transpose(0, 2, 1)

    jm23 = j ** (-2.0 / 3.0)
    jm43 = j ** (-4.0 / 3.0)
    i1bar = jm23 * i1
    d1 = i1bar - 3.0

    di1bar_df = jm23[:, None, None] * (
        2.0 * f_np - (2.0 / 3.0) * i1[:, None, None] * finv_t
    )
    fc = np.einsum("nik,nkj->nij", f_np, c_mat)
    di2_df = 2.0 * (i1[:, None, None] * f_np - fc)
    di2bar_df = jm43[:, None, None] * (
        di2_df - (4.0 / 3.0) * i2[:, None, None] * finv_t
    )

    p_c10 = di1bar_df.reshape(-1)
    p_c01 = di2bar_df.reshape(-1)
    p_c20 = ((2.0 * d1)[:, None, None] * di1bar_df).reshape(-1)
    p_c30 = ((3.0 * (d1**2))[:, None, None] * di1bar_df).reshape(-1)
    p_bulk = (((j - 1.0) * j)[:, None, None] * finv_t).reshape(-1)

    def _fit_candidate(
        family: str,
        cols: list[FloatArray],
        keys: tuple[str, ...],
    ) -> SymbolicDistillationResult:
        design = np.column_stack(cols)
        scales = np.maximum(np.linalg.norm(design, axis=0), 1.0e-12)
        c_sc, _ = nnls(design / scales[None, :], p_target)
        c_raw = c_sc / scales
        params = {k: float(v) for k, v in zip(keys, c_raw, strict=True)}
        if "c10" in params:
            params["c10"] = max(params["c10"], 1.0e-3)
        if "bulk_modulus" in params:
            params["bulk_modulus"] = max(params["bulk_modulus"], 1.0e-2)
        spec = MaterialSpec(
            name=f"{name}-{family}",
            model=family,
            properties={k: CanonicalQuantity(v, Unit.MPA) for k, v in params.items()},
        )
        adm = admit(spec)
        p_sym = first_piola(f_probes, spec).detach().cpu().numpy().reshape(-1)
        rmse = float(np.sqrt(np.mean((p_sym - p_target) ** 2)))
        ss_res = float(np.sum((p_sym - p_target) ** 2))
        ss_tot = max(float(np.sum((p_target - np.mean(p_target)) ** 2)), 1.0e-12)
        r2 = 1.0 - ss_res / ss_tot
        body = {
            "schema": SYMBOLIC_DISTILL_SCHEMA,
            "model_family": family,
            "parameters_mpa": params,
            "probe_r2": r2,
            "probe_rmse_mpa": rmse,
            "admission_passed": bool(adm.passed),
        }
        return SymbolicDistillationResult(
            model_family=family,
            material_spec=spec,
            parameters_mpa=params,
            probe_r2=r2,
            probe_rmse_mpa=rmse,
            admission_passed=bool(adm.passed),
            receipt_sha256=hashlib.sha256(canonical_json_bytes(body)).hexdigest(),
        )

    cand_yeoh = _fit_candidate(
        "yeoh", [p_c10, p_c20, p_c30, p_bulk], ("c10", "c20", "c30", "bulk_modulus")
    )
    cand_mr = _fit_candidate(
        "mooney_rivlin", [p_c10, p_c01, p_bulk], ("c10", "c01", "bulk_modulus")
    )
    if cand_mr.admission_passed and (
        not cand_yeoh.admission_passed or cand_mr.probe_r2 > cand_yeoh.probe_r2
    ):
        return cand_mr
    return cand_yeoh


__all__ = (
    "SYMBOLIC_DISTILL_SCHEMA",
    "SymbolicDistillationResult",
    "distill_pann_to_symbolic_yeoh",
)
