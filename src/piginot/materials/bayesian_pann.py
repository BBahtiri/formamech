"""Polyconvex-preserving Bayesian PANN Laplace posterior & Next-Test Planner (W2.4).

Constructs a diagonal Gauss-Newton / Laplace posterior directly in the
**unconstrained parameter space** of :class:`PolyconvexNeuralMaterial`. Because
every unconstrained parameter vector maps via ``softplus`` weights and exact
reference-state subtraction to a strictly polyconvex, objective, coercive
strain-energy density with ``W(I) = 0`` and ``P(I) = 0``, **100% of posterior
samples satisfy all continuum-mechanics admissibility axioms**.

Provides:
* :class:`BayesianPannPosterior`: posterior sampling + predictive mean/std
  stress intervals feeding directly into ASME V&V 10 ``u_input``.
* :func:`recommend_next_lab_test`: ranks unseen physical deformation modes
  (uniaxial, equibiaxial, pure shear, biaxial 2:1, compression) by epistemic
  predictive uncertainty to guide minimum-coupon active lab testing.
"""

from __future__ import annotations

import copy
import hashlib
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Final

import numpy as np
import torch
from numpy.typing import NDArray

from piginot.contracts.canonical import canonical_json_bytes
from piginot.materials.neural_polyconvex import PolyconvexNeuralMaterial

FloatArray = NDArray[np.float64]
BAYESIAN_PANN_SCHEMA: Final = "formamech.bayesian-pann-posterior-v1"


@dataclass(frozen=True, slots=True)
class NextLabTestRecommendation:
    """Ranked candidate physical coupon test maximizing material information gain."""

    mode_name: str
    epistemic_std_mpa: float
    mean_stress_mpa: float
    relative_uncertainty: float
    priority_rank: int
    rationale: str

    def document(self) -> dict[str, Any]:
        return {
            "mode_name": self.mode_name,
            "epistemic_std_mpa": float(self.epistemic_std_mpa),
            "mean_stress_mpa": float(self.mean_stress_mpa),
            "relative_uncertainty": float(self.relative_uncertainty),
            "priority_rank": self.priority_rank,
            "rationale": self.rationale,
        }


class BayesianPannPosterior:
    """Diagonal Gauss-Newton Laplace posterior over unconstrained PANN parameters."""

    def __init__(
        self,
        map_model: PolyconvexNeuralMaterial,
        posterior_std_flat: FloatArray,
        *,
        prior_precision: float,
        noise_std_mpa: float,
        n_calibration_points: int,
    ) -> None:
        self.map_model = copy.deepcopy(map_model)
        self.posterior_std_flat = np.asarray(posterior_std_flat, dtype=np.float64)
        self.prior_precision = float(prior_precision)
        self.noise_std_mpa = float(noise_std_mpa)
        self.n_calibration_points = int(n_calibration_points)

        with torch.no_grad():
            self._map_flat: FloatArray = (
                torch.cat([p.detach().reshape(-1) for p in self.map_model.parameters()])
                .cpu()
                .numpy()
                .astype(np.float64)
            )

    def _model_from_flat(self, flat_vec: FloatArray) -> PolyconvexNeuralMaterial:
        draw = copy.deepcopy(self.map_model)
        offset = 0
        with torch.no_grad():
            for p in draw.parameters():
                numel = p.numel()
                chunk = torch.tensor(
                    flat_vec[offset : offset + numel].reshape(p.shape),
                    dtype=p.dtype,
                    device=p.device,
                )
                p.copy_(chunk)
                offset += numel
        return draw

    def sample_models(
        self,
        n_samples: int = 16,
        *,
        seed: int = 0,
    ) -> list[PolyconvexNeuralMaterial]:
        """Draw ``n_samples`` strictly polyconvex, zero-anchored PANN realizations."""
        rng = np.random.default_rng(seed)
        models: list[PolyconvexNeuralMaterial] = []
        for _ in range(int(n_samples)):
            eps = rng.normal(0.0, 1.0, size=self._map_flat.shape)
            flat_draw = self._map_flat + eps * self.posterior_std_flat
            models.append(self._model_from_flat(flat_draw))
        return models

    def predict_stress_moments(
        self,
        deformation_f: torch.Tensor,
        *,
        n_samples: int = 16,
        seed: int = 0,
    ) -> tuple[FloatArray, FloatArray]:
        """Return ``(mean_P, std_P)`` of shape ``(..., 3, 3)`` and feed ASME V&V 10 ``u_input``."""
        draws = self.sample_models(n_samples=n_samples, seed=seed)
        preds = [
            m.first_piola(deformation_f).detach().cpu().numpy().astype(np.float64)
            for m in draws
        ]
        stack = np.stack(preds, axis=0)
        return np.mean(stack, axis=0), np.std(stack, axis=0)

    def estimate_vv10_u_input_mpa(
        self,
        deformation_f: torch.Tensor,
        *,
        n_samples: int = 16,
        seed: int = 0,
    ) -> float:
        """Compute scalar ASME V&V 10 ``u_input`` (RMS epistemic stress std in MPa)."""
        _, std_p = self.predict_stress_moments(
            deformation_f, n_samples=n_samples, seed=seed
        )
        return float(np.sqrt(np.mean(std_p**2)))

    def document(self) -> dict[str, Any]:
        body = {
            "schema": BAYESIAN_PANN_SCHEMA,
            "parameter_count": int(self._map_flat.size),
            "prior_precision": self.prior_precision,
            "noise_std_mpa": self.noise_std_mpa,
            "n_calibration_points": self.n_calibration_points,
            "mean_param_std": float(np.mean(self.posterior_std_flat)),
            "max_param_std": float(np.max(self.posterior_std_flat)),
        }
        body["receipt_sha256"] = hashlib.sha256(canonical_json_bytes(body)).hexdigest()
        return body


def fit_bayesian_pann_laplace(
    map_model: PolyconvexNeuralMaterial,
    f_calibration: torch.Tensor,
    *,
    noise_std_mpa: float = 0.15,
    prior_precision: float = 10.0,
) -> BayesianPannPosterior:
    """Fit diagonal Gauss-Newton Laplace posterior around a trained MAP PANN."""
    params = list(map_model.parameters())
    total_params = sum(p.numel() for p in params)
    hess_diag = np.zeros(total_params, dtype=np.float64)
    inv_var = 1.0 / max(float(noise_std_mpa) ** 2, 1.0e-12)

    # Diagonal Gauss-Newton Fisher information sum_n ||dP_n / dtheta||^2 / sigma^2
    n_pts = int(f_calibration.shape[0])
    for idx in range(n_pts):
        f_one = f_calibration[idx : idx + 1].detach().clone().requires_grad_(True)
        w_one = map_model.energy_density(f_one)
        (p_mat,) = torch.autograd.grad(w_one.sum(), f_one, create_graph=True)
        p_out = p_mat.reshape(-1)
        # Aggregate dominant axial/shear stress components for fast Fisher curvature
        for comp in (0, 4, 8, 1):
            grads = torch.autograd.grad(
                p_out[comp],
                params,
                retain_graph=(comp != 1),
                allow_unused=True,
            )
            flat_g = np.concatenate(
                [
                    (
                        np.zeros(p.numel(), dtype=np.float64)
                        if g is None
                        else g.detach().cpu().numpy().reshape(-1).astype(np.float64)
                    )
                    for p, g in zip(params, grads, strict=True)
                ]
            )
            hess_diag += inv_var * (flat_g**2)

    precision_diag = hess_diag + float(prior_precision)
    post_std = 1.0 / np.sqrt(np.maximum(precision_diag, 1.0e-12))
    # Cap per-parameter step std modestly so draws stay well-behaved in extreme tails
    post_std = np.minimum(post_std, 0.35)
    return BayesianPannPosterior(
        map_model=map_model,
        posterior_std_flat=post_std,
        prior_precision=prior_precision,
        noise_std_mpa=noise_std_mpa,
        n_calibration_points=n_pts,
    )


def default_candidate_lab_modes() -> dict[str, torch.Tensor]:
    """Standard continuum mechanics coupon test protocols for active lab planning."""
    modes: dict[str, list[FloatArray]] = {
        "uniaxial_tension": [
            np.diag([lam, 1.0 / np.sqrt(lam), 1.0 / np.sqrt(lam)])
            for lam in np.linspace(1.05, 1.45, 6)
        ],
        "equibiaxial_tension": [
            np.diag([lam, lam, 1.0 / (lam * lam)]) for lam in np.linspace(1.05, 1.35, 6)
        ],
        "pure_shear": [
            np.diag([lam, 1.0, 1.0 / lam]) for lam in np.linspace(1.05, 1.45, 6)
        ],
        "uniaxial_compression": [
            np.diag([lam, 1.0 / np.sqrt(lam), 1.0 / np.sqrt(lam)])
            for lam in np.linspace(0.70, 0.95, 6)
        ],
        "simple_shear": [
            np.array([[1.0, gam, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
            for gam in np.linspace(0.10, 0.50, 6)
        ],
    }
    return {
        k: torch.tensor(np.stack(v, axis=0), dtype=torch.float64)
        for k, v in modes.items()
    }


def recommend_next_lab_test(
    posterior: BayesianPannPosterior,
    *,
    candidate_modes: Mapping[str, torch.Tensor] | None = None,
    n_samples: int = 16,
    seed: int = 0,
) -> tuple[NextLabTestRecommendation, ...]:
    """Rank candidate lab coupon protocols by highest epistemic stress uncertainty."""
    modes = (
        default_candidate_lab_modes() if candidate_modes is None else candidate_modes
    )
    scored: list[tuple[float, str, float, float]] = []
    for name, f_batch in modes.items():
        mean_p, std_p = posterior.predict_stress_moments(
            f_batch, n_samples=n_samples, seed=seed
        )
        ep_std = float(np.sqrt(np.mean(std_p**2)))
        mean_mag = float(np.sqrt(np.mean(mean_p**2)))
        scored.append((ep_std, name, mean_mag, ep_std / max(mean_mag, 1.0e-6)))

    scored.sort(key=lambda item: -item[0])
    out: list[NextLabTestRecommendation] = []
    for rank, (ep_std, name, mean_mag, rel_u) in enumerate(scored, start=1):
        out.append(
            NextLabTestRecommendation(
                mode_name=name,
                epistemic_std_mpa=ep_std,
                mean_stress_mpa=mean_mag,
                relative_uncertainty=rel_u,
                priority_rank=rank,
                rationale=(
                    f"Rank #{rank}: {name} yields epistemic stress std = {ep_std:.3f} MPa "
                    f"(relative {rel_u * 100:.1f}%), maximizing information gain for next lab test."
                ),
            )
        )
    return tuple(out)


def verify_posterior_polyconvexity_invariants(
    posterior: BayesianPannPosterior,
    *,
    n_samples: int = 8,
    seed: int = 0,
) -> tuple[bool, float, float]:
    """Verify every Bayesian posterior draw satisfies W(I)=0, P(I)=0, and W(F)>=0."""
    eye = torch.eye(3, dtype=torch.float64).unsqueeze(0)
    probe = torch.tensor(
        [
            [[1.3, 0.1, 0.0], [0.0, 0.9, 0.0], [0.0, 0.0, 0.88]],
            [[0.85, 0.0, 0.0], [0.0, 1.2, 0.15], [0.0, 0.0, 1.0]],
        ],
        dtype=torch.float64,
    )
    max_w_ref = 0.0
    max_p_ref = 0.0
    all_ok = True
    for m in posterior.sample_models(n_samples=n_samples, seed=seed):
        w_ref = abs(float(m.energy_density(eye).item()))
        p_ref = float(torch.max(torch.abs(m.first_piola(eye))).item())
        w_pos = float(torch.min(m.energy_density(probe)).item())
        max_w_ref = max(max_w_ref, w_ref)
        max_p_ref = max(max_p_ref, p_ref)
        if w_ref > 1.0e-9 or p_ref > 1.0e-9 or w_pos < -1.0e-9:
            all_ok = False
    return all_ok, max_w_ref, max_p_ref


__all__ = (
    "BAYESIAN_PANN_SCHEMA",
    "BayesianPannPosterior",
    "NextLabTestRecommendation",
    "default_candidate_lab_modes",
    "fit_bayesian_pann_laplace",
    "recommend_next_lab_test",
    "verify_posterior_polyconvexity_invariants",
)
