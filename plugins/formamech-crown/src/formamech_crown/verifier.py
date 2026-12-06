"""Mathematically sound IBP & linear-relaxation CROWN over reduced-basis CAD boxes (W3.4)."""

from __future__ import annotations

import hashlib
import itertools
import json
import math
from dataclasses import dataclass
from enum import StrEnum
from typing import Any, Final

import numpy as np
from numpy.typing import NDArray
from torch import nn

FloatArray = NDArray[np.float64]
CROWN_CERTIFICATE_SCHEMA: Final = "formamech.crown-reduced-basis-v1"


class CrownStatus(StrEnum):
    """Fail-closed status of reduced-basis continuous parametric envelope verification."""

    CERTIFIED = "CERTIFIED"
    ABSTAIN_VACUOUS = "ABSTAIN_VACUOUS"
    REFUSED_UNSUPPORTED_ARCHITECTURE = "REFUSED_UNSUPPORTED_ARCHITECTURE"


@dataclass(frozen=True, slots=True)
class ReducedBasisParamBox:
    """Continuous parametric CAD design envelope ``theta in [lower, upper]``."""

    names: tuple[str, ...]
    lower: FloatArray
    upper: FloatArray

    def __post_init__(self) -> None:
        if self.lower.ndim != 1 or self.upper.ndim != 1:
            raise ValueError("lower and upper bounds must be 1D arrays")
        if (
            self.lower.shape != self.upper.shape
            or len(self.names) != self.lower.shape[0]
        ):
            raise ValueError("names, lower, and upper must have matching lengths")
        if bool(np.any(self.upper < self.lower)):
            raise ValueError("Every upper bound must satisfy upper >= lower")


@dataclass(frozen=True, slots=True)
class CrownVerificationConfig:
    """Configuration for reduced-basis IBP / CROWN & Gauss–Legendre certification."""

    subdivisions_per_dim: int = 1
    max_allowed_width: float | None = None
    quadrature_order: int = 3
    soundness_eps: float = 1.0e-12

    def __post_init__(self) -> None:
        if self.subdivisions_per_dim < 1:
            raise ValueError("subdivisions_per_dim must be >= 1")
        if self.quadrature_order < 1:
            raise ValueError("quadrature_order must be >= 1")


@dataclass(frozen=True, slots=True)
class CrownBoundCertificate:
    """Auditable continuous-box enclosure certificate from IBP + CROWN."""

    status: CrownStatus
    ibp_lower: FloatArray
    ibp_upper: FloatArray
    crown_lower: FloatArray
    crown_upper: FloatArray
    quadrature_mean: FloatArray
    tightening_ratio: float  # crown_width / ibp_width (<= 1.0)
    sub_boxes_evaluated: int
    reason: str
    receipt_sha256: str

    def document(self) -> dict[str, Any]:
        return {
            "schema": CROWN_CERTIFICATE_SCHEMA,
            "status": self.status.value,
            "ibp_lower": [float(v) for v in self.ibp_lower],
            "ibp_upper": [float(v) for v in self.ibp_upper],
            "crown_lower": [float(v) for v in self.crown_lower],
            "crown_upper": [float(v) for v in self.crown_upper],
            "quadrature_mean": [float(v) for v in self.quadrature_mean],
            "tightening_ratio": float(self.tightening_ratio),
            "sub_boxes_evaluated": self.sub_boxes_evaluated,
            "reason": self.reason,
            "receipt_sha256": self.receipt_sha256,
        }


def _sha256_json(obj: Any) -> str:
    raw = json.dumps(obj, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def _extract_reduced_basis_layers(
    model: nn.Module,
) -> tuple[bool, list[tuple[FloatArray, FloatArray, str]], str]:
    """Validate model is a compact reduced-basis MLP (no cross-attention / transformers)."""
    if not isinstance(model, nn.Sequential):
        return (
            False,
            [],
            f"ADR-205 refusal: expected compact reduced-basis nn.Sequential, got {type(model).__name__}",
        )

    layers: list[tuple[FloatArray, FloatArray, str]] = []
    pending: nn.Linear | None = None
    for mod in model:
        cls_name = type(mod).__name__
        if "Attention" in cls_name or "Transformer" in cls_name or "Slice" in cls_name:
            return (
                False,
                [],
                f"ADR-205 refusal: cross-attention/transformer module {cls_name!r} is explicitly out of scope for IBP/CROWN",
            )
        if isinstance(mod, nn.Linear):
            if pending is not None:
                w = pending.weight.detach().cpu().numpy().astype(np.float64)
                b = (
                    pending.bias.detach().cpu().numpy().astype(np.float64)
                    if pending.bias is not None
                    else np.zeros(pending.out_features, dtype=np.float64)
                )
                layers.append((w, b, "linear"))
            pending = mod
        elif isinstance(mod, (nn.ReLU, nn.Tanh)):
            if pending is None:
                return (False, [], "Activation must follow nn.Linear")
            act = "relu" if isinstance(mod, nn.ReLU) else "tanh"
            w = pending.weight.detach().cpu().numpy().astype(np.float64)
            b = (
                pending.bias.detach().cpu().numpy().astype(np.float64)
                if pending.bias is not None
                else np.zeros(pending.out_features, dtype=np.float64)
            )
            layers.append((w, b, act))
            pending = None
        else:
            return (
                False,
                [],
                f"ADR-205 refusal: unsupported module {cls_name!r} for exact IBP/CROWN relaxation",
            )

    if pending is not None:
        w = pending.weight.detach().cpu().numpy().astype(np.float64)
        b = (
            pending.bias.detach().cpu().numpy().astype(np.float64)
            if pending.bias is not None
            else np.zeros(pending.out_features, dtype=np.float64)
        )
        layers.append((w, b, "linear"))

    if not layers:
        return (False, [], "Model contains no nn.Linear layers")
    return (True, layers, "OK")


def _activation_linear_relaxation(
    l_vec: FloatArray,
    u_vec: FloatArray,
    act: str,
    eps: float,
) -> tuple[FloatArray, FloatArray, FloatArray, FloatArray]:
    """Return sound linear bounds ``alpha_l * z + beta_l <= act(z) <= alpha_u * z + beta_u``."""
    n = l_vec.shape[0]
    a_l = np.zeros(n, dtype=np.float64)
    b_l = np.zeros(n, dtype=np.float64)
    a_u = np.zeros(n, dtype=np.float64)
    b_u = np.zeros(n, dtype=np.float64)

    if act == "linear":
        a_l[:] = 1.0
        a_u[:] = 1.0
        return (a_l, b_l, a_u, b_u)

    for i in range(n):
        lo = float(l_vec[i])
        hi = float(u_vec[i])
        if act == "relu":
            if lo >= 0.0:
                a_l[i] = a_u[i] = 1.0
            elif hi <= 0.0:
                a_l[i] = a_u[i] = 0.0
            else:
                slope = hi / (hi - lo)
                a_u[i] = slope
                b_u[i] = -slope * lo + eps
                # Minimum-area lower bound choice
                a_l[i] = 1.0 if hi >= -lo else 0.0
                b_l[i] = -eps
        elif act == "tanh":
            t_lo = math.tanh(lo)
            t_hi = math.tanh(hi)
            if hi - lo <= 1.0e-12:
                mid = 0.5 * (lo + hi)
                slope = 1.0 - math.tanh(mid) ** 2
                a_l[i] = a_u[i] = slope
                b_l[i] = math.tanh(mid) - slope * mid - eps
                b_u[i] = math.tanh(mid) - slope * mid + eps
            elif lo >= 0.0:
                # Strictly concave on [lo, hi]
                slope_s = (t_hi - t_lo) / (hi - lo)
                a_l[i] = slope_s
                b_l[i] = t_lo - slope_s * lo - eps
                mid = 0.5 * (lo + hi)
                t_m = math.tanh(mid)
                slope_t = 1.0 - t_m * t_m
                a_u[i] = slope_t
                b_u[i] = t_m - slope_t * mid + eps
            elif hi <= 0.0:
                # Strictly convex on [lo, hi]
                slope_s = (t_hi - t_lo) / (hi - lo)
                a_u[i] = slope_s
                b_u[i] = t_lo - slope_s * lo + eps
                mid = 0.5 * (lo + hi)
                t_m = math.tanh(mid)
                slope_t = 1.0 - t_m * t_m
                a_l[i] = slope_t
                b_l[i] = t_m - slope_t * mid - eps
            else:
                # Straddles 0: exact closed-form parallel strip using sech^2(z*) = slope_s
                slope_s = (t_hi - t_lo) / (hi - lo)
                cand = [lo, hi]
                if 0.0 < slope_s < 1.0:
                    z_star = math.acosh(1.0 / math.sqrt(slope_s))
                    if lo < -z_star < hi:
                        cand.append(-z_star)
                    if lo < z_star < hi:
                        cand.append(z_star)
                res_vals = [math.tanh(z) - slope_s * z for z in cand]
                a_l[i] = a_u[i] = slope_s
                b_l[i] = min(res_vals) - eps
                b_u[i] = max(res_vals) + eps
        else:
            raise ValueError(f"Unsupported activation {act!r}")

    return (a_l, b_l, a_u, b_u)


def _eval_box_ibp_and_crown(
    layers: list[tuple[FloatArray, FloatArray, str]],
    lo_in: FloatArray,
    hi_in: FloatArray,
    eps: float,
) -> tuple[FloatArray, FloatArray, FloatArray, FloatArray]:
    """Compute both forward IBP and backward linear-relaxation CROWN on one box."""
    # 1. Forward IBP pass recording pre-activation intervals [z_l, z_u]
    pre_bounds: list[tuple[FloatArray, FloatArray]] = []
    cur_l = lo_in.copy()
    cur_u = hi_in.copy()
    for w, b, act in layers:
        c = 0.5 * (cur_l + cur_u)
        r = 0.5 * (cur_u - cur_l)
        wc = w @ c + b
        wr = np.abs(w) @ r
        z_l = wc - wr
        z_u = wc + wr
        pre_bounds.append((z_l, z_u))
        if act == "relu":
            cur_l = np.maximum(z_l, 0.0)
            cur_u = np.maximum(z_u, 0.0)
        elif act == "tanh":
            cur_l = np.tanh(z_l)
            cur_u = np.tanh(z_u)
        else:
            cur_l = z_l
            cur_u = z_u

    ibp_l = cur_l
    ibp_u = cur_u

    # 2. Backward CROWN substitution from final layer back to input box
    out_dim = layers[-1][0].shape[0]
    a_u_mat: FloatArray = np.eye(out_dim, dtype=np.float64)
    a_l_mat: FloatArray = np.eye(out_dim, dtype=np.float64)
    c_u_vec: FloatArray = np.zeros(out_dim, dtype=np.float64)
    c_l_vec: FloatArray = np.zeros(out_dim, dtype=np.float64)

    # Apply final layer activation relaxation if final layer is nonlinear
    last_act = layers[-1][2]
    if last_act != "linear":
        al, bl, au, bu = _activation_linear_relaxation(
            pre_bounds[-1][0], pre_bounds[-1][1], last_act, eps
        )
        c_u_vec = c_u_vec + bu
        a_u_mat = np.diag(au)
        c_l_vec = c_l_vec + bl
        a_l_mat = np.diag(al)

    for k in range(len(layers) - 1, -1, -1):
        w, b, _ = layers[k]
        # Back-propagate through affine z^(k) = W a^(k-1) + b
        c_u_vec = c_u_vec + a_u_mat @ b
        a_u_mat = a_u_mat @ w
        c_l_vec = c_l_vec + a_l_mat @ b
        a_l_mat = a_l_mat @ w

        if k > 0:
            prev_act = layers[k - 1][2]
            al, bl, au, bu = _activation_linear_relaxation(
                pre_bounds[k - 1][0], pre_bounds[k - 1][1], prev_act, eps
            )
            au_pos = np.maximum(a_u_mat, 0.0)
            au_neg = np.minimum(a_u_mat, 0.0)
            c_u_vec = c_u_vec + au_pos @ bu + au_neg @ bl
            a_u_mat = au_pos * au[None, :] + au_neg * al[None, :]

            al_pos = np.maximum(a_l_mat, 0.0)
            al_neg = np.minimum(a_l_mat, 0.0)
            c_l_vec = c_l_vec + al_pos @ bl + al_neg @ bu
            a_l_mat = al_pos * al[None, :] + al_neg * au[None, :]

    c0 = 0.5 * (lo_in + hi_in)
    r0 = 0.5 * (hi_in - lo_in)
    crown_u = a_u_mat @ c0 + np.abs(a_u_mat) @ r0 + c_u_vec
    crown_l = a_l_mat @ c0 - np.abs(a_l_mat) @ r0 + c_l_vec
    # Intersect with sound IBP so CROWN is guaranteed never looser than IBP
    crown_l = np.maximum(crown_l, ibp_l)
    crown_u = np.minimum(crown_u, ibp_u)
    return (ibp_l, ibp_u, crown_l, crown_u)


def _eval_layers_point(
    layers: list[tuple[FloatArray, FloatArray, str]], x: FloatArray
) -> FloatArray:
    h = x
    for w, b, act in layers:
        z = w @ h + b
        if act == "relu":
            h = np.maximum(z, 0.0)
        elif act == "tanh":
            h = np.tanh(z)
        else:
            h = z
    return h


def _gauss_legendre_box_mean(
    layers: list[tuple[FloatArray, FloatArray, str]],
    lo: FloatArray,
    hi: FloatArray,
    order: int,
) -> FloatArray:
    """Tensor-product Gauss–Legendre quadrature mean over compact CAD box."""
    nodes_1d, weights_1d = np.polynomial.legendre.leggauss(order)
    # Map [-1, 1] -> [0, 1] normalized weight sum == 1
    w_norm = 0.5 * weights_1d
    dim = lo.shape[0]
    out_dim = layers[-1][0].shape[0]
    mean: FloatArray = np.zeros(out_dim, dtype=np.float64)

    grid_coords = [
        0.5 * (lo[d] + hi[d]) + 0.5 * (hi[d] - lo[d]) * nodes_1d for d in range(dim)
    ]
    for idx_tuple in itertools.product(range(order), repeat=dim):
        pt = np.array(
            [grid_coords[d][idx_tuple[d]] for d in range(dim)], dtype=np.float64
        )
        wt = 1.0
        for d in range(dim):
            wt *= float(w_norm[idx_tuple[d]])
        mean = mean + wt * _eval_layers_point(layers, pt)
    return mean


def verify_reduced_basis_crown(
    model: nn.Module,
    param_box: ReducedBasisParamBox,
    *,
    config: CrownVerificationConfig | None = None,
) -> CrownBoundCertificate:
    """Propagate IBP & linear-relaxation CROWN bounds continuously over ``param_box``."""
    cfg = config or CrownVerificationConfig()
    ok, layers, msg = _extract_reduced_basis_layers(model)
    if not ok:
        empty = np.zeros(0, dtype=np.float64)
        body = {
            "schema": CROWN_CERTIFICATE_SCHEMA,
            "status": CrownStatus.REFUSED_UNSUPPORTED_ARCHITECTURE.value,
            "reason": msg,
        }
        return CrownBoundCertificate(
            status=CrownStatus.REFUSED_UNSUPPORTED_ARCHITECTURE,
            ibp_lower=empty,
            ibp_upper=empty,
            crown_lower=empty,
            crown_upper=empty,
            quadrature_mean=empty,
            tightening_ratio=1.0,
            sub_boxes_evaluated=0,
            reason=msg,
            receipt_sha256=_sha256_json(body),
        )

    dim = param_box.lower.shape[0]
    out_dim = layers[-1][0].shape[0]
    k_sub = cfg.subdivisions_per_dim

    # Build sub-box partitions along each parameter dimension
    edges = [
        np.linspace(float(param_box.lower[d]), float(param_box.upper[d]), k_sub + 1)
        for d in range(dim)
    ]

    ibp_l_all: FloatArray = np.full(out_dim, np.inf, dtype=np.float64)
    ibp_u_all: FloatArray = np.full(out_dim, -np.inf, dtype=np.float64)
    crown_l_all: FloatArray = np.full(out_dim, np.inf, dtype=np.float64)
    crown_u_all: FloatArray = np.full(out_dim, -np.inf, dtype=np.float64)

    sub_count = 0
    for cell in itertools.product(range(k_sub), repeat=dim):
        lo_c = np.array([edges[d][cell[d]] for d in range(dim)], dtype=np.float64)
        hi_c = np.array([edges[d][cell[d] + 1] for d in range(dim)], dtype=np.float64)
        il, iu, cl, cu = _eval_box_ibp_and_crown(layers, lo_c, hi_c, cfg.soundness_eps)
        ibp_l_all = np.minimum(ibp_l_all, il)
        ibp_u_all = np.maximum(ibp_u_all, iu)
        crown_l_all = np.minimum(crown_l_all, cl)
        crown_u_all = np.maximum(crown_u_all, cu)
        sub_count += 1

    # Also compute unsplit IBP reference width for transparent tightening comparison
    base_il, base_iu, _, _ = _eval_box_ibp_and_crown(
        layers, param_box.lower, param_box.upper, cfg.soundness_eps
    )
    base_width = max(float(np.mean(base_iu - base_il)), 1.0e-12)
    crown_width = float(np.mean(crown_u_all - crown_l_all))
    tightening_ratio = crown_width / base_width

    quad_mean = _gauss_legendre_box_mean(
        layers, param_box.lower, param_box.upper, cfg.quadrature_order
    )

    max_width = float(np.max(crown_u_all - crown_l_all))
    if cfg.max_allowed_width is not None and max_width > cfg.max_allowed_width:
        status = CrownStatus.ABSTAIN_VACUOUS
        reason = (
            f"Abstained fail-closed: max certified bound width {max_width:.4f} "
            f"exceeded max_allowed_width={cfg.max_allowed_width:.4f}"
        )
    else:
        status = CrownStatus.CERTIFIED
        reason = (
            f"Certified sound continuous enclosure across {sub_count} sub-box(es) "
            f"(tightening_ratio={tightening_ratio:.3f} vs unsplit IBP)."
        )

    body_ok = {
        "schema": CROWN_CERTIFICATE_SCHEMA,
        "status": status.value,
        "crown_lower": [round(float(v), 10) for v in crown_l_all],
        "crown_upper": [round(float(v), 10) for v in crown_u_all],
        "tightening_ratio": round(tightening_ratio, 6),
        "sub_boxes_evaluated": sub_count,
    }
    return CrownBoundCertificate(
        status=status,
        ibp_lower=base_il,
        ibp_upper=base_iu,
        crown_lower=crown_l_all,
        crown_upper=crown_u_all,
        quadrature_mean=quad_mean,
        tightening_ratio=tightening_ratio,
        sub_boxes_evaluated=sub_count,
        reason=reason,
        receipt_sha256=_sha256_json(body_ok),
    )


__all__ = (
    "CROWN_CERTIFICATE_SCHEMA",
    "CrownBoundCertificate",
    "CrownStatus",
    "CrownVerificationConfig",
    "ReducedBasisParamBox",
    "verify_reduced_basis_crown",
)
