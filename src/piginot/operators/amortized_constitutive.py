"""Amortized polyconvex constitutive operator: one forward pass from full-field DIC to a material law.

Iterative inverse FEM (FEMU, EUCLID) identifies a hyperelastic law by solving many
forward problems. This operator is trained once on FEM-simulated experiments and
then maps a new experiment (full-field displacement frames plus reaction forces
at a fixed load-factor protocol) directly to a :class:`PolyconvexNeuralMaterial`.

Why the output is always admissible: the network predicts the *unconstrained*
parameters of the PANN, and the PANN maps any unconstrained vector to a strictly
polyconvex, objective, coercive, zero-anchored strain energy (``W(I) = 0``,
``P(I) = 0``). No prediction can leave the admissible set, so the Material
Admission checks in :mod:`piginot.materials.admission` remain a verification and
not a repair step.

Discretization independence: the encoder never sees nodal values. Each frame is
reduced to quantiles of element-wise principal stretches and the Jacobian plus
the reaction forces, so the same trained operator accepts meshes of any size.

This is a clean-room implementation of the idea in Flaschel, Liu & Kuhl,
"Neural operators solve inverse problems for constitutive model discovery"
(arXiv:2607.15049). It differs from the paper: the encoder uses invariant
quantiles instead of Laplacian eigenfunctions, and the output is a PANN rather
than the paper's operator families.
"""

from __future__ import annotations

import copy
import hashlib
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, cast

import numpy as np
import torch
from numpy.typing import NDArray
from torch import nn

from piginot.contracts import canonical_json_bytes, strict_json_loads
from piginot.materials.neural_polyconvex import (
    PolyconvexNeuralConfig,
    PolyconvexNeuralMaterial,
)

FloatArray = NDArray[np.float64]

QUANTILES: tuple[float, ...] = (0.10, 0.25, 0.50, 0.75, 0.90)
FEATURES_PER_FRAME = 3 * len(QUANTILES) + 1  # quantiles of (l1, l2, J) + load factor


def element_deformation_gradients(
    displacement: FloatArray, cells: NDArray[np.int64], d_phys: FloatArray
) -> FloatArray:
    """Per-element 2D ``F = I + sum_a u_a (x) grad N_a`` for P1 triangles (``Q = 1``)."""
    n_nodes = displacement.size // 2
    u = displacement.reshape(n_nodes, 2)[cells]  # (E, 3, 2)
    grad = np.einsum("eai,eaj->eij", u, d_phys[:, 0])  # (E, 2, 2)
    return np.asarray(grad + np.eye(2)[None], dtype=np.float64)


def frame_invariant_features(f2d: FloatArray) -> FloatArray:
    """Mesh-independent quantiles of principal stretches and ``J`` of one frame."""
    c = np.einsum("eki,ekj->eij", f2d, f2d)
    tr, det = c[:, 0, 0] + c[:, 1, 1], c[:, 0, 0] * c[:, 1, 1] - c[:, 0, 1] ** 2
    disc = np.sqrt(np.maximum(tr * tr - 4.0 * det, 0.0))
    l1 = np.sqrt(np.maximum(0.5 * (tr + disc), 1.0e-12))
    l2 = np.sqrt(np.maximum(0.5 * (tr - disc), 1.0e-12))
    j = np.linalg.det(f2d)
    qs = np.asarray(QUANTILES)
    out: FloatArray = np.concatenate(
        [np.quantile(l1, qs), np.quantile(l2, qs), np.quantile(j, qs)]
    ).astype(np.float64)
    return out


@dataclass(frozen=True, slots=True)
class FieldObservation:
    """One experiment: frames at a fixed load-factor protocol.

    ``frame_features`` is ``(L, FEATURES_PER_FRAME - 1)`` invariant features (see
    :func:`frame_invariant_features`), ``reactions`` is ``(L, R)`` in newtons.
    """

    load_factors: FloatArray
    frame_features: FloatArray
    reactions: FloatArray

    def __post_init__(self) -> None:
        lf = np.asarray(self.load_factors)
        if lf.ndim != 1 or self.frame_features.shape[0] != lf.shape[0]:
            raise ValueError("frame_features must have one row per load factor")
        if self.reactions.shape[0] != lf.shape[0]:
            raise ValueError("reactions must have one row per load factor")


@dataclass(frozen=True, slots=True)
class AmortizedConstitutiveConfig:
    pann: PolyconvexNeuralConfig = field(
        default_factory=lambda: PolyconvexNeuralConfig(
            hidden_dims=(12,),
            initial_shear_mpa=1.0,
            initial_bulk_mpa=3.0,
            min_shear_mpa=0.05,
            min_bulk_mpa=0.10,
            initial_icnn_scale=0.15,
            invariant_basis="isochoric_polyconvex",
            seed=0,
        )
    )
    n_reactions: int = 2
    reaction_scale_n: float = 10.0
    width: int = 128
    seed: int = 0


def theta_size(config: PolyconvexNeuralConfig) -> int:
    return sum(p.numel() for p in PolyconvexNeuralMaterial(config).parameters())


def material_to_theta(material: PolyconvexNeuralMaterial) -> torch.Tensor:
    """Flatten the unconstrained PANN parameters (the space where admissibility is free)."""
    return torch.cat([p.detach().reshape(-1) for p in material.parameters()])


class AmortizedPannOperator(nn.Module):
    """DeepSets encoder over frames, MLP head to unconstrained PANN parameters."""

    def __init__(self, config: AmortizedConstitutiveConfig | None = None) -> None:
        super().__init__()
        self.config = AmortizedConstitutiveConfig() if config is None else config
        cfg = self.config
        torch.manual_seed(cfg.seed)
        in_dim = FEATURES_PER_FRAME + cfg.n_reactions
        w = cfg.width
        self.frame_encoder = nn.Sequential(
            nn.Linear(in_dim, w), nn.GELU(), nn.Linear(w, w), nn.GELU()
        )
        self.head = nn.Sequential(
            nn.Linear(2 * w, w), nn.GELU(), nn.Linear(w, theta_size(cfg.pann))
        )
        self._template = PolyconvexNeuralMaterial(cfg.pann)
        base = material_to_theta(self._template)
        self.register_buffer("theta_base", base.to(torch.float64))
        self.double()
        # Start at the template material: residual zero at initialization.
        last = self.head[-1]
        assert isinstance(last, nn.Linear)
        nn.init.zeros_(last.weight)
        nn.init.zeros_(last.bias)

    def frame_inputs(self, obs: FieldObservation) -> torch.Tensor:
        cfg = self.config
        lf = torch.as_tensor(obs.load_factors, dtype=torch.float64)[:, None]
        feats = torch.as_tensor(obs.frame_features, dtype=torch.float64)
        reac = (
            torch.as_tensor(obs.reactions, dtype=torch.float64) / cfg.reaction_scale_n
        )
        return torch.cat([lf, feats, reac], dim=1)

    def theta(self, inputs: torch.Tensor) -> torch.Tensor:
        """``(L, D)`` frame inputs (or ``(B, L, D)``) -> unconstrained parameters."""
        batched = inputs.ndim == 3
        x = inputs if batched else inputs[None]
        emb = self.frame_encoder(x)
        pooled = torch.cat([emb.mean(dim=1), emb.max(dim=1).values], dim=1)
        theta: torch.Tensor = self.theta_base + self.head(pooled)
        return theta if batched else theta[0]

    @torch.no_grad()
    def predict(self, obs: FieldObservation) -> PolyconvexNeuralMaterial:
        """One forward pass to an admissible-by-construction material."""
        return self.material_from_theta(self.theta(self.frame_inputs(obs)))

    def material_from_theta(self, theta: torch.Tensor) -> PolyconvexNeuralMaterial:
        material = copy.deepcopy(self._template)
        torch.nn.utils.vector_to_parameters(
            theta.detach().to(torch.float64), list(material.parameters())
        )
        return material

    def stress(self, theta: torch.Tensor, f3: torch.Tensor) -> torch.Tensor:
        """Differentiable first Piola stress of the material ``theta`` at ``f3`` ``(S, 3, 3)``."""
        names = [n for n, _ in self._template.named_parameters()]
        sizes = [p.numel() for p in self._template.parameters()]
        shapes = [tuple(p.shape) for p in self._template.parameters()]
        params = {
            f"material.{n}": chunk.reshape(s)
            for n, chunk, s in zip(
                names, torch.split(theta, sizes), shapes, strict=True
            )
        }
        f = f3.detach().clone().requires_grad_(True)
        out: torch.Tensor = torch.func.functional_call(
            _PiolaCall(self._template), params, (f,)
        )
        return out


class _PiolaCall(nn.Module):
    def __init__(self, material: PolyconvexNeuralMaterial) -> None:
        super().__init__()
        self.material = material

    def forward(self, f: torch.Tensor) -> torch.Tensor:
        return self.material.first_piola(f)


def observation_from_frames(
    load_factors: Sequence[float],
    frame_f2d: Sequence[FloatArray],
    reactions: FloatArray,
) -> FieldObservation:
    """Build an observation from per-frame element deformation gradients."""
    feats = np.stack([frame_invariant_features(f) for f in frame_f2d])
    return FieldObservation(
        load_factors=np.asarray(load_factors, dtype=np.float64),
        frame_features=feats,
        reactions=np.asarray(reactions, dtype=np.float64),
    )


def stacked_state_document(op: AmortizedPannOperator) -> Mapping[str, object]:
    return {
        "schema": "formamech.amortized-constitutive-v1",
        "theta_size": int(torch.as_tensor(op.theta_base).numel()),
        "width": op.config.width,
        "n_reactions": op.config.n_reactions,
        "pann_hidden_dims": list(op.config.pann.hidden_dims),
        "quantiles": list(QUANTILES),
    }


OPERATOR_SCHEMA = "formamech.amortized-constitutive-checkpoint-v1"
_CHECKPOINT_SUFFIX = ".safetensors"


def _require_safetensors_path(path: str | Path) -> Path:
    """Checkpoints are safetensors only: pickle-based formats are never deserialised."""
    out = Path(path)
    if out.suffix.lower() != _CHECKPOINT_SUFFIX:
        raise ValueError(
            f"{out.name}: amortized operator checkpoints are {_CHECKPOINT_SUFFIX} files; "
            "pickle formats (.pt, .pth, .bin) are not loaded. Re-save the operator with "
            "save_amortized_operator to a .safetensors path."
        )
    return out


def save_amortized_operator(op: AmortizedPannOperator, path: str | Path) -> Path:
    """Persist weights together with the configuration needed to rebuild the operator.

    The file is a safetensors archive: tensors plus a string header carrying the schema
    and the configuration, so loading never executes anything from the file.
    """
    try:
        from safetensors.torch import save as save_safetensors
    except ModuleNotFoundError as exc:
        raise RuntimeError("install formamech[ml] to save operator weights") from exc

    out = _require_safetensors_path(path)
    cfg = op.config
    config_doc = {
        "pann": cfg.pann.document(),
        "n_reactions": cfg.n_reactions,
        "reaction_scale_n": cfg.reaction_scale_n,
        "width": cfg.width,
        "seed": cfg.seed,
    }
    tensors = {
        name: tensor.detach().contiguous().cpu().clone()
        for name, tensor in op.state_dict().items()
    }
    payload = save_safetensors(
        tensors,
        metadata={
            "schema": OPERATOR_SCHEMA,
            "config": canonical_json_bytes(config_doc).decode("utf-8"),
        },
    )
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_bytes(payload)
    return out


def load_amortized_operator(path: str | Path) -> AmortizedPannOperator:
    """Load a checkpoint; a bare tensor file is read against the default configuration."""
    try:
        from safetensors import SafetensorError, safe_open
    except ModuleNotFoundError as exc:
        raise RuntimeError("install formamech[ml] to load operator weights") from exc

    source = _require_safetensors_path(path)
    try:
        with safe_open(str(source), framework="pt", device="cpu") as f:
            meta = dict(f.metadata() or {})
            state = {name: f.get_tensor(name) for name in f.keys()}  # noqa: SIM118
    except SafetensorError as exc:
        raise ValueError(
            f"{source.name} is not a valid safetensors file: {exc}"
        ) from exc

    if meta.get("schema") == OPERATOR_SCHEMA:
        c = cast("Mapping[str, Any]", strict_json_loads(meta["config"]))
        cfg = AmortizedConstitutiveConfig(
            pann=PolyconvexNeuralConfig.from_document(dict(c["pann"])),
            n_reactions=int(c["n_reactions"]),
            reaction_scale_n=float(c["reaction_scale_n"]),
            width=int(c["width"]),
            seed=int(c["seed"]),
        )
    else:
        cfg = AmortizedConstitutiveConfig()
    op = AmortizedPannOperator(cfg)
    op.load_state_dict(state)  # strict: a wrong key or shape is an error
    op.eval()
    return op


def observation_from_npz(path: str | Path | Any) -> FieldObservation:
    """Read ``load_factors (L,)``, ``reactions (L, R)`` and ``frame_f2d (L, E, 2, 2)`` from an ``.npz``."""
    source = path if hasattr(path, "read") else Path(path)
    with np.load(source, allow_pickle=False) as z:
        return observation_from_frames(
            z["load_factors"].tolist(),
            [np.asarray(f, dtype=np.float64) for f in z["frame_f2d"]],
            np.asarray(z["reactions"], dtype=np.float64),
        )


def identify_material(
    op: AmortizedPannOperator,
    obs: FieldObservation,
    *,
    max_stretch: float = 1.5,
    points: int = 25,
) -> dict[str, Any]:
    """One forward pass, then the checks and response curve an engineer needs to trust the result."""
    t0 = time.perf_counter()
    material = op.predict(obs)
    infer_ms = (time.perf_counter() - t0) * 1.0e3
    lam = torch.linspace(1.0, float(max_stretch), int(points), dtype=torch.float64)
    f = torch.zeros(lam.shape[0], 3, 3, dtype=torch.float64)
    f[:, 0, 0] = lam
    f[:, 1, 1] = f[:, 2, 2] = lam**-0.5
    gen = torch.Generator().manual_seed(0)
    probe = torch.eye(3, dtype=torch.float64) + 0.15 * torch.randn(
        32, 3, 3, dtype=torch.float64, generator=gen
    )
    probe = probe[torch.linalg.det(probe) > 0.3]
    q, _ = torch.linalg.qr(torch.randn(3, 3, dtype=torch.float64, generator=gen))
    if float(torch.linalg.det(q)) < 0.0:
        q[:, 0] = -q[:, 0]
    with torch.no_grad():
        p_curve = material.first_piola(f)[:, 0, 0]
        p_id = material.first_piola(torch.eye(3, dtype=torch.float64)[None])
        p = material.first_piola(probe)
        p_rot = material.first_piola(q @ probe)
    theta = material_to_theta(material)
    return {
        "schema": "formamech.amortized-identification-v1",
        "claim_level": "UNVALIDATED",
        "inference_ms": infer_ms,
        "theta_size": int(theta.numel()),
        "theta_sha256": hashlib.sha256(theta.numpy().tobytes()).hexdigest(),
        "checks": {
            "stress_free_reference_max_abs_mpa": float(p_id.abs().max()),
            "objectivity_rel_error": float(
                (p_rot - q @ p).abs().max() / p.abs().max().clamp_min(1e-30)
            ),
            "all_finite": bool(torch.isfinite(p).all()),
        },
        "uniaxial_response": {
            "stretch": lam.tolist(),
            "nominal_stress_mpa": p_curve.tolist(),
        },
        "material": material,
    }


__all__ = (
    "OPERATOR_SCHEMA",
    "identify_material",
    "load_amortized_operator",
    "observation_from_npz",
    "save_amortized_operator",
    "FEATURES_PER_FRAME",
    "QUANTILES",
    "AmortizedConstitutiveConfig",
    "AmortizedPannOperator",
    "FieldObservation",
    "element_deformation_gradients",
    "frame_invariant_features",
    "material_to_theta",
    "observation_from_frames",
    "stacked_state_document",
    "theta_size",
)
