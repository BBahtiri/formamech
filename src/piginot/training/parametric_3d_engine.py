"""Heterogeneous multi-mesh 3D parametric operator training, serving & qualification (V3-2).

Trains one reusable 16-channel GALE :class:`Surface3DEnergyOperator` across a
Halton QMC DOE of distinct 3D CAD solids, fits a ``TRAIN``-only
:class:`GeometryOODDetector3D`, persists tamper-checked
``formamech.parametric-3d-bundle-v1`` artifacts, serves unseen 3D CAD variants
in ``fast`` / ``certified`` / warm-started ``exact`` ``TET10`` FEM modes, and
qualifies up to ``HOLDOUT_VERIFIED`` with mandatory 100% OOD/topology refusal.
"""

from __future__ import annotations

import hashlib
import json
import math
import time
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Final, Literal

import numpy as np
import torch
from numpy.typing import NDArray
from safetensors.torch import load as load_safetensors
from safetensors.torch import save as save_safetensors

from piginot.bounds.conformal_3d import (
    Conformal3DAssessment,
    Conformal3DCalibrationRecord,
    PhysicalUnitErrorSummary,
    summarize_physical_errors,
)
from piginot.cad.parametric_3d import (
    ParametricCadSpec3D,
    ParametricInstance3D,
    ParametricTopology3DError,
    TopologyStabilityGuard3D,
    sample_parametric_cad_3d_doe,
)
from piginot.certify.adjoint_3d import (
    Dwr3DCertificationResult,
    estimate_qoi_dwr_3d,
)
from piginot.certify.receipt import (
    ArtifactDigests,
    TrustReceipt,
    VerificationTier,
)
from piginot.certify.regime_guards import (
    PhysicsRegimeGuard3D,
    RegimeGuardVerdict,
)
from piginot.contracts import MaterialSpec, Quantity, Unit, canonical_json_bytes
from piginot.fem.backend_3d import (
    DirichletBC3D,
    FemRequest3D,
    FemResult3D,
    Solver3D,
    TorchFemBackend3D,
    TractionBC3D,
    _cauchy_von_mises_3d,
    _project_cell_scalar_to_nodes_3d,
    assemble_surface_tractions_3d,
    compute_3d_element_hotspots,
    face_node_indices_3d,
)
from piginot.fem.linear_solvers import LinearSolverConfig
from piginot.lifting.adf_3d import (
    GeneralFaceADFLifting3D,
    build_adf_lifting_from_mesh_faces,
)
from piginot.operators.geometry_3d import (
    SURFACE_3D_GALE_FEATURE_DIM,
    GeometryOODDetector3D,
    GeometryOODReport3D,
    build_gale_surface_3d_tensors,
    pad_and_stack_surface_3d_batch,
)
from piginot.operators.surface_operator_3d import (
    Surface3DConfig,
    Surface3DEncoding,
    Surface3DEnergyOperator,
)
from piginot.physics import energy_density, first_piola, reference_modulus
from piginot.training.compute import (
    ComputeRuntimeConfig,
    ComputeRuntimeSession,
    autocast_context,
    validate_loss_finite,
)
from piginot.training.energy_engine_3d import (
    _volumetric_quadrature_3d,
    lifted_displacement_and_gradient,
)
from piginot.training.parametric_3d_progress import (
    TrainingControl,
    TrainingStoppedAtTimeLimit,
    array_digest,
    binding_hash,
    pack_state,
    unpack_state,
)
from piginot.training.preconditioned_pino import (
    MeshHelmholtzPreconditioner,
    PreconditionerKind,
    PrePinoConfig,
    TetDiscreteGradientOperator,
    preconditioned_variational_surrogate,
)

FloatArray = NDArray[np.float64]
PARAMETRIC_3D_BUNDLE_SCHEMA: Final = "formamech.parametric-3d-bundle-v1"
PARAMETRIC_3D_PREDICTION_SCHEMA: Final = "formamech.parametric-3d-prediction-v1"
PARAMETRIC_3D_QUALIFICATION_SCHEMA: Final = "formamech.parametric-3d-qualification-v1"
# The relative error a ``certified`` answer may carry before it falls back to an
# exact FEM solve, when the caller names none. It is the same 25% that qualification
# (``max_mean_displacement_rel_l2``) and the red team (``RedTeamConfig``) use by
# default, so a checked answer is judged by the limit the bundle was judged by.
DEFAULT_CERTIFIED_ERROR_TOLERANCE: Final = 0.25
PredictMode3D = Literal["fast", "certified", "exact"]


def _sha256_doc(doc: object) -> str:
    return hashlib.sha256(canonical_json_bytes(doc)).hexdigest()


def _finite_or_none(value: float) -> float | None:
    number = float(value)
    return number if math.isfinite(number) else None


@dataclass(frozen=True, slots=True)
class Parametric3DPhysicsConfig:
    """Declarative material & traction specification for a 3D parametric CAD family."""

    youngs_modulus_mpa: float = 12.0
    poisson_ratio: float = 0.35
    traction_mpa: tuple[float, float, float] = (0.40, 0.0, 0.0)
    load_steps: int = 2
    material_model: str = "compressible_neo_hookean"
    material_name: str = "parametric-3d-nh"
    material_properties: tuple[tuple[str, float, str], ...] = ()

    @classmethod
    def from_material_spec(
        cls,
        material: MaterialSpec,
        *,
        traction_mpa: tuple[float, float, float] = (0.40, 0.0, 0.0),
        load_steps: int = 2,
    ) -> Parametric3DPhysicsConfig:
        """Build a parametric 3D physics config from any registered ``MaterialSpec``."""
        props = tuple(
            (str(k), float(v.value), v.unit.value)
            for k, v in sorted(material.properties.items())
        )
        e_mod = float(reference_modulus(material))
        nu = (
            float(material.properties["poisson_ratio"].value)
            if "poisson_ratio" in material.properties
            else 0.35
        )
        return cls(
            youngs_modulus_mpa=e_mod,
            poisson_ratio=nu,
            traction_mpa=traction_mpa,
            load_steps=load_steps,
            material_model=material.model,
            material_name=material.name,
            material_properties=props,
        )

    def material_spec(self) -> MaterialSpec:
        if (
            self.material_model == "compressible_neo_hookean"
            and not self.material_properties
        ):
            return MaterialSpec(
                name=self.material_name,
                model="compressible_neo_hookean",
                properties={
                    "elastic_modulus": Quantity(
                        self.youngs_modulus_mpa, Unit.MPA
                    ).to_canonical(),
                    "poisson_ratio": Quantity(
                        self.poisson_ratio, Unit.ONE
                    ).to_canonical(),
                },
            )
        return MaterialSpec(
            name=self.material_name,
            model=self.material_model,
            properties={
                str(k): Quantity(float(val), Unit(str(unit_s))).to_canonical()
                for k, val, unit_s in self.material_properties
            },
        )

    def document(self) -> dict[str, Any]:
        doc: dict[str, Any] = {
            "youngs_modulus_mpa": float(self.youngs_modulus_mpa),
            "poisson_ratio": float(self.poisson_ratio),
            "traction_mpa": [float(v) for v in self.traction_mpa],
            "load_steps": int(self.load_steps),
        }
        if (
            self.material_model != "compressible_neo_hookean"
            or self.material_name != "parametric-3d-nh"
            or self.material_properties
        ):
            doc["material_model"] = self.material_model
            doc["material_name"] = self.material_name
            doc["material_properties"] = {
                str(k): {"value": float(val), "unit": str(unit_s)}
                for k, val, unit_s in self.material_properties
            }
        return doc

    @classmethod
    def from_document(cls, doc: Mapping[str, Any]) -> Parametric3DPhysicsConfig:
        raw_props = doc.get("material_properties")
        props: tuple[tuple[str, float, str], ...] = ()
        if isinstance(raw_props, Mapping):
            props = tuple(
                (str(k), float(v["value"]), str(v["unit"]))
                for k, v in sorted(raw_props.items())
            )
        return cls(
            youngs_modulus_mpa=float(doc.get("youngs_modulus_mpa", 12.0)),
            poisson_ratio=float(doc.get("poisson_ratio", 0.35)),
            traction_mpa=tuple(
                float(v) for v in doc.get("traction_mpa", (0.4, 0.0, 0.0))
            ),  # type: ignore[arg-type]
            load_steps=int(doc.get("load_steps", 2)),
            material_model=str(doc.get("material_model", "compressible_neo_hookean")),
            material_name=str(doc.get("material_name", "parametric-3d-nh")),
            material_properties=props,
        )


@dataclass(frozen=True, slots=True)
class Parametric3DTrainingConfig:
    """Hyperparameters for multi-mesh heterogeneous 3D operator training."""

    epochs: int = 40
    learning_rate: float = 3.0e-3
    barrier_weight: float = 400.0
    barrier_threshold: float = 0.2
    supervision_weight: float = 30.0
    quadrature_subsample: int | None = 64
    use_fem_supervision: bool = False
    seed: int = 0
    compute_config: ComputeRuntimeConfig | None = None
    preconditioning: PrePinoConfig | None = None

    def __post_init__(self) -> None:
        if type(self.epochs) is not int or self.epochs < 1:
            raise ValueError("epochs must be >= 1")
        if not math.isfinite(self.learning_rate) or self.learning_rate <= 0.0:
            raise ValueError("learning_rate must be positive")
        if self.preconditioning is not None and not isinstance(
            self.preconditioning, PrePinoConfig
        ):
            raise TypeError("preconditioning must be a PrePinoConfig or None")


@dataclass(frozen=True, slots=True)
class Parametric3DBundle:
    """In-memory handle for a geometry-generalizing 3D parametric surrogate bundle."""

    spec: ParametricCadSpec3D
    physics: Parametric3DPhysicsConfig
    operator: Surface3DEnergyOperator
    ood_detector: GeometryOODDetector3D
    training_mode: str
    loss_history: tuple[float, ...]
    train_count: int
    claim_level: str = "NOT_VERIFIED"

    @property
    def bundle_hash(self) -> str:
        return _sha256_doc(
            {
                "schema": PARAMETRIC_3D_BUNDLE_SCHEMA,
                "spec_hash": self.spec.spec_hash,
                "physics": self.physics.document(),
                "operator_config": asdict(self.operator.config),
                "ood_detector_hash": self.ood_detector.detector_hash,
                "training_mode": self.training_mode,
            }
        )


def _norm_param_vector(
    spec: ParametricCadSpec3D, params: Mapping[str, float]
) -> list[float]:
    out: list[float] = []
    for p in spec.parameters:
        span = max(p.upper - p.lower, 1.0e-12)
        out.append((float(params[p.name]) - p.lower) / span)
    return out


def _build_fem_request(
    inst: ParametricInstance3D,
    physics: Parametric3DPhysicsConfig,
    *,
    linear_solver: LinearSolverConfig | None = None,
) -> FemRequest3D:
    return FemRequest3D(
        request_id=inst.instance_id,
        mesh=inst.imported.mesh,
        material=physics.material_spec(),
        dirichlet_bcs=(
            DirichletBC3D(
                "clamped", inst.clamped_face_tags, ("x", "y", "z"), (0.0, 0.0, 0.0)
            ),
        ),
        traction_bcs=(
            TractionBC3D("loaded", inst.loaded_face_tags, physics.traction_mpa),
        ),
        load_steps=physics.load_steps,
        linear_solver=linear_solver,
    )


def _training_binding(
    spec: ParametricCadSpec3D,
    physics: Parametric3DPhysicsConfig,
    train_instances: Sequence[ParametricInstance3D],
    op_cfg: Surface3DConfig,
    t_cfg: Parametric3DTrainingConfig,
    dtype: torch.dtype,
    solver: object,
) -> str:
    """Hash of everything that defines a training run, to bind kept progress to it."""
    return binding_hash(
        {
            "spec": spec.name,
            "physics": physics.document(),
            "instances": [
                {
                    "parameters": {
                        k: float(v) for k, v in sorted(inst.parameters.items())
                    },
                    "mesh": array_digest(
                        inst.imported.mesh.nodes, inst.imported.mesh.cells
                    ),
                    "clamped": sorted(str(t) for t in inst.clamped_face_tags),
                    "loaded": sorted(str(t) for t in inst.loaded_face_tags),
                }
                for inst in train_instances
            ],
            "operator_config": asdict(op_cfg),
            "training": training_settings_document(t_cfg),
            "preconditioning": repr(t_cfg.preconditioning),
            "compute": repr(t_cfg.compute_config),
            "dtype": str(dtype),
            "solver": f"{type(solver).__module__}.{type(solver).__qualname__}",
            "torch": torch.__version__,
        }
    )


def train_parametric_3d_operator(
    spec: ParametricCadSpec3D,
    physics: Parametric3DPhysicsConfig,
    train_instances: Sequence[ParametricInstance3D],
    *,
    operator_config: Surface3DConfig | None = None,
    training_config: Parametric3DTrainingConfig | None = None,
    dtype: torch.dtype = torch.float64,
    backend: TorchFemBackend3D | None = None,
    control: TrainingControl | None = None,
) -> Parametric3DBundle:
    """Train one GALE ``Surface3DEnergyOperator`` across heterogeneous 3D CAD meshes.

    ``control`` (optional) gives a deadline, charges each FEM anchor solve and each
    epoch as it runs, and keeps the progress of a run that would pass the deadline:
    it then raises :class:`~piginot.training.parametric_3d_progress.TrainingStoppedAtTimeLimit`
    and the next call with the same inputs continues where it stopped.
    """
    if len(train_instances) < 2:
        raise ValueError(
            "train_parametric_3d_operator requires >= 2 TRAIN 3D CAD variants"
        )
    t_cfg = Parametric3DTrainingConfig() if training_config is None else training_config
    c_cfg = (
        ComputeRuntimeConfig() if t_cfg.compute_config is None else t_cfg.compute_config
    )
    session = ComputeRuntimeSession(c_cfg)
    device = session.device
    session.activate()
    torch.manual_seed(t_cfg.seed)

    mat = physics.material_spec()
    p_dim = len(spec.parameters)
    op_cfg = (
        Surface3DConfig(
            parameter_dim=p_dim,
            surface_feature_dim=SURFACE_3D_GALE_FEATURE_DIM,
            hidden_dim=48,
            slice_count=8,
            num_blocks=2,
            num_heads=4,
        )
        if operator_config is None
        else operator_config
    )
    if op_cfg.surface_feature_dim != SURFACE_3D_GALE_FEATURE_DIM:
        session.abort()
        raise ValueError(
            f"parametric 3D operator requires surface_feature_dim={SURFACE_3D_GALE_FEATURE_DIM}"
        )
    if op_cfg.parameter_dim != p_dim:
        session.abort()
        raise ValueError(
            f"operator_config.parameter_dim={op_cfg.parameter_dim} != {p_dim}"
        )

    operator = Surface3DEnergyOperator(op_cfg).to(dtype=dtype, device=device)
    solver = TorchFemBackend3D() if backend is None else backend
    store = (
        None
        if control is None
        else control.bind(
            _training_binding(
                spec, physics, train_instances, op_cfg, t_cfg, dtype, solver
            )
        )
    )
    anchors_total = len(train_instances) if t_cfg.use_fem_supervision else 0
    anchors_done = 0

    def _stop(what: str, epochs_done: int) -> TrainingStoppedAtTimeLimit:
        session.abort()
        return TrainingStoppedAtTimeLimit(
            f"training stopped before the call's time limit during the {what}: "
            f"{anchors_done} of {anchors_total} FEM anchors and {epochs_done} of "
            f"{t_cfg.epochs} epochs are done"
            + (" and kept" if store is not None else ""),
            {
                "anchors_done": anchors_done,
                "anchors_total": anchors_total,
                "epochs_done": epochs_done,
                "epochs_total": t_cfg.epochs,
            },
        )

    # Precompute surface GALE tensors, 3D ADF liftings, quadrature & optional FEM anchors
    surf_items: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = []
    liftings: list[GeneralFaceADFLifting3D] = []
    quad_data: list[tuple[torch.Tensor, torch.Tensor, float]] = []
    nodes_list: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = []
    fem_targets: list[torch.Tensor | None] = []

    for inst in train_instances:
        mesh = inst.imported.mesh
        surf_items.append(
            build_gale_surface_3d_tensors(
                mesh,
                clamped_face_tags=inst.clamped_face_tags,
                loaded_face_tags=inst.loaded_face_tags,
                dtype=dtype,
                device=device,
            )
        )
        lift = build_adf_lifting_from_mesh_faces(
            mesh, inst.clamped_face_tags, displacement_scale_mm=1.0
        )
        liftings.append(lift)
        q_pts, q_wts, vol = _volumetric_quadrature_3d(mesh, dtype=dtype, device=device)
        quad_data.append((q_pts, q_wts, vol))
        n_t = torch.tensor(mesh.nodes, dtype=dtype, device=device).unsqueeze(0)
        n_sc, n_off = lift.scale_and_offset(n_t)
        f_ext = torch.tensor(
            assemble_surface_tractions_3d(
                mesh,
                (TractionBC3D("loaded", inst.loaded_face_tags, physics.traction_mpa),),
            ),
            dtype=dtype,
            device=device,
        ).unsqueeze(0)
        nodes_list.append((n_t, n_sc, n_off, f_ext))

        if t_cfg.use_fem_supervision:
            key = array_digest(mesh.nodes, mesh.cells)
            u_anchor = None if store is None else store.anchor(key)
            if u_anchor is None:
                if control is not None and not control.room_for_a_solve():
                    raise _stop("FEM anchor solves", 0)
                if control is not None and control.charge_solve is not None:
                    control.charge_solve(1)
                solve_started = time.monotonic()
                fem_res = solver.solve(_build_fem_request(inst, physics))
                if control is not None:
                    control.timed_solve(solve_started)
                if not fem_res.converged:
                    session.abort()
                    raise RuntimeError(
                        f"3D FEM anchor failed on {inst.instance_id}: {fem_res.reason}"
                    )
                u_anchor = np.asarray(fem_res.nodal_displacement, dtype=np.float64)
                if store is not None:
                    store.save_anchor(key, u_anchor)
            anchors_done += 1
            fem_targets.append(
                torch.tensor(u_anchor, dtype=dtype, device=device).unsqueeze(0)
            )
        else:
            fem_targets.append(None)

    s_cent, s_norm, s_area, s_feat, s_mask = pad_and_stack_surface_3d_batch(surf_items)
    p_batch = torch.tensor(
        [_norm_param_vector(spec, inst.parameters) for inst in train_instances],
        dtype=dtype,
        device=device,
    )  # (B, P)
    e_ref = reference_modulus(mat)
    eye3 = torch.eye(3, dtype=dtype, device=device)
    optimizer = torch.optim.Adam(operator.parameters(), lr=t_cfg.learning_rate)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(t_cfg.epochs, 1), eta_min=t_cfg.learning_rate * 0.05
    )
    gen = torch.Generator(device="cpu")
    gen.manual_seed(t_cfg.seed)
    n_b = len(train_instances)
    loss_history: list[float] = []
    pre_cfg = t_cfg.preconditioning
    use_pre_pino = pre_cfg is not None and pre_cfg.kind is not PreconditionerKind.NONE

    # A run stopped at a time limit saved everything the next epoch depends on
    # (weights, optimizer, schedule, random streams, losses), so continuing gives
    # the same bundle as an uninterrupted run.
    kept = None if store is None else store.checkpoint()
    resumed: dict[str, Any] | None = (
        None if kept is None else unpack_state(kept.meta["state"], kept.tensors)
    )
    start_epoch = 0
    if resumed is not None:
        operator.load_state_dict(resumed["operator"])
        optimizer.load_state_dict(resumed["optimizer"])
        scheduler.load_state_dict(resumed["scheduler"])
        gen.set_state(resumed["gen"])
        torch.set_rng_state(resumed["torch_rng"])
        loss_history = [float(v) for v in resumed["loss_history"]]
        start_epoch = int(resumed["epoch"])

    def _before_epoch(
        epoch: int, best: tuple[float, dict[str, torch.Tensor]] | None = None
    ) -> float:
        """Stop (keeping the run) when the next epoch would pass the deadline."""
        if control is not None and not control.room_for_an_epoch():
            if store is not None:
                tensors: dict[str, torch.Tensor] = {}
                state = pack_state(
                    "s",
                    {
                        "epoch": epoch,
                        "operator": operator.state_dict(),
                        "optimizer": optimizer.state_dict(),
                        "scheduler": scheduler.state_dict(),
                        "gen": gen.get_state(),
                        "torch_rng": torch.get_rng_state(),
                        "loss_history": list(loss_history),
                        "best_energy": None if best is None else best[0],
                        "best_state": None if best is None else best[1],
                    },
                    tensors,
                )
                store.save_checkpoint({"state": state}, tensors)
            raise _stop("training epochs", epoch)
        if control is not None and control.charge_epochs is not None:
            control.charge_epochs(1)
        return time.monotonic()

    if use_pre_pino and pre_cfg is not None:
        tet_grads = [
            TetDiscreteGradientOperator.from_tet_mesh(
                nodes_list[i][0][0], train_instances[i].imported.mesh.cells
            )
            for i in range(n_b)
        ]
        preconds = [
            MeshHelmholtzPreconditioner.from_mesh_connectivity(
                nodes_list[i][0][0],
                train_instances[i].imported.mesh.cells,
                clamped_node_indices=face_node_indices_3d(
                    train_instances[i].imported.mesh,
                    train_instances[i].clamped_face_tags,
                ),
                alpha=pre_cfg.helmholtz_alpha,
                reg=pre_cfg.helmholtz_reg,
                cg_sweeps=pre_cfg.cg_sweeps,
            )
            for i in range(n_b)
        ]

        def _inst_energy(i_idx: int, u_in: torch.Tensor) -> torch.Tensor:
            tg = tet_grads[i_idx]
            _, _, _, f_ext_i = nodes_list[i_idx]
            g_u = tg.grad_u(u_in)
            f_d = eye3 + g_u
            det_d = torch.linalg.det(f_d)
            adm_d = det_d > 1.0e-5
            safe_d = torch.where(adm_d[..., None, None], f_d, eye3.expand_as(f_d))
            w_d = torch.where(
                adm_d, energy_density(safe_d, mat), torch.zeros_like(det_d)
            )
            strain_d = torch.sum(w_d * tg.qp_weights.unsqueeze(0))
            ext_d = torch.sum(f_ext_i * u_in)
            f_sq = float(torch.sum(f_ext_i * f_ext_i).item())
            l_char_i = max(tg.total_volume ** (1.0 / 3.0), 1.0e-6)
            w_scale = max(f_sq / max(e_ref * l_char_i, 1.0e-12), 1.0e-12)
            pi_d = (strain_d - ext_d) / w_scale
            bar_d = torch.mean(torch.relu(t_cfg.barrier_threshold - det_d).square())
            tot_d: torch.Tensor = pi_d + t_cfg.barrier_weight * bar_d
            u_ref_i = fem_targets[i_idx]
            if u_ref_i is not None:
                ref_n = torch.linalg.vector_norm(u_ref_i).clamp_min(1.0e-6)
                rel = torch.linalg.vector_norm(u_in - u_ref_i) / ref_n
                tot_d = tot_d + t_cfg.supervision_weight * (rel + 0.5 * rel.square())
            return tot_d

        best_energy = float("inf")
        best_state = {k: v.detach().clone() for k, v in operator.state_dict().items()}
        if resumed is not None and resumed.get("best_state") is not None:
            best_energy = float(resumed["best_energy"])
            best_state = {
                k: v.to(device=device) for k, v in resumed["best_state"].items()
            }

        for epoch in range(start_epoch, t_cfg.epochs):
            epoch_started = _before_epoch(epoch, (best_energy, best_state))
            optimizer.zero_grad(set_to_none=True)
            with autocast_context(c_cfg):
                enc_all = operator.encode_surface(
                    s_cent, s_norm, s_area, s_feat, surface_mask=s_mask
                )
            total_surr = torch.zeros((), dtype=dtype, device=device)
            true_pi_acc = 0.0
            for i in range(n_b):
                enc_i = Surface3DEncoding(
                    slice_tokens=enc_all.slice_tokens[i : i + 1],
                    origin=enc_all.origin[i : i + 1],
                    extent=enc_all.extent[i : i + 1],
                )
                p_i = p_batch[i : i + 1]
                n_t, n_sc, n_off, _ = nodes_list[i]
                with autocast_context(c_cfg):
                    u_nodes = operator.displacement(
                        encoding=enc_i,
                        query_xyz=n_t,
                        parameters=p_i,
                        lifting_offset=n_off,
                        lifting_scale=n_sc,
                    )
                u_eval = u_nodes.to(dtype=dtype)
                with torch.no_grad():
                    true_pi_acc += float(_inst_energy(i, u_eval).item()) / float(n_b)
                surr_i, _, _ = preconditioned_variational_surrogate(
                    u_eval, lambda u_in, idx=i: _inst_energy(idx, u_in), preconds[i]
                )
                total_surr = total_surr + surr_i / float(n_b)

            loss_val = validate_loss_finite(true_pi_acc)
            if loss_val < best_energy:
                best_energy = loss_val
                best_state = {
                    k: v.detach().clone() for k, v in operator.state_dict().items()
                }
            total_surr.backward()  # type: ignore[no-untyped-call]
            torch.nn.utils.clip_grad_norm_(operator.parameters(), max_norm=5.0)
            optimizer.step()
            scheduler.step()
            loss_history.append(loss_val)
            if control is not None:
                control.timed_epoch(epoch_started)

        operator.load_state_dict(best_state)
        if pre_cfg.kind is PreconditionerKind.SOBOLEV_LBFGS and pre_cfg.lbfgs_steps > 0:
            lbfgs = torch.optim.LBFGS(
                operator.parameters(),
                lr=pre_cfg.lbfgs_lr,
                max_iter=pre_cfg.lbfgs_steps,
                history_size=pre_cfg.lbfgs_history_size,
                tolerance_grad=1.0e-12,
                tolerance_change=1.0e-14,
                line_search_fn="strong_wolfe",
            )

            def _parametric_lbfgs_closure() -> torch.Tensor:
                lbfgs.zero_grad()
                enc_all_l = operator.encode_surface(
                    s_cent, s_norm, s_area, s_feat, surface_mask=s_mask
                )
                tot_l = torch.zeros((), dtype=dtype, device=device)
                for i_l in range(n_b):
                    enc_il = Surface3DEncoding(
                        slice_tokens=enc_all_l.slice_tokens[i_l : i_l + 1],
                        origin=enc_all_l.origin[i_l : i_l + 1],
                        extent=enc_all_l.extent[i_l : i_l + 1],
                    )
                    n_tl, n_scl, n_offl, _ = nodes_list[i_l]
                    u_l = operator.displacement(
                        encoding=enc_il,
                        query_xyz=n_tl,
                        parameters=p_batch[i_l : i_l + 1],
                        lifting_offset=n_offl,
                        lifting_scale=n_scl,
                    ).to(dtype=dtype)
                    tot_l = tot_l + _inst_energy(i_l, u_l) / float(n_b)
                tot_l.backward()  # type: ignore[no-untyped-call]
                return tot_l

            try:
                lbfgs.step(_parametric_lbfgs_closure)  # type: ignore[no-untyped-call]
                with torch.no_grad():
                    enc_all_f = operator.encode_surface(
                        s_cent, s_norm, s_area, s_feat, surface_mask=s_mask
                    )
                    fin_pi = 0.0
                    for i_f in range(n_b):
                        enc_if = Surface3DEncoding(
                            slice_tokens=enc_all_f.slice_tokens[i_f : i_f + 1],
                            origin=enc_all_f.origin[i_f : i_f + 1],
                            extent=enc_all_f.extent[i_f : i_f + 1],
                        )
                        n_tf, n_scf, n_offf, _ = nodes_list[i_f]
                        u_f = operator.displacement(
                            encoding=enc_if,
                            query_xyz=n_tf,
                            parameters=p_batch[i_f : i_f + 1],
                            lifting_offset=n_offf,
                            lifting_scale=n_scf,
                        ).to(dtype=dtype)
                        fin_pi += float(_inst_energy(i_f, u_f).item()) / float(n_b)
                if math.isfinite(fin_pi) and fin_pi <= best_energy:
                    best_energy = fin_pi
                    loss_history.append(fin_pi)
                else:
                    operator.load_state_dict(best_state)
            except RuntimeError:
                operator.load_state_dict(best_state)
    else:
        for epoch in range(start_epoch, t_cfg.epochs):
            epoch_started = _before_epoch(epoch)
            optimizer.zero_grad(set_to_none=True)
            with autocast_context(c_cfg):
                enc_all = operator.encode_surface(
                    s_cent, s_norm, s_area, s_feat, surface_mask=s_mask
                )
            total_loss = torch.zeros((), dtype=dtype, device=device)
            for i in range(n_b):
                enc_i = Surface3DEncoding(
                    slice_tokens=enc_all.slice_tokens[i : i + 1],
                    origin=enc_all.origin[i : i + 1],
                    extent=enc_all.extent[i : i + 1],
                )
                p_i = p_batch[i : i + 1]
                q_pts_all, q_wts_all, vol_i = quad_data[i]
                n_q = int(q_pts_all.shape[0])
                if (
                    t_cfg.quadrature_subsample is not None
                    and t_cfg.quadrature_subsample < n_q
                ):
                    idx = torch.randperm(n_q, generator=gen)[
                        : t_cfg.quadrature_subsample
                    ].to(device=device)
                    q_pts = q_pts_all[idx].unsqueeze(0)
                    q_wts = q_wts_all[idx] * (
                        float(n_q) / float(t_cfg.quadrature_subsample)
                    )
                else:
                    q_pts = q_pts_all.unsqueeze(0)
                    q_wts = q_wts_all

                with autocast_context(c_cfg):
                    _, grad_u = lifted_displacement_and_gradient(
                        operator,
                        encoding=enc_i,
                        query_xyz=q_pts,
                        parameters=p_i,
                        lifting=liftings[i],  # type: ignore[arg-type]
                        create_graph=True,
                    )
                f_def = eye3 + grad_u.to(dtype=dtype)
                det_f = torch.linalg.det(f_def)
                adm = det_f > 1.0e-5
                safe_f = torch.where(adm[..., None, None], f_def, eye3.expand_as(f_def))
                w_d = torch.where(
                    adm, energy_density(safe_f, mat), torch.zeros_like(det_f)
                )
                strain_e = torch.sum(w_d * q_wts.unsqueeze(0))

                n_t, n_sc, n_off, f_ext = nodes_list[i]
                with autocast_context(c_cfg):
                    u_nodes = operator.displacement(
                        encoding=enc_i,
                        query_xyz=n_t,
                        parameters=p_i,
                        lifting_offset=n_off,
                        lifting_scale=n_sc,
                    )
                u_eval = u_nodes.to(dtype=dtype)
                ext_w = torch.sum(f_ext * u_eval)
                e_scale = max(e_ref * vol_i, 1.0e-12)
                pi_i = (strain_e - ext_w) / e_scale
                bar_i = torch.mean(torch.relu(t_cfg.barrier_threshold - det_f).square())
                inst_loss = pi_i + t_cfg.barrier_weight * bar_i

                u_ref = fem_targets[i]
                if u_ref is not None:
                    ref_n = torch.linalg.vector_norm(u_ref).clamp_min(1.0e-6)
                    rel = torch.linalg.vector_norm(u_eval - u_ref) / ref_n
                    inst_loss = inst_loss + t_cfg.supervision_weight * (
                        rel + 0.5 * rel.square()
                    )
                total_loss = total_loss + inst_loss / float(n_b)

            loss_val = validate_loss_finite(float(total_loss.detach().item()))
            total_loss.backward()  # type: ignore[no-untyped-call]
            torch.nn.utils.clip_grad_norm_(operator.parameters(), max_norm=5.0)
            optimizer.step()
            scheduler.step()
            loss_history.append(loss_val)
            if control is not None:
                control.timed_epoch(epoch_started)

    session.complete()
    operator = operator.to(device="cpu")

    # Fit TRAIN-only GeometryOODDetector3D using geometric descriptors + pooled slice latents
    with torch.no_grad():
        latents: list[list[float]] = []
        for inst in train_instances:
            sc, sn, sa, sf = build_gale_surface_3d_tensors(
                inst.imported.mesh,
                clamped_face_tags=inst.clamped_face_tags,
                loaded_face_tags=inst.loaded_face_tags,
                dtype=dtype,
            )
            enc = operator.encode_surface(sc, sn, sa, sf)
            pooled = enc.slice_tokens.mean(dim=1)[0, :8].tolist()
            latents.append([float(v) for v in pooled])

    ood_detector = GeometryOODDetector3D.fit(
        [inst.descriptor for inst in train_instances],
        latent_vectors=latents,
    )
    if use_pre_pino:
        training_mode = (
            "multi-fidelity-pre-pino"
            if t_cfg.use_fem_supervision
            else "variational-pre-pino-label-free"
        )
    else:
        training_mode = (
            "multi-fidelity-label-efficient"
            if t_cfg.use_fem_supervision
            else "variational-energy-label-free"
        )
    if store is not None:
        # Done: the kept anchors and checkpoint have served their purpose.
        store.clear()
    return Parametric3DBundle(
        spec=spec,
        physics=physics,
        operator=operator,
        ood_detector=ood_detector,
        training_mode=training_mode,
        loss_history=tuple(loss_history),
        train_count=len(train_instances),
        claim_level="NOT_VERIFIED",
    )


def training_settings_document(config: Parametric3DTrainingConfig) -> dict[str, Any]:
    """The training settings a bundle records, so a retrain can repeat them."""
    return {
        "epochs": config.epochs,
        "learning_rate": config.learning_rate,
        "barrier_weight": config.barrier_weight,
        "barrier_threshold": config.barrier_threshold,
        "supervision_weight": config.supervision_weight,
        "quadrature_subsample": config.quadrature_subsample,
        "use_fem_supervision": config.use_fem_supervision,
        "seed": config.seed,
    }


def save_parametric_3d_bundle(
    bundle: Parametric3DBundle,
    output_dir: Path | str,
    *,
    extra_designs: Sequence[Mapping[str, float]] = (),
    training: Parametric3DTrainingConfig | None = None,
    retrained_from: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    """Persist a tamper-checked ``formamech.parametric-3d-bundle-v1`` directory.

    ``extra_designs`` are the designs added to the sampled ones on purpose (for
    example red-team counterexamples). They are recorded in the manifest, only when
    there are any, so a retrain can keep them and sample the same number of designs.
    ``training`` records the settings the bundle was trained with and
    ``retrained_from`` the bundle it was retrained from (its folder and hash), so a
    retrain can be like for like and a red team can re-check what the earlier
    bundle got wrong. Both are written only when given; neither enters the bundle
    hash.
    """
    out = Path(output_dir).resolve()
    out.mkdir(parents=True, exist_ok=True)
    state = {
        k: v.detach().contiguous().cpu()
        for k, v in bundle.operator.state_dict().items()
    }
    dtype_str = str(next(iter(state.values())).dtype).removeprefix("torch.")
    w_bytes = save_safetensors(state, metadata={"schema": PARAMETRIC_3D_BUNDLE_SCHEMA})
    (out / "weights.safetensors").write_bytes(w_bytes)
    w_sha = hashlib.sha256(w_bytes).hexdigest()

    manifest: dict[str, Any] = {
        "schema": PARAMETRIC_3D_BUNDLE_SCHEMA,
        "bundle_hash": bundle.bundle_hash,
        "spec": bundle.spec.document(),
        "physics": bundle.physics.document(),
        "operator_config": asdict(bundle.operator.config),
        "ood_detector": bundle.ood_detector.document(),
        "training_mode": bundle.training_mode,
        "loss_history": list(bundle.loss_history),
        "train_count": bundle.train_count,
        "claim_level": bundle.claim_level,
        "dtype": dtype_str,
        "weights_sha256": w_sha,
    }
    from piginot.materials import (
        NEURAL_PANN_PREFIX,
        neural_material_for,
        serialize_neural_material_bytes,
    )

    if bundle.physics.material_model.startswith(NEURAL_PANN_PREFIX):
        neural_mat = neural_material_for(bundle.physics.material_model)
        if neural_mat is None:
            raise ValueError(
                f"neural material {bundle.physics.material_model!r} is not registered; "
                "cannot save self-contained parametric 3D bundle"
            )
        nm_bytes = serialize_neural_material_bytes(neural_mat)
        (out / "neural_material.safetensors").write_bytes(nm_bytes)
        manifest["neural_material_file"] = "neural_material.safetensors"
        manifest["neural_material_sha256"] = hashlib.sha256(nm_bytes).hexdigest()

    if extra_designs:
        manifest["extra_designs"] = [
            {str(k): float(v) for k, v in sorted(d.items())} for d in extra_designs
        ]
    if training is not None:
        manifest["training"] = training_settings_document(training)
    if retrained_from is not None:
        manifest["retrained_from"] = {str(k): str(v) for k, v in retrained_from.items()}
    manifest["manifest_sha256"] = _sha256_doc(manifest)
    (out / "bundle.json").write_bytes(canonical_json_bytes(manifest) + b"\n")
    return manifest


def load_parametric_3d_bundle(bundle_dir: Path | str) -> Parametric3DBundle:
    """Verify SHA-256 digests and load a ``formamech.parametric-3d-bundle-v1`` bundle."""
    root = Path(bundle_dir).resolve()
    raw = json.loads((root / "bundle.json").read_text(encoding="utf-8"))
    if raw.get("schema") != PARAMETRIC_3D_BUNDLE_SCHEMA:
        raise ValueError(
            f"unexpected parametric 3D bundle schema {raw.get('schema')!r}"
        )
    recorded = raw.get("manifest_sha256")
    without_m = {k: v for k, v in raw.items() if k != "manifest_sha256"}
    if _sha256_doc(without_m) != recorded:
        raise ValueError("parametric 3D bundle manifest SHA-256 mismatch")
    w_bytes = (root / "weights.safetensors").read_bytes()
    if hashlib.sha256(w_bytes).hexdigest() != raw["weights_sha256"]:
        raise ValueError("parametric 3D bundle weights SHA-256 mismatch")

    spec = ParametricCadSpec3D.from_document(raw["spec"])
    physics = Parametric3DPhysicsConfig.from_document(raw["physics"])

    from piginot.materials import (
        NEURAL_PANN_PREFIX,
        deserialize_neural_material_bytes,
        register_neural_material,
    )

    nm_file = raw.get("neural_material_file")
    if nm_file is not None or physics.material_model.startswith(NEURAL_PANN_PREFIX):
        if not isinstance(nm_file, str) or not nm_file:
            raise ValueError(
                f"parametric 3D bundle declares neural material {physics.material_model!r} "
                "without neural_material_file"
            )
        nm_path = root / nm_file
        if not nm_path.is_file():
            raise FileNotFoundError(
                f"parametric 3D bundle neural material file missing: {nm_path}"
            )
        nm_bytes = nm_path.read_bytes()
        expected_nm_sha = raw.get("neural_material_sha256")
        if (
            not isinstance(expected_nm_sha, str)
            or hashlib.sha256(nm_bytes).hexdigest() != expected_nm_sha
        ):
            raise ValueError(
                "parametric 3D bundle neural_material.safetensors SHA-256 mismatch"
            )
        loaded_nm = deserialize_neural_material_bytes(nm_bytes)
        if loaded_nm.model_name != physics.material_model:
            raise ValueError(
                f"parametric 3D bundle neural material model mismatch: "
                f"manifest={physics.material_model!r}, weights={loaded_nm.model_name!r}"
            )
        register_neural_material(loaded_nm)

    op_cfg = Surface3DConfig(**dict(raw["operator_config"]))
    dtype = torch.float32 if raw.get("dtype") == "float32" else torch.float64
    op = Surface3DEnergyOperator(op_cfg).to(dtype=dtype)
    tensors = load_safetensors(w_bytes)
    op.load_state_dict({k: v.to(dtype=dtype) for k, v in tensors.items()}, strict=True)
    ood = GeometryOODDetector3D.from_document(raw["ood_detector"])
    return Parametric3DBundle(
        spec=spec,
        physics=physics,
        operator=op,
        ood_detector=ood,
        training_mode=str(raw["training_mode"]),
        loss_history=tuple(float(v) for v in raw.get("loss_history", ())),
        train_count=int(raw["train_count"]),
        claim_level=str(raw.get("claim_level", "NOT_VERIFIED")),
    )


@dataclass(frozen=True, slots=True)
class Parametric3DPredictionReport:
    """Result of predicting (or refusing) an unseen 3D CAD parameter variant."""

    parameters: Mapping[str, float]
    mode: PredictMode3D
    accepted: bool
    ood_report: GeometryOODReport3D | None
    volume_mm3: float | None
    max_displacement_mm: float | None
    peak_von_mises_mpa: float | None
    compliance_n_mm: float | None
    min_det_f: float | None
    displacement_rel_l2_error: float | None
    fem_result: FemResult3D | None
    nodal_displacement: FloatArray | None
    nodal_von_mises_mpa: FloatArray | None
    wall_time_s: float
    claim_level: str
    reason: str
    quadrature_peak_von_mises_mpa: float | None = None
    element_peak_von_mises_mpa: FloatArray | None = None
    conformal_uq: Conformal3DAssessment | None = None
    regime_verdict: RegimeGuardVerdict | None = None
    dwr_3d: Dwr3DCertificationResult | None = None
    escalated: bool = False
    serving_path: str = "operator"
    trust_receipt: Mapping[str, Any] | None = None
    trust_receipt_sha256: str | None = None
    # Certified mode: the relative error the answer's own estimates were judged
    # against, and why it fell back to FEM (None when it did not need to).
    error_tolerance: float | None = None
    escalation_reason: str | None = None

    @property
    def report_hash(self) -> str:
        return _sha256_doc(self.document())

    def document(self) -> dict[str, Any]:
        doc: dict[str, Any] = {
            "schema": PARAMETRIC_3D_PREDICTION_SCHEMA,
            "parameters": {k: float(v) for k, v in sorted(self.parameters.items())},
            "mode": self.mode,
            "accepted": self.accepted,
            "ood_report": None
            if self.ood_report is None
            else self.ood_report.document(),
            "volume_mm3": self.volume_mm3,
            "max_displacement_mm": self.max_displacement_mm,
            "peak_von_mises_mpa": self.peak_von_mises_mpa,
            "quadrature_peak_von_mises_mpa": self.quadrature_peak_von_mises_mpa,
            "compliance_n_mm": self.compliance_n_mm,
            "min_det_f": self.min_det_f,
            "displacement_rel_l2_error": self.displacement_rel_l2_error,
            "wall_time_s": float(self.wall_time_s),
            "claim_level": self.claim_level,
            "serving_path": self.serving_path,
            "escalated": self.escalated,
            "reason": self.reason,
        }
        if self.fem_result is not None and self.fem_result.reference_solver is not None:
            # An external program produced the solve: say which, in the report itself.
            doc["reference_solver"] = dict(self.fem_result.reference_solver)
        if self.conformal_uq is not None:
            doc["conformal_uq"] = self.conformal_uq.document()
        if self.regime_verdict is not None:
            doc["regime_verdict"] = self.regime_verdict.document()
        if self.dwr_3d is not None:
            doc["dwr_3d"] = self.dwr_3d.document()
        if self.error_tolerance is not None:
            doc["error_tolerance"] = float(self.error_tolerance)
        if self.escalation_reason is not None:
            doc["escalation_reason"] = self.escalation_reason
        if self.trust_receipt is not None:
            doc["trust_receipt"] = dict(self.trust_receipt)
            doc["trust_receipt_sha256"] = self.trust_receipt_sha256
        return doc


def _solver_hotspots(
    fem_res: FemResult3D,
    surrogate_element_peak: Any,
    surrogate_quadrature_peak: float | None,
) -> tuple[Any, float | None]:
    """Stress hotspots to report once a reference solve has replaced the surrogate's field.

    The in-house solvers report their own Gauss-point peaks and the surrogate's value
    stays as the fallback it always was. A solver that does not report Gauss-point
    stress (an external reference) must not be given the surrogate's number, or a
    comparison of the two would measure the surrogate against itself: the hotspots are
    then left out instead.
    """
    if fem_res.reference_solver is not None:
        return fem_res.element_peak_von_mises_mpa, fem_res.quadrature_peak_von_mises_mpa
    elem = fem_res.element_peak_von_mises_mpa
    quad = fem_res.quadrature_peak_von_mises_mpa
    return (
        surrogate_element_peak if elem is None else elem,
        surrogate_quadrature_peak if quad is None else quad,
    )


def _build_3d_trust_receipt(
    *,
    bundle: Parametric3DBundle,
    mode: str,
    serving_path: str,
    mesh_id: str | None,
    accepted: bool,
    min_det_f: float | None,
    conformal_uq: Conformal3DAssessment | None,
    dwr_3d: Dwr3DCertificationResult | None,
    fem_res: FemResult3D | None,
    reason: str,
    needs_fem: bool = False,
) -> tuple[dict[str, Any], str]:
    """Build the 3D Trust Receipt.

    ``needs_fem``: the answer's own checks asked for an exact FEM solve (an error
    estimate above tolerance, a regime guard, a red-team fence). Without a converged
    solve the answer is then not DWR-bounded, whatever the DWR verdict says.
    """
    tier0_doc: dict[str, Any] | None = None
    if accepted and min_det_f is not None:
        tier0_doc = {
            "passed": bool(math.isfinite(min_det_f) and min_det_f > 1.0e-6),
            "min_det_f_3d": float(min_det_f),
        }
    conf_doc = None if conformal_uq is None else conformal_uq.document()
    dwr_doc = (
        None
        if dwr_3d is None
        else {
            "verdict": dwr_3d.verdict.value,
            "eta_energy": dwr_3d.eta_energy,
            "one_step_disp_rel_l2": dwr_3d.one_step_disp_rel_l2,
            "escalation_tolerance": dwr_3d.escalation_tolerance,
            "worst_relative_estimate": dwr_3d.worst_relative_estimate,
            "worst_quantity": dwr_3d.worst_quantity,
            "within_tolerance": not dwr_3d.should_escalate,
        }
    )
    tier2_doc: dict[str, Any] | None = (
        None
        if fem_res is None
        else {
            "converged": bool(fem_res.converged),
            "serving_path": serving_path,
            "newton_iterations": fem_res.total_newton_iterations,
        }
    )
    if tier2_doc is not None and fem_res is not None and fem_res.snap_stats is not None:
        tier2_doc["snap_preconditioning"] = dict(fem_res.snap_stats)
    if (
        tier2_doc is not None
        and fem_res is not None
        and fem_res.reference_solver is not None
    ):
        tier2_doc["reference_solver"] = dict(fem_res.reference_solver)
    if not accepted:
        tier = VerificationTier.REFUSED
    elif fem_res is not None and fem_res.converged:
        tier = VerificationTier.DISCRETE_FEM_VERIFIED
    elif dwr_doc is not None and dwr_doc.get("verdict") == "OK" and not needs_fem:
        tier = VerificationTier.DWR_BOUNDED
    elif (
        tier0_doc is not None
        and tier0_doc.get("passed") is True
        and conf_doc is not None
        and conf_doc.get("refused") is False
    ):
        tier = VerificationTier.CONFORMAL_BOUNDED
    elif tier0_doc is not None and tier0_doc.get("passed") is True:
        tier = VerificationTier.SURROGATE_ADMISSIBLE
    else:
        tier = VerificationTier.SURROGATE_UNCHECKED

    receipt = TrustReceipt(
        mode=mode,
        serving_path=serving_path,
        claim_level=bundle.claim_level,
        verification_tier=tier,
        artifact_digests=ArtifactDigests(
            bundle_manifest_sha256=bundle.bundle_hash,
            mesh_id=mesh_id,
            problem_hash=bundle.spec.spec_hash,
            solver_backend_id=None if fem_res is None else fem_res.backend_name,
        ),
        tier0_admissibility=tier0_doc,
        tier1_conformal=conf_doc,
        tier1_dwr=dwr_doc,
        tier2_fem=tier2_doc,
        reason=reason,
    )
    return receipt.document(), receipt.receipt_sha256


def predict_parametric_3d(
    bundle: Parametric3DBundle,
    parameters: Mapping[str, float],
    *,
    mode: PredictMode3D = "fast",
    backend: Solver3D | None = None,
    linear_solver: LinearSolverConfig | None = None,
    conformal_record: Conformal3DCalibrationRecord | None = None,
    regime_guard: PhysicsRegimeGuard3D | None = None,
    escalate: bool = True,
    dwr_tolerance: float | None = None,
    escalate_because: str | None = None,
    snap_mode: str = "auto",
    snap_config: Any | None = None,
    emit_receipt: bool = True,
    instance: ParametricInstance3D | None = None,
) -> Parametric3DPredictionReport:
    """Evaluate (or fail-closed refuse) an unseen 3D CAD variant.

    ``instance`` serves a variant that was already built and verified (for example
    on a different mesh size than the bundle's spec); by default it is built from
    ``parameters`` with the bundle's own spec.

    * ``fast``: zero-FEM 3D operator + unsmoothed element hotspots + <1% conformal
      UQ / draft ARP6983/ED-324 shifts + physics-regime guards + RFC 8785 Trust Receipt.
    * ``certified``: fast path + single-linearization 3D DWR adjoint. The answer
      falls back to a warm-started exact FEM solve when its own error estimate
      (any QoI's relative DWR estimate, or the one-step field change) exceeds
      ``dwr_tolerance`` (default :data:`DEFAULT_CERTIFIED_ERROR_TOLERANCE`), when the
      linearization is folded or unstable, when a regime guard fails, or when the
      caller names a reason in ``escalate_because`` (a red-team fence, say). With
      ``escalate=False`` the operator answer is served instead and its receipt is
      not DWR-bounded.
    * ``exact``: warm-started 3D nonlinear FEM verification solve.
    """
    tolerance = (
        DEFAULT_CERTIFIED_ERROR_TOLERANCE
        if dwr_tolerance is None
        else float(dwr_tolerance)
    )
    if not (math.isfinite(tolerance) and tolerance > 0.0):
        raise ValueError("dwr_tolerance must be finite and positive")
    t0 = time.perf_counter()
    guard = TopologyStabilityGuard3D(bundle.spec)
    try:
        inst = (
            instance
            if instance is not None
            else guard.build_and_verify(parameters, instance_id="query-3d")
        )
    except ParametricTopology3DError as exc:
        reason = f"topology refused: {exc}"
        rc_doc, rc_sha = (
            _build_3d_trust_receipt(
                bundle=bundle,
                mode=mode,
                serving_path="refused",
                mesh_id=None,
                accepted=False,
                min_det_f=None,
                conformal_uq=None,
                dwr_3d=None,
                fem_res=None,
                reason=reason,
            )
            if emit_receipt
            else (None, None)
        )
        return Parametric3DPredictionReport(
            parameters=dict(parameters),
            mode=mode,
            accepted=False,
            ood_report=None,
            volume_mm3=None,
            max_displacement_mm=None,
            peak_von_mises_mpa=None,
            compliance_n_mm=None,
            min_det_f=None,
            displacement_rel_l2_error=None,
            fem_result=None,
            nodal_displacement=None,
            nodal_von_mises_mpa=None,
            wall_time_s=time.perf_counter() - t0,
            claim_level=bundle.claim_level,
            reason=reason,
            serving_path="refused",
            trust_receipt=rc_doc,
            trust_receipt_sha256=rc_sha,
        )

    mesh = inst.imported.mesh
    dtype = next(bundle.operator.parameters()).dtype
    sc, sn, sa, sf = build_gale_surface_3d_tensors(
        mesh,
        clamped_face_tags=inst.clamped_face_tags,
        loaded_face_tags=inst.loaded_face_tags,
        dtype=dtype,
    )
    with torch.no_grad():
        enc = bundle.operator.encode_surface(sc, sn, sa, sf)
        pooled = [float(v) for v in enc.slice_tokens.mean(dim=1)[0, :8].tolist()]

    ood_rep = bundle.ood_detector.score(inst.descriptor, latent_vector=pooled)
    if not ood_rep.accepted:
        reason = f"OOD refused: {ood_rep.reason}"
        rc_doc, rc_sha = (
            _build_3d_trust_receipt(
                bundle=bundle,
                mode=mode,
                serving_path="refused",
                mesh_id=mesh.mesh_id,
                accepted=False,
                min_det_f=None,
                conformal_uq=None,
                dwr_3d=None,
                fem_res=None,
                reason=reason,
            )
            if emit_receipt
            else (None, None)
        )
        return Parametric3DPredictionReport(
            parameters=dict(inst.parameters),
            mode=mode,
            accepted=False,
            ood_report=ood_rep,
            volume_mm3=float(inst.imported.volume_mm3),
            max_displacement_mm=None,
            peak_von_mises_mpa=None,
            compliance_n_mm=None,
            min_det_f=None,
            displacement_rel_l2_error=None,
            fem_result=None,
            nodal_displacement=None,
            nodal_von_mises_mpa=None,
            wall_time_s=time.perf_counter() - t0,
            claim_level=bundle.claim_level,
            reason=reason,
            serving_path="refused",
            trust_receipt=rc_doc,
            trust_receipt_sha256=rc_sha,
        )

    lift = build_adf_lifting_from_mesh_faces(
        mesh, inst.clamped_face_tags, displacement_scale_mm=1.0
    )
    p_t = torch.tensor([_norm_param_vector(bundle.spec, inst.parameters)], dtype=dtype)
    nodes_t = torch.tensor(mesh.nodes, dtype=dtype).unsqueeze(0)
    n_sc, n_off = lift.scale_and_offset(nodes_t)
    with torch.no_grad():
        u_pred_t = bundle.operator.displacement(
            encoding=enc,
            query_xyz=nodes_t,
            parameters=p_t,
            lifting_offset=n_off,
            lifting_scale=n_sc,
        )
    u_pred = u_pred_t[0].to(torch.float64).numpy()

    # Cell centroid gradient for det(F), unsmoothed element hotspots & nodal Cauchy VM
    nodes_np = np.asarray(mesh.nodes, dtype=np.float64)
    cells_np = np.asarray(mesh.cells, dtype=np.int64)
    cell_centers = np.mean(nodes_np[cells_np[:, :4]], axis=1)
    p0, p1, p2, p3 = (
        nodes_np[cells_np[:, 0]],
        nodes_np[cells_np[:, 1]],
        nodes_np[cells_np[:, 2]],
        nodes_np[cells_np[:, 3]],
    )
    cell_vols = np.abs(np.einsum("ij,ij->i", np.cross(p1 - p0, p2 - p0), p3 - p0) / 6.0)
    c_t = torch.tensor(cell_centers, dtype=dtype).unsqueeze(0)
    _, grad_c = lifted_displacement_and_gradient(
        bundle.operator,
        encoding=enc,
        query_xyz=c_t,
        parameters=p_t,
        lifting=lift,  # type: ignore[arg-type]
        create_graph=False,
    )
    f_c = (
        grad_c[0].detach().to(torch.float64).numpy()
        + np.eye(3, dtype=np.float64)[None, :, :]
    )
    min_det = float(np.min(np.linalg.det(f_c)))
    if min_det <= 1.0e-6 or not np.all(np.isfinite(f_c)):
        reason = f"inadmissible predicted 3D deformation (min det F = {min_det:.4g})"
        rc_doc, rc_sha = (
            _build_3d_trust_receipt(
                bundle=bundle,
                mode=mode,
                serving_path="refused",
                mesh_id=mesh.mesh_id,
                accepted=False,
                min_det_f=min_det,
                conformal_uq=None,
                dwr_3d=None,
                fem_res=None,
                reason=reason,
            )
            if emit_receipt
            else (None, None)
        )
        return Parametric3DPredictionReport(
            parameters=dict(inst.parameters),
            mode=mode,
            accepted=False,
            ood_report=ood_rep,
            volume_mm3=float(inst.imported.volume_mm3),
            max_displacement_mm=float(np.max(np.linalg.norm(u_pred, axis=1))),
            peak_von_mises_mpa=None,
            compliance_n_mm=None,
            min_det_f=min_det,
            displacement_rel_l2_error=None,
            fem_result=None,
            nodal_displacement=u_pred,
            nodal_von_mises_mpa=None,
            wall_time_s=time.perf_counter() - t0,
            claim_level=bundle.claim_level,
            reason=reason,
            serving_path="refused",
            trust_receipt=rc_doc,
            trust_receipt_sha256=rc_sha,
        )

    with torch.no_grad():
        p_c = first_piola(
            torch.from_numpy(np.ascontiguousarray(f_c)), bundle.physics.material_spec()
        ).numpy()
    elem_peak_vm, quad_peak_vm, _ = compute_3d_element_hotspots(
        p_c[:, None, :, :], f_c[:, None, :, :]
    )
    vm_cell = _cauchy_von_mises_3d(p_c[:, None, :, :], f_c[:, None, :, :])[:, 0]
    vm_nodes = _project_cell_scalar_to_nodes_3d(mesh, vm_cell, cell_vols)
    f_ext = assemble_surface_tractions_3d(
        mesh,
        (TractionBC3D("loaded", inst.loaded_face_tags, bundle.physics.traction_mpa),),
    )
    comp = float(np.sum(f_ext * u_pred))
    max_u_pred = float(np.max(np.linalg.norm(u_pred, axis=1)))
    peak_vm_nodal = float(np.max(vm_nodes))

    # Negligible-overhead (<1%) 3D split-conformal UQ & draft ARP6983/ED-324 shifts
    conformal_uq: Conformal3DAssessment | None = None
    if conformal_record is not None:
        conformal_uq = conformal_record.evaluate(
            {
                "max_displacement_mm": max_u_pred,
                "peak_von_mises_mpa": peak_vm_nodal,
                "quadrature_peak_von_mises_mpa": quad_peak_vm,
                "compliance_n_mm": comp,
            },
            latent_vector=pooled,
        )

    # Physics-regime transition guards
    regime_verdict: RegimeGuardVerdict | None = None
    if regime_guard is not None:
        req_tmp = _build_fem_request(inst, bundle.physics, linear_solver=linear_solver)
        regime_verdict = regime_guard.evaluate(
            mesh,
            nodal_displacement=u_pred,
            min_det_f=min_det,
            element_peak_von_mises_mpa=elem_peak_vm,
            clamped_face_tags=inst.clamped_face_tags,
            loaded_face_tags=inst.loaded_face_tags,
            traction_mpa=bundle.physics.traction_mpa,
            material=req_tmp.material,
            dirichlet_bcs=req_tmp.dirichlet_bcs,
            traction_bcs=req_tmp.traction_bcs,
        )
        # A fast answer has no FEM to fall back on; certified escalates below.
        if not regime_verdict.passed and mode == "fast":
            reason = f"physics-regime guard refused: {regime_verdict.reason}"
            rc_doc, rc_sha = (
                _build_3d_trust_receipt(
                    bundle=bundle,
                    mode=mode,
                    serving_path="refused",
                    mesh_id=mesh.mesh_id,
                    accepted=False,
                    min_det_f=min_det,
                    conformal_uq=conformal_uq,
                    dwr_3d=None,
                    fem_res=None,
                    reason=reason,
                )
                if emit_receipt
                else (None, None)
            )
            return Parametric3DPredictionReport(
                parameters=dict(inst.parameters),
                mode=mode,
                accepted=False,
                ood_report=ood_rep,
                volume_mm3=float(inst.imported.volume_mm3),
                max_displacement_mm=max_u_pred,
                peak_von_mises_mpa=peak_vm_nodal,
                quadrature_peak_von_mises_mpa=quad_peak_vm,
                element_peak_von_mises_mpa=elem_peak_vm,
                compliance_n_mm=comp,
                min_det_f=min_det,
                displacement_rel_l2_error=None,
                fem_result=None,
                nodal_displacement=u_pred,
                nodal_von_mises_mpa=vm_nodes,
                wall_time_s=time.perf_counter() - t0,
                claim_level=bundle.claim_level,
                reason=reason,
                conformal_uq=conformal_uq,
                regime_verdict=regime_verdict,
                serving_path="refused",
                trust_receipt=rc_doc,
                trust_receipt_sha256=rc_sha,
            )

    fem_res: FemResult3D | None = None
    dwr_3d: Dwr3DCertificationResult | None = None
    disp_err: float | None = None
    final_u = u_pred
    final_vm = vm_nodes
    final_elem_vm = elem_peak_vm
    # None once an external solver replaced the field: it reports no Gauss-point stress.
    final_quad_vm: float | None = quad_peak_vm
    final_min_det = min_det
    final_comp = comp
    escalated = False
    serving_path = "operator"

    def _solve_exact_with_policy(
        solver_inst: Solver3D,
        fem_req: FemRequest3D,
    ) -> tuple[FemResult3D, str]:
        def judged(res: FemResult3D) -> tuple[FemResult3D, str]:
            if res.converged:
                snapped = res.snap_stats is not None
                return res, "snap_newton_3d" if snapped else "warm_newton_3d"
            # A prediction that is far off must not cost the answer.
            from piginot.fem.starting_guess_3d import solve_again_from_rest

            again = solve_again_from_rest(
                solver_inst, fem_req, res, {"not_used": ["surrogate_prediction"]}
            )
            return again, "cold_newton_3d" if again.converged else "solve_failed"

        effective_snap = snap_config
        if effective_snap is None and str(snap_mode).lower() != "off":
            from piginot.serving.snap import resolve_snap_config

            effective_snap = resolve_snap_config(snap_mode, has_proposer=True)
        if effective_snap is not None:
            from piginot.serving.snap import OperatorTargetProposer

            u_flat = u_pred.reshape(-1)

            def _p3d_target(lf: float) -> FloatArray:
                return np.asarray(float(lf) * u_flat, dtype=np.float64)

            proposer = OperatorTargetProposer(
                target=_p3d_target,
                proposer_id="parametric-3d-operator-target",
            )
            res = solver_inst.solve(
                fem_req,
                initial_displacement=u_pred,
                snap_proposer=proposer,
                snap_config=effective_snap,
            )
            return judged(res)
        return judged(solver_inst.solve(fem_req, initial_displacement=u_pred))

    escalation_reason: str | None = None
    fallback_failed = False
    if mode == "certified":
        req = _build_fem_request(inst, bundle.physics, linear_solver=linear_solver)
        dwr_3d = estimate_qoi_dwr_3d(
            req,
            u_pred,
            linear_solver=linear_solver,
            escalation_tolerance=tolerance,
        )
        disp_err = dwr_3d.one_step_disp_rel_l2
        serving_path = "operator+dwr_3d"
        why: list[str] = []
        if dwr_3d.should_escalate:
            why.append(dwr_3d.reason)
        if regime_verdict is not None and not regime_verdict.passed:
            why.append(f"physics-regime guard: {regime_verdict.reason}")
        if escalate_because:
            why.append(str(escalate_because))
        escalation_reason = "; ".join(why) if why else None
        if escalate and escalation_reason is not None:
            solver = TorchFemBackend3D() if backend is None else backend
            fem_res, serving_path = _solve_exact_with_policy(solver, req)
            escalated = True
            if fem_res.converged:
                ref_n = max(float(np.linalg.norm(fem_res.nodal_displacement)), 1.0e-12)
                disp_err = float(
                    np.linalg.norm(u_pred - fem_res.nodal_displacement) / ref_n
                )
                final_u = fem_res.nodal_displacement
                final_vm = fem_res.nodal_von_mises_mpa
                final_min_det = fem_res.min_det_f
                final_comp = fem_res.external_work_n_mm
                final_elem_vm, final_quad_vm = _solver_hotspots(
                    fem_res, final_elem_vm, final_quad_vm
                )
            else:
                fallback_failed = True
    elif mode == "exact":
        solver = TorchFemBackend3D() if backend is None else backend
        req = _build_fem_request(inst, bundle.physics, linear_solver=linear_solver)
        fem_res, serving_path = _solve_exact_with_policy(solver, req)
        if fem_res.converged:
            ref_n = max(float(np.linalg.norm(fem_res.nodal_displacement)), 1.0e-12)
            disp_err = float(
                np.linalg.norm(u_pred - fem_res.nodal_displacement) / ref_n
            )
            final_u = fem_res.nodal_displacement
            final_vm = fem_res.nodal_von_mises_mpa
            final_min_det = fem_res.min_det_f
            final_comp = fem_res.external_work_n_mm
            final_elem_vm, final_quad_vm = _solver_hotspots(
                fem_res, final_elem_vm, final_quad_vm
            )

    if fallback_failed:
        reason_ok = (
            f"fell back to exact 3D FEM ({escalation_reason}), but the solve did not "
            "converge: the surrogate answer is served unchecked"
        )
    elif escalated:
        reason_ok = f"escalated to exact 3D FEM: {escalation_reason}"
    elif escalation_reason is not None:
        reason_ok = (
            f"accepted without the FEM fallback (escalate=False): {escalation_reason}"
        )
    else:
        reason_ok = "accepted"
    rc_doc, rc_sha = (
        _build_3d_trust_receipt(
            bundle=bundle,
            mode=mode,
            serving_path=serving_path,
            mesh_id=mesh.mesh_id,
            accepted=True,
            min_det_f=final_min_det,
            conformal_uq=conformal_uq,
            dwr_3d=dwr_3d,
            fem_res=fem_res,
            reason=reason_ok,
            needs_fem=escalation_reason is not None,
        )
        if emit_receipt
        else (None, None)
    )
    return Parametric3DPredictionReport(
        parameters=dict(inst.parameters),
        mode=mode,
        accepted=True,
        ood_report=ood_rep,
        volume_mm3=float(inst.imported.volume_mm3),
        max_displacement_mm=float(np.max(np.linalg.norm(final_u, axis=1))),
        peak_von_mises_mpa=float(np.max(final_vm)),
        quadrature_peak_von_mises_mpa=final_quad_vm,
        element_peak_von_mises_mpa=final_elem_vm,
        compliance_n_mm=final_comp,
        min_det_f=final_min_det,
        displacement_rel_l2_error=disp_err,
        fem_result=fem_res,
        nodal_displacement=final_u,
        nodal_von_mises_mpa=final_vm,
        wall_time_s=time.perf_counter() - t0,
        claim_level=bundle.claim_level,
        reason=reason_ok,
        conformal_uq=conformal_uq,
        regime_verdict=regime_verdict,
        dwr_3d=dwr_3d,
        escalated=escalated,
        serving_path=serving_path,
        trust_receipt=rc_doc,
        trust_receipt_sha256=rc_sha,
        error_tolerance=tolerance if mode == "certified" else None,
        escalation_reason=escalation_reason,
    )


@dataclass(frozen=True, slots=True)
class Parametric3DQualificationReport:
    """Held-out unseen 3D CAD qualification & adversarial OOD refusal report."""

    bundle_hash: str
    passed: bool
    granted_claim_level: str
    holdout_count: int
    ood_probe_count: int
    ood_refusal_rate: float
    mean_displacement_rel_l2: float
    max_displacement_rel_l2: float
    reason: str
    physical_unit_errors: Mapping[str, PhysicalUnitErrorSummary] | None = None
    # The acceptance limit the mean error was judged against, so a pass can be
    # read for what it is (a claim at 25% is not a claim at 50%).
    mean_error_limit: float | None = None
    # Which solver produced the reference solutions the surrogate was compared with.
    # "Agrees with the solver" names a solver, and a reader must be able to tell
    # whether it was the program that trained the surrogate or an independent one.
    reference_solver: Mapping[str, Any] | None = None
    # The limit on the worst relative error of the Gauss-point peak von Mises
    # stress over the held-out designs, when the stress was gated too. None: the
    # peak stress is measured (physical_unit_errors) but does not decide the pass.
    peak_stress_error_limit: float | None = None

    @property
    def manifest_hash(self) -> str:
        return _sha256_doc(self.document())

    def document(self) -> dict[str, Any]:
        doc: dict[str, Any] = {
            "schema": PARAMETRIC_3D_QUALIFICATION_SCHEMA,
            "bundle_hash": self.bundle_hash,
            "passed": self.passed,
            "granted_claim_level": self.granted_claim_level,
            "holdout_count": self.holdout_count,
            "ood_probe_count": self.ood_probe_count,
            "ood_refusal_rate": float(self.ood_refusal_rate),
            # A holdout that could not be evaluated has no error to report; canonical
            # JSON cannot carry inf, so it is recorded as null (and ``passed`` is false).
            "mean_displacement_rel_l2": _finite_or_none(self.mean_displacement_rel_l2),
            "max_displacement_rel_l2": _finite_or_none(self.max_displacement_rel_l2),
            "reason": self.reason,
        }
        if self.mean_error_limit is not None:
            doc["mean_error_limit"] = float(self.mean_error_limit)
        if self.peak_stress_error_limit is not None:
            doc["peak_stress_error_limit"] = float(self.peak_stress_error_limit)
        if self.reference_solver is not None:
            doc["reference_solver"] = dict(self.reference_solver)
        if self.physical_unit_errors is not None:
            doc["physical_unit_errors"] = {
                k: v.document() for k, v in sorted(self.physical_unit_errors.items())
            }
        return doc


def qualify_parametric_3d_bundle(
    bundle: Parametric3DBundle,
    *,
    holdout_count: int = 3,
    seed_offset: int = 101,
    max_mean_displacement_rel_l2: float = 0.25,
    ood_probes: Sequence[Mapping[str, float]] | None = None,
    backend: Solver3D | None = None,
    max_peak_stress_rel_error: float | None = None,
) -> Parametric3DQualificationReport:
    """Qualify a 3D parametric bundle on unseen in-envelope solids + OOD refusal probes.

    ``backend`` is the reference solver the surrogate is compared with (the in-house
    solver when ``None``). The report records which one it was, so the claim it grants
    names the solver it was earned against.

    The pass is decided by the mean relative L2 error of the displacement field.
    The Gauss-point peak von Mises stress is always measured (in
    ``physical_unit_errors``); with ``max_peak_stress_rel_error`` its worst relative
    error over the held-out designs must stay within that limit too.
    """
    if max_peak_stress_rel_error is not None and not (
        math.isfinite(max_peak_stress_rel_error) and max_peak_stress_rel_error > 0.0
    ):
        raise ValueError("max_peak_stress_rel_error must be a positive finite number")
    from piginot.reference_solvers import in_house_reference_document

    reference = (
        dict(getattr(backend, "info", None) or {})
        if backend is not None
        else in_house_reference_document()
    )
    if not reference:
        reference = {"id": str(getattr(backend, "backend_name", "custom"))}
    doe = sample_parametric_cad_3d_doe(
        bundle.spec, count=holdout_count, seed_offset=seed_offset
    )
    errs: list[float] = []
    u_true_list: list[float] = []
    u_pred_list: list[float] = []
    vm_true_list: list[float] = []
    vm_pred_list: list[float] = []
    for inst in doe.instances:
        rep_fast = predict_parametric_3d(
            bundle, inst.parameters, mode="fast", backend=backend
        )
        rep = predict_parametric_3d(
            bundle, inst.parameters, mode="exact", backend=backend
        )
        if not rep.accepted or rep.displacement_rel_l2_error is None:
            return Parametric3DQualificationReport(
                bundle_hash=bundle.bundle_hash,
                passed=False,
                granted_claim_level="NOT_VERIFIED",
                holdout_count=holdout_count,
                ood_probe_count=0,
                ood_refusal_rate=0.0,
                mean_displacement_rel_l2=float("inf"),
                max_displacement_rel_l2=float("inf"),
                reason=f"in-envelope holdout {inst.instance_id} failed: {rep.reason}",
                mean_error_limit=max_mean_displacement_rel_l2,
                reference_solver=reference,
                peak_stress_error_limit=max_peak_stress_rel_error,
            )
        errs.append(rep.displacement_rel_l2_error)
        if (
            rep_fast.max_displacement_mm is not None
            and rep.max_displacement_mm is not None
        ):
            u_pred_list.append(rep_fast.max_displacement_mm)
            u_true_list.append(rep.max_displacement_mm)
        if (
            rep_fast.quadrature_peak_von_mises_mpa is not None
            and rep.quadrature_peak_von_mises_mpa is not None
        ):
            vm_pred_list.append(rep_fast.quadrature_peak_von_mises_mpa)
            vm_true_list.append(rep.quadrature_peak_von_mises_mpa)

    phys_errs: dict[str, PhysicalUnitErrorSummary] = {}
    if u_true_list:
        phys_errs["max_displacement_mm"] = summarize_physical_errors(
            "max_displacement_mm", "mm", u_true_list, u_pred_list
        )
    if vm_true_list:
        phys_errs["quadrature_peak_von_mises_mpa"] = summarize_physical_errors(
            "quadrature_peak_von_mises_mpa", "MPa", vm_true_list, vm_pred_list
        )

    # Default adversarial OOD probes outside parameter box
    if ood_probes is None:
        nom = bundle.spec.nominal_parameters()
        p0 = bundle.spec.parameters[0]
        probes: list[dict[str, float]] = [
            {**nom, p0.name: p0.upper + 0.5 * (p0.upper - p0.lower)},
            {**nom, p0.name: max(0.1, p0.lower - 0.5 * (p0.upper - p0.lower))},
        ]
    else:
        probes = [dict(p) for p in ood_probes]

    refused = 0
    for probe in probes:
        rep_p = predict_parametric_3d(bundle, probe, mode="fast", backend=backend)
        if not rep_p.accepted:
            refused += 1
    refusal_rate = float(refused) / float(max(len(probes), 1))
    mean_err = float(np.mean(errs))
    max_err = float(np.max(errs))
    passed = (mean_err <= max_mean_displacement_rel_l2) and (
        refusal_rate >= 1.0 - 1e-12
    )
    reason = (
        "passed"
        if passed
        else f"mean_disp_err={mean_err:.4f} (limit {max_mean_displacement_rel_l2:.4f}), "
        f"ood_refusal={refusal_rate:.2f}"
    )
    if max_peak_stress_rel_error is not None:
        stress = phys_errs.get("quadrature_peak_von_mises_mpa")
        if stress is None or stress.sample_count < len(errs):
            # A gate that could not measure every held-out design does not pass.
            passed = False
            prefix = "" if reason == "passed" else f"{reason}, "
            reason = prefix + (
                "peak stress gated but the surrogate gave no peak stress for "
                f"{len(errs) - (0 if stress is None else stress.sample_count)} of "
                f"{len(errs)} held-out designs"
            )
        elif stress.max_rel_error > max_peak_stress_rel_error:
            passed = False
            prefix = "" if reason == "passed" else f"{reason}, "
            reason = (
                f"{prefix}worst_peak_stress_err={stress.max_rel_error:.4f} "
                f"(limit {max_peak_stress_rel_error:.4f})"
            )
    claim = "HOLDOUT_VERIFIED" if passed else "NOT_VERIFIED"
    return Parametric3DQualificationReport(
        bundle_hash=bundle.bundle_hash,
        passed=passed,
        granted_claim_level=claim,
        holdout_count=len(errs),
        ood_probe_count=len(probes),
        ood_refusal_rate=refusal_rate,
        mean_displacement_rel_l2=mean_err,
        max_displacement_rel_l2=max_err,
        reason=reason,
        physical_unit_errors=phys_errs if phys_errs else None,
        mean_error_limit=max_mean_displacement_rel_l2,
        reference_solver=reference,
        peak_stress_error_limit=max_peak_stress_rel_error,
    )


__all__ = (
    "PARAMETRIC_3D_BUNDLE_SCHEMA",
    "PARAMETRIC_3D_PREDICTION_SCHEMA",
    "PARAMETRIC_3D_QUALIFICATION_SCHEMA",
    "Parametric3DBundle",
    "Parametric3DPhysicsConfig",
    "Parametric3DPredictionReport",
    "Parametric3DQualificationReport",
    "Parametric3DTrainingConfig",
    "load_parametric_3d_bundle",
    "predict_parametric_3d",
    "qualify_parametric_3d_bundle",
    "save_parametric_3d_bundle",
    "train_parametric_3d_operator",
    "training_settings_document",
)
