"""Zero-shot test-time physics LoRA adaptation (Tier 1.5) before Tier 2 FEM escalation.

Injects zero-initialized low-rank adapters into a frozen clone of an
``EnergyFormOperator`` (or ``BoundaryEnergyOperator``) and executes a bounded
pass (typically 20-200 steps) of purely label-free potential-energy fine-tuning
for the current query geometry/loading. If energy fails to decrease or the
minimum deformation Jacobian falls below ``min_det_f``, rolls back cleanly to
the unmodified base weights.
"""

from __future__ import annotations

import copy
import hashlib
import math
import time
from collections.abc import Sequence
from dataclasses import dataclass
from enum import StrEnum
from typing import TYPE_CHECKING, Any, Final, TypeVar

import torch
from torch import nn

from piginot.contracts import MaterialSpec, canonical_json_bytes
from piginot.contracts.state_machine import (
    StateMachineSpec,
    TransitionSpec,
    register_state_machine,
)
from piginot.lifting.base import DirichletLifting
from piginot.objectives.energy import (
    PotentialEnergyConfig,
    TriangleDomain,
    plane_stress_potential_energy,
)
from piginot.objectives.hierarchical_energy import (
    SUPPORTED_QUADRATURE_ORDERS,
    deterministic_triangle_quadrature,
    subdivide_triangle_domain,
)
from piginot.operators.boundary_energy_operator import (
    BoundaryEnergyEncoding,
    BoundaryEnergyOperator,
)
from piginot.operators.energy_operator import EnergyFormOperator, QueryFrame
from piginot.operators.low_rank_adapter import (
    DEFAULT_TARGET_MODULES,
    LowRankLinear,
    _replace_target_linears,
)
from piginot.verification.amortization import ReuseDecision, ReuseOption

if TYPE_CHECKING:
    from piginot.fem.backend_3d import TractionBC3D
    from piginot.geometry.mesh3d import CanonicalMesh3D
    from piginot.lifting.adf_3d import GeneralFaceADFLifting3D
    from piginot.operators.surface_operator_3d import Surface3DEnergyOperator
    from piginot.training.energy_engine_3d import Lifting3D
    from piginot.training.preconditioned_pino import PrePinoConfig


class TestTimeLoraStatus(StrEnum):
    """Explicit outcome states for Tier 1.5 test-time physics LoRA adaptation."""

    ADAPTING = "ADAPTING"
    APPLIED = "APPLIED"
    ROLLED_BACK = "ROLLED_BACK"


TestTimeLoraStatus.__test__ = False  # type: ignore[attr-defined]


TTA_LORA_MACHINE: Final[StateMachineSpec[TestTimeLoraStatus]] = register_state_machine(
    StateMachineSpec(
        machine_id="formamech.serving.test_time_lora",
        description=(
            "Tier 1.5 label-free test-time physics LoRA lifecycle: adapt under "
            "variational energy and commit only on admissible energy drop."
        ),
        states=tuple(TestTimeLoraStatus),
        initial_states=(TestTimeLoraStatus.ADAPTING,),
        terminal_states=(TestTimeLoraStatus.APPLIED, TestTimeLoraStatus.ROLLED_BACK),
        transitions=(
            TransitionSpec(
                TestTimeLoraStatus.ADAPTING,
                TestTimeLoraStatus.APPLIED,
                "commit_improved",
                "Admissible energy strictly decreased; keep adapted LoRA weights.",
            ),
            TransitionSpec(
                TestTimeLoraStatus.ADAPTING,
                TestTimeLoraStatus.ROLLED_BACK,
                "rollback_to_base",
                "No admissible energy drop (or non-finite loss); zero LoRA B weights.",
            ),
        ),
    )
)


@dataclass(frozen=True, slots=True)
class TestTimeLoraConfig:
    """Bounded budget and safety contract for Tier 1.5 test-time physics LoRA."""

    __test__ = False

    steps: int = 50
    rank: int = 4
    alpha: float = 4.0
    learning_rate: float = 5.0e-3
    target_substrings: tuple[str, ...] = DEFAULT_TARGET_MODULES
    quadrature_degree: int = 2
    min_det_f: float = 0.05
    grad_clip_norm: float = 1.0
    seed: int = 0
    max_steps_ceiling: int = 200
    enable_residual_floor_guard: bool = True
    validation_quadrature_degree: int | None = None
    residual_floor_window: int = 5
    min_relative_energy_progress: float = 1.0e-5
    max_validation_aliasing_ratio: float = 1.02

    def __post_init__(self) -> None:
        if type(self.steps) is not int or not (
            1 <= self.steps <= self.max_steps_ceiling
        ):
            raise ValueError(
                f"steps must be an integer in [1, {self.max_steps_ceiling}]"
            )
        if type(self.rank) is not int or self.rank < 1:
            raise ValueError("rank must be a positive integer")
        if not math.isfinite(self.alpha) or self.alpha <= 0.0:
            raise ValueError("alpha must be finite and positive")
        if not math.isfinite(self.learning_rate) or self.learning_rate <= 0.0:
            raise ValueError("learning_rate must be finite and positive")
        if not math.isfinite(self.min_det_f) or self.min_det_f <= 0.0:
            raise ValueError("min_det_f must be finite and positive")
        if (
            self.validation_quadrature_degree is not None
            and self.validation_quadrature_degree not in SUPPORTED_QUADRATURE_ORDERS
        ):
            raise ValueError(
                f"validation_quadrature_degree must be one of {SUPPORTED_QUADRATURE_ORDERS}"
            )
        if (
            type(self.residual_floor_window) is not int
            or self.residual_floor_window < 1
        ):
            raise ValueError("residual_floor_window must be a positive integer")
        if (
            not math.isfinite(self.min_relative_energy_progress)
            or self.min_relative_energy_progress < 0.0
        ):
            raise ValueError(
                "min_relative_energy_progress must be finite and nonnegative"
            )
        if (
            not math.isfinite(self.max_validation_aliasing_ratio)
            or self.max_validation_aliasing_ratio < 1.0
        ):
            raise ValueError("max_validation_aliasing_ratio must be finite and >= 1.0")

    def document(self) -> dict[str, Any]:
        return {
            "steps": self.steps,
            "rank": self.rank,
            "alpha": self.alpha,
            "learning_rate": self.learning_rate,
            "target_substrings": list(self.target_substrings),
            "quadrature_degree": self.quadrature_degree,
            "min_det_f": self.min_det_f,
            "seed": self.seed,
            "enable_residual_floor_guard": self.enable_residual_floor_guard,
            "validation_quadrature_degree": self.validation_quadrature_degree,
            "residual_floor_window": self.residual_floor_window,
            "min_relative_energy_progress": self.min_relative_energy_progress,
            "max_validation_aliasing_ratio": self.max_validation_aliasing_ratio,
        }


@dataclass(frozen=True, slots=True)
class TestTimeLoraReport:
    """Auditable provenance record for one Tier 1.5 test-time LoRA adaptation."""

    __test__ = False

    steps_taken: int
    adapted_layers: tuple[str, ...]
    adapter_parameter_count: int
    initial_energy: float
    final_energy: float
    energy_drop: float
    final_min_det_f: float
    improved: bool
    rolled_back: bool
    adapter_digest: str
    wall_seconds: float
    halted_by_residual_floor: bool = False
    halt_reason: str = "completed"
    initial_validation_energy: float | None = None
    final_validation_energy: float | None = None
    initial_discrete_residual: float | None = None
    final_discrete_residual: float | None = None

    def __post_init__(self) -> None:
        if self.improved == self.rolled_back:
            raise ValueError(
                "TestTimeLoraReport invariant violated: improved and rolled_back "
                f"must be strictly opposite (got improved={self.improved}, "
                f"rolled_back={self.rolled_back})"
            )

    @property
    def status(self) -> TestTimeLoraStatus:
        """Explicit finite-state outcome (APPLIED vs ROLLED_BACK)."""
        return (
            TestTimeLoraStatus.APPLIED
            if self.improved
            else TestTimeLoraStatus.ROLLED_BACK
        )

    def document(self) -> dict[str, Any]:
        return {
            "steps_taken": self.steps_taken,
            "adapted_layers": list(self.adapted_layers),
            "adapter_parameter_count": self.adapter_parameter_count,
            "initial_energy": self.initial_energy,
            "final_energy": self.final_energy,
            "energy_drop": self.energy_drop,
            "final_min_det_f": self.final_min_det_f,
            "improved": self.improved,
            "rolled_back": self.rolled_back,
            "adapter_digest": self.adapter_digest,
            "wall_seconds": self.wall_seconds,
            "halted_by_residual_floor": self.halted_by_residual_floor,
            "halt_reason": self.halt_reason,
            "initial_validation_energy": self.initial_validation_energy,
            "final_validation_energy": self.final_validation_energy,
            "initial_discrete_residual": self.initial_discrete_residual,
            "final_discrete_residual": self.final_discrete_residual,
        }


def _adapter_digest(module: nn.Module, config: TestTimeLoraConfig) -> str:
    hasher = hashlib.blake2b(digest_size=32)
    hasher.update(canonical_json_bytes(config.document()))
    for name, tensor in sorted(module.state_dict().items()):
        if name.endswith(".lora_a") or name.endswith(".lora_b"):
            hasher.update(name.encode("utf-8"))
            hasher.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    return f"blake2b256:{hasher.hexdigest()}"


def _break_even_skip_report(reuse: ReuseDecision) -> TestTimeLoraReport:
    """Zero-step rolled-back report emitted when the break-even gate refuses LoRA."""
    return TestTimeLoraReport(
        steps_taken=0,
        adapted_layers=(),
        adapter_parameter_count=0,
        initial_energy=0.0,
        final_energy=0.0,
        energy_drop=0.0,
        final_min_det_f=0.0,
        improved=False,
        rolled_back=True,
        adapter_digest="none",
        wall_seconds=0.0,
        halt_reason=f"break_even_not_met:{reuse.option.value}",
    )


OpT = TypeVar("OpT", EnergyFormOperator, BoundaryEnergyOperator)


def adapt_operator_at_test_time(
    base_operator: OpT,
    *,
    domain: TriangleDomain,
    parameters: torch.Tensor,
    frame: QueryFrame,
    lifting: DirichletLifting,
    material: MaterialSpec,
    boundary_encoding: BoundaryEnergyEncoding | None = None,
    config: TestTimeLoraConfig | None = None,
    energy_config: PotentialEnergyConfig | None = None,
    reuse: ReuseDecision | None = None,
) -> tuple[OpT, TestTimeLoraReport]:
    """Run zero-shot label-free physics LoRA adaptation on a frozen operator clone.

    When ``reuse`` (a break-even :class:`ReuseDecision`) is given and does not
    select ``TEST_TIME_LORA``, adaptation is skipped and the unmodified base
    operator is returned with ``halt_reason="break_even_not_met"``.
    """
    cfg = TestTimeLoraConfig() if config is None else config
    if reuse is not None and reuse.option is not ReuseOption.TEST_TIME_LORA:
        return base_operator, _break_even_skip_report(reuse)
    ecfg = PotentialEnergyConfig() if energy_config is None else energy_config
    t0 = time.perf_counter()

    cloned = copy.deepcopy(base_operator)
    for param in cloned.parameters():
        param.requires_grad_(False)

    target_root: nn.Module = (
        cloned.decoder if isinstance(cloned, BoundaryEnergyOperator) else cloned
    )
    gen = torch.Generator().manual_seed(cfg.seed)
    adapted_layers = _replace_target_linears(
        target_root,
        cfg.target_substrings,
        rank=cfg.rank,
        alpha=cfg.alpha,
        generator=gen,
    )
    if not adapted_layers:
        raise ValueError(
            f"no nn.Linear layers matched target_substrings={cfg.target_substrings}"
        )

    adapter_params = [p for p in cloned.parameters() if p.requires_grad]
    param_count = sum(int(p.numel()) for p in adapter_params)
    pts, weights = deterministic_triangle_quadrature(
        domain, degree=cfg.quadrature_degree
    )
    pts = pts.to(dtype=parameters.dtype, device=parameters.device)
    weights = weights.to(dtype=parameters.dtype, device=parameters.device)
    query_batched = pts.unsqueeze(0)

    # Independent higher-order validation quadrature (NeuroForge residual-floor &
    # quadrature-aliasing guard).
    if cfg.validation_quadrature_degree is not None:
        val_pts, val_weights = deterministic_triangle_quadrature(
            domain, degree=cfg.validation_quadrature_degree
        )
    elif cfg.quadrature_degree == 1:
        val_pts, val_weights = deterministic_triangle_quadrature(domain, degree=2)
    elif cfg.quadrature_degree == 2:
        val_pts, val_weights = deterministic_triangle_quadrature(domain, degree=5)
    else:
        val_pts, val_weights = deterministic_triangle_quadrature(
            subdivide_triangle_domain(domain), degree=2
        )
    val_pts = val_pts.to(dtype=parameters.dtype, device=parameters.device)
    val_weights = val_weights.to(dtype=parameters.dtype, device=parameters.device)
    val_query_batched = val_pts.unsqueeze(0)

    detached_encoding = (
        None
        if boundary_encoding is None
        else BoundaryEnergyEncoding(
            tokens=boundary_encoding.tokens.detach(),
            frame=QueryFrame(
                origin=boundary_encoding.frame.origin.detach(),
                extent=boundary_encoding.frame.extent.detach(),
            ),
        )
    )

    def _eval_energy_on(
        q_batched: torch.Tensor, w_quad: torch.Tensor, *, create_graph: bool
    ) -> Any:
        if isinstance(cloned, BoundaryEnergyOperator):
            if detached_encoding is None:
                raise ValueError(
                    "boundary_encoding is required for BoundaryEnergyOperator TTA"
                )
            _, grad_u = cloned.displacement_and_gradient(
                encoding=detached_encoding,
                query_xy=q_batched,
                parameters=parameters,
                lifting=lifting,
                create_graph=create_graph,
            )
        else:
            _, grad_u = cloned.displacement_and_gradient(
                query_xy=q_batched,
                parameters=parameters,
                frame=frame,
                lifting=lifting,
                create_graph=create_graph,
            )
        return plane_stress_potential_energy(
            grad_u[0],
            w_quad,
            material,
            config=ecfg,
            reference_area=domain.area,
        )

    init_terms = _eval_energy_on(query_batched, weights, create_graph=False)
    init_energy = float(init_terms.total.detach().item())
    init_val_terms = _eval_energy_on(val_query_batched, val_weights, create_graph=False)
    init_val_energy = float(init_val_terms.total.detach().item())
    val_scale = max(abs(init_val_energy), 1.0e-12)

    optimizer = torch.optim.Adam(adapter_params, lr=cfg.learning_rate)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(cfg.steps, 1), eta_min=cfg.learning_rate * 0.1
    )

    best_energy = init_energy
    best_val_energy = init_val_energy
    best_det = min(init_terms.minimum_determinant, init_val_terms.minimum_determinant)
    best_state = {
        name: t.detach().clone()
        for name, t in cloned.state_dict().items()
        if name.endswith(".lora_a") or name.endswith(".lora_b")
    }

    steps_taken = 0
    stagnant_checks = 0
    halted_by_floor = False
    halt_reason = "completed"
    check_interval = 1 if cfg.steps <= 12 else max(1, cfg.steps // 10)

    for step_idx in range(1, cfg.steps + 1):
        optimizer.zero_grad(set_to_none=True)
        terms = _eval_energy_on(query_batched, weights, create_graph=True)
        loss = terms.total
        if not bool(torch.isfinite(loss).item()):
            halt_reason = "nonfinite-loss"
            break
        loss.backward()
        torch.nn.utils.clip_grad_norm_(adapter_params, cfg.grad_clip_norm)
        optimizer.step()
        scheduler.step()
        steps_taken += 1

        val_train = float(loss.detach().item())
        should_check_val = cfg.enable_residual_floor_guard and (
            step_idx % check_interval == 0 or step_idx == cfg.steps
        )
        if should_check_val:
            val_terms = _eval_energy_on(
                val_query_batched, val_weights, create_graph=False
            )
            cur_val = float(val_terms.total.detach().item())
            cur_det = min(terms.minimum_determinant, val_terms.minimum_determinant)
            if not math.isfinite(cur_val):
                halted_by_floor = True
                halt_reason = "validation-nonfinite-guard"
                break
            rel_gain = (best_val_energy - cur_val) / val_scale
            if cur_val < best_val_energy and cur_det >= cfg.min_det_f:
                best_val_energy = cur_val
                best_energy = val_train
                best_det = cur_det
                best_state = {
                    name: t.detach().clone()
                    for name, t in cloned.state_dict().items()
                    if name.endswith(".lora_a") or name.endswith(".lora_b")
                }
                if rel_gain >= cfg.min_relative_energy_progress:
                    stagnant_checks = 0
                else:
                    stagnant_checks += 1
            else:
                stagnant_checks += 1
                aliasing_slack = (cfg.max_validation_aliasing_ratio - 1.0) * val_scale
                if cur_val > best_val_energy + aliasing_slack:
                    halted_by_floor = True
                    halt_reason = "validation-aliasing-guard"
                    break
            if stagnant_checks >= cfg.residual_floor_window:
                halted_by_floor = True
                halt_reason = "residual-floor-plateau"
                break
        elif not cfg.enable_residual_floor_guard:
            if val_train < best_energy and terms.minimum_determinant >= cfg.min_det_f:
                best_energy = val_train
                best_det = terms.minimum_determinant
                best_state = {
                    name: t.detach().clone()
                    for name, t in cloned.state_dict().items()
                    if name.endswith(".lora_a") or name.endswith(".lora_b")
                }

    if cfg.enable_residual_floor_guard:
        improved = (
            best_val_energy < init_val_energy - 1.0e-12 and best_det >= cfg.min_det_f
        )
    else:
        improved = best_energy < init_energy - 1.0e-12 and best_det >= cfg.min_det_f
    rolled_back = not improved
    if improved:
        with torch.no_grad():
            params_map = dict(cloned.named_parameters())
            for name, tensor in best_state.items():
                params_map[name].copy_(tensor)
        final_energy = best_energy
        final_val_energy = best_val_energy
        final_det = best_det
    else:
        # Reset LoRA B factors strictly to zero -> exact base-model bit-identity.
        with torch.no_grad():
            for mod in cloned.modules():
                if isinstance(mod, LowRankLinear):
                    mod.lora_b.zero_()
        final_energy = init_energy
        final_val_energy = init_val_energy
        final_det = init_terms.minimum_determinant
        if halt_reason == "completed":
            halt_reason = "rolled-back"

    report = TestTimeLoraReport(
        steps_taken=steps_taken,
        adapted_layers=adapted_layers,
        adapter_parameter_count=param_count,
        initial_energy=init_energy,
        final_energy=final_energy,
        energy_drop=init_energy - final_energy,
        final_min_det_f=final_det,
        improved=improved,
        rolled_back=rolled_back,
        adapter_digest=_adapter_digest(cloned, cfg),
        wall_seconds=time.perf_counter() - t0,
        halted_by_residual_floor=halted_by_floor,
        halt_reason=halt_reason,
        initial_validation_energy=init_val_energy,
        final_validation_energy=final_val_energy,
    )
    return cloned, report


def adapt_surface_operator_3d_at_test_time(
    base_operator: Surface3DEnergyOperator,
    *,
    mesh: CanonicalMesh3D,
    material: MaterialSpec,
    clamped_face_tags: Sequence[str],
    loaded_face_tags: Sequence[str],
    lifting: Lifting3D | GeneralFaceADFLifting3D,
    parameter_vector: Sequence[float],
    traction_bcs: Sequence[TractionBC3D] = (),
    nodal_external_forces: torch.Tensor | None = None,
    config: TestTimeLoraConfig | None = None,
    pre_pino_config: PrePinoConfig | None = None,
    reuse: ReuseDecision | None = None,
) -> tuple[Surface3DEnergyOperator, TestTimeLoraReport]:
    """Zero-shot label-free 3D test-time physics LoRA with NeuroForge & Pre-PINO guards.

    Injects zero-initialized 3D LoRA adapters into a frozen clone of
    ``Surface3DEnergyOperator``, optimizes the discrete 3D tetrahedral potential
    energy (optionally Sobolev/Helmholtz preconditioned via Track 3A
    :class:`~piginot.training.preconditioned_pino.PrePinoConfig`), and enforces
    an independent NeuroForge discrete-energy & free-DOF residual floor guard
    with exact zero-``lora_b`` rollback if energy does not decrease admissibly.

    A ``reuse`` decision that does not select ``TEST_TIME_LORA`` skips adaptation
    before any compute (break-even gate) and returns the base operator.
    """
    if reuse is not None and reuse.option is not ReuseOption.TEST_TIME_LORA:
        return base_operator, _break_even_skip_report(reuse)
    from piginot.operators.geometry_3d import (
        SURFACE_3D_GALE_FEATURE_DIM,
        build_gale_surface_3d_tensors,
    )
    from piginot.operators.low_rank_adapter_3d import (
        DEFAULT_3D_LORA_TARGETS,
        LowRankAdapter3DConfig,
        inject_lora_3d,
    )
    from piginot.operators.surface_operator_3d import Surface3DEncoding
    from piginot.physics import energy_density, first_piola, reference_modulus
    from piginot.training.energy_engine_3d import build_surface_3d_tensors
    from piginot.training.preconditioned_pino import (
        MeshHelmholtzPreconditioner,
        PreconditionerKind,
        TetDiscreteGradientOperator,
    )

    cfg = (
        TestTimeLoraConfig(target_substrings=DEFAULT_3D_LORA_TARGETS)
        if config is None
        else config
    )
    targets = (
        DEFAULT_3D_LORA_TARGETS
        if cfg.target_substrings == DEFAULT_TARGET_MODULES
        else cfg.target_substrings
    )
    t0 = time.perf_counter()

    # Locking guard on incompressible materials
    nu_prop = material.properties.get("poisson_ratio")
    if nu_prop is not None:
        mesh.validate_incompressibility_locking(float(nu_prop.value))

    adapter_cfg_3d = LowRankAdapter3DConfig(
        rank=cfg.rank,
        alpha=cfg.alpha,
        target_substrings=targets,
        max_steps=cfg.steps,
        from_scratch_reference_steps=max(cfg.steps * 10, 200),
        max_step_budget_fraction=1.0,
        learning_rate=cfg.learning_rate,
        seed=cfg.seed,
    )
    cloned, replaced = inject_lora_3d(base_operator, adapter_cfg_3d)
    adapted_layers = tuple(replaced)
    adapter_params = [p for p in cloned.parameters() if p.requires_grad]
    param_count = sum(int(p.numel()) for p in adapter_params)

    dtype = next(base_operator.parameters()).dtype
    device = next(base_operator.parameters()).device
    if base_operator.config.surface_feature_dim == SURFACE_3D_GALE_FEATURE_DIM:
        s_cent, s_norm, s_area, s_feat = build_gale_surface_3d_tensors(
            mesh,
            clamped_face_tags=clamped_face_tags,
            loaded_face_tags=loaded_face_tags,
            dtype=dtype,
            device=device,
        )
    else:
        s_cent, s_norm, s_area, s_feat = build_surface_3d_tensors(
            mesh,
            clamped_face_tags=clamped_face_tags,
            loaded_face_tags=loaded_face_tags,
            dtype=dtype,
            device=device,
        )

    nodes_t = torch.tensor(mesh.nodes, dtype=dtype, device=device)  # (N, 3)
    nodes_b = nodes_t.unsqueeze(0)  # (1, N, 3)
    node_scale, node_offset = lifting.scale_and_offset(nodes_b)
    tet_grad = TetDiscreteGradientOperator.from_tet_mesh(nodes_t, mesh.cells)

    # Identify clamped nodes directly from surface triangles (zero fem import needed!)
    clamped_nodes: set[int] = set()
    for tag in clamped_face_tags:
        for tri_idx in mesh.semantic_face_tags.get(tag, ()):
            a, b, c = mesh.surface_triangles[tri_idx]
            clamped_nodes.update((int(a), int(b), int(c)))
    if mesh.cells and len(mesh.cells[0]) == 10:
        local_edges = ((0, 1, 4), (1, 2, 5), (2, 0, 6), (0, 3, 7), (1, 3, 8), (2, 3, 9))
        for cell in mesh.cells:
            for i_a, i_b, i_m in local_edges:
                if int(cell[i_a]) in clamped_nodes and int(cell[i_b]) in clamped_nodes:
                    clamped_nodes.add(int(cell[i_m]))
    free_mask = torch.ones(len(mesh.nodes), dtype=dtype, device=device)
    if clamped_nodes:
        free_mask[sorted(clamped_nodes)] = 0.0

    if nodal_external_forces is not None:
        f_ext = nodal_external_forces.to(dtype=dtype, device=device).reshape(
            len(mesh.nodes), 3
        )
    elif traction_bcs:
        from piginot.fem.backend_3d import assemble_surface_tractions_3d

        f_ext = torch.tensor(
            assemble_surface_tractions_3d(mesh, traction_bcs),
            dtype=dtype,
            device=device,
        )
    else:
        f_ext = torch.zeros((len(mesh.nodes), 3), dtype=dtype, device=device)

    p_t = torch.tensor([list(parameter_vector)], dtype=dtype, device=device)
    eye3 = torch.eye(3, dtype=dtype, device=device)
    energy_scale = max(reference_modulus(material) * tet_grad.total_volume, 1.0e-12)
    flat_cells = tet_grad.cells.reshape(-1)

    precond: MeshHelmholtzPreconditioner | None = None
    if (
        pre_pino_config is not None
        and pre_pino_config.kind is not PreconditionerKind.NONE
    ):
        precond = MeshHelmholtzPreconditioner.from_mesh_connectivity(
            nodes_t,
            mesh.cells,
            clamped_node_indices=sorted(clamped_nodes),
            alpha=pre_pino_config.helmholtz_alpha,
            reg=pre_pino_config.helmholtz_reg,
            cg_sweeps=pre_pino_config.cg_sweeps,
        )

    def _eval_discrete_3d() -> tuple[torch.Tensor, torch.Tensor, float, float, float]:
        enc = cloned.encode_surface(s_cent, s_norm, s_area, s_feat)
        enc_1 = Surface3DEncoding(
            slice_tokens=enc.slice_tokens, origin=enc.origin, extent=enc.extent
        )
        u_nodes = cloned.displacement(
            encoding=enc_1,
            query_xyz=nodes_b,
            parameters=p_t,
            lifting_offset=node_offset,
            lifting_scale=node_scale,
        )  # (1, N, 3)
        grad_u = tet_grad.grad_u(u_nodes)  # (1, E, Q, 3, 3)
        f_def = grad_u + eye3.view(1, 1, 1, 3, 3)
        det_f = torch.linalg.det(f_def)
        min_det = float(det_f.min().detach().item())
        w_q = energy_density(f_def, material)  # (1, E, Q)
        strain_e = torch.sum(w_q * tet_grad.qp_weights.unsqueeze(0))
        ext_w = torch.sum(u_nodes[0] * f_ext)
        pi_total = (strain_e - ext_w) / energy_scale
        barrier = 200.0 * torch.relu(float(cfg.min_det_f) - det_f).square().mean()

        with torch.no_grad():
            p_q = first_piola(f_def.detach(), material)[0]  # (E, Q, 3, 3)
            f_el = torch.einsum(
                "eq,eqij,eqaj->eai", tet_grad.qp_weights, p_q, tet_grad.d_phys
            )
            f_int = torch.zeros_like(f_ext)
            f_int.index_add_(0, flat_cells, f_el.reshape(-1, 3))
            r_free = (f_int - f_ext) * free_mask.unsqueeze(-1)
            res_norm = float(torch.linalg.vector_norm(r_free).item())
        return (
            u_nodes,
            pi_total + barrier,
            float(pi_total.detach().item()),
            min_det,
            res_norm,
        )

    _, _, init_energy, init_det, init_res = _eval_discrete_3d()
    e_scale = max(abs(init_energy), 1.0e-12)

    optimizer = torch.optim.Adam(adapter_params, lr=cfg.learning_rate)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(cfg.steps, 1), eta_min=cfg.learning_rate * 0.1
    )

    best_energy = init_energy
    best_det = init_det
    best_res = init_res
    best_state = {
        name: t.detach().clone()
        for name, t in cloned.state_dict().items()
        if name.endswith(".lora_a") or name.endswith(".lora_b")
    }

    steps_taken = 0
    stagnant_checks = 0
    halted_by_floor = False
    halt_reason = "completed"

    for _ in range(cfg.steps):
        optimizer.zero_grad(set_to_none=True)
        u_nodes, loss, pi_val, cur_det, cur_res = _eval_discrete_3d()
        if not bool(torch.isfinite(loss).item()):
            halt_reason = "nonfinite-loss"
            break
        if precond is not None:
            grad_u_nodal = torch.autograd.grad(loss, u_nodes, retain_graph=True)[0]
            pre_grad = precond.apply(grad_u_nodal.detach()).detach()
            surrogate = torch.sum(u_nodes * pre_grad)
            torch.autograd.backward(surrogate)
        else:
            torch.autograd.backward(loss)
        torch.nn.utils.clip_grad_norm_(adapter_params, cfg.grad_clip_norm)
        optimizer.step()
        scheduler.step()
        steps_taken += 1

        if cfg.enable_residual_floor_guard:
            rel_gain = (best_energy - pi_val) / e_scale
            if pi_val < best_energy and cur_det >= cfg.min_det_f:
                best_energy = pi_val
                best_det = cur_det
                best_res = cur_res
                best_state = {
                    name: t.detach().clone()
                    for name, t in cloned.state_dict().items()
                    if name.endswith(".lora_a") or name.endswith(".lora_b")
                }
                if rel_gain >= cfg.min_relative_energy_progress:
                    stagnant_checks = 0
                else:
                    stagnant_checks += 1
            else:
                stagnant_checks += 1
                aliasing_slack = (cfg.max_validation_aliasing_ratio - 1.0) * e_scale
                if pi_val > best_energy + aliasing_slack:
                    halted_by_floor = True
                    halt_reason = "validation-aliasing-guard"
                    break
            if stagnant_checks >= cfg.residual_floor_window:
                halted_by_floor = True
                halt_reason = "residual-floor-plateau"
                break
        elif pi_val < best_energy and cur_det >= cfg.min_det_f:
            best_energy = pi_val
            best_det = cur_det
            best_res = cur_res
            best_state = {
                name: t.detach().clone()
                for name, t in cloned.state_dict().items()
                if name.endswith(".lora_a") or name.endswith(".lora_b")
            }

    improved = best_energy < init_energy - 1.0e-12 and best_det >= cfg.min_det_f
    rolled_back = not improved
    if improved:
        with torch.no_grad():
            params_map = dict(cloned.named_parameters())
            for name, tensor in best_state.items():
                params_map[name].copy_(tensor)
        final_energy = best_energy
        final_det = best_det
        final_res = best_res
    else:
        with torch.no_grad():
            for mod in cloned.modules():
                if isinstance(mod, LowRankLinear):
                    mod.lora_b.zero_()
        final_energy = init_energy
        final_det = init_det
        final_res = init_res
        if halt_reason == "completed":
            halt_reason = "rolled-back"

    report = TestTimeLoraReport(
        steps_taken=steps_taken,
        adapted_layers=adapted_layers,
        adapter_parameter_count=param_count,
        initial_energy=init_energy,
        final_energy=final_energy,
        energy_drop=init_energy - final_energy,
        final_min_det_f=final_det,
        improved=improved,
        rolled_back=rolled_back,
        adapter_digest=_adapter_digest(cloned, cfg),
        wall_seconds=time.perf_counter() - t0,
        halted_by_residual_floor=halted_by_floor,
        halt_reason=halt_reason,
        initial_validation_energy=init_energy,
        final_validation_energy=final_energy,
        initial_discrete_residual=init_res,
        final_discrete_residual=final_res,
    )
    return cloned, report


__all__ = (
    "TTA_LORA_MACHINE",
    "TestTimeLoraConfig",
    "TestTimeLoraReport",
    "TestTimeLoraStatus",
    "adapt_operator_at_test_time",
    "adapt_surface_operator_3d_at_test_time",
)
