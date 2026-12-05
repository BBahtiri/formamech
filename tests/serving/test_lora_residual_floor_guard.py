"""NeuroForge residual-floor guard & 3D Pre-PINO test-time LoRA tests (P2-C)."""

from __future__ import annotations

import pytest
import torch

from campaigns.vvuq_suite import rectangular_strip_mesh
from piginot.contracts import CanonicalQuantity, MaterialSpec, Unit
from piginot.fem.backend_3d import TractionBC3D
from piginot.geometry import make_brick_tet10_mesh
from piginot.lifting import AffineDirichletLifting
from piginot.objectives.energy import TriangleDomain
from piginot.operators.energy_operator import (
    EnergyFormOperator,
    EnergyOperatorConfig,
    QueryFrame,
)
from piginot.operators.surface_operator_3d import (
    Surface3DConfig,
    Surface3DEnergyOperator,
)
from piginot.serving.test_time_lora import (
    TestTimeLoraConfig,
    TestTimeLoraStatus,
    adapt_operator_at_test_time,
    adapt_surface_operator_3d_at_test_time,
)
from piginot.training.energy_engine_3d import PlanarClampLifting3D
from piginot.training.preconditioned_pino import PreconditionerKind, PrePinoConfig


def _neo_hookean_material(e_mpa: float = 10.0, nu: float = 0.35) -> MaterialSpec:
    return MaterialSpec(
        name="nh-lora-guard",
        model="compressible_neo_hookean",
        properties={
            "elastic_modulus": CanonicalQuantity(e_mpa, Unit.MPA),
            "poisson_ratio": CanonicalQuantity(nu, Unit.ONE),
        },
    )


def test_lora_residual_floor_config_validation() -> None:
    cfg = TestTimeLoraConfig()
    doc = cfg.document()
    assert doc["enable_residual_floor_guard"] is True
    assert doc["residual_floor_window"] == 5

    with pytest.raises(ValueError, match="validation_quadrature_degree"):
        TestTimeLoraConfig(validation_quadrature_degree=3)
    with pytest.raises(ValueError, match="residual_floor_window"):
        TestTimeLoraConfig(residual_floor_window=0)
    with pytest.raises(ValueError, match="min_relative_energy_progress"):
        TestTimeLoraConfig(min_relative_energy_progress=-1.0)
    with pytest.raises(ValueError, match="max_validation_aliasing_ratio"):
        TestTimeLoraConfig(max_validation_aliasing_ratio=0.95)


def test_2d_lora_residual_floor_guard_halts_plateau_and_preserves_validation_drop() -> (
    None
):
    mesh = rectangular_strip_mesh(length_mm=10.0, height_mm=4.0, nx=4, ny=2)
    domain = TriangleDomain(
        torch.tensor(mesh.nodes, dtype=torch.float64),
        torch.tensor(mesh.cells, dtype=torch.int64),
    )
    mat = _neo_hookean_material()
    torch.manual_seed(0)
    op = EnergyFormOperator(
        EnergyOperatorConfig(
            parameter_names=("strain",),
            hidden_dim=16,
            latent_token_count=8,
            parameter_hidden_dim=16,
            num_attention_heads=2,
            decoder_layers=2,
            positional_frequencies=2,
        )
    ).to(torch.float64)
    frame = QueryFrame(
        origin=torch.tensor([[0.0, 0.0]], dtype=torch.float64),
        extent=torch.tensor([[10.0, 4.0]], dtype=torch.float64),
    )

    class _StripLift:
        def __call__(self, q: torch.Tensor) -> AffineDirichletLifting:
            s = (q[..., 0] / 10.0).clamp(0.0, 1.0)
            offset = torch.stack((1.2 * s, torch.zeros_like(s)), dim=-1)
            scale = (s * (1.0 - s) * 4.0).unsqueeze(-1).expand_as(q)
            return AffineDirichletLifting(offset=offset, scale=scale)

    lifting = _StripLift()
    params = torch.tensor([[0.12]], dtype=torch.float64)

    # Tight plateau window + tiny learning rate should halt early before running all 30 steps
    _, rep = adapt_operator_at_test_time(
        op,
        domain=domain,
        parameters=params,
        frame=frame,
        lifting=lifting,
        material=mat,
        config=TestTimeLoraConfig(
            steps=30,
            rank=4,
            learning_rate=1.0e-6,
            quadrature_degree=1,
            enable_residual_floor_guard=True,
            residual_floor_window=2,
            min_relative_energy_progress=1.0e-2,
            seed=1,
        ),
    )
    assert rep.halted_by_residual_floor is True
    assert rep.halt_reason == "residual-floor-plateau"
    assert rep.steps_taken < 30
    assert rep.initial_validation_energy is not None
    assert rep.final_validation_energy is not None
    assert rep.final_validation_energy <= rep.initial_validation_energy + 1.0e-12


def test_3d_surface_operator_tta_with_pre_pino_sobolev_preconditioning() -> None:
    mesh = make_brick_tet10_mesh(16.0, 4.0, 4.0, nx=2, ny=1, nz=1)
    mat = _neo_hookean_material(10.0, 0.35)
    torch.manual_seed(7)
    base_op = Surface3DEnergyOperator(
        Surface3DConfig(
            parameter_dim=1,
            surface_feature_dim=6,
            hidden_dim=16,
            slice_count=4,
            num_heads=4,
            num_blocks=1,
        )
    ).to(torch.float64)
    lifting = PlanarClampLifting3D(axis="x", plane_coord=0.0, extent_mm=16.0)
    tractions = (TractionBC3D("pull", ("x_max",), (0.35, 0.0, 0.0)),)

    adapted, rep = adapt_surface_operator_3d_at_test_time(
        base_op,
        mesh=mesh,
        material=mat,
        clamped_face_tags=("x_min",),
        loaded_face_tags=("x_max",),
        lifting=lifting,
        parameter_vector=(0.35,),
        traction_bcs=tractions,
        config=TestTimeLoraConfig(
            steps=10,
            rank=4,
            learning_rate=2.0e-2,
            enable_residual_floor_guard=True,
            residual_floor_window=6,
            seed=2,
        ),
        pre_pino_config=PrePinoConfig(
            kind=PreconditionerKind.HELMHOLTZ_CG,
            helmholtz_alpha=0.5,
            cg_sweeps=15,
        ),
    )
    assert rep.improved is True
    assert rep.rolled_back is False
    assert rep.status is TestTimeLoraStatus.APPLIED
    assert rep.final_energy < rep.initial_energy
    assert rep.initial_discrete_residual is not None
    assert rep.final_discrete_residual is not None
    assert rep.adapter_parameter_count > 0
    assert len(rep.adapted_layers) >= 1

    # Strict rollback test: impossible min_det_f forces bit-identical base weights
    rb_op, rb_rep = adapt_surface_operator_3d_at_test_time(
        base_op,
        mesh=mesh,
        material=mat,
        clamped_face_tags=("x_min",),
        loaded_face_tags=("x_max",),
        lifting=lifting,
        parameter_vector=(0.35,),
        traction_bcs=tractions,
        config=TestTimeLoraConfig(steps=3, rank=2, min_det_f=50.0, seed=0),
    )
    assert rb_rep.improved is False
    assert rb_rep.rolled_back is True
    assert rb_rep.status is TestTimeLoraStatus.ROLLED_BACK
    nodes_t = torch.tensor(mesh.nodes, dtype=torch.float64).unsqueeze(0)
    from piginot.training.energy_engine_3d import build_surface_3d_tensors

    s_c, s_n, s_a, s_f = build_surface_3d_tensors(
        mesh,
        clamped_face_tags=("x_min",),
        loaded_face_tags=("x_max",),
        dtype=torch.float64,
    )
    p_t = torch.tensor([[0.35]], dtype=torch.float64)
    with torch.no_grad():
        u_base = base_op.displacement(
            encoding=base_op.encode_surface(s_c, s_n, s_a, s_f),
            query_xyz=nodes_t,
            parameters=p_t,
        )
        u_rb = rb_op.displacement(
            encoding=rb_op.encode_surface(s_c, s_n, s_a, s_f),
            query_xyz=nodes_t,
            parameters=p_t,
        )
        u_ad = adapted.displacement(
            encoding=adapted.encode_surface(s_c, s_n, s_a, s_f),
            query_xyz=nodes_t,
            parameters=p_t,
        )
    assert torch.equal(u_base, u_rb)
    assert not torch.equal(u_base, u_ad)
