"""Full FEM & autograd tests for V6-R2: 3D SDF contact & DiffMJX gradients."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest
import torch

from piginot.contracts import MaterialSpec, Quantity, Unit
from piginot.fem.backend_3d import DirichletBC3D
from piginot.fem.diff_contact_3d import (
    ContactStep,
    RigidSdfIndenter3D,
    SdfContact3DResult,
    SdfPrimitiveKind,
    assemble_sdf_contact_3d,
    diffmjx_straight_through_contact_force,
    solve_3d_sdf_contact,
)
from piginot.geometry.mesh3d import make_brick_tet10_mesh


def _gel_material() -> MaterialSpec:
    return MaterialSpec(
        name="gelsight-gel",
        model="compressible_neo_hookean",
        properties={
            "elastic_modulus": Quantity(0.30, Unit.MPA).to_canonical(),
            "poisson_ratio": Quantity(0.48, Unit.ONE).to_canonical(),
        },
    )


def test_sdf_contact_consistent_tangent_matches_fd_with_friction() -> None:
    """Exact 3D SDF contact consistent tangent matches central FD with Coulomb friction."""
    mesh = make_brick_tet10_mesh(12.0, 12.0, 4.0, nx=2, ny=2, nz=1)
    nodes = np.asarray(mesh.nodes, dtype=np.float64)
    top_nids = tuple(i for i, p in enumerate(nodes) if abs(p[2] - 4.0) < 1.0e-6)
    ind = RigidSdfIndenter3D(
        name="punch-fd",
        kind=SdfPrimitiveKind.SPHERE,
        contact_face_tags=("z_max",),
        center_mm=(6.0, 6.0, 6.4),
        radius_mm=3.0,
        tangential_shift_mm=(0.15, -0.10, 0.0),
        penalty_mpa_per_mm=40.0,
        friction_mu=0.5,
        friction_reg_mm=1.0e-2,
    )
    u = np.zeros(3 * len(nodes), dtype=np.float64)
    lam = np.zeros(len(top_nids), dtype=np.float64)
    _, k_c, _, _, _, active, _, _, _ = assemble_sdf_contact_3d(
        nodes, u, top_nids, ind, lam
    )
    assert active > 0
    k_dense = k_c.toarray()
    eps = 1.0e-6
    active_dofs = np.nonzero(np.linalg.norm(k_dense, axis=0) > 1.0e-9)[0][:12]
    max_err = 0.0
    for j in active_dofs:
        du = np.zeros_like(u)
        du[j] = eps
        fp = assemble_sdf_contact_3d(nodes, u + du, top_nids, ind, lam)[0]
        fm = assemble_sdf_contact_3d(nodes, u - du, top_nids, ind, lam)[0]
        fd_col = (fp - fm) / (2.0 * eps)
        max_err = max(max_err, float(np.max(np.abs(k_dense[:, j] - fd_col))))
    assert max_err < 1.0e-6, f"SDF contact tangent FD err {max_err:.3e}"


@pytest.mark.parametrize(
    "kind",
    [
        SdfPrimitiveKind.SPHERE,
        SdfPrimitiveKind.FLAT_PUNCH,
        SdfPrimitiveKind.BOX,
        SdfPrimitiveKind.WEDGE_EDGE,
    ],
)
def test_solve_3d_sdf_contact_primitives_converge_on_tet10(
    kind: SdfPrimitiveKind,
) -> None:
    """All 3D rigid SDF indenter geometries converge cleanly on incompressible TET10 gel."""
    mesh = make_brick_tet10_mesh(16.0, 16.0, 4.0, nx=3, ny=3, nz=1)
    ind = RigidSdfIndenter3D(
        name=f"ind-{kind.value}",
        kind=kind,
        contact_face_tags=("z_max",),
        initial_center_mm=(8.0, 8.0, 7.05),
        center_mm=(8.0, 8.0, 6.45),
        radius_mm=3.0,
        half_extents_mm=(3.0, 3.0, 3.0),
        corner_rounding_mm=0.35,
        penalty_mpa_per_mm=25.0,
        friction_mu=0.35 if kind is SdfPrimitiveKind.SPHERE else 0.0,
        tangential_shift_mm=(0.15, 0.0, 0.0)
        if kind is SdfPrimitiveKind.SPHERE
        else (0.0, 0.0, 0.0),
    )
    res = solve_3d_sdf_contact(
        mesh,
        _gel_material(),
        dirichlet_bcs=(
            DirichletBC3D("base", ("z_min",), ("x", "y", "z"), (0.0, 0.0, 0.0)),
        ),
        indenter=ind,
        load_steps=2,
        max_al_iterations=5,
        penetration_tol_mm=5.0e-3,
    )
    assert res.converged, f"{kind.value} failed: {res.reason}"
    assert res.active_contact_nodes > 0
    assert res.total_contact_force_n[2] < -1.0e-3  # downward normal force on gel pad
    assert res.min_det_f > 0.4
    assert len(res.summary_document()["result_hash"]) == 64


def test_diffmjx_straight_through_contact_hard_forward_smooth_backward() -> None:
    """Separated bodies produce exact 0 forward force yet nonzero smooth backward gradient."""
    gap = torch.tensor([0.5, -0.2], dtype=torch.float64, requires_grad=True)
    normals = torch.tensor([[0.0, 0.0, -1.0], [0.0, 0.0, -1.0]], dtype=torch.float64)
    forces = diffmjx_straight_through_contact_force(
        gap, normals, penalty_mpa_per_mm=100.0, cfd_temperature_mm=0.5
    )
    # Forward pass is strictly hard contact: separated node (gap=+0.5) has exact zero force
    assert float(forces[0, 2].item()) == 0.0
    assert abs(float(forces[1, 2].item()) - (-20.0)) < 1.0e-12

    # Backward pass yields nonzero smooth gradient even for the separated body (gap=+0.5)!
    loss = forces[:, 2].sum()
    loss.backward()
    assert gap.grad is not None
    assert float(gap.grad[0].item()) > 1.0  # nonzero Contacts-From-Distance signal!
    assert float(gap.grad[1].item()) > 50.0


def _block_contact(**kwargs: Any) -> tuple[SdfContact3DResult, list[float]]:
    mesh = make_brick_tet10_mesh(6.0, 6.0, 3.0, nx=2, ny=2, nz=2)
    material = MaterialSpec(
        name="layer",
        model="compressible_neo_hookean",
        properties={
            "elastic_modulus": Quantity(2.0, Unit.MPA).to_canonical(),
            "poisson_ratio": Quantity(0.45, Unit.ONE).to_canonical(),
        },
    )
    ind = RigidSdfIndenter3D(
        name="punch",
        kind=SdfPrimitiveKind.SPHERE,
        contact_face_tags=("z_max",),
        initial_center_mm=(3.0, 3.0, 6.05),
        center_mm=(3.0, 3.0, 5.7),
        radius_mm=3.0,
        penalty_mpa_per_mm=40.0,
    )
    kwargs.setdefault("load_steps", 2 if "next_indenter" not in kwargs else 8)
    seen: list[float] = []
    res = solve_3d_sdf_contact(
        mesh,
        material,
        dirichlet_bcs=(
            DirichletBC3D("base", ("z_min",), ("x", "y", "z"), (0.0, 0.0, 0.0)),
        ),
        indenter=ind,
        penetration_tol_mm=1.0e-3,
        on_load_step=lambda factor, _t, _n, _l: seen.append(factor),
        **kwargs,
    )
    return res, seen


def test_a_second_material_equal_to_the_first_gives_the_same_solve() -> None:
    """The several-materials path agrees with one material, and reports every load step."""
    one, seen = _block_contact()
    assert one.converged and seen == [0.5, 1.0]
    same = MaterialSpec(
        name="pad",
        model="compressible_neo_hookean",
        properties={
            "elastic_modulus": Quantity(2.0, Unit.MPA).to_canonical(),
            "poisson_ratio": Quantity(0.45, Unit.ONE).to_canonical(),
        },
    )
    n_cells = len(make_brick_tet10_mesh(6.0, 6.0, 3.0, nx=2, ny=2, nz=2).cells)
    two, _ = _block_contact(
        extra_materials=(same,),
        cell_material_ids=[k % 2 for k in range(n_cells)],
    )
    assert two.converged
    assert two.total_contact_force_n[2] == pytest.approx(
        one.total_contact_force_n[2], rel=1e-6
    )


def test_several_materials_refuse_what_one_solve_cannot_hold() -> None:
    n_cells = len(make_brick_tet10_mesh(6.0, 6.0, 3.0, nx=2, ny=2, nz=2).cells)

    def mat(e_mpa: float) -> MaterialSpec:
        return MaterialSpec(
            name=f"m{e_mpa:g}",
            model="compressible_neo_hookean",
            properties={
                "elastic_modulus": Quantity(e_mpa, Unit.MPA).to_canonical(),
                "poisson_ratio": Quantity(0.45, Unit.ONE).to_canonical(),
            },
        )

    with pytest.raises(ValueError, match="need cell_material_ids"):
        _block_contact(extra_materials=(mat(1.0),))
    with pytest.raises(ValueError, match="one id per cell"):
        _block_contact(extra_materials=(mat(1.0),), cell_material_ids=[0, 1])
    with pytest.raises(ValueError, match="must index"):
        _block_contact(extra_materials=(mat(1.0),), cell_material_ids=[2] * n_cells)
    with pytest.raises(ValueError, match="factor of 10000"):
        _block_contact(extra_materials=(mat(1.0e5),), cell_material_ids=[1] * n_cells)


def _ball(depth: float, **changes: Any) -> RigidSdfIndenter3D:
    values: dict[str, Any] = {
        "name": "punch",
        "kind": SdfPrimitiveKind.SPHERE,
        "contact_face_tags": ("z_max",),
        "center_mm": (3.0, 3.0, 6.0 - depth),
        "radius_mm": 3.0,
        "penalty_mpa_per_mm": 40.0,
        **changes,
    }
    return RigidSdfIndenter3D(**values)


def test_a_path_placed_step_by_step_ends_where_the_straight_one_does() -> None:
    straight, _ = _block_contact()
    asked: list[ContactStep | None] = []

    def place(step: ContactStep | None) -> RigidSdfIndenter3D | None:
        asked.append(step)
        depths = (0.12, 0.3)
        return _ball(depths[len(asked) - 1]) if len(asked) <= len(depths) else None

    placed, seen = _block_contact(next_indenter=place)
    assert placed.converged and len(seen) == 2
    assert placed.total_contact_force_n[2] == pytest.approx(
        straight.total_contact_force_n[2], rel=2.0e-3
    )
    first, last = asked[1], asked[-1]
    assert asked[0] is None and first is not None and last is not None
    assert first.converged and last.converged
    assert float(last.contact_node_forces_n[:, 2].sum()) == pytest.approx(
        float(last.total_contact_force_n[2])
    )
    assert abs(first.total_contact_force_n[2]) < abs(last.total_contact_force_n[2])


def test_a_step_that_does_not_converge_goes_back_and_asks_again() -> None:
    # Nearly through the block in one go, with a very stiff contact.
    too_far = _ball(2.8, penalty_mpa_per_mm=4000.0)
    asked: list[ContactStep | None] = []

    def place(step: ContactStep | None) -> RigidSdfIndenter3D | None:
        asked.append(step)
        path = (_ball(0.12), too_far, _ball(0.3))
        return path[len(asked) - 1] if len(asked) <= len(path) else None

    res, seen = _block_contact(next_indenter=place)
    failed = asked[2]
    assert failed is not None and not failed.converged
    assert asked[1] is not None
    assert failed.contact_node_forces_n == pytest.approx(asked[1].contact_node_forces_n)
    assert res.converged and len(seen) == 2
    straight, _ = _block_contact()
    assert res.total_contact_force_n[2] == pytest.approx(
        straight.total_contact_force_n[2], rel=2.0e-3
    )

    # Giving up after the failed step is a solve that did not converge.
    asked.clear()
    gave_up, _ = _block_contact(next_indenter=lambda s: too_far if s is None else None)
    assert not gave_up.converged and gave_up.reason != "converged"
    # So is running out of steps on it.
    no_end, _ = _block_contact(next_indenter=lambda s: too_far, load_steps=2)
    assert not no_end.converged and no_end.reason != "converged"
    with pytest.raises(ValueError, match="must place the first load step"):
        _block_contact(next_indenter=lambda s: None)


def test_friction_switched_on_after_the_press_starts_from_rest() -> None:
    """Pressing spreads the surface; only the slip after friction comes on is resisted."""
    asked: list[ContactStep | None] = []

    def place(step: ContactStep | None) -> RigidSdfIndenter3D | None:
        asked.append(step)
        path = (
            _ball(0.15),
            _ball(0.3),
            _ball(0.3, friction_mu=0.5),
            _ball(0.3, friction_mu=0.5, tangential_shift_mm=(0.02, 0.0, 0.0)),
        )
        return path[len(asked) - 1] if len(asked) <= len(path) else None

    res, _ = _block_contact(next_indenter=place)
    assert res.converged
    smooth, held, dragged = asked[2], asked[3], asked[4]
    assert smooth is not None and held is not None and dragged is not None
    assert held.contact_node_forces_n == pytest.approx(
        smooth.contact_node_forces_n, abs=1.0e-3
    )
    pulled = float(dragged.total_contact_force_n[0])
    assert 0.01 < pulled < 0.5 * abs(float(dragged.total_contact_force_n[2]))
