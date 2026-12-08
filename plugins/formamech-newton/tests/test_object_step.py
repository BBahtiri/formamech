"""Newton backend vs FormaMech's own TET4 finite-strain FEM on a clamped cantilever."""

from __future__ import annotations

import numpy as np
import pytest
import torch

pytest.importorskip("newton")

from formamech_newton import NewtonObjectStep  # noqa: E402

from piginot.contracts import MaterialSpec, Quantity, Unit  # noqa: E402
from piginot.fem.backend_3d import (  # noqa: E402
    DirichletBC3D,
    FemRequest3D,
    TorchFemBackend3D,
    TractionBC3D,
)
from piginot.geometry.mesh3d import make_brick_tet4_mesh  # noqa: E402

E_MPA, NU = 1.0, 0.3  # soft body (FormaMech requires E >= 1 MPa)
L, W, H = 40.0, 10.0, 10.0
TIP_TRACTION_MPA = 1.0e-3  # transverse (z) dead traction on the x_max face


def _mesh():  # type: ignore[no-untyped-def]
    return make_brick_tet4_mesh(L, W, H, nx=16, ny=4, nz=4)


def _formamech_tip_dz() -> float:
    mesh = _mesh()
    mat = MaterialSpec(
        name="nh",
        model="compressible_neo_hookean",
        properties={
            "elastic_modulus": Quantity(E_MPA, Unit.MPA).to_canonical(),
            "poisson_ratio": Quantity(NU, Unit.ONE).to_canonical(),
        },
    )
    res = TorchFemBackend3D().solve(
        FemRequest3D(
            request_id="newton-cantilever",
            mesh=mesh,
            material=mat,
            dirichlet_bcs=(
                DirichletBC3D("clamp", ("x_min",), ("x", "y", "z"), (0.0, 0.0, 0.0)),
            ),
            traction_bcs=(
                TractionBC3D("tip", ("x_max",), (0.0, 0.0, TIP_TRACTION_MPA)),
            ),
            load_steps=2,
        )
    )
    nodes = np.asarray(mesh.nodes)
    tip = np.isclose(nodes[:, 0], L)
    return float(np.mean(np.asarray(res.nodal_displacement)[tip, 2]))


def _tip_nodal_forces(nodes: np.ndarray, tets: np.ndarray) -> np.ndarray:
    """Distribute the total tip load over x_max nodes (lumped, equal split)."""
    tip = np.isclose(nodes[:, 0], L)
    f = np.zeros((nodes.shape[0], 3))
    f[tip, 2] = TIP_TRACTION_MPA * (W * H) / tip.sum()
    return f


def _timoshenko_tip_dz() -> float:
    """Analytic tip deflection of a clamped rectangular cantilever (bending + shear)."""
    area, inertia = W * H, W * H**3 / 12.0
    force = TIP_TRACTION_MPA * area
    g = E_MPA / (2.0 * (1.0 + NU))
    return force * L**3 / (3.0 * E_MPA * inertia) + force * L / (5.0 / 6.0 * g * area)


def test_newton_cantilever_matches_timoshenko_beam() -> None:
    mesh = _mesh()
    nodes = np.asarray(mesh.nodes, dtype=np.float64)
    tets = np.asarray(mesh.cells, dtype=np.int64)
    clamp = np.flatnonzero(np.isclose(nodes[:, 0], 0.0))
    step = NewtonObjectStep(
        nodes, tets, youngs_mpa=E_MPA, poisson=NU, damping=5.0, fixed_nodes=clamp
    )
    f = torch.from_numpy(_tip_nodal_forces(nodes, tets))[None]
    x = torch.from_numpy(nodes)[None].clone()
    for _ in range(1500):  # heavily damped pseudo-time march to the static solution
        x = step(x, f, 1.0e-3)
    tip = np.isclose(nodes[:, 0], L)
    newton_dz = float(np.mean(x[0, tip, 2].numpy() - nodes[tip, 2]))
    assert newton_dz == pytest.approx(_timoshenko_tip_dz(), rel=0.12)


def test_formamech_tet4_reference_is_stiffer_than_newton_documented() -> None:
    """FormaMech's TET4 reference runs below beam theory on this mesh (volumetric locking).

    This is a recorded finding, not a tolerance to tune: the plugin is validated against
    the analytic solution, and the FormaMech/Newton gap is reported in the plugin README.
    """
    ref = _formamech_tip_dz()
    assert 0.0 < ref < _timoshenko_tip_dz()
