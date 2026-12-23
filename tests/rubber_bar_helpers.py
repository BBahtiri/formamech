"""A soft bar that is held at one end and pushed sideways at the other."""

from __future__ import annotations

from typing import Any

from piginot.contracts import MaterialSpec, Quantity, Unit
from piginot.fem.backend_3d import DirichletBC3D, FemRequest3D, TractionBC3D
from piginot.geometry.mesh3d import CanonicalMesh3D, make_brick_tet4_mesh


def rubber(modulus_mpa: float = 3.0, poisson: float = 0.4) -> MaterialSpec:
    return MaterialSpec(
        name="rubber",
        model="compressible_neo_hookean",
        properties={
            "elastic_modulus": Quantity(modulus_mpa, Unit.MPA).to_canonical(),
            "poisson_ratio": Quantity(poisson, Unit.ONE).to_canonical(),
        },
    )


def bar_mesh(
    size_mm: tuple[float, float, float] = (40.0, 10.0, 10.0),
    counts: tuple[int, int, int] = (8, 2, 2),
) -> CanonicalMesh3D:
    return make_brick_tet4_mesh(*size_mm, *counts)


def bar_request(
    push_mpa: tuple[float, float, float] = (0.0, 0.0, -0.02),
    *,
    mesh: CanonicalMesh3D | None = None,
    material: MaterialSpec | None = None,
    held: str = "x_min",
    loaded: str = "x_max",
    **changes: Any,
) -> FemRequest3D:
    return FemRequest3D(
        request_id="bar",
        mesh=bar_mesh() if mesh is None else mesh,
        material=rubber() if material is None else material,
        dirichlet_bcs=(DirichletBC3D("held", (held,), ("x", "y", "z"), (0.0,) * 3),),
        traction_bcs=(TractionBC3D("push", (loaded,), push_mpa),),
        **{"load_steps": 2, **changes},
    )
