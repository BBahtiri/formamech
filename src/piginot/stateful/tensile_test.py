"""The tensile test of a datasheet, pulled again to see what the metal took until it broke.

A round bar breaks in the neck that forms on the way, and there the metal has stretched many
times as far as the elongation of the bar says. So the bar is solved here (an eighth of it, for
its three planes of symmetry) until its neck is as thin as in the test, and the work in the
middle of the neck is read.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass, replace
from functools import lru_cache
from typing import Final

import numpy as np
from numpy.typing import NDArray

from piginot.fem.backend_3d import DirichletBC3D
from piginot.geometry.mesh3d import CanonicalMesh3D, make_brick_tet4_mesh
from piginot.stateful.crack_models import CrackLaw, CrackModel
from piginot.stateful.crack_path_3d import CrackGrowthConfig, CrackPoint
from piginot.stateful.crack_yielding_3d import YieldingBody3D, YieldPath3D
from piginot.stateful.ductile_metal import (
    VOID_GROWTH_EXPONENT,
    DuctileMetal,
    MetalDatasheet,
)

FloatArray = NDArray[np.float64]

#: Radius (mm) of the bar, and half the five diameters over which it is measured.
_RADIUS: Final = 5.0
_HALF_LENGTH: Final = 25.0
#: The bar is thinner by this share in the middle, so that it necks there.
_THINNER: Final = 0.01
#: Elements across the radius and along that length.
_ACROSS: Final = 3
_ALONG: Final = 14
#: No bar stretches further than this until it breaks.
_LONGEST: Final = 1.5


def eighth_of_round_bar(
    half_length_mm: float,
    radius_at: Callable[[FloatArray], FloatArray],
    *,
    across: int = _ACROSS,
    along: int = _ALONG,
    grading: float = 1.6,
) -> CanonicalMesh3D:
    """TET4 mesh of an eighth of a round bar along z, with its middle at the origin.

    ``radius_at``: its radius (mm) at some heights. ``grading`` above 1 makes the elements
    small near the middle. The planes of symmetry are ``x_min``, ``y_min`` and ``z_min``, and
    the end is ``z_max``.
    """
    box = make_brick_tet4_mesh(1.0, 1.0, 1.0, across, across, along)
    x = np.asarray(box.nodes, dtype=np.float64)
    square, height = x[:, :2], half_length_mm * x[:, 2] ** grading
    # Squares around the axis become circles towards the surface.
    side, away = square.max(axis=1), np.linalg.norm(square, axis=1)
    circle = square * (side / np.where(away > 0.0, away, 1.0))[:, None]
    round_ = (side**2)[:, None]
    flat = ((1.0 - round_) * 0.8 * square + round_ * circle) * radius_at(height)[
        :, None
    ]
    nodes = np.column_stack((flat, height))
    return replace(
        box,
        nodes=tuple(map(tuple, nodes.tolist())),
        metadata={"kind": "eighth-of-round-bar"},
    )


@dataclass(frozen=True, slots=True, eq=False)
class PulledBar:
    """A bar on its way to breaking. Everything is of the whole bar."""

    point: CrackPoint
    #: Largest weighted plastic work at a node.
    work_mpa: float
    #: Radius of the thinnest section (mm).
    radius_mm: float


def pull_round_bar(
    mesh: CanonicalMesh3D,
    metal: DuctileMetal,
    until: Callable[[PulledBar], bool],
    *,
    largest_step_mm: float = math.inf,
) -> list[PulledBar]:
    """Pull a bar that does not tear, a step at a time, ``until`` it is as wanted."""
    flow = metal.hardening
    ends = [
        DirichletBC3D(f"middle_{axis}", (f"{axis}_min",), (axis,), (0.0,))
        for axis in ("x", "y", "z")
    ]
    body = YieldingBody3D(
        mesh,
        metal,
        # What a tear would cost, which there is none of.
        CrackLaw(flow.youngs_modulus_mpa, flow.poisson_ratio, 1.0, 1.0, CrackModel.AT1),
        dirichlet_bcs=(*ends, DirichletBC3D("pull", ("z_max",), ("z",), (1.0,))),
        intact=np.ones(len(mesh.nodes), dtype=bool),
    )
    path = YieldPath3D(
        body, CrackGrowthConfig(follow_until=0.0), largest_step_mm=largest_step_mm
    )
    nodes = body.curved_nodes
    edge = int(np.argmax(nodes[:, 0] - 1.0e3 * (nodes[:, 1] + nodes[:, 2])))
    bars: list[PulledBar] = []
    while path.advance():
        moved = path.part.displacement.reshape(-1, 3)[edge, 0]
        bars.append(
            PulledBar(
                path.points[-1],
                float(np.max(body.to_nodes(path.part.tearing_work_mpa))),
                float(nodes[edge, 0] + moved),
            )
        )
        if until(bars[-1]):
            return bars
    raise ValueError(
        "the tensile test of this metal could not be followed until it breaks: "
        f"{path.ended_early or path.report().reason}"
    )


@lru_cache(maxsize=32)
def critical_work(
    metal: MetalDatasheet, void_growth_exponent: float = VOID_GROWTH_EXPONENT
) -> float:
    """Weighted plastic work (MPa) in the neck of the test bar when it breaks."""
    wanted = _RADIUS * math.sqrt(1.0 - metal.broken_section)

    def radius(height: FloatArray) -> FloatArray:
        return np.asarray(_RADIUS * (1.0 - _THINNER * (1.0 - height / _HALF_LENGTH)))

    bars = pull_round_bar(
        eighth_of_round_bar(_HALF_LENGTH, radius),
        DuctileMetal(
            metal.hardening(), 2.0 * metal.tensile_strength_mpa, void_growth_exponent
        ),
        lambda bar: (
            bar.radius_mm <= wanted
            or bar.point.displacement_mm > _LONGEST * _HALF_LENGTH
        ),
        largest_step_mm=0.05 * _HALF_LENGTH,
    )
    if bars[-1].radius_mm > wanted:
        raise ValueError("no test bar gets that thin before it breaks")
    thinner = [_RADIUS - bar.radius_mm for bar in bars]
    return float(np.interp(_RADIUS - wanted, thinner, [bar.work_mpa for bar in bars]))


def ductile_metal(
    metal: MetalDatasheet, void_growth_exponent: float = VOID_GROWTH_EXPONENT
) -> DuctileMetal:
    """The metal of a datasheet, with the work after which it tears."""
    return DuctileMetal(
        metal.hardening(),
        critical_work(metal, void_growth_exponent),
        void_growth_exponent,
    )


__all__ = (
    "PulledBar",
    "critical_work",
    "ductile_metal",
    "eighth_of_round_bar",
    "pull_round_bar",
)
