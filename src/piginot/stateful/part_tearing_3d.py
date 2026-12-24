"""At which load a rubber part tears on from a cut it has, and which way the tear goes.

:func:`tear_part` is :func:`~piginot.stateful.part_fracture_3d.break_part` for rubber: the
part stretches as far as it does (:mod:`~piginot.stateful.crack_tearing_3d`), and its answer
has the same shape.
"""

from __future__ import annotations

import time
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Final

from piginot.contracts import MaterialSpec
from piginot.fem.backend_3d import DirichletBC3D, TractionBC3D
from piginot.geometry.mesh3d import CanonicalMesh3D
from piginot.stateful.crack_mesh_3d import (
    FlatCrack,
    MeshSetup,
    choose_length,
    fine_along_the_crack,
)
from piginot.stateful.crack_models import BrittleMaterial, CrackModel
from piginot.stateful.crack_path_3d import CrackGrowthConfig
from piginot.stateful.crack_rubber import CrackedRubber
from piginot.stateful.crack_tearing_3d import TearingBody3D, TearPath3D
from piginot.stateful.part_fracture_3d import (
    CrackStart,
    PathRecord,
    depth_mm,
    ended_early,
    findings_of,
    follow,
    section_mm2,
    starts_at_support,
)
from piginot.stateful.part_histories_3d import PartHistory
from piginot.stateful.rubber import moduli_at_rest

#: Elements to a length scale. Fewer than for linear displacements do as well.
_ELEMENTS: Final = 3.0
#: How much longer a cut counts than its broken nodes reach, in length scales: measured on
#: the load at which a cut in the edge of a sheet goes on.
_TIP_AHEAD: Final = 2.0
#: Share of the section that the mesh has nodes for. The load is highest long before that.
_SHARE_TO_FOLLOW: Final = 0.15
#: The load at which the part tears is wanted, not the way of the tear to its end.
TEAR_CONFIG: Final = CrackGrowthConfig(
    damage_tolerance=5.0e-3, softening_per_step=0.1, follow_until=0.9
)


@dataclass(frozen=True, slots=True)
class TearSetup(MeshSetup[TearingBody3D]):
    """That of a rubber part."""

    rubber: CrackedRubber

    @property
    def elements_to_length(self) -> float:
        return _ELEMENTS

    def body(self, mesh: CanonicalMesh3D) -> TearingBody3D:
        return TearingBody3D(
            mesh,
            self.rubber,
            self.law,
            dirichlet_bcs=self.supports,
            traction_bcs=self.loads,
            intact=self.intact_nodes(mesh),
        )


def tear_part(
    mesh: CanonicalMesh3D,
    material: MaterialSpec,
    tear_energy_n_per_mm: float,
    *,
    dirichlet_bcs: Sequence[DirichletBC3D],
    traction_bcs: Sequence[TractionBC3D],
    cut: FlatCrack,
    intact_faces: Sequence[str] = (),
    intact_within_mm: float | None = None,
    length_scale_mm: float | None = None,
    max_nodes: int = 3_000,
    config: CrackGrowthConfig = TEAR_CONFIG,
) -> PartHistory:
    """Raise the loads of a rubber part until it tears, and follow the tear.

    ``tear_energy_n_per_mm``: energy to tear a unit of area (N/mm is kJ/m^2).
    ``max_nodes``: corners of the elements at the start, which may double on the way. The
    displacement has about eight nodes to each of them.
    """
    t0 = time.perf_counter()
    if not traction_bcs:
        raise ValueError("the part has no load that could tear it")
    modulus, ratio = moduli_at_rest(material)
    resists = BrittleMaterial(
        youngs_modulus_mpa=modulus,
        poisson_ratio=ratio,
        toughness_n_per_mm=tear_energy_n_per_mm,
        model=CrackModel.AT1,
    )
    warnings: list[str] = []
    if length_scale_mm is None:
        area = section_mm2(
            mesh,
            resists,
            dirichlet_bcs,
            traction_bcs,
            intact_faces,
            cut,
            max_nodes,
            intact_within_mm,
        )
        chosen = choose_length(
            resists,
            area,
            max_nodes,
            crack_depth_mm=depth_mm(cut, mesh),
            share=_SHARE_TO_FOLLOW,
            elements=_ELEMENTS,
        )
        length_scale_mm = chosen.length_scale_mm
        warnings.extend(chosen.warnings)
    setup = TearSetup(
        resists.law(length_scale_mm),
        dirichlet_bcs,
        traction_bcs,
        intact_faces,
        max_nodes,
        CrackedRubber(material),
        intact_within_mm=intact_within_mm,
    )
    start = CrackStart.of(
        mesh,
        fine_along_the_crack(mesh, setup, cut, tip_ahead=_TIP_AHEAD),
        setup,
        cut,
        tip_ahead=_TIP_AHEAD,
    )
    warnings.extend(start.warnings)
    path = TearPath3D(start.body, config, cracked=start.cracked)
    record = PathRecord(path)
    shots, begins = follow(record, setup)
    # How much softer a tear makes the part can not be told from how rubber stretches.
    findings = findings_of(path, setup, begins) | {"softer_at_highest_load": None}
    warnings.extend(starts_at_support(dirichlet_bcs, begins))
    warnings.extend(ended_early(path))
    return start.history(
        record,
        shots,
        findings,
        warnings,
        time.perf_counter() - t0,
        model="rubber",
    )


__all__ = ("TEAR_CONFIG", "TearSetup", "tear_part")
