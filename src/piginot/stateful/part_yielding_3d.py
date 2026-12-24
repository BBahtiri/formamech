"""How much a metal part carries past yield, how far it moves, and where it tears.

:func:`tear_metal_part` is :func:`~piginot.stateful.part_fracture_3d.break_part` for metal that
yields first (:mod:`~piginot.stateful.crack_yielding_3d`), and its answer has the same shape.

What yielded metal remembers can not be brought to another mesh without blurring it, so the
mesh has to be fine where the part tears from the start. A run on the part's own mesh finds
that place. It also says how the part moves until then, so the one on the finer mesh can take
long steps.
"""

from __future__ import annotations

import time
from collections.abc import Sequence
from dataclasses import dataclass, replace
from typing import Any, Final

import numpy as np
from numpy.typing import NDArray

from piginot.fem.backend_3d import DirichletBC3D, TractionBC3D, face_node_indices_3d
from piginot.geometry.mesh3d import CanonicalMesh3D
from piginot.geometry.refinement_3d import longest_edges
from piginot.stateful.crack_mesh_3d import (
    MeshSetup,
    StartMesh,
    choose_length,
    corner_mesh,
    fine_near,
    section_to_break_mm2,
)
from piginot.stateful.crack_models import BrittleMaterial, CrackLaw, CrackModel
from piginot.stateful.crack_path_3d import CrackGrowthConfig, CrackPoint
from piginot.stateful.crack_yielding_3d import (
    DUCTILITY_FIELD,
    TORN,
    Way,
    YieldingBody3D,
    YieldPath3D,
)
from piginot.stateful.ductile_metal import DuctileMetal
from piginot.stateful.part_fracture_3d import (
    CrackBegins,
    CrackStart,
    PathRecord,
    Shot,
    ended_early,
    findings_of,
    follow,
    starts_at_support,
)
from piginot.stateful.part_histories_3d import PartHistory

FloatArray = NDArray[np.float64]

#: Elements to a length scale. As for rubber, few do where the displacement is quadratic.
_ELEMENTS: Final = 3.0
#: Share of the section that the mesh has nodes for.
_SHARE_TO_FOLLOW: Final = 0.15
#: A finer mesh is worth a second run when its elements are shorter by this much.
_FINER: Final = 0.8
#: Difference of the two highest loads that is worth a warning.
_FAR_APART: Final = 0.1
#: A tear that leaves less of the load than this, before the part has moved on by more than
#: that, ran at once.
_AT_ONCE: Final = 0.5
_SOON: Final = 1.05
#: What the part carries at most is wanted, and where it tears, not the way of the tear.
YIELD_CONFIG: Final = CrackGrowthConfig(
    damage_tolerance=5.0e-3, max_turns=60, follow_until=0.95
)


@dataclass(frozen=True, slots=True)
class YieldSetup(MeshSetup[YieldingBody3D]):
    """That of a metal part."""

    metal: DuctileMetal

    @property
    def elements_to_length(self) -> float:
        return _ELEMENTS

    @property
    def refines_on_the_way(self) -> bool:
        return False

    def body(self, mesh: CanonicalMesh3D) -> YieldingBody3D:
        return YieldingBody3D(
            mesh,
            self.metal,
            self.law,
            dirichlet_bcs=self.supports,
            traction_bcs=self.loads,
            intact=self.intact_nodes(mesh),
        )


def _named(shots: Sequence[Shot], path: YieldPath3D) -> list[Shot]:
    """The states by what metal does: it gives way for long before it is in two."""
    named = [
        replace(shot, label="While it gives way") if shot.id == "cracking" else shot
        for shot in shots
    ]
    if path.peak is None or not path.finished or named[-1].id == "highest_load":
        return named
    last = path.points[-1]
    if last.largest_damage < TORN:
        end = "At the end"
    elif last.load_n < _AT_ONCE * path.peak.load_n:
        end = "Torn apart"
    else:
        end = "With a tear in it"
    return [*named[:-1], replace(named[-1], label=end)]


@dataclass(frozen=True, slots=True, eq=False)
class _Run:
    """The part followed on one mesh."""

    setup: YieldSetup
    start: CrackStart[YieldingBody3D]
    record: PathRecord
    shots: list[Shot]
    begins: CrackBegins
    path: YieldPath3D

    @classmethod
    def on(
        cls,
        own: CanonicalMesh3D,
        mesh: StartMesh,
        setup: YieldSetup,
        config: CrackGrowthConfig,
        coarser: _Run | None = None,
    ) -> _Run:
        start = CrackStart.of(own, mesh, setup, None)
        guide: Way | None = None
        if coarser is not None:
            before = coarser.path
            whole = sum(p.largest_damage < TORN for p in before.points)
            # With the state at rest and the first one that is torn.
            guide = before.way.up_to(whole + 2).on(before.body, start.body)
        path = YieldPath3D(start.body, config, guide=guide)
        record = PathRecord(path)
        shots, begins = follow(record, setup)
        return cls(setup, start, record, _named(shots, path), begins, path)

    @property
    def answers(self) -> bool:
        """It says how much the part carries at most, or at least when it begins to tear."""
        return self.path.peak_passed or self.tears is not None

    @property
    def tears(self) -> tuple[CrackPoint, CrackPoint] | None:
        """The last point before there was a tear, and the first one with it."""
        points = self.path.points
        first = next(
            (k for k, p in enumerate(points) if p.largest_damage >= TORN), None
        )
        return None if first is None else (points[max(first - 1, 0)], points[first])

    def where_it_tears(self) -> FloatArray:
        """The nodes that are torn, or else those that are nearest to it."""
        body = self.path.body
        torn = self.path.damage >= 0.5
        if not np.any(torn):
            used = body.ductility_used(self.path.part)
            used[body.intact] = 0.0
            torn = used >= 0.8 * float(np.max(used))
        return np.asarray(body.nodes[torn])


def _law(metal: DuctileMetal, toughness: float, length_scale_mm: float) -> CrackLaw:
    """A tear that starts only with the plastic work: AT1 has no damage before its onset."""
    return CrackLaw(
        metal.hardening.youngs_modulus_mpa,
        metal.hardening.poisson_ratio,
        toughness,
        length_scale_mm,
        CrackModel.AT1,
    )


def _length_for(
    run: _Run,
    law: CrackLaw,
    supports: Sequence[DirichletBC3D],
    loads: Sequence[TractionBC3D],
    max_nodes: int,
) -> float:
    """Length scale for the section that tears, as far as the nodes allow."""
    body = run.path.body
    held, loaded = (
        np.asarray(
            face_node_indices_3d(body.mesh, [t for bc in bcs for t in bc.face_tags])
        )
        for bcs in (supports, loads)
    )
    area = section_to_break_mm2(
        body.nodes, body.cells, run.where_it_tears().mean(axis=0), held, loaded
    )
    material = BrittleMaterial(
        youngs_modulus_mpa=law.youngs_modulus_mpa,
        poisson_ratio=law.poisson_ratio,
        toughness_n_per_mm=law.toughness_n_per_mm,
        model=CrackModel.AT1,
    )
    return choose_length(
        material, area, max_nodes, share=_SHARE_TO_FOLLOW, elements=_ELEMENTS
    ).length_scale_mm


def tear_metal_part(
    mesh: CanonicalMesh3D,
    metal: DuctileMetal,
    toughness_n_per_mm: float,
    *,
    dirichlet_bcs: Sequence[DirichletBC3D],
    traction_bcs: Sequence[TractionBC3D],
    intact_faces: Sequence[str] = (),
    intact_within_mm: float | None = None,
    length_scale_mm: float | None = None,
    max_nodes: int = 1_500,
    config: CrackGrowthConfig = YIELD_CONFIG,
) -> PartHistory:
    """Move the loads of a metal part on until it lets go of them.

    ``toughness_n_per_mm``: energy that a tear takes for each area once the metal is worked
    out. ``max_nodes``: corners of the elements, where the part's own mesh has fewer. The
    displacement has about eight nodes to each of them.
    """
    t0 = time.perf_counter()
    if not traction_bcs:
        raise ValueError("the part has no load that could tear it")
    own = StartMesh(*corner_mesh(mesh), 1.0)
    edge = float(np.median(longest_edges(own.mesh)[1]))

    def setup_with(length: float) -> YieldSetup:
        return YieldSetup(
            _law(metal, toughness_n_per_mm, length),
            dirichlet_bcs,
            traction_bcs,
            intact_faces,
            max_nodes,
            metal,
            intact_within_mm=intact_within_mm,
        )

    # The length over which a tear is smeared on elements that are as long as these.
    first = setup_with(1.0)
    first = setup_with(edge / first.longest_edge_mm)
    run = coarse = _Run.on(mesh, own, first, config)
    warnings: list[str] = []
    if coarse.answers:
        length = length_scale_mm or _length_for(
            coarse, first.law, dirichlet_bcs, traction_bcs, max_nodes
        )
        if length < _FINER * first.law.length_scale_mm:
            setup = setup_with(length)
            finer = fine_near(mesh, setup, coarse.where_it_tears())
            fine = _Run.on(mesh, finer, setup, config, coarse)
            if fine.answers:
                run = fine
            else:
                warnings.append(
                    "This is from the mesh of the part as it is. A finer one, where it "
                    "tears, was not solved to the end: "
                    f"{fine.path.report().reason}."
                )
    findings = _findings(run, metal)
    if run is not coarse:
        findings |= _beside(run, coarse, warnings)
    warnings.extend(starts_at_support(dirichlet_bcs, run.begins))
    warnings.extend(_not_followed(run))
    return run.start.history(
        run.record,
        run.shots,
        findings,
        warnings,
        time.perf_counter() - t0,
        model="ductile",
    )


def _not_followed(run: _Run) -> tuple[str, ...]:
    """A warning when the tear was not followed as far as was asked for."""
    if run.path.ended_early is None or run.tears is None:
        return ended_early(run.path)
    return (
        "The highest load and the place where the part begins to tear are known, but not "
        f"the way of the tear: {run.path.ended_early}.",
    )


def _beside(fine: _Run, coarse: _Run, warnings: list[str]) -> dict[str, Any]:
    """What the coarser mesh said, and a warning when that is something else."""
    one, other = fine.path.peak, coarse.path.peak
    assert one is not None and other is not None
    if abs(one.load_n / other.load_n - 1.0) > _FAR_APART:
        warnings.append(
            f"On the coarser mesh of the part it carried {other.load_factor:.3g} times "
            f"the load, not {one.load_factor:.3g} times. So the answer still depends on "
            "the elements, as it does where a tear starts in a sharp inner corner. Give "
            "the corner the radius of the real part, or allow more nodes."
        )
    return {"highest_load_factor_coarser_mesh": other.load_factor}


def _findings(run: _Run, metal: DuctileMetal) -> dict[str, Any]:
    path, tears = run.path, run.tears
    out = findings_of(path, run.setup, run.begins)
    peak = path.peak
    states = {p.load_factor: p for p in run.record.points}
    at_peak = None if peak is None else states[peak.load_factor]
    before, torn = tears or (None, None)
    return out | {
        # Compares with a part that stays elastic.
        "softer_at_highest_load": None,
        "breaks_suddenly": (
            None
            if before is None
            else any(
                p.load_n < _AT_ONCE * before.load_n
                for p in path.points
                if 1.0 < p.displacement_mm / before.displacement_mm < _SOON
            )
        ),
        "yield_load_factor": path.points[0].load_factor if path.points else None,
        "tears": torn is not None,
        "tear_starts_load_factor": None if before is None else before.load_factor,
        "tear_starts_movement_mm": None if before is None else before.displacement_mm,
        "plastic_strain_at_highest_load": (
            None if at_peak is None else at_peak.peak_state["plastic_strain"]
        ),
        "largest_ductility_used": (
            None
            if peak is None
            else run.record.points[-1].peak_state[
                DUCTILITY_FIELD.removeprefix("nodal_")
            ]
        ),
        "work_until_highest_load_n_mm": None if peak is None else peak.work_n_mm,
        "critical_work_mpa": metal.critical_work_mpa,
    }


__all__ = ("YIELD_CONFIG", "YieldSetup", "tear_metal_part")
