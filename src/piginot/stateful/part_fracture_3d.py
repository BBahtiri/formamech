"""At which load a part breaks, where its crack starts and which way it goes.

:func:`break_part` follows a crack through a part with
:class:`~piginot.stateful.crack_growth_3d.CrackPath3D`, on a mesh that gets finer ahead of
the crack (:mod:`~piginot.stateful.crack_mesh_3d`). The answer is a
:class:`~piginot.stateful.part_histories_3d.PartHistory`, like that of every other load
history of a part, so a reader finds curves, states and fields in the same places.
"""

from __future__ import annotations

import math
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from typing import Any, Final, Generic

import numpy as np
from numpy.typing import NDArray
from scipy.spatial import cKDTree  # type: ignore[import-untyped]

from piginot.fem.backend_3d import (
    DirichletBC3D,
    TractionBC3D,
    face_node_indices_3d,
)
from piginot.geometry.level_surface_3d import LevelSurface, level_surface
from piginot.geometry.mesh3d import CanonicalMesh3D
from piginot.geometry.refinement_3d import carry_over
from piginot.stateful.crack_damage_3d import DamagedMesh3D
from piginot.stateful.crack_growth_3d import CrackPath3D
from piginot.stateful.crack_mesh_3d import (
    TIP_AHEAD,
    TIP_AHEAD_TO_BREAK,
    CrackSetup,
    FlatCrack,
    MeshSetup,
    OwnNumbers,
    StartMesh,
    breaks_elsewhere,
    choose_length,
    corner_mesh,
    cross_section_mm2,
    fine_ahead,
    fine_at_places,
    fine_where_it_starts,
    opening_density,
    section_to_break_mm2,
    stands_on_two,
    stressed_places,
    whole_part,
)
from piginot.stateful.crack_models import BrittleMaterial, CrackModel
from piginot.stateful.crack_path_3d import BodyT, CrackGrowthConfig, EnergyPath3D
from piginot.stateful.load_history_3d import (
    HistoryPoint,
    LoadHistory3DResult,
    PartFields,
)
from piginot.stateful.part_histories_3d import PartHistory, PartState

FloatArray = NDArray[np.float64]
IntArray = NDArray[np.int64]

#: Name of the damage among the fields of a state. 1 is broken.
DAMAGE_FIELD = "nodal_damage"
#: Name of the share of the tensile strength that each place has seen.
STRENGTH_FIELD = "nodal_strength_used"
#: Shares of a part, kept free of cracks around the faces that stay intact, from which on
#: the answer gets a warning, and from which on there is none.
_MUCH_INTACT: Final = 1.0 / 3.0
_ALL_INTACT: Final = 0.75
#: How far from the part a place may be where its crack is said to start, over its size.
_PLACE_OFF: Final = 0.05


@dataclass(frozen=True, slots=True, eq=False)
class Shot:
    """The part at one point of the path, on the mesh it had there."""

    id: str
    label: str
    point_index: int
    displacement_mm: FloatArray
    von_mises_mpa: FloatArray
    damage: FloatArray
    #: More fields, by their names.
    extra: Mapping[str, FloatArray]


@dataclass(slots=True, eq=False)
class PathRecord:
    """What is written down along the path."""

    path: EnergyPath3D[Any]
    #: Tensile strength that the use of it is counted against.
    strength_mpa: float | None = None
    points: list[HistoryPoint] = field(default_factory=list)
    #: Of all nodes that came in, in their order.
    parents: list[IntArray] = field(default_factory=list)
    #: Largest energy density that opens a crack, so far.
    seen_mpa: FloatArray = field(default_factory=lambda: np.zeros(0))
    #: Of the last point.
    displacement_mm: FloatArray = field(default_factory=lambda: np.zeros((0, 3)))
    von_mises_mpa: FloatArray = field(default_factory=lambda: np.zeros(0))
    fields: Mapping[str, FloatArray] = field(default_factory=dict)

    def refined(self, parents: IntArray) -> None:
        self.parents.append(parents)
        if len(self.seen_mpa):
            self.seen_mpa = carry_over(self.seen_mpa, parents)

    def add(self, load_factor: float | None = None) -> None:
        """Write down the last solved point of the path.

        ``load_factor``: at another load than the one that took the crack there.
        """
        path, body = self.path, self.path.body
        point = path.points[-1]
        factor = point.load_factor if load_factor is None else load_factor
        share = factor / point.load_factor
        state = path.state(factor)
        self.displacement_mm = state.displacement_mm
        self.von_mises_mpa = body.at_nodes(
            state.von_mises_mpa * body.volumes
        ) / body.at_nodes(body.volumes)
        self.fields = state.fields
        opens = state.opening_mpa
        self.seen_mpa = (
            np.maximum(self.seen_mpa, opens) if len(self.seen_mpa) else opens
        )
        self.points.append(
            HistoryPoint(
                time_s=0.0,
                load_factor=factor,
                tool_travel_mm=0.0,
                load_displacement_mm=share * point.displacement_mm,
                max_displacement_mm=float(
                    np.max(np.linalg.norm(state.displacement_mm, axis=1))
                ),
                tool_force_n=0.0,
                contact_area_mm2=0.0,
                peak_contact_pressure_mpa=0.0,
                peak_von_mises_mpa=float(np.max(state.von_mises_mpa)),
                peak_state={
                    "damage": point.largest_damage,
                    "crack_area_mm2": point.crack_area_mm2,
                    **{
                        name.removeprefix("nodal_"): float(np.max(values))
                        for name, values in state.fields.items()
                    },
                },
                applied_work_n_mm=point.work_n_mm,
                stored_energy_n_mm=share**2 * point.elastic_energy_n_mm,
                dissipated_energy_n_mm=point.crack_energy_n_mm
                + point.plastic_work_n_mm,
                kinetic_energy_n_mm=0.0,
                min_det_f=state.min_det_f,
                newton_iterations=point.turns,
            )
        )

    def shot(self, id_: str, label: str) -> Shot:
        path = self.path
        extra = dict(self.fields)
        if self.strength_mpa is not None:
            # The even bar reaches its strength at this energy density.
            at_strength = 0.5 * self.strength_mpa**2 / path.body.law.youngs_modulus_mpa
            used = np.sqrt(self.seen_mpa / at_strength)
            extra[STRENGTH_FIELD] = np.minimum(used, 1.0)
        return Shot(
            id_,
            label,
            len(self.points),
            self.displacement_mm,
            self.von_mises_mpa,
            path.damage,
            extra,
        )

    def on_final_mesh(self, values: FloatArray, first: int) -> FloatArray:
        """A field of a mesh on the path on the last one. ``first``: nodes of the first."""
        if not self.parents:
            return values
        return carry_over(values, np.concatenate(self.parents)[len(values) - first :])


def at_rest(points: Sequence[HistoryPoint]) -> HistoryPoint:
    """The point before all others."""
    return HistoryPoint(
        *(0.0,) * 9,
        peak_state=dict.fromkeys(points[0].peak_state, 0.0)
        if points
        else {"damage": 0.0, "crack_area_mm2": 0.0},
        applied_work_n_mm=0.0,
        stored_energy_n_mm=0.0,
        dissipated_energy_n_mm=0.0,
        kinetic_energy_n_mm=0.0,
        min_det_f=1.0,
        newton_iterations=0,
    )


def faces_at(
    mesh: CanonicalMesh3D, at: FloatArray, within_mm: float
) -> tuple[str, ...]:
    """Faces that close to a point, the nearest first."""
    nodes = np.asarray(mesh.nodes, dtype=np.float64)
    triangles = np.asarray(mesh.surface_triangles, dtype=np.int64)
    out: list[tuple[float, str]] = []
    for tag, faces in mesh.semantic_face_tags.items():
        of_face = nodes[np.unique(triangles[list(faces)])]
        away = float(np.min(np.linalg.norm(of_face - at, axis=1)))
        if away <= within_mm:
            out.append((away, tag))
    return tuple(tag for _, tag in sorted(out))


def depth_mm(crack: FlatCrack | None, mesh: CanonicalMesh3D) -> float | None:
    """How deep a crack is in the part. None without one."""
    if crack is None:
        return None
    linear, _ = corner_mesh(mesh)
    return crack.depth_mm(
        np.asarray(linear.nodes, dtype=np.float64),
        np.asarray(linear.cells, dtype=np.int64),
    )


def section_mm2(
    mesh: CanonicalMesh3D,
    material: BrittleMaterial,
    supports: Sequence[DirichletBC3D],
    loads: Sequence[TractionBC3D],
    intact_faces: Sequence[str],
    crack: FlatCrack | None,
    max_nodes: int,
    intact_within_mm: float | None = None,
    places: FloatArray | None = None,
) -> float:
    """Area (mm^2) that a crack has to go through. ``places``: where it may start."""
    linear, _ = corner_mesh(mesh)
    if crack is not None:
        area, _ = cross_section_mm2(
            np.asarray(linear.nodes, dtype=np.float64),
            np.asarray(linear.cells, dtype=np.int64),
            np.asarray(crack.center_mm),
            crack.unit_normal,
        )
        if not area > 0.0:
            raise ValueError("the crack given does not cut the part")
        return area
    # The most stretched place is seen only with small elements there. Any law will do as
    # long as there is no crack.
    corners = np.asarray(linear.nodes, dtype=np.float64)[np.asarray(linear.cells)]
    volume = float(np.sum(np.linalg.det(corners[:, 1:] - corners[:, :1]))) / 6.0
    law = replace(material, model=CrackModel.AT2).law(0.1 * volume ** (1.0 / 3.0))
    setup = CrackSetup(
        law,
        supports,
        loads,
        intact_faces,
        max_nodes // 3,
        intact_within_mm=intact_within_mm,
    )
    size = volume ** (1.0 / 3.0)
    hot: list[FloatArray] = []
    if places is not None:
        hot, linear = list(places), fine_at_places(mesh, setup, places).mesh
    else:
        linear = fine_where_it_starts(mesh, setup, None).mesh
        body = setup.body(linear)
        density = opening_density(body, whole_part(body)[0])
        for node in np.argsort(-density):
            if density[node] < 0.4 * density.max() or len(hot) == 4:
                break
            at = body.nodes[node]
            if all(np.linalg.norm(at - other) > 0.25 * size for other in hot):
                hot.append(at)
    nodes = np.asarray(linear.nodes, dtype=np.float64)
    cells = np.asarray(linear.cells, dtype=np.int64)
    held, loaded = (
        np.asarray(
            face_node_indices_3d(linear, [t for bc in bcs for t in bc.face_tags])
        )
        for bcs in (supports, loads)
    )
    # It is not sure at which of them the crack starts, so the largest section counts. The
    # cuts go a little inside the part, where they do not run along its surface.
    return max(
        section_to_break_mm2(
            nodes,
            cells,
            nodes[np.linalg.norm(nodes - at, axis=1) <= 0.12 * size].mean(axis=0),
            held,
            loaded,
        )
        for at in hot
    )


def _places(
    mesh: CanonicalMesh3D, points: Sequence[Sequence[float]]
) -> FloatArray | None:
    """The places as numbers. ``None`` without any."""
    if not len(points):
        return None
    given = np.asarray(points, dtype=np.float64)
    if given.ndim != 2 or given.shape[1] != 3 or not np.all(np.isfinite(given)):
        raise ValueError("give each place as three coordinates in mm")
    nodes = np.asarray(mesh.nodes, dtype=np.float64)
    away, _ = cKDTree(nodes).query(given)
    most = _PLACE_OFF * float(np.linalg.norm(nodes.max(axis=0) - nodes.min(axis=0)))
    if np.any(away > most):
        far = ", ".join(f"{v:.3g}" for v in given[int(np.argmax(away))])
        raise ValueError(f"the place ({far}) mm is not on the part")
    return given


def _room_to_crack(body: DamagedMesh3D, setup: MeshSetup[Any]) -> tuple[str, ...]:
    """A warning, or a refusal, when much of the part is kept free of cracks."""
    if not setup.intact_faces:
        return ()
    space = body.at_nodes(body.volumes)
    share = float(space[body.intact].sum() / space.sum())
    if share <= _MUCH_INTACT:
        return ()
    says = (
        f"No crack can come within {setup.kept_within_mm:.3g} mm of the faces that stay "
        f"intact, and that is {share:.0%} of the part"
    )
    instead = (
        "Give the width that is held together there as intact_within_mm, such as that "
        "under the head of a bolt, or allow more nodes."
        if setup.intact_within_mm is None
        else "Give a smaller intact_within_mm, or fewer intact_faces."
    )
    if share > _ALL_INTACT:
        raise ValueError(f"{says}. Too little is left that could break. {instead}")
    return (f"{says}. The breaking load may come out too high. {instead}",)


@dataclass(frozen=True, slots=True, eq=False)
class CrackStart(Generic[BodyT]):
    """A part on the mesh that its crack starts on."""

    #: The mesh of the part before it was made finer.
    own: CanonicalMesh3D
    start: StartMesh
    body: BodyT
    cracked: FloatArray | None
    warnings: tuple[str, ...]

    @classmethod
    def of(
        cls,
        own: CanonicalMesh3D,
        start: StartMesh,
        setup: MeshSetup[BodyT],
        crack: FlatCrack | None,
        *,
        tip_ahead: float = TIP_AHEAD,
    ) -> CrackStart[BodyT]:
        """``start``: the mesh that was made finer from the ``own`` one. ``tip_ahead``: see
        :meth:`~piginot.stateful.crack_mesh_3d.FlatCrack.cracked`.
        """
        body = setup.body(start.mesh)
        cracked = None
        if crack is not None:
            cracked = crack.cracked(
                body.nodes, body.cells, setup.law.length_scale_mm, tip_ahead
            )
            if not np.any(cracked):
                raise ValueError("the crack given does not cut the part")
        warnings = _room_to_crack(body, setup)
        if start.elastic_share < 0.9:
            warnings += (
                f"The mesh is coarse away from the crack: the part moves by "
                f"{start.elastic_share:.0%} of what it should before it cracks. Movements "
                "come out too small, and where a part is held in more than one way, so "
                "may the share of the load that the cracked place takes. Allow more "
                "nodes.",
            )
        return cls(own, start, body, cracked, warnings)

    def history(
        self,
        record: PathRecord,
        shots: Sequence[Shot],
        findings: Mapping[str, Any],
        warnings: Sequence[str],
        wall_time_s: float,
        *,
        model: str | None = None,
    ) -> PartHistory:
        """What was written down along the path, on the numbers of the part's own mesh."""
        path, mesh = record.path, self.start.mesh
        report = path.report()
        result = LoadHistory3DResult(
            mesh_id=mesh.metadata.get("refined_from") or mesh.mesh_id,
            model_id=f"phase-field-{model or path.body.law.model.value}",
            total_load_n=path.body.unit_load_n,
            points=(at_rest(record.points), *record.points),
            energy_balance_error_rel=report.energy_balance_error_rel or 0.0,
            convergence=report,
            wall_time_s=wall_time_s,
        )
        numbers = OwnNumbers(self.own, self.start.number, path.body.mesh)

        def on_part(values: FloatArray) -> FloatArray:
            return numbers.of(record.on_final_mesh(values, len(mesh.nodes)))

        return PartHistory(
            result=result,
            mesh=numbers.mesh,
            states=tuple(
                PartState(
                    shot.id,
                    shot.label,
                    PartFields(
                        shot.point_index,
                        on_part(shot.displacement_mm),
                        on_part(shot.von_mises_mpa),
                        {
                            DAMAGE_FIELD: on_part(shot.damage),
                            **{name: on_part(v) for name, v in shot.extra.items()},
                        },
                    ),
                )
                for shot in shots
            ),
            findings=findings,
            warnings=tuple(warnings),
        )


def starts_at_support(
    supports: Sequence[DirichletBC3D], begins: CrackBegins
) -> tuple[str, ...]:
    """A warning when a crack starts where the model holds the part."""
    # A face that can slide along itself, such as a plane of symmetry, stresses no edge.
    held = {tag for bc in supports if len(bc.components) > 1 for tag in bc.face_tags}
    there = sorted(held & set(begins.faces))
    if not there:
        return ()
    return (
        f"The crack starts at {' and '.join(there)}, where the part is held. A support "
        "in the model does not give way at all, so the stress at its edge is higher than "
        "in the real part, and it breaks too early there. To see where it breaks "
        "otherwise, keep that face intact.",
    )


def break_part(
    mesh: CanonicalMesh3D,
    material: BrittleMaterial,
    *,
    dirichlet_bcs: Sequence[DirichletBC3D],
    traction_bcs: Sequence[TractionBC3D],
    crack: FlatCrack | None = None,
    intact_faces: Sequence[str] = (),
    intact_within_mm: float | None = None,
    length_scale_mm: float | None = None,
    max_nodes: int = 12_000,
    config: CrackGrowthConfig | None = None,
    starts_near_mm: Sequence[Sequence[float]] = (),
) -> PartHistory:
    """Raise the loads of a part until it breaks, and follow the crack.

    ``crack``: one that the part has already. ``intact_faces``: no crack comes near these,
    such as a clamped edge where the model has more stress than the real part.
    ``intact_within_mm``: how near, such as the width that a tightened bolt presses on.
    Default: the length scale, so give it where answers on several meshes are compared.
    ``length_scale_mm``: over which the crack is smeared. Default: small beside the part,
    as far as ``max_nodes`` allows. The mesh starts within that number and may grow to
    twice as many nodes on the way.
    The mesh of a part without a crack is made fine at the places that are stressed most,
    all that are nearly as much as the first one (:func:`~piginot.stateful.crack_mesh_3d.stressed_places`),
    and the solve finds which of them gives way. ``starts_near_mm``: other places for that,
    such as those that a trained operator names. When the part is stretched more elsewhere
    than at them, the solver looks for itself after all.
    """
    t0 = time.perf_counter()
    cfg = CrackGrowthConfig() if config is None else config
    places = _places(mesh, starts_near_mm)
    if places is not None and crack is not None:
        raise ValueError(
            "a crack that is there tells where it goes on: leave starts_near_mm out"
        )
    if not traction_bcs:
        raise ValueError("the part has no load that could break it")
    if crack is None and material.tensile_strength_mpa is None:
        raise ValueError(
            "a part without a crack breaks at its tensile strength: give "
            "tensile_strength_mpa, or the crack that the part has"
        )
    if material.tensile_strength_mpa is None and material.model is CrackModel.COHESIVE:
        # Of the brittle models the one that stays whole away from the crack.
        material = replace(material, model=CrackModel.AT1)
    warnings: list[str] = []
    followed, length_scale_given = material, length_scale_mm
    if length_scale_mm is None:
        area = section_mm2(
            mesh,
            material,
            dirichlet_bcs,
            traction_bcs,
            intact_faces,
            crack,
            max_nodes,
            intact_within_mm,
            places,
        )
        chosen = choose_length(
            material,
            area,
            max_nodes,
            crack_depth_mm=depth_mm(crack, mesh),
            on_two=stands_on_two(mesh, dirichlet_bcs),
        )
        length_scale_mm, followed = chosen.length_scale_mm, chosen.material
        warnings.extend(chosen.warnings)
    law = followed.law(length_scale_mm)
    setup = CrackSetup(
        law,
        dirichlet_bcs,
        traction_bcs,
        intact_faces,
        max_nodes,
        intact_within_mm=intact_within_mm,
    )
    start, moved = None, None
    if places is not None:
        start = CrackStart.of(mesh, fine_at_places(mesh, setup, places), setup, None)
        moved, _ = whole_part(start.body)
        stretched = opening_density(start.body, moved)
        if breaks_elsewhere(start.body, setup, stretched, places):
            history = break_part(
                mesh,
                material,
                dirichlet_bcs=dirichlet_bcs,
                traction_bcs=traction_bcs,
                intact_faces=intact_faces,
                intact_within_mm=intact_within_mm,
                length_scale_mm=length_scale_given,
                max_nodes=max_nodes,
                config=config,
            )
            return replace(
                history, findings={**history.findings, "started_at_places": False}
            )
    found = None
    if start is None and crack is None:
        found = stressed_places(mesh, setup)
        fine = fine_at_places(mesh, setup, found.at_mm)
        body = setup.body(fine.mesh)
        moved, stored = whole_part(body)
        share = stored / found.elastic_energy_n_mm
        start = CrackStart.of(mesh, replace(fine, elastic_share=share), setup, None)
    if start is None:
        start = CrackStart.of(
            mesh,
            fine_where_it_starts(mesh, setup, crack),
            setup,
            crack,
            tip_ahead=TIP_AHEAD_TO_BREAK[law.model],
        )
    warnings.extend(start.warnings)
    # A crack that is there runs as soon as it sets off, so its first step is short.
    for long_first_step in (True, False) if crack is None else (False,):
        path = CrackPath3D(
            start.body, cfg, cracked=start.cracked, long_first_step=long_first_step
        )
        if moved is not None:
            path.displacement = moved.copy()
        record = PathRecord(path, material.tensile_strength_mpa)
        shots, begins = follow(record, setup)
        if not path.began_past_peak:
            break
    findings = findings_of(path, setup, begins)
    if places is not None:
        findings["started_at_places"] = True
    if found is not None:
        findings["places_checked_mm"] = found.at_mm.tolist()
    warnings.extend(starts_at_support(dirichlet_bcs, begins))
    warnings.extend(ended_early(path))
    return start.history(record, shots, findings, warnings, time.perf_counter() - t0)


@dataclass(frozen=True, slots=True)
class CrackBegins:
    """Where a crack began."""

    at_mm: tuple[float, float, float] | None = None
    faces: tuple[str, ...] = ()

    def seen(self, path: EnergyPath3D[BodyT], setup: MeshSetup[BodyT]) -> CrackBegins:
        """The same, or the place where the damage of the path is half open by now."""
        grown = path.damage - path.damage_at_start
        most = int(np.argmax(grown))
        if self.at_mm is not None or grown[most] < 0.5 * path.body.law.open_damage:
            return self
        at = path.body.nodes[most]
        return CrackBegins(
            (float(at[0]), float(at[1]), float(at[2])),
            faces_at(path.body.mesh, at, 1.5 * setup.longest_edge_mm),
        )


def ended_early(path: EnergyPath3D[BodyT]) -> tuple[str, ...]:
    """A warning when the crack was not followed as far as was asked for."""
    if path.ended_early is None or path.peak is None:
        return ()
    share = path.points[-1].load_n / path.peak.load_n
    return (
        f"The crack was followed until the part carried {share:.0%} of its highest "
        f"load, and no further: {path.ended_early}. The breaking load is known, the "
        "rest of the way of the crack is not.",
    )


def follow(record: PathRecord, setup: MeshSetup[Any]) -> tuple[list[Shot], CrackBegins]:
    """Take the path to its end, and keep the states worth looking at.

    A path that began past its highest load is left at once: it takes a new one.
    """
    path = record.path
    begins = CrackBegins()
    peak: Shot | None = None
    halfway: Shot | None = None
    goal = path.config.follow_until
    while not path.finished:
        fine, parents = (
            fine_ahead(path, setup) if setup.refines_on_the_way else (True, None)
        )
        if parents is not None:
            record.refined(parents)
        if not fine:
            path.stop_here(
                "the crack reached a place where the mesh is too coarse for it, and "
                f"{setup.most_nodes} nodes were not enough to make it finer"
            )
            break
        if not path.advance() or path.began_past_peak:
            break
        record.add()
        begins = begins.seen(path, setup)
        loads = [p.load_n for p in path.points]
        if loads[-1] >= max(loads):
            peak, halfway = record.shot("highest_load", "At its highest load"), None
        elif halfway is None and loads[-1] <= 0.5 * (1.0 + goal) * max(loads):
            halfway = record.shot("cracking", "While it breaks")
    shots = [s for s in (peak, halfway) if s is not None]
    if record.points and (not shots or shots[-1].point_index != len(record.points)):
        shots.append(
            record.shot("broken", "Broken")
            if path.finished
            else record.shot("last", "At the last step solved")
        )
    return shots, begins


def findings_of(
    path: EnergyPath3D[BodyT], setup: MeshSetup[BodyT], begins: CrackBegins
) -> dict[str, Any]:
    """The answers, by the names a program looks for."""
    law, points = setup.law, path.points
    peak = path.peak
    out: dict[str, Any] = {
        "highest_load_known": path.peak_passed,
        "highest_load_factor": None,
        "highest_load_n": None,
        "movement_at_highest_load_mm": None,
        "softer_at_highest_load": None,
        "breaks_suddenly": None,
        "open_crack_load_factor": None,
        "crack_starts_at_mm": None if begins.at_mm is None else list(begins.at_mm),
        "crack_starts_at_faces": list(begins.faces),
        "crack_area_mm2": None,
        "energy_taken_n_mm": None,
        "length_scale_mm": law.length_scale_mm,
        "intact_within_mm": (setup.kept_within_mm if setup.intact_faces else None),
        "open_damage": law.open_damage,
        "element_size_at_crack_mm": law.length_scale_mm / setup.elements_to_length,
        "nodes": len(path.body.nodes),
    }
    if peak is None:
        return out
    first, last = points[0], points[-1]
    after = [p.displacement_mm for p in points[points.index(peak) :]]
    out |= {
        "highest_load_factor": peak.load_factor,
        "highest_load_n": peak.load_n,
        "movement_at_highest_load_mm": peak.displacement_mm,
        # Movement for the same load, beside that of the whole part.
        "softer_at_highest_load": (
            peak.displacement_mm / peak.load_n * first.load_n / first.displacement_mm
            - 1.0
        ),
        "crack_area_mm2": last.crack_area_mm2,
        "energy_taken_n_mm": last.crack_energy_n_mm,
    }
    if path.peak_passed:
        # The crack runs by itself even when the load is moved slowly and held.
        out["breaks_suddenly"] = any(
            b < a * (1.0 - 1.0e-6) for a, b in zip(after, after[1:], strict=False)
        )
    opened = next((p for p in points if p.largest_damage >= law.open_damage), None)
    if opened is not None and float(np.max(path.damage_at_start)) < law.open_damage:
        out["open_crack_load_factor"] = opened.load_factor
    return out


def crack_surface(
    mesh: CanonicalMesh3D, fields: PartFields, findings: Mapping[str, Any]
) -> LevelSurface | None:
    """The surface around everything that is broken in a state. None without a crack."""
    if DAMAGE_FIELD not in fields.extra or not math.isfinite(findings["open_damage"]):
        return None
    surface = level_surface(
        np.asarray(mesh.cells, dtype=np.int64),
        fields.extra[DAMAGE_FIELD],
        float(findings["open_damage"]),
    )
    return surface if len(surface.triangles) else None


__all__ = ("DAMAGE_FIELD", "STRENGTH_FIELD", "break_part", "crack_surface")
