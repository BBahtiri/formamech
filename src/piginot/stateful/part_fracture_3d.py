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
from typing import Any

import numpy as np
from numpy.typing import NDArray

from piginot.fem.backend_3d import (
    DirichletBC3D,
    TractionBC3D,
    face_node_indices_3d,
)
from piginot.geometry.level_surface_3d import LevelSurface, level_surface
from piginot.geometry.mesh3d import CanonicalMesh3D
from piginot.geometry.refinement_3d import carry_over
from piginot.stateful.crack_growth_3d import (
    CrackGrowthConfig,
    CrackPath3D,
)
from piginot.stateful.crack_mesh_3d import (
    ELEMENTS_TO_LENGTH,
    CrackSetup,
    FlatCrack,
    OwnNumbers,
    choose_length,
    corner_mesh,
    cross_section_mm2,
    fine_ahead,
    fine_where_it_starts,
    opening_density,
    section_to_break_mm2,
    whole_part,
)
from piginot.stateful.crack_models import BrittleMaterial, CrackLaw, CrackModel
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


@dataclass(frozen=True, slots=True, eq=False)
class _Shot:
    """The part at one point of the path, on the mesh it had there."""

    id: str
    label: str
    point_index: int
    displacement_mm: FloatArray
    von_mises_mpa: FloatArray
    damage: FloatArray
    strength_used: FloatArray | None


@dataclass(slots=True, eq=False)
class _Record:
    """What is written down along the path."""

    path: CrackPath3D
    #: Tensile strength that the use of it is counted against.
    strength_mpa: float | None
    points: list[HistoryPoint] = field(default_factory=list)
    #: Of all nodes that came in, in their order.
    parents: list[IntArray] = field(default_factory=list)
    #: Largest energy density that opens a crack, so far.
    seen_mpa: FloatArray = field(default_factory=lambda: np.zeros(0))
    von_mises_mpa: FloatArray = field(default_factory=lambda: np.zeros(0))

    def refined(self, parents: IntArray) -> None:
        self.parents.append(parents)
        if len(self.seen_mpa):
            self.seen_mpa = carry_over(self.seen_mpa, parents)

    def add(self) -> None:
        """Write down the last solved point of the path."""
        path, body = self.path, self.path.body
        point = path.points[-1]
        factor = point.load_factor
        u = factor * path.displacement
        strain = body.strain(u)
        stress = body.law.stress(strain, body.stiffness_left(path.damage))
        mean = np.trace(stress, axis1=1, axis2=2) / 3.0
        rest = stress - mean[:, None, None] * np.eye(3)
        of_elements = np.sqrt(1.5 * np.sum(rest**2, axis=(1, 2)))
        volumes = body.at_nodes(body.volumes)
        self.von_mises_mpa = body.at_nodes(of_elements * body.volumes) / volumes
        opens = body.elastic_energy(u, path.damage)[1] / volumes
        self.seen_mpa = (
            np.maximum(self.seen_mpa, opens) if len(self.seen_mpa) else opens
        )
        self.points.append(
            HistoryPoint(
                time_s=0.0,
                load_factor=factor,
                tool_travel_mm=0.0,
                load_displacement_mm=point.displacement_mm,
                max_displacement_mm=float(
                    np.max(np.linalg.norm(u.reshape(-1, 3), axis=1))
                ),
                tool_force_n=0.0,
                contact_area_mm2=0.0,
                peak_contact_pressure_mpa=0.0,
                peak_von_mises_mpa=float(np.max(of_elements)),
                peak_state={
                    "damage": point.largest_damage,
                    "crack_area_mm2": point.crack_area_mm2,
                },
                applied_work_n_mm=point.work_n_mm,
                stored_energy_n_mm=point.elastic_energy_n_mm,
                dissipated_energy_n_mm=point.crack_energy_n_mm,
                kinetic_energy_n_mm=0.0,
                min_det_f=float(1.0 + np.min(np.trace(strain, axis1=1, axis2=2))),
                newton_iterations=point.turns,
            )
        )

    def shot(self, id_: str, label: str) -> _Shot:
        path = self.path
        used = None
        if self.strength_mpa is not None:
            # The even bar reaches its strength at this energy density.
            at_strength = 0.5 * self.strength_mpa**2 / path.body.law.youngs_modulus_mpa
            used = np.minimum(np.sqrt(self.seen_mpa / at_strength), 1.0)
        return _Shot(
            id_,
            label,
            len(self.points),
            path.points[-1].load_factor * path.displacement.reshape(-1, 3),
            self.von_mises_mpa,
            path.damage,
            used,
        )

    def on_final_mesh(self, values: FloatArray, first: int) -> FloatArray:
        """A field of a mesh on the path on the last one. ``first``: nodes of the first."""
        if not self.parents:
            return values
        return carry_over(values, np.concatenate(self.parents)[len(values) - first :])


def _at_rest() -> HistoryPoint:
    return HistoryPoint(
        *(0.0,) * 9,
        peak_state={"damage": 0.0, "crack_area_mm2": 0.0},
        applied_work_n_mm=0.0,
        stored_energy_n_mm=0.0,
        dissipated_energy_n_mm=0.0,
        kinetic_energy_n_mm=0.0,
        min_det_f=1.0,
        newton_iterations=0,
    )


def _faces_at(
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


def _section(
    mesh: CanonicalMesh3D,
    material: BrittleMaterial,
    supports: Sequence[DirichletBC3D],
    loads: Sequence[TractionBC3D],
    intact_faces: Sequence[str],
    crack: FlatCrack | None,
    max_nodes: int,
) -> float:
    """Area (mm^2) that a crack has to go through."""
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
    setup = CrackSetup(law, supports, loads, intact_faces, max_nodes // 3)
    linear = fine_where_it_starts(mesh, setup, None).mesh
    body = setup.body(linear)
    nodes, cells = body.nodes, body.cells
    density = opening_density(body, whole_part(body)[0])
    size = volume ** (1.0 / 3.0)
    hot: list[FloatArray] = []
    for node in np.argsort(-density):
        if density[node] < 0.4 * density.max() or len(hot) == 4:
            break
        if all(np.linalg.norm(nodes[node] - other) > 0.25 * size for other in hot):
            hot.append(nodes[node])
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


def break_part(
    mesh: CanonicalMesh3D,
    material: BrittleMaterial,
    *,
    dirichlet_bcs: Sequence[DirichletBC3D],
    traction_bcs: Sequence[TractionBC3D],
    crack: FlatCrack | None = None,
    intact_faces: Sequence[str] = (),
    length_scale_mm: float | None = None,
    max_nodes: int = 12_000,
    config: CrackGrowthConfig | None = None,
) -> PartHistory:
    """Raise the loads of a part until it breaks, and follow the crack.

    ``crack``: one that the part has already. ``intact_faces``: no crack comes near these,
    such as a clamped edge where the model has more stress than the real part.
    ``length_scale_mm``: over which the crack is smeared. Default: small beside the part,
    as far as ``max_nodes`` allows. The mesh starts within that number and may grow to
    twice as many nodes on the way.
    """
    t0 = time.perf_counter()
    cfg = CrackGrowthConfig() if config is None else config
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
    followed = material
    if length_scale_mm is None:
        area = _section(
            mesh, material, dirichlet_bcs, traction_bcs, intact_faces, crack, max_nodes
        )
        chosen = choose_length(material, area, max_nodes, crack)
        length_scale_mm, followed = chosen.length_scale_mm, chosen.material
        warnings.extend(chosen.warnings)
    law = followed.law(length_scale_mm)
    setup = CrackSetup(law, dirichlet_bcs, traction_bcs, intact_faces, max_nodes)
    start = fine_where_it_starts(mesh, setup, crack)
    body = setup.body(start.mesh)
    cracked = None if crack is None else crack.cracked(body.nodes, body.cells)
    if cracked is not None and not np.any(cracked):
        raise ValueError("the crack given does not cut the part")
    if start.elastic_share < 0.9:
        warnings.append(
            f"The mesh is coarse away from the crack: the part moves by "
            f"{start.elastic_share:.0%} of what it should before it cracks. Movements "
            "come out too small, and where a part is held in more than one way, so may "
            "the share of the load that the cracked place takes. Allow more nodes."
        )
    path = CrackPath3D(body, cfg, cracked=cracked)
    record = _Record(path, material.tensile_strength_mpa)
    shots, begins = _follow(record, setup)

    result = LoadHistory3DResult(
        mesh_id=start.mesh.metadata.get("refined_from") or start.mesh.mesh_id,
        model_id=f"phase-field-{law.model.value}",
        total_load_n=body.unit_load_n,
        points=(_at_rest(), *record.points),
        energy_balance_error_rel=path.report().energy_balance_error_rel or 0.0,
        convergence=path.report(),
        wall_time_s=time.perf_counter() - t0,
    )
    numbers = OwnNumbers(mesh, start.number, path.body.mesh)
    first = len(start.mesh.nodes)

    def fields(shot: _Shot) -> PartFields:
        def on_part(values: FloatArray) -> FloatArray:
            return numbers.of(record.on_final_mesh(values, first))

        extra = {DAMAGE_FIELD: on_part(shot.damage)}
        if shot.strength_used is not None:
            extra[STRENGTH_FIELD] = on_part(shot.strength_used)
        return PartFields(
            shot.point_index,
            on_part(shot.displacement_mm),
            on_part(shot.von_mises_mpa),
            extra,
        )

    states = tuple(PartState(shot.id, shot.label, fields(shot)) for shot in shots)
    findings = _findings(path, law, begins)
    # A face that can slide along itself, such as a plane of symmetry, stresses no edge.
    held = {
        tag for bc in dirichlet_bcs if len(bc.components) > 1 for tag in bc.face_tags
    }
    at_support = sorted(held & set(findings["crack_starts_at_faces"]))
    if at_support:
        warnings.append(
            f"The crack starts at {' and '.join(at_support)}, where the part is held. A "
            "support in the model does not give way at all, so the stress at its edge is "
            "higher than in the real part, and it breaks too early there. To see where "
            "it breaks otherwise, keep that face intact."
        )
    if path.ended_early is not None:
        share = path.points[-1].load_n / findings["highest_load_n"]
        warnings.append(
            f"The crack was followed until the part carried {share:.0%} of its highest "
            f"load, and no further: {path.ended_early}. The breaking load is known, the "
            "rest of the way of the crack is not."
        )
    return PartHistory(
        result=result,
        mesh=numbers.mesh,
        states=states,
        findings=findings,
        warnings=tuple(warnings),
    )


@dataclass(frozen=True, slots=True)
class _Begins:
    """Where a crack began."""

    at_mm: tuple[float, float, float] | None = None
    faces: tuple[str, ...] = ()


def _follow(record: _Record, setup: CrackSetup) -> tuple[list[_Shot], _Begins]:
    """Take the path to its end, and keep the states worth looking at."""
    path = record.path
    begins = _Begins()
    peak: _Shot | None = None
    halfway: _Shot | None = None
    goal = path.config.follow_until
    while not path.finished:
        fine, parents = fine_ahead(path, setup)
        if parents is not None:
            record.refined(parents)
        if not fine:
            path.stop_here(
                "the crack reached a place where the mesh is too coarse for it, and "
                f"{2 * setup.max_nodes} nodes were not enough to make it finer"
            )
            break
        if not path.advance():
            break
        record.add()
        grown = path.damage - path.damage_at_start
        if begins.at_mm is None and float(np.max(grown)) >= 0.5 * (
            path.body.law.open_damage
        ):
            at = path.body.nodes[int(np.argmax(grown))]
            begins = _Begins(
                (float(at[0]), float(at[1]), float(at[2])),
                _faces_at(path.body.mesh, at, 1.5 * setup.longest_edge_mm),
            )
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


def _findings(path: CrackPath3D, law: CrackLaw, begins: _Begins) -> dict[str, Any]:
    """The answers, by the names a program looks for."""
    points = path.points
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
        "open_damage": law.open_damage,
        "element_size_at_crack_mm": law.length_scale_mm / ELEMENTS_TO_LENGTH,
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
