"""Solve an optimised design again on finer meshes of the same shape.

An optimiser tunes a design against the numbers of one coarse mesh, so those are the last
numbers to trust for what it found: tetrahedra with straight sides and no midside nodes give
way far less in bending than the part would. Here the shape stays as it is, its elements are
cut where the stress changes most, and it is solved with quadratic elements until the
largest displacement and the compliance settle.

Halilovic & Heinzel (arXiv:2612.36920) re-verify every returned optimum apart from the
quadrature it was optimised on. This is the finite element counterpart. It says how far the
numbers depend on the mesh; it is not a proven bound on the error.
"""

from __future__ import annotations

import math
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, Final, Literal

import numpy as np
from numpy.typing import NDArray
from scipy.sparse import coo_matrix  # type: ignore[import-untyped]
from scipy.sparse.csgraph import connected_components  # type: ignore[import-untyped]
from scipy.spatial import cKDTree  # type: ignore[import-untyped]

from piginot.fem.backend_3d import TorchFemBackend3D
from piginot.geometry.mesh3d import CanonicalMesh3D, CellType3D, elevate_to_tet10
from piginot.geometry.refinement_3d import longest_edges, refine_tetrahedra

FloatArray = NDArray[np.float64]
BoolArray = NDArray[np.bool_]

MESH_CHECK_SCHEMA: Final = "formamech.mesh-check-v1"
#: The numbers hold when they change by less than this from one mesh to the next.
HOLDS_WITHIN: Final = 0.05
#: Finer meshes at most.
MOST_MESHES: Final = 8
#: Elements are cut that together carry this share of the estimated error (Dörfler,
#: *SIAM J. Numer. Anal.* 33, 1996).
_MARKED_SHARE: Final = 0.6
#: A suggested limit stays this far inside what the two meshes say.
_MARGIN: Final = 0.98

MeshCheckStatus = Literal["HOLDS", "EXCEEDS_LIMIT", "STILL_CHANGES", "NOT_CHECKED"]
#: What ended the check before the numbers had settled: what it may spend, the shape
#: itself, or a solve that failed. Empty where nothing did.
StoppedBy = Literal["", "budget", "shape", "solver"]


@dataclass(frozen=True, slots=True)
class MeshSolution:
    """What one solve of the design gives."""

    max_displacement_mm: float
    compliance_mj: float
    #: Displacement of every node ``(n, 3)``; only says where to refine.
    nodal_displacement: FloatArray


@dataclass(frozen=True, slots=True)
class DisplacementLimit:
    """The displacement that the design must not exceed.

    An optimiser only sees its own mesh. Where that one is too stiff, the optimiser is held
    to a lower figure there through ``argument``, and ``max_displacement_mm`` stays what is
    checked.
    """

    max_displacement_mm: float
    #: The argument that sets what the optimiser holds its own mesh to.
    argument: str
    #: What it held its own mesh to in this run.
    held_to_mm: float


@dataclass(frozen=True, slots=True)
class MeshCheckBudget:
    """What a check may spend. ``deadline`` is a :func:`time.perf_counter` value."""

    max_dofs: int = 150_000
    max_solves: int = MOST_MESHES
    deadline: float | None = None


@dataclass(frozen=True, slots=True)
class FinerMesh:
    nodes: int
    max_displacement_mm: float
    compliance_mj: float
    #: Largest relative change of the two numbers from the finer mesh before this one.
    change: float | None


@dataclass(frozen=True, slots=True)
class MeshCheck:
    status: MeshCheckStatus
    reason: str
    design_nodes: int
    design_max_displacement_mm: float
    design_compliance_mj: float
    meshes: tuple[FinerMesh, ...]
    fem_solves: int
    limit_max_displacement_mm: float | None = None
    suggested_arguments: dict[str, float] = field(default_factory=dict)
    stopped_by: StoppedBy = ""

    @property
    def holds(self) -> bool:
        return self.status == "HOLDS"

    @property
    def max_displacement_mm(self) -> float | None:
        """On the finest mesh."""
        return self.meshes[-1].max_displacement_mm if self.meshes else None

    @property
    def compliance_mj(self) -> float | None:
        """On the finest mesh."""
        return self.meshes[-1].compliance_mj if self.meshes else None

    def document(self) -> dict[str, Any]:
        return {
            "schema": MESH_CHECK_SCHEMA,
            "status": self.status,
            "reason": self.reason,
            "stopped_by": self.stopped_by,
            "holds_within": HOLDS_WITHIN,
            "design_mesh": {
                "nodes": self.design_nodes,
                "max_displacement_mm": self.design_max_displacement_mm,
                "compliance_mj": self.design_compliance_mj,
            },
            "meshes": [
                {
                    "nodes": m.nodes,
                    "max_displacement_mm": m.max_displacement_mm,
                    "compliance_mj": m.compliance_mj,
                    "change": m.change,
                }
                for m in self.meshes
            ],
            "max_displacement_mm": self.max_displacement_mm,
            "compliance_mj": self.compliance_mj,
            "limit_max_displacement_mm": self.limit_max_displacement_mm,
            "suggested_arguments": dict(self.suggested_arguments),
            "fem_solves": self.fem_solves,
        }


def solid_part_of(mesh: CanonicalMesh3D, keep: BoolArray) -> CanonicalMesh3D:
    """The kept cells of a TET4 mesh as a mesh of its own.

    A face of the new surface that was a face of the old one keeps its tags, so supports and
    loads are where they were.
    """
    if mesh.cell_type is not CellType3D.TET4:
        raise ValueError(
            f"only TET4 cells can be taken out, got {mesh.cell_type.value}"
        )
    cells = np.asarray(mesh.cells, dtype=np.int64)[np.asarray(keep, dtype=np.bool_)]
    if not len(cells):
        raise ValueError("no cell is kept")
    used = np.unique(cells)
    number = np.full(len(mesh.nodes), -1, dtype=np.int64)
    number[used] = np.arange(len(used))

    # A face that one kept cell has, and no other, is on the surface.
    faces = cells[:, ((0, 2, 1), (0, 1, 3), (1, 2, 3), (0, 3, 2))].reshape(-1, 3)
    _, first, count = np.unique(
        np.sort(faces, axis=1), axis=0, return_index=True, return_counts=True
    )
    surface = faces[np.sort(first[count == 1])]

    old = {
        tuple(sorted(int(n) for n in tri)): i
        for i, tri in enumerate(mesh.surface_triangles)
    }
    was = [old.get(tuple(sorted(int(n) for n in tri))) for tri in surface]
    tags = {
        name: tuple(i for i, o in enumerate(was) if o is not None and o in members)
        for name, members in (
            (name, set(tagged)) for name, tagged in mesh.semantic_face_tags.items()
        )
    }
    return CanonicalMesh3D(
        nodes=tuple(mesh.nodes[int(i)] for i in used),
        cells=tuple(tuple(int(v) for v in c) for c in number[cells]),
        cell_type=CellType3D.TET4,
        surface_triangles=tuple(
            (int(a), int(b), int(c)) for a, b, c in number[surface]
        ),
        semantic_face_tags=tags,
        unit=mesh.unit,
        metadata={"solid_part_of": mesh.mesh_id},
    )


def pieces_of(mesh: CanonicalMesh3D) -> int:
    """How many pieces the mesh falls into where cells hold together across faces only.

    Cells that share just an edge or a corner turn about it freely, or carry force
    through a line or a point, so no mesh gives their stiffness.
    """
    cells = np.asarray(mesh.cells, dtype=np.int64)
    faces = cells[:, ((0, 2, 1), (0, 1, 3), (1, 2, 3), (0, 3, 2))].reshape(-1, 3)
    _, face = np.unique(np.sort(faces, axis=1), axis=0, return_inverse=True)
    face = face.reshape(-1)
    order = np.argsort(face, kind="stable")
    twice = np.nonzero(face[order][1:] == face[order][:-1])[0]
    a, b = order[twice] // 4, order[twice + 1] // 4
    joined = coo_matrix((np.ones(len(a)), (a, b)), shape=(len(cells), len(cells)))
    return int(connected_components(joined, directed=False)[0])


def not_checked(
    design_mesh: CanonicalMesh3D,
    reason: str,
    *,
    design_max_displacement_mm: float,
    design_compliance_mj: float,
) -> MeshCheck:
    """The answer for a design that no finer mesh can be asked about."""
    return MeshCheck(
        status="NOT_CHECKED",
        reason=reason,
        design_nodes=len(design_mesh.nodes),
        design_max_displacement_mm=float(design_max_displacement_mm),
        design_compliance_mj=float(design_compliance_mj),
        meshes=(),
        fem_solves=0,
        stopped_by="shape",
    )


def _stress_jumps(
    mesh: CanonicalMesh3D, u: FloatArray, youngs: float, poisson: float
) -> FloatArray:
    """For each element, how far its stress is from the one averaged at its corners.

    The recovery estimator of Zienkiewicz & Zhu (1987) with small strains. It only ranks
    the elements, so it serves a large-strain solve as well.
    """
    cells, grads, weights, _ = TorchFemBackend3D()._element_geometry(mesh)
    lam = youngs * poisson / ((1.0 + poisson) * (1.0 - 2.0 * poisson))
    mu = youngs / (2.0 * (1.0 + poisson))
    slope = np.einsum("eai,eqaj->eqij", u[cells], grads, optimize=True)
    strain = 0.5 * (slope + np.swapaxes(slope, 2, 3))
    stress = 2.0 * mu * strain
    stress += lam * np.trace(strain, axis1=2, axis2=3)[..., None, None] * np.eye(3)
    volume = weights.sum(axis=1)
    mean = (stress * weights[..., None, None]).sum(axis=1) / volume[:, None, None]
    at_node = np.zeros((len(u), 3, 3))
    weight = np.zeros(len(u))
    for corner in range(4):
        np.add.at(at_node, cells[:, corner], mean * volume[:, None, None])
        np.add.at(weight, cells[:, corner], volume)
    at_node /= np.maximum(weight, 1.0e-30)[:, None, None]
    smooth = at_node[cells[:, :4]].mean(axis=1)
    return np.asarray(volume * ((smooth - mean) ** 2).sum(axis=(1, 2)), np.float64)


def _refined(
    mesh: CanonicalMesh3D, error: FloatArray, max_nodes: int
) -> CanonicalMesh3D:
    """The TET4 mesh with the elements halved that carry most of the error."""
    centres, longest = longest_edges(mesh)
    order = np.argsort(error, kind="stable")[::-1]
    share = np.cumsum(error[order])
    if share[-1] > 0.0:
        order = order[: int(np.searchsorted(share, _MARKED_SHARE * share[-1])) + 1]
    wanted = 1.01 * longest
    wanted[order] = 0.5 * longest[order]
    tree = cKDTree(centres)
    return refine_tetrahedra(
        mesh, lambda at: wanted[tree.query(at)[1]], max_nodes=max_nodes
    )


def check_on_finer_meshes(
    design_mesh: CanonicalMesh3D,
    solve: Callable[[CanonicalMesh3D], MeshSolution | None],
    *,
    design_max_displacement_mm: float,
    design_compliance_mj: float,
    youngs_modulus_mpa: float,
    poisson_ratio: float,
    limit: DisplacementLimit | None = None,
    budget: MeshCheckBudget | None = None,
) -> MeshCheck:
    """Solve the shape of a TET4 design on finer quadratic meshes until it settles.

    ``solve`` gets a TET10 mesh and must solve it with the physics and the loads that the
    design was optimised for. It returns ``None`` where its iteration does not converge
    and raises ``ValueError`` or ``RuntimeError`` where it cannot solve the mesh.
    """
    spend = budget or MeshCheckBudget()
    meshes: list[FinerMesh] = []
    solves = 0
    current = design_mesh
    stopped = ""
    stopped_by: StoppedBy = ""
    took = 0.0
    last_dofs = 0
    while solves < min(spend.max_solves, MOST_MESHES):
        finer = elevate_to_tet10(current)
        dofs = 3 * len(finer.nodes)
        if dofs > spend.max_dofs:
            stopped = f"a finer mesh needs {dofs} DOFs and {spend.max_dofs} are allowed"
            stopped_by = "budget"
            break
        if spend.deadline is not None and last_dofs:
            # A sparse solve grows about like this with the size of the mesh.
            expected = took * (dofs / last_dofs) ** 1.5
            if time.perf_counter() + expected > spend.deadline:
                stopped, stopped_by = "the time for one call ran out", "budget"
                break
        started = time.perf_counter()
        solves += 1
        try:
            solution = solve(finer)
        except (ValueError, RuntimeError) as exc:
            stopped, stopped_by = f"a finer mesh could not be solved: {exc}", "solver"
            break
        took, last_dofs = time.perf_counter() - started, dofs
        if solution is None:
            stopped = "the solve of a finer mesh did not converge"
            stopped_by = "solver"
            break
        u = solution.max_displacement_mm
        c = solution.compliance_mj
        change = None
        if meshes:
            before = meshes[-1]
            change = max(
                abs(u - before.max_displacement_mm) / max(abs(u), 1.0e-30),
                abs(c - before.compliance_mj) / max(abs(c), 1.0e-30),
            )
        meshes.append(FinerMesh(len(finer.nodes), u, c, change))
        if change is not None and change <= HOLDS_WITHIN:
            break
        error = _stress_jumps(
            finer, solution.nodal_displacement, youngs_modulus_mpa, poisson_ratio
        )
        cells_before = len(current.cells)
        current = _refined(current, error, max(spend.max_dofs // 3, 1))
        if len(current.cells) == cells_before:
            stopped = f"no finer mesh fits {spend.max_dofs} DOFs"
            stopped_by = "budget"
            break
    else:
        stopped = (
            f"{solves} finer meshes were allowed"
            if solves
            else "no FEM solve was left for them"
        )
        stopped_by = "budget"

    return _verdict(
        design_mesh,
        tuple(meshes),
        solves,
        stopped,
        stopped_by,
        design_max_displacement_mm,
        design_compliance_mj,
        limit,
    )


def _verdict(
    design_mesh: CanonicalMesh3D,
    meshes: tuple[FinerMesh, ...],
    solves: int,
    stopped: str,
    stopped_by: StoppedBy,
    design_max_displacement_mm: float,
    design_compliance_mj: float,
    limit: DisplacementLimit | None,
) -> MeshCheck:
    status: MeshCheckStatus
    suggested: dict[str, float] = {}
    last = meshes[-1] if meshes else None
    if (
        limit is not None
        and last is not None
        and last.max_displacement_mm > limit.max_displacement_mm * (1.0 + 1.0e-9)
    ):
        status = "EXCEEDS_LIMIT"
        reason = (
            f"on a mesh of {last.nodes} nodes the part moves "
            f"{last.max_displacement_mm:.4g} mm, over the limit of "
            f"{limit.max_displacement_mm:.4g} mm; the optimiser's mesh said "
            f"{design_max_displacement_mm:.4g} mm"
        )
        if design_max_displacement_mm <= limit.held_to_mm * (1.0 + 1.0e-9):
            # What the optimiser's mesh has to say for the finer one to keep the limit.
            asked = (
                _MARGIN
                * limit.max_displacement_mm
                * design_max_displacement_mm
                / last.max_displacement_mm
            )
            digits = 3 - math.floor(math.log10(asked))
            suggested = {limit.argument: math.floor(asked * 10**digits) / 10**digits}
        else:
            reason += (
                ". The optimiser found no shape that keeps "
                f"{limit.held_to_mm:.4g} mm on its own mesh either"
            )
    elif last is not None and last.change is not None and last.change <= HOLDS_WITHIN:
        status = "HOLDS"
        reason = (
            f"on a mesh of {last.nodes} nodes the part moves "
            f"{last.max_displacement_mm:.4g} mm, within {100 * last.change:.1f} % of the "
            "mesh before"
        )
    elif last is not None and last.change is not None:
        status = "STILL_CHANGES"
        reason = (
            f"the numbers still changed by {100 * last.change:.0f} % on the finest of "
            f"{len(meshes)} meshes ({last.nodes} nodes): {stopped}"
        )
    else:
        status = "NOT_CHECKED"
        solved = "one was" if meshes else "none was"
        reason = f"two finer meshes are needed and {solved} solved: {stopped}"
    return MeshCheck(
        status=status,
        reason=reason,
        design_nodes=len(design_mesh.nodes),
        design_max_displacement_mm=float(design_max_displacement_mm),
        design_compliance_mj=float(design_compliance_mj),
        meshes=meshes,
        fem_solves=solves,
        limit_max_displacement_mm=(
            None if limit is None else float(limit.max_displacement_mm)
        ),
        suggested_arguments=suggested,
        stopped_by="" if status == "HOLDS" else stopped_by,
    )


__all__ = (
    "HOLDS_WITHIN",
    "MESH_CHECK_SCHEMA",
    "MOST_MESHES",
    "DisplacementLimit",
    "FinerMesh",
    "MeshCheck",
    "MeshCheckBudget",
    "MeshCheckStatus",
    "MeshSolution",
    "check_on_finer_meshes",
    "not_checked",
    "pieces_of",
    "solid_part_of",
)
