"""Mesh-size sensitivity of a parametric 3D surrogate bundle (discretization check).

Qualification of a ``formamech.parametric-3d-bundle-v1`` bundle compares the
surrogate with exact FEM on a mesh generated from the bundle's own spec, so the
reference mesh size is fixed by the bundle (``mesh_size_mm``). That leaves two
questions open: is that reference mesh itself converged, and does the surrogate
give consistent answers when the same CAD is meshed differently?

:func:`check_parametric_3d_discretization` answers both on a few held-out
designs. Each design is remeshed from CAD at several mesh sizes (independent
remeshes, not nested midpoint refinements), solved with exact FEM and served by
the surrogate on every mesh, and the fields are compared at physical points that
lie inside every mesh. It reports

* the surrogate error against the FEM solution of the same mesh,
* the surrogate error against the finest FEM solution,
* how far the FEM solution itself moves between meshes (the reference floor),
* how far the surrogate moves between meshes,
* whether the surrogate was refused on any mesh.

Scope: agreement across the tested mesh sizes. Remeshing a curved CAD part
changes both the discretization and the polygonal approximation of the curved
edges, and the two are not separated here. Measured changes between meshes are
not continuum error bounds, and nothing here is experimental validation.
"""

from __future__ import annotations

import enum
import hashlib
import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Any, Final

import numpy as np
import torch
from numpy.typing import NDArray
from scipy.spatial import cKDTree  # type: ignore[import-untyped]

from piginot.cad.parametric_3d import (
    ParametricInstance3D,
    ParametricTopology3DError,
    TopologyStabilityGuard3D,
    sample_parametric_cad_3d_doe,
)
from piginot.contracts import canonical_json_bytes
from piginot.fem.backend_3d import FemResult3D, Solver3D, TorchFemBackend3D
from piginot.geometry.mesh3d import CanonicalMesh3D
from piginot.lifting.adf_3d import build_adf_lifting_from_mesh_faces
from piginot.operators.geometry_3d import build_gale_surface_3d_tensors
from piginot.training.parametric_3d_engine import (
    Parametric3DBundle,
    _build_fem_request,
    _norm_param_vector,
    predict_parametric_3d,
)

PARAMETRIC_3D_DISCRETIZATION_SCHEMA: Final = (
    "formamech.parametric-3d-discretization-check-v1"
)

DISCRETIZATION_SCOPE: Final = (
    "Agreement of the surrogate and of the exact FEM model across the tested mesh "
    "sizes of the held-out designs. Remeshing changes the discretization and the "
    "polygonal approximation of curved edges together. Measured changes between "
    "meshes are not continuum error bounds, and this is not experimental validation."
)

FloatArray = NDArray[np.float64]

_QOI_NAMES: Final = (
    "max_displacement_mm",
    "quadrature_peak_von_mises_mpa",
    "compliance_n_mm",
)
_MIN_COMMON_PROBES: Final = 10
_LOCATE_TOLERANCE: Final = 1.0e-9
_LOCATE_CANDIDATES: Final = 24


class DiscretizationVerdict(enum.StrEnum):
    """Outcome of the check, from most to least severe."""

    INCOMPLETE = "INCOMPLETE"
    MESH_SENSITIVE = "MESH_SENSITIVE"
    REFERENCE_NOT_CONVERGED = "REFERENCE_NOT_CONVERGED"
    MESH_STABLE = "MESH_STABLE"


@dataclass(frozen=True, slots=True)
class DiscretizationCheckConfig:
    """Declared protocol and limits. The limits are chosen by the caller, not derived."""

    holdout_count: int = 2
    seed_offset: int = 101
    mesh_scales: tuple[float, ...] = (0.7, 1.0, 1.5)
    probe_count: int = 200
    max_surrogate_error: float = 0.25
    max_surrogate_spread: float = 0.05
    max_reference_drift: float = 0.05

    def __post_init__(self) -> None:
        if (
            isinstance(self.holdout_count, bool)
            or not isinstance(self.holdout_count, int)
            or not 1 <= self.holdout_count <= 8
        ):
            raise ValueError("holdout_count must be an integer in 1..8")
        if (
            isinstance(self.seed_offset, bool)
            or not isinstance(self.seed_offset, int)
            or self.seed_offset < 0
        ):
            raise ValueError("seed_offset must be a nonnegative integer")
        scales = tuple(float(s) for s in self.mesh_scales)
        if not 2 <= len(scales) <= 5:
            raise ValueError("mesh_scales must hold 2 to 5 values")
        if any(not math.isfinite(s) or not 0.4 <= s <= 2.5 for s in scales):
            raise ValueError("every mesh scale must be finite and within 0.4..2.5")
        if len({round(s, 9) for s in scales}) != len(scales):
            raise ValueError("mesh_scales must be distinct")
        if 1.0 not in scales:
            scales = (*scales, 1.0)
        if min(scales) >= 1.0:
            raise ValueError(
                "mesh_scales needs at least one scale below 1.0 (a finer mesh than "
                "the bundle's own), otherwise the reference cannot be assessed"
            )
        object.__setattr__(self, "mesh_scales", tuple(sorted(scales, reverse=True)))
        if (
            isinstance(self.probe_count, bool)
            or not isinstance(self.probe_count, int)
            or not 20 <= self.probe_count <= 2000
        ):
            raise ValueError("probe_count must be an integer in 20..2000")
        for label in (
            "max_surrogate_error",
            "max_surrogate_spread",
            "max_reference_drift",
        ):
            value = getattr(self, label)
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(float(value))
                or float(value) <= 0.0
            ):
                raise ValueError(f"{label} must be finite and positive")
            object.__setattr__(self, label, float(value))

    def document(self) -> dict[str, Any]:
        return {
            "holdout_count": self.holdout_count,
            "seed_offset": self.seed_offset,
            "mesh_scales": list(self.mesh_scales),
            "probe_count": self.probe_count,
            "max_surrogate_error": self.max_surrogate_error,
            "max_surrogate_spread": self.max_surrogate_spread,
            "max_reference_drift": self.max_reference_drift,
        }


@dataclass(frozen=True, slots=True)
class Parametric3DDiscretizationReport:
    """Hashed result of one discretization check, bound to a bundle by content hash."""

    bundle_hash: str
    spec_mesh_size_mm: float
    config: DiscretizationCheckConfig
    designs: tuple[Mapping[str, Any], ...]
    summary: Mapping[str, Any]
    verdict: DiscretizationVerdict
    findings: tuple[str, ...]
    # Which solver produced the reference solutions (the same record qualification
    # carries), so "agrees with FEM" names the program it was measured against.
    reference_solver: Mapping[str, Any] | None = None

    @property
    def passed(self) -> bool:
        return self.verdict is DiscretizationVerdict.MESH_STABLE

    def document(self) -> dict[str, Any]:
        doc: dict[str, Any] = {
            "schema": PARAMETRIC_3D_DISCRETIZATION_SCHEMA,
            "bundle_hash": self.bundle_hash,
            "spec_mesh_size_mm": float(self.spec_mesh_size_mm),
            "config": self.config.document(),
            "designs": [dict(d) for d in self.designs],
            "summary": dict(self.summary),
            "verdict": self.verdict.value,
            "passed": self.passed,
            "findings": list(self.findings),
            "claim_effect": (
                "none: this report adds evidence and never raises or lowers the "
                "claim level granted by qualification"
            ),
            "scope": DISCRETIZATION_SCOPE,
        }
        if self.reference_solver is not None:
            doc["reference_solver"] = dict(self.reference_solver)
        return doc

    @property
    def report_hash(self) -> str:
        return hashlib.sha256(canonical_json_bytes(self.document())).hexdigest()


# --------------------------------------------------------------------------- #
# Point location and interpolation on a tetrahedral mesh
# --------------------------------------------------------------------------- #


class TetMeshInterpolator:
    """Locate points in a ``TET4``/``TET10`` mesh and interpolate nodal fields.

    Points are located with the straight-edge tetrahedra spanned by the four
    corner nodes. ``TET10`` fields are interpolated with the quadratic shape
    functions in the node order ``(v0, v1, v2, v3, e01, e12, e20, e03, e13, e23)``.
    """

    def __init__(self, mesh: CanonicalMesh3D) -> None:
        nodes = np.asarray(mesh.nodes, dtype=np.float64)
        cells = np.asarray(mesh.cells, dtype=np.int64)
        if cells.shape[1] not in (4, 10):
            raise ValueError("only TET4 and TET10 meshes can be interpolated")
        self._cells = cells
        self._quadratic = cells.shape[1] == 10
        corners = nodes[cells[:, :4]]
        self._origin = corners[:, 0, :]
        edges = np.stack(
            (
                corners[:, 1] - corners[:, 0],
                corners[:, 2] - corners[:, 0],
                corners[:, 3] - corners[:, 0],
            ),
            axis=2,
        )
        self._inverse = np.linalg.inv(edges)
        self._tree = cKDTree(corners.mean(axis=1))
        self.node_count = nodes.shape[0]

    def _barycentric(
        self, point: FloatArray, cell_ids: NDArray[np.int64]
    ) -> FloatArray:
        rel = point[None, :] - self._origin[cell_ids]
        lam = np.einsum("cij,cj->ci", self._inverse[cell_ids], rel)
        return np.concatenate((1.0 - lam.sum(axis=1, keepdims=True), lam), axis=1)

    def locate(self, points: FloatArray) -> tuple[NDArray[np.int64], FloatArray]:
        """Containing cell and barycentric coordinates per point; ``-1`` when outside."""
        pts = np.asarray(points, dtype=np.float64).reshape(-1, 3)
        found = np.full(pts.shape[0], -1, dtype=np.int64)
        bary = np.zeros((pts.shape[0], 4), dtype=np.float64)
        k = min(_LOCATE_CANDIDATES, self._cells.shape[0])
        _, nearest = self._tree.query(pts, k=k)
        nearest = np.asarray(nearest, dtype=np.int64).reshape(pts.shape[0], -1)
        all_cells = np.arange(self._cells.shape[0], dtype=np.int64)
        for i, point in enumerate(pts):
            for candidates in (nearest[i], all_cells):
                lam = self._barycentric(point, candidates)
                inside = np.flatnonzero(lam.min(axis=1) >= -_LOCATE_TOLERANCE)
                if inside.size:
                    best = inside[np.argmax(lam[inside].min(axis=1))]
                    found[i] = candidates[best]
                    bary[i] = lam[best]
                    break
        return found, bary

    def interpolate(
        self,
        nodal: FloatArray,
        cell_ids: NDArray[np.int64],
        bary: FloatArray,
    ) -> FloatArray:
        """Interpolate a nodal field ``(N, ...)`` at located points."""
        values = np.asarray(nodal, dtype=np.float64)
        if values.shape[0] != self.node_count:
            raise ValueError("nodal field length must match the mesh node count")
        cells = self._cells[cell_ids]
        if not self._quadratic:
            weights: FloatArray = bary
        else:
            l0, l1, l2, l3 = bary[:, 0], bary[:, 1], bary[:, 2], bary[:, 3]
            weights = np.stack(
                (
                    l0 * (2.0 * l0 - 1.0),
                    l1 * (2.0 * l1 - 1.0),
                    l2 * (2.0 * l2 - 1.0),
                    l3 * (2.0 * l3 - 1.0),
                    4.0 * l0 * l1,
                    4.0 * l1 * l2,
                    4.0 * l2 * l0,
                    4.0 * l0 * l3,
                    4.0 * l1 * l3,
                    4.0 * l2 * l3,
                ),
                axis=1,
            )
        gathered = values[cells]
        return np.asarray(
            np.einsum("pk,pk...->p...", weights, gathered), dtype=np.float64
        )


# --------------------------------------------------------------------------- #
# Surrogate evaluation at arbitrary points
# --------------------------------------------------------------------------- #


def _surrogate_displacement_at(
    bundle: Parametric3DBundle,
    inst: ParametricInstance3D,
    points: FloatArray,
) -> FloatArray:
    """Surrogate displacement at physical points, encoded from this instance's mesh."""
    mesh = inst.imported.mesh
    dtype = next(bundle.operator.parameters()).dtype
    sc, sn, sa, sf = build_gale_surface_3d_tensors(
        mesh,
        clamped_face_tags=inst.clamped_face_tags,
        loaded_face_tags=inst.loaded_face_tags,
        dtype=dtype,
    )
    lift = build_adf_lifting_from_mesh_faces(
        mesh, inst.clamped_face_tags, displacement_scale_mm=1.0
    )
    p_t = torch.tensor([_norm_param_vector(bundle.spec, inst.parameters)], dtype=dtype)
    q_t = torch.tensor(points, dtype=dtype).unsqueeze(0)
    scale, offset = lift.scale_and_offset(q_t)
    with torch.no_grad():
        enc = bundle.operator.encode_surface(sc, sn, sa, sf)
        u = bundle.operator.displacement(
            encoding=enc,
            query_xyz=q_t,
            parameters=p_t,
            lifting_offset=offset,
            lifting_scale=scale,
        )
    return np.asarray(u[0].to(torch.float64).numpy(), dtype=np.float64)


# --------------------------------------------------------------------------- #
# Metrics and verdict
# --------------------------------------------------------------------------- #


def _finite(value: object) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    number = float(value)  # type: ignore[arg-type]
    return number if math.isfinite(number) else None


def _relative_gap(value: float | None, reference: float | None) -> float | None:
    if value is None or reference is None:
        return None
    return abs(value - reference) / max(abs(reference), 1.0e-12)


def _field_gap(a: FloatArray, b: FloatArray, reference: FloatArray) -> float:
    return float(np.linalg.norm(a - b) / max(float(np.linalg.norm(reference)), 1.0e-12))


def _worst(values: Sequence[float | None]) -> float | None:
    clean = [v for v in values if v is not None]
    return max(clean) if clean else None


@dataclass(slots=True)
class _MeshRun:
    scale: float
    inst: ParametricInstance3D
    fem: FemResult3D | None = None
    fem_error: str | None = None
    accepted: bool | None = None
    reason: str = ""
    surrogate_qoi: dict[str, float | None] | None = None
    surrogate_min_det_f: float | None = None
    interpolator: TetMeshInterpolator | None = None


def _fem_qoi(run: _MeshRun) -> dict[str, float | None]:
    if run.fem is None or not run.fem.converged:
        return dict.fromkeys(_QOI_NAMES)
    return {
        "max_displacement_mm": _finite(run.fem.max_displacement_mm),
        "quadrature_peak_von_mises_mpa": _finite(run.fem.quadrature_peak_von_mises_mpa),
        "compliance_n_mm": _finite(run.fem.external_work_n_mm),
    }


def _design_document(
    *,
    bundle: Parametric3DBundle,
    instance_id: str,
    parameters: Mapping[str, float],
    runs: Sequence[_MeshRun],
    base_h: float,
    config: DiscretizationCheckConfig,
    probes: FloatArray | None,
    probe_note: str | None,
) -> dict[str, Any]:
    """One design's per-mesh records and cross-mesh metrics (runs are coarse to fine)."""
    fem_fields: dict[float, FloatArray] = {}
    sur_fields: dict[float, FloatArray] = {}
    if probes is not None:
        for run in runs:
            assert run.interpolator is not None
            cell_ids, bary = run.interpolator.locate(probes)
            if run.fem is not None and run.fem.converged:
                fem_fields[run.scale] = run.interpolator.interpolate(
                    run.fem.nodal_displacement, cell_ids, bary
                )
            sur_fields[run.scale] = _surrogate_displacement_at(bundle, run.inst, probes)
    finest = runs[-1].scale
    reference = fem_fields.get(finest)
    fem_qoi = {run.scale: _fem_qoi(run) for run in runs}

    meshes: list[dict[str, Any]] = []
    for run in runs:
        mesh = run.inst.imported.mesh
        sur_q = run.surrogate_qoi or dict.fromkeys(_QOI_NAMES)
        field: dict[str, float | None] = {
            "surrogate_vs_same_mesh_fem": None,
            "surrogate_vs_finest_fem": None,
            "fem_vs_finest_fem": None,
        }
        if reference is not None and run.scale in sur_fields:
            if run.scale in fem_fields:
                field["surrogate_vs_same_mesh_fem"] = _field_gap(
                    sur_fields[run.scale], fem_fields[run.scale], fem_fields[run.scale]
                )
                field["fem_vs_finest_fem"] = (
                    None
                    if run.scale == finest
                    else _field_gap(fem_fields[run.scale], reference, reference)
                )
            field["surrogate_vs_finest_fem"] = _field_gap(
                sur_fields[run.scale], reference, reference
            )
        meshes.append(
            {
                "scale": float(run.scale),
                "mesh_size_mm": float(base_h * run.scale),
                "mesh_id": mesh.mesh_id,
                "node_count": len(mesh.nodes),
                "cell_count": len(mesh.cells),
                "volume_mm3": _finite(run.inst.imported.volume_mm3),
                "volume_change_vs_finest": (
                    None
                    if run.scale == finest
                    else _relative_gap(
                        _finite(run.inst.imported.volume_mm3),
                        _finite(runs[-1].inst.imported.volume_mm3),
                    )
                ),
                "fem": {
                    "converged": bool(run.fem is not None and run.fem.converged),
                    "error": run.fem_error,
                    "qoi": fem_qoi[run.scale],
                },
                "surrogate": {
                    "accepted": run.accepted,
                    "reason": run.reason,
                    "min_det_f": run.surrogate_min_det_f,
                    "qoi": sur_q,
                },
                "field_relative_l2": field,
                "qoi_surrogate_vs_same_mesh_fem": {
                    name: _relative_gap(sur_q[name], fem_qoi[run.scale][name])
                    for name in _QOI_NAMES
                },
                "qoi_fem_change_vs_finest_fem": {
                    name: (
                        None
                        if run.scale == finest
                        else _relative_gap(
                            fem_qoi[run.scale][name], fem_qoi[finest][name]
                        )
                    )
                    for name in _QOI_NAMES
                },
            }
        )

    spread: float | None = None
    if reference is not None and len(sur_fields) >= 2:
        scales = sorted(sur_fields)
        spread = max(
            _field_gap(sur_fields[a], sur_fields[b], reference)
            for i, a in enumerate(scales)
            for b in scales[i + 1 :]
        )
    spec_run = next(m for m in meshes if m["scale"] == 1.0)
    return {
        "instance_id": instance_id,
        "parameters": {k: float(v) for k, v in sorted(parameters.items())},
        "probe_count": 0 if probes is None else int(probes.shape[0]),
        "probe_note": probe_note,
        "meshes": meshes,
        "surrogate_spread": spread,
        "surrogate_error_at_spec_mesh": spec_run["field_relative_l2"][
            "surrogate_vs_same_mesh_fem"
        ],
        "reference_drift_at_spec_mesh": spec_run["field_relative_l2"][
            "fem_vs_finest_fem"
        ],
    }


def _assess(
    designs: Sequence[Mapping[str, Any]], config: DiscretizationCheckConfig
) -> tuple[DiscretizationVerdict, tuple[str, ...], dict[str, Any]]:
    """Reduce the per-design records to a verdict, the findings behind it and a summary."""
    incomplete: list[str] = []
    sensitive: list[str] = []
    not_converged: list[str] = []
    info: list[str] = []
    worst_error: list[float | None] = []
    worst_spread: list[float | None] = []
    worst_drift: list[float | None] = []
    noise_exceeds = 0
    tested: set[float] = set()
    for design in designs:
        name = str(design["instance_id"])
        if int(design["probe_count"]) < _MIN_COMMON_PROBES:
            incomplete.append(
                f"{name}: fewer than {_MIN_COMMON_PROBES} probe points lie inside every "
                f"mesh ({design['probe_note'] or 'no reason recorded'})"
            )
        for mesh in design["meshes"]:
            size = float(mesh["mesh_size_mm"])
            tested.add(round(size, 6))
            tag = f"{name} at {size:.3g} mm"
            if not mesh["fem"]["converged"]:
                incomplete.append(
                    f"{tag}: exact FEM did not converge ({mesh['fem']['error']})"
                )
            surrogate = mesh["surrogate"]
            if surrogate["accepted"] is not True:
                sensitive.append(f"{tag}: surrogate refused ({surrogate['reason']})")
            err = mesh["field_relative_l2"]["surrogate_vs_same_mesh_fem"]
            if err is not None and err > config.max_surrogate_error:
                sensitive.append(
                    f"{tag}: surrogate field error {err:.3g} exceeds "
                    f"{config.max_surrogate_error:g}"
                )
        err_spec = design["surrogate_error_at_spec_mesh"]
        drift = design["reference_drift_at_spec_mesh"]
        spread = design["surrogate_spread"]
        worst_error.append(
            _worst(
                [
                    m["field_relative_l2"]["surrogate_vs_same_mesh_fem"]
                    for m in design["meshes"]
                ]
            )
        )
        worst_spread.append(spread)
        worst_drift.append(drift)
        if spread is not None and spread > config.max_surrogate_spread:
            sensitive.append(
                f"{name}: surrogate moves {spread:.3g} between meshes, above "
                f"{config.max_surrogate_spread:g}"
            )
        if drift is not None and drift > config.max_reference_drift:
            not_converged.append(
                f"{name}: exact FEM at the bundle's mesh size differs from the finest "
                f"mesh by {drift:.3g}, above {config.max_reference_drift:g}"
            )
        if drift is not None and err_spec is not None and drift > err_spec:
            noise_exceeds += 1
            info.append(
                f"{name}: the FEM reference moves by {drift:.3g} between mesh sizes, more "
                f"than the surrogate error of {err_spec:.3g} measured against it"
            )
    summary: dict[str, Any] = {
        "design_count": len(designs),
        "tested_mesh_sizes_mm": sorted(tested),
        "worst_surrogate_error": _worst(worst_error),
        "worst_surrogate_spread": _worst(worst_spread),
        "worst_reference_drift_at_spec_mesh": _worst(worst_drift),
        "designs_where_reference_noise_exceeds_surrogate_error": noise_exceeds,
    }
    if incomplete:
        verdict = DiscretizationVerdict.INCOMPLETE
    elif sensitive:
        verdict = DiscretizationVerdict.MESH_SENSITIVE
    elif not_converged:
        verdict = DiscretizationVerdict.REFERENCE_NOT_CONVERGED
    else:
        verdict = DiscretizationVerdict.MESH_STABLE
    return verdict, tuple([*incomplete, *sensitive, *not_converged, *info]), summary


# --------------------------------------------------------------------------- #
# Entry point
# --------------------------------------------------------------------------- #


def _build_instance(
    bundle: Parametric3DBundle,
    parameters: Mapping[str, float],
    scale: float,
    instance_id: str,
) -> ParametricInstance3D:
    spec = replace(bundle.spec, mesh_size_mm=bundle.spec.mesh_size_mm * scale)
    try:
        return TopologyStabilityGuard3D(spec).build_and_verify(
            parameters, instance_id=instance_id
        )
    except ParametricTopology3DError as exc:
        raise ValueError(
            f"cannot remesh {instance_id} at {spec.mesh_size_mm:.4g} mm: {exc}"
        ) from exc


def check_parametric_3d_discretization(
    bundle: Parametric3DBundle,
    *,
    config: DiscretizationCheckConfig | None = None,
    backend: Solver3D | None = None,
    dof_guard: Callable[[int], None] | None = None,
    solve_guard: Callable[[int], None] | None = None,
) -> Parametric3DDiscretizationReport:
    """Measure a 3D bundle's mesh-size sensitivity on held-out designs.

    Spends one exact FEM solve per design and mesh scale. Every mesh is built
    first, then ``dof_guard`` is called with the DOF count of each of them and
    ``solve_guard`` once with the number of solves about to run, all before the
    first solve starts, so a caller can refuse a refinement that is too large or
    a budget that is too small (the harness passes its own checks).

    ``backend`` is the reference solver (the in-house FEM when ``None``), the same
    choice qualification takes; the report records which one it was.
    """
    from piginot.reference_solvers import in_house_reference_document

    cfg = DiscretizationCheckConfig() if config is None else config
    solver: Solver3D = TorchFemBackend3D() if backend is None else backend
    reference = (
        dict(getattr(backend, "info", None) or {})
        if backend is not None
        else in_house_reference_document()
    ) or {"id": str(getattr(backend, "backend_name", "custom"))}
    base_h = float(bundle.spec.mesh_size_mm)
    doe = sample_parametric_cad_3d_doe(
        bundle.spec, count=cfg.holdout_count, seed_offset=cfg.seed_offset
    )

    plan: list[tuple[str, Mapping[str, float], list[_MeshRun]]] = []
    for design in doe.instances:
        runs: list[_MeshRun] = []
        for index, scale in enumerate(cfg.mesh_scales):
            inst = _build_instance(
                bundle, design.parameters, scale, f"{design.instance_id}-m{index}"
            )
            if dof_guard is not None:
                dof_guard(3 * len(inst.imported.mesh.nodes))
            runs.append(_MeshRun(scale=scale, inst=inst))
        plan.append((design.instance_id, design.parameters, runs))
    if solve_guard is not None:
        solve_guard(sum(len(runs) for _, _, runs in plan))

    documents: list[dict[str, Any]] = []
    for instance_id, parameters, runs in plan:
        for run in runs:
            run.interpolator = TetMeshInterpolator(run.inst.imported.mesh)
            try:
                run.fem = solver.solve(_build_fem_request(run.inst, bundle.physics))
                if not run.fem.converged:
                    run.fem_error = str(run.fem.reason)
            except (ValueError, RuntimeError, np.linalg.LinAlgError) as exc:
                run.fem_error = f"{type(exc).__name__}: {exc}"
            rep = predict_parametric_3d(
                bundle,
                run.inst.parameters,
                mode="fast",
                instance=run.inst,
                emit_receipt=False,
            )
            run.accepted = bool(rep.accepted)
            run.reason = str(rep.reason)
            run.surrogate_min_det_f = _finite(rep.min_det_f)
            run.surrogate_qoi = {
                "max_displacement_mm": _finite(rep.max_displacement_mm),
                "quadrature_peak_von_mises_mpa": _finite(
                    rep.quadrature_peak_von_mises_mpa
                ),
                "compliance_n_mm": _finite(rep.compliance_n_mm),
            }
        probes, note = _common_probes(runs, cfg.probe_count)
        documents.append(
            _design_document(
                bundle=bundle,
                instance_id=instance_id,
                parameters=parameters,
                runs=runs,
                base_h=base_h,
                config=cfg,
                probes=probes,
                probe_note=note,
            )
        )
    verdict, findings, summary = _assess(documents, cfg)
    return Parametric3DDiscretizationReport(
        bundle_hash=bundle.bundle_hash,
        spec_mesh_size_mm=base_h,
        config=cfg,
        designs=tuple(documents),
        summary=summary,
        verdict=verdict,
        findings=findings,
        reference_solver=reference,
    )


def _common_probes(
    runs: Sequence[_MeshRun], limit: int
) -> tuple[FloatArray | None, str | None]:
    """Cell centroids of the coarsest mesh that lie inside every mesh of the design."""
    coarse = runs[0].inst.imported.mesh
    nodes = np.asarray(coarse.nodes, dtype=np.float64)
    cells = np.asarray(coarse.cells, dtype=np.int64)
    candidates = nodes[cells[:, :4]].mean(axis=1)
    order = np.lexsort((candidates[:, 2], candidates[:, 1], candidates[:, 0]))
    candidates = candidates[order]
    keep = np.ones(candidates.shape[0], dtype=bool)
    for run in runs[1:]:
        assert run.interpolator is not None
        cell_ids, _ = run.interpolator.locate(candidates)
        keep &= cell_ids >= 0
    common = candidates[keep]
    if common.shape[0] == 0:
        return None, "no centroid of the coarsest mesh lies inside the other meshes"
    if common.shape[0] > limit:
        picks = np.unique(np.linspace(0, common.shape[0] - 1, limit).astype(np.int64))
        common = common[picks]
    return common, None


__all__ = (
    "DISCRETIZATION_SCOPE",
    "PARAMETRIC_3D_DISCRETIZATION_SCHEMA",
    "DiscretizationCheckConfig",
    "DiscretizationVerdict",
    "Parametric3DDiscretizationReport",
    "TetMeshInterpolator",
    "check_parametric_3d_discretization",
)
