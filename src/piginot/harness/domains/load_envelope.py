"""Convex load-combination hunter and permanent failure-regression replay capabilities.

``certify.hunt_worst_load_3d`` screens a convex load polytope with one linear
stiffness factorization (exact 3x3 Cauchy stress-tensor superposition), verifies
governing vertices with direct nonlinear 3D FEM, builds a 2D operating envelope when
there are two basis loads, emits candidate edit hints, and optionally saves verified
failures into ``certification_3d/failure_regression_cases.json``.

``certify.replay_regression_loads_3d`` replays every saved failure load case against
the current mesh, brief, and material via direct nonlinear 3D FEM.
"""

from __future__ import annotations

import os
import tempfile
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

from piginot.certify.failure_regression import (
    FAILURE_REGRESSION_FILENAME,
    REGRESSION_REPLAY_FILENAME,
    FaceForceEntry,
    FailureRegressionError,
    FailureRegressionSuite,
    load_failure_regression_suite,
    replay_regression_suite,
    save_failure_regression_suite,
)
from piginot.certify.load_envelope import (
    DEFAULT_ENVELOPE_RAYS,
    ENVELOPE_SCOPE,
    LOAD_ENVELOPE_FILENAME,
    MAX_BASIS_LOADS,
    MAX_POLYGON_VERTICES,
    LoadBasisCase,
    LoadEnvelopeError,
    LoadPolygon,
    axial_lateral_basis_and_polygon,
    hunt_worst_load_3d,
    regression_cases_from_hunt,
)
from piginot.certify.requirement_contract import load_case_digest
from piginot.contracts.canonical import canonical_json_bytes
from piginot.harness.artifacts import ArtifactKind
from piginot.harness.contracts import CapabilityDomain, CapabilitySpec, CostClass
from piginot.harness.domains.part_brief import (
    CORNER_RADIUS,
    PEAK_CHECK,
    _workspace,
    finer_mesh_of,
    requirement_in,
)
from piginot.harness.domains.part_learning import taught_solver
from piginot.harness.registry import CapabilityRegistry
from piginot.harness.session import HarnessContext

if TYPE_CHECKING:
    from piginot.certify.part_check import PeakCheckMode

_FACE_FORCE_SCHEMA: dict[str, Any] = {
    "type": "object",
    "required": ["face", "force_n"],
    "properties": {
        "face": {"type": "string"},
        "force_n": {
            "type": "array",
            "items": {"type": "number"},
            "minItems": 3,
            "maxItems": 3,
        },
    },
    "additionalProperties": False,
}

_BASIS_LOAD_SCHEMA: dict[str, Any] = {
    "type": "object",
    "required": ["name", "face_forces"],
    "properties": {
        "name": {"type": "string"},
        "face_forces": {
            "type": "array",
            "items": _FACE_FORCE_SCHEMA,
            "minItems": 1,
        },
    },
    "additionalProperties": False,
}


def _write_json_atomic(path: Path, payload: Mapping[str, Any]) -> Path:
    """Atomically write canonical UTF-8 JSON (rejecting NaN/Infinity)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    raw = canonical_json_bytes(payload) + b"\n"
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb",
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as handle:
            tmp_path = Path(handle.name)
            handle.write(raw)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, path)
    except BaseException:
        if tmp_path is not None and tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise
    return path


def _parse_basis_and_polygon(
    mesh: Any,
    brief: Any,
    args: Mapping[str, Any],
) -> tuple[tuple[LoadBasisCase, ...], LoadPolygon]:
    raw_basis = args.get("basis_loads")
    raw_vertices = args.get("polygon_vertices")
    if raw_basis is not None:
        if raw_vertices is None:
            raise LoadEnvelopeError(
                "polygon_vertices is required when basis_loads is provided"
            )
        if not isinstance(raw_basis, Sequence) or isinstance(raw_basis, (str, bytes)):
            raise LoadEnvelopeError("basis_loads must be an array")
        if not isinstance(raw_vertices, Sequence) or isinstance(
            raw_vertices, (str, bytes)
        ):
            raise LoadEnvelopeError("polygon_vertices must be an array")
        basis_cases: list[LoadBasisCase] = []
        for item in raw_basis:
            if not isinstance(item, Mapping):
                raise LoadEnvelopeError("each basis_loads entry must be an object")
            raw_forces = item.get("face_forces")
            if not isinstance(raw_forces, Sequence) or isinstance(
                raw_forces, (str, bytes)
            ):
                raise LoadEnvelopeError("basis_loads[].face_forces must be an array")
            entries: list[FaceForceEntry] = []
            for ff in raw_forces:
                if not isinstance(ff, Mapping):
                    raise LoadEnvelopeError("each face_forces entry must be an object")
                vec = ff.get("force_n")
                if (
                    not isinstance(vec, Sequence)
                    or isinstance(vec, (str, bytes))
                    or len(vec) != 3
                ):
                    raise LoadEnvelopeError(
                        "face_forces[].force_n must be a 3-number array [fx, fy, fz]"
                    )
                entries.append(
                    FaceForceEntry(
                        face=str(ff["face"]),
                        force_n=(float(vec[0]), float(vec[1]), float(vec[2])),
                    )
                )
            basis_cases.append(
                LoadBasisCase(name=str(item["name"]), face_forces_n=tuple(entries))
            )
        verts: list[tuple[float, ...]] = []
        for row in raw_vertices:
            if not isinstance(row, Sequence) or isinstance(row, (str, bytes)):
                raise LoadEnvelopeError(
                    "polygon_vertices entries must be number arrays"
                )
            verts.append(tuple(float(c) for c in row))
        polygon = LoadPolygon(
            basis_names=tuple(b.name for b in basis_cases),
            vertices=tuple(verts),
        )
        return tuple(basis_cases), polygon

    raw_range = args.get("axial_range", [0.0, 1.15])
    if (
        not isinstance(raw_range, Sequence)
        or isinstance(raw_range, (str, bytes))
        or len(raw_range) != 2
    ):
        raise LoadEnvelopeError("axial_range must be a 2-number array [min, max]")
    axial_range = (float(raw_range[0]), float(raw_range[1]))
    lateral_share = float(args.get("lateral_share", 0.30))
    custom_verts: list[list[float]] | None = None
    if raw_vertices is not None:
        if not isinstance(raw_vertices, Sequence) or isinstance(
            raw_vertices, (str, bytes)
        ):
            raise LoadEnvelopeError("polygon_vertices must be an array")
        custom_verts = [[float(c) for c in row] for row in raw_vertices]
    return axial_lateral_basis_and_polygon(
        mesh,
        brief,
        axial_range=axial_range,
        lateral_share=lateral_share,
        polygon_vertices=custom_verts,
    )


def _hunt_fem_solve_estimate(_ctx: HarnessContext, args: Mapping[str, Any]) -> int:
    n_ver = int(args.get("max_verified_vertices", 2))
    peak = str(args.get("peak_check", "auto"))
    return 1 + n_ver * (3 if peak == "auto" else 1) + 4


def _replay_fem_solve_estimate(ctx: HarnessContext, args: Mapping[str, Any]) -> int:
    peak = str(args.get("peak_check", "auto"))
    multiplier = 3 if peak == "auto" else 1
    ws = _workspace(ctx, args)
    suite_path = ws.root / FAILURE_REGRESSION_FILENAME
    count = 1
    if suite_path.is_file():
        ctx.record_input(suite_path, ArtifactKind.FAILURE_REGRESSION_SUITE)
        try:
            loaded = load_failure_regression_suite(suite_path)
        except (FailureRegressionError, ValueError, OSError):
            count = 1
        else:
            count = len(loaded.cases) if loaded is not None else 1
    return count * multiplier


def _solver_arg(args: Mapping[str, Any]) -> dict[str, str]:
    use_taught = bool(args.get("use_taught_solver", True))
    return {"trained_start": "auto" if use_taught else "off"}


def _hunt(ctx: HarnessContext, args: Mapping[str, Any]) -> dict[str, Any]:
    from piginot.ui.workbench_3d.brief_3d import (
        BriefError,
        brief_in_sync,
        load_design_brief,
    )

    ws = _workspace(ctx, args)
    mesh = ws.load_mesh()
    if mesh is None:
        raise FileNotFoundError(
            "no 3D mesh in this workspace; call cad.import_3d or "
            "cad.generate_sample_3d first"
        )
    loaded = load_design_brief(ws)
    if loaded is None:
        raise FileNotFoundError(
            "no design brief for the imported part; call cad.set_design_brief_3d "
            "to state the clamped faces, the loads and the material"
        )
    brief, brief_doc = loaded
    if not brief_in_sync(ws, brief_doc):
        raise BriefError(
            "the supports and loads of this part were changed after the brief was "
            "saved, so the brief no longer describes what would be solved; call "
            "cad.set_design_brief_3d again"
        )
    ctx.check_dofs(len(mesh.nodes) * 3)
    ctx.check_mesh_3d(mesh)
    dirichlet_bcs, _ = ws.boundary_conditions()
    requirement = requirement_in(ctx, args, brief)
    brief_sha = str(brief_doc["brief_sha256"])
    ctx.record_resolved_argument("brief_sha256", brief_sha)

    pinned_faces = sorted(
        f.face_tag for f in brief.faces if f.role == "loaded" and f.pin
    )
    if pinned_faces:
        raise LoadEnvelopeError(
            "unilateral pin load(s) are not linearly superposable and cannot be "
            f"screened with load envelopes: {', '.join(pinned_faces)}"
        )

    save_failures = bool(args.get("save_failures_as_regression", True))
    replace_suite = bool(args.get("replace_regression_suite", False))
    suite_path = ws.root / FAILURE_REGRESSION_FILENAME
    existing_suite: FailureRegressionSuite | None = None
    if save_failures and not replace_suite and suite_path.is_file():
        ctx.record_input(suite_path, ArtifactKind.FAILURE_REGRESSION_SUITE)
        existing_suite = load_failure_regression_suite(suite_path)
        if existing_suite is not None and existing_suite.geometry_id != mesh.mesh_id:
            raise FailureRegressionError(
                f"existing failure regression suite geometry_id "
                f"({existing_suite.geometry_id!r}) does not match current mesh_id "
                f"({mesh.mesh_id!r}); pass replace_regression_suite=True to replace "
                "it, or re-import cleanly"
            )

    basis_cases, polygon = _parse_basis_and_polygon(mesh, brief, args)
    peak_check = cast("PeakCheckMode", str(args.get("peak_check", "auto")))
    raw_disp_limit = args.get("max_displacement_mm")
    disp_limit = None if raw_disp_limit is None else float(raw_disp_limit)

    report = hunt_worst_load_3d(
        mesh,
        dirichlet_bcs=dirichlet_bcs,
        basis_cases=basis_cases,
        polygon=polygon,
        youngs_modulus_mpa=brief.material.youngs_modulus_mpa,
        poisson_ratio=brief.material.poisson_ratio,
        density_g_per_cm3=brief.material.density_g_per_cm3,
        requirement=requirement,
        brief_sha256=brief_sha,
        load_case_sha256=load_case_digest(brief_doc),
        max_displacement_mm_limit=disp_limit,
        max_verified_vertices=int(args.get("max_verified_vertices", 2)),
        peak_check=peak_check,
        load_steps=int(args.get("load_steps", 2)),
        envelope_rays=int(args.get("envelope_rays", DEFAULT_ENVELOPE_RAYS)),
        charge=ctx.consume_fem_solves,
        backend=taught_solver(ctx, ws, _solver_arg(args)),
        finer=finer_mesh_of(ctx, ws, mesh) if peak_check == "auto" else None,
        max_nodes=ctx.max_dofs // 3,
        deadline=ctx.stop_at,
    )

    envelope_path = ws.root / LOAD_ENVELOPE_FILENAME
    new_cases = regression_cases_from_hunt(report)
    saved = bool(save_failures and new_cases)
    updated: FailureRegressionSuite | None = None
    if saved:
        if existing_suite is not None and not replace_suite:
            updated = existing_suite.with_merged_cases(
                new_cases, brief_sha256=brief_sha
            )
        else:
            updated = FailureRegressionSuite(
                geometry_id=mesh.mesh_id,
                cases=new_cases,
                last_brief_sha256=brief_sha,
            )
    with ctx.writing_results():
        _write_json_atomic(envelope_path, report.document())
        ctx.record_artifact(envelope_path)
        if updated is not None:
            save_failure_regression_suite(suite_path, updated)
            ctx.record_artifact(suite_path)
        ctx.set_receipt(report.receipt_sha256)

    suite_case_count = (
        len(updated.cases)
        if updated is not None
        else (len(existing_suite.cases) if existing_suite is not None else 0)
    )
    return {
        **report.document(),
        "workspace_dir": ctx.relative_path(ws.root),
        "report_path": ctx.relative_path(envelope_path),
        "regression_suite_path": ctx.relative_path(suite_path) if saved else None,
        "regression_cases_saved": len(new_cases) if saved else 0,
        "regression_suite_case_count": suite_case_count,
    }


def _replay(ctx: HarnessContext, args: Mapping[str, Any]) -> dict[str, Any]:
    from piginot.ui.workbench_3d.brief_3d import (
        BriefError,
        brief_in_sync,
        load_design_brief,
    )

    ws = _workspace(ctx, args)
    mesh = ws.load_mesh()
    if mesh is None:
        raise FileNotFoundError(
            "no 3D mesh in this workspace; call cad.import_3d or "
            "cad.generate_sample_3d first"
        )
    loaded = load_design_brief(ws)
    if loaded is None:
        raise FileNotFoundError(
            "no design brief for the imported part; call cad.set_design_brief_3d "
            "to state the clamped faces, the loads and the material"
        )
    brief, brief_doc = loaded
    if not brief_in_sync(ws, brief_doc):
        raise BriefError(
            "the supports and loads of this part were changed after the brief was "
            "saved, so the brief no longer describes what would be solved; call "
            "cad.set_design_brief_3d again"
        )
    ctx.check_dofs(len(mesh.nodes) * 3)
    ctx.check_mesh_3d(mesh)
    dirichlet_bcs, _ = ws.boundary_conditions()
    requirement = requirement_in(ctx, args, brief)
    brief_sha = str(brief_doc["brief_sha256"])
    ctx.record_resolved_argument("brief_sha256", brief_sha)

    suite_path = ws.root / FAILURE_REGRESSION_FILENAME
    if suite_path.is_file():
        ctx.record_input(suite_path, ArtifactKind.FAILURE_REGRESSION_SUITE)
    suite = load_failure_regression_suite(suite_path)
    if suite is None:
        raise FileNotFoundError(
            "no saved failure regression cases; call certify.hunt_worst_load_3d first"
        )

    pinned_tags = {f.face_tag for f in brief.faces if f.role == "loaded" and f.pin}
    suite_tags = {entry.face for case in suite.cases for entry in case.face_forces}
    pinned_used = sorted(pinned_tags & suite_tags)
    if pinned_used:
        raise FailureRegressionError(
            "unilateral pin load(s) are not modeled by uniform face tractions and "
            f"cannot be replayed: {', '.join(pinned_used)}"
        )

    peak_check = cast("PeakCheckMode", str(args.get("peak_check", "auto")))
    report = replay_regression_suite(
        suite,
        mesh=mesh,
        dirichlet_bcs=dirichlet_bcs,
        youngs_modulus_mpa=brief.material.youngs_modulus_mpa,
        poisson_ratio=brief.material.poisson_ratio,
        density_g_per_cm3=brief.material.density_g_per_cm3,
        requirement=requirement,
        current_brief_sha256=brief_sha,
        peak_check=peak_check,
        load_steps=int(args.get("load_steps", 2)),
        charge=ctx.consume_fem_solves,
        backend=taught_solver(ctx, ws, _solver_arg(args)),
        finer=finer_mesh_of(ctx, ws, mesh) if peak_check == "auto" else None,
        max_nodes=ctx.max_dofs // 3,
        deadline=ctx.stop_at,
    )

    replay_path = ws.root / REGRESSION_REPLAY_FILENAME
    with ctx.writing_results():
        _write_json_atomic(replay_path, report.document())
        ctx.record_artifact(replay_path)
        ctx.set_receipt(report.receipt_sha256)

    return {
        **report.document(),
        "workspace_dir": ctx.relative_path(ws.root),
        "report_path": ctx.relative_path(replay_path),
    }


def register_capabilities(reg: CapabilityRegistry) -> None:
    """Register load-envelope hunting and failure-regression replay capabilities."""
    reg.register(
        CapabilitySpec(
            name="certify.hunt_worst_load_3d",
            domain=CapabilityDomain.GOVERNANCE,
            summary=(
                "Hunt worst-case load combinations over a convex polytope and build "
                "a 2D operating envelope."
            ),
            description=(
                "Screens every vertex of a convex load polytope using a single linear "
                "stiffness factorization and exact 3x3 Cauchy stress-tensor "
                "superposition, then verifies governing vertices with direct nonlinear "
                "3D FEM (and optional finer-mesh peak checks). Builds a 2D operating "
                "envelope clipped with Sutherland-Hodgman when there are two basis "
                "loads, emits candidate edit hints, and can persist verified failures "
                "to certification_3d/failure_regression_cases.json. Refuses to "
                "overwrite a tampered or mismatched regression suite unless "
                "replace_regression_suite=True."
            ),
            input_schema={
                "type": "object",
                "properties": {
                    "workspace_dir": {"type": "string"},
                    "polygon_vertices": {
                        "type": "array",
                        "items": {"type": "array", "items": {"type": "number"}},
                        "minItems": 2,
                        "maxItems": MAX_POLYGON_VERTICES,
                    },
                    "basis_loads": {
                        "type": "array",
                        "items": _BASIS_LOAD_SCHEMA,
                        "minItems": 2,
                        "maxItems": MAX_BASIS_LOADS,
                    },
                    "axial_range": {
                        "type": "array",
                        "items": {"type": "number"},
                        "minItems": 2,
                        "maxItems": 2,
                        "default": [0.0, 1.15],
                    },
                    "lateral_share": {
                        "type": "number",
                        "exclusiveMinimum": 0.0,
                        "default": 0.30,
                    },
                    "max_displacement_mm": {
                        "type": "number",
                        "exclusiveMinimum": 0.0,
                    },
                    "max_verified_vertices": {
                        "type": "integer",
                        "minimum": 1,
                        "maximum": 8,
                        "default": 2,
                    },
                    "peak_check": PEAK_CHECK,
                    "load_steps": {
                        "type": "integer",
                        "minimum": 1,
                        "maximum": 10,
                        "default": 2,
                    },
                    "envelope_rays": {
                        "type": "integer",
                        "minimum": 8,
                        "maximum": 360,
                        "default": DEFAULT_ENVELOPE_RAYS,
                    },
                    "save_failures_as_regression": {
                        "type": "boolean",
                        "default": True,
                    },
                    "replace_regression_suite": {
                        "type": "boolean",
                        "default": False,
                    },
                    "corner_radius_mm": CORNER_RADIUS,
                    "safety_factor_target": {
                        "type": "number",
                        "minimum": 1.0,
                        "maximum": 20.0,
                    },
                    "allowable_von_mises_mpa": {
                        "type": "number",
                        "exclusiveMinimum": 0.0,
                    },
                    "use_taught_solver": {
                        "type": "boolean",
                        "default": True,
                    },
                },
                "additionalProperties": False,
            },
            cost_class=CostClass.SOLVER_ORACLE,
            default_fem_solves=7,
            fem_solve_estimate=_hunt_fem_solve_estimate,
            tags=("certify", "3d", "envelope", "worst-case", "regression", "loads"),
            epistemic_scope=ENVELOPE_SCOPE,
        ),
        _hunt,
    )

    reg.register(
        CapabilitySpec(
            name="certify.replay_regression_loads_3d",
            domain=CapabilityDomain.GOVERNANCE,
            summary=(
                "Replay every saved failure load case in the workspace via direct "
                "nonlinear 3D FEM."
            ),
            description=(
                "Loads and SHA-256 verifies certification_3d/failure_regression_cases.json "
                "and replays each saved load case on the current mesh, material, and "
                "requirement using direct nonlinear 3D FEM. Writes a signed report to "
                "certification_3d/regression_replay.json and records whether the brief "
                "changed since discovery (for example after a material upgrade)."
            ),
            input_schema={
                "type": "object",
                "properties": {
                    "workspace_dir": {"type": "string"},
                    "peak_check": PEAK_CHECK,
                    "load_steps": {
                        "type": "integer",
                        "minimum": 1,
                        "maximum": 10,
                        "default": 2,
                    },
                    "corner_radius_mm": CORNER_RADIUS,
                    "safety_factor_target": {
                        "type": "number",
                        "minimum": 1.0,
                        "maximum": 20.0,
                    },
                    "allowable_von_mises_mpa": {
                        "type": "number",
                        "exclusiveMinimum": 0.0,
                    },
                    "use_taught_solver": {
                        "type": "boolean",
                        "default": True,
                    },
                },
                "additionalProperties": False,
            },
            cost_class=CostClass.SOLVER_ORACLE,
            default_fem_solves=3,
            fem_solve_estimate=_replay_fem_solve_estimate,
            tags=("certify", "3d", "regression", "replay", "loads"),
            epistemic_scope=(
                "Direct nonlinear 3D FEM replay of saved failure load cases on the "
                "current mesh and brief. Numerical verification only; not physical "
                "experimental validation and not a regulatory certificate."
            ),
        ),
        _replay,
    )


__all__ = ("register_capabilities",)
