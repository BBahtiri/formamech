"""5-Primitive Bi-Directional Sensitivity MCP Oracle Profile (W1.2).

Exposes FormaMech's composable Physics Oracle primitives designed for direct
invocation by AI CAD agents (``build123d-mcp``, ``freecad-mcp``, Claude Code,
Cursor, Codex):

1. ``verify_cad_physics`` — Certified 3D structural check + Tier 1.25 CRE + signed Credibility Passport.
2. ``compute_brep_sensitivities`` — Face-anchored normal shape sensitivities & ranked CAD edit directives.
3. ``discover_material_from_test`` — Reality-closed ASME V&V 10 calibration under strict holdout firewall.
4. ``export_qualified_twin`` — Parity-verified WebGPU / FMI 3.0 / OCI export gated by qualification checks.
5. ``audit_credibility_passport`` — RFC 8785 & ASME V&V 40 verification + interactive HTML/Markdown rendering.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import TYPE_CHECKING, Any, Final

from piginot.contracts import CanonicalQuantity, MaterialSpec, Unit

if TYPE_CHECKING:
    from piginot.geometry.mesh3d import CanonicalMesh3D
    from piginot.mcp_server import FormaMechMcpServer, McpToolSpec

ORACLE_TOOL_NAMES: Final[tuple[str, ...]] = (
    "verify_cad_physics",
    "compute_brep_sensitivities",
    "discover_material_from_test",
    "export_qualified_twin",
    "audit_credibility_passport",
)


def _neo_hookean_spec(youngs_modulus_mpa: float, poisson_ratio: float) -> MaterialSpec:
    e_val = float(youngs_modulus_mpa)
    nu_val = float(poisson_ratio)
    if 1.0 <= e_val <= 10_000.0:
        return MaterialSpec(
            name="neo-hookean-oracle",
            model="compressible_neo_hookean",
            properties={
                "elastic_modulus": CanonicalQuantity(e_val, Unit.MPA),
                "poisson_ratio": CanonicalQuantity(nu_val, Unit.ONE),
            },
        )
    # Soft elastomers (E < 1 MPa) and structural metals (E > 10 GPa) use exact
    # decoupled Neo-Hookean via the registered Yeoh formula (c20 = c30 = 0).
    mu = e_val / (2.0 * (1.0 + nu_val))
    bulk = e_val / (3.0 * (1.0 - 2.0 * nu_val))
    return MaterialSpec(
        name="neo-hookean-metal-oracle",
        model="yeoh",
        properties={
            "c10": CanonicalQuantity(0.5 * mu, Unit.MPA),
            "c20": CanonicalQuantity(0.0, Unit.MPA),
            "c30": CanonicalQuantity(0.0, Unit.MPA),
            "bulk_modulus": CanonicalQuantity(bulk, Unit.MPA),
        },
    )


def _load_or_build_mesh_3d(
    server: FormaMechMcpServer, args: Mapping[str, Any]
) -> tuple[CanonicalMesh3D, str, dict[str, list[str]]]:
    """Load a 3D STEP/project inside workspace or synthesize a parametric 3D brick mesh."""
    from piginot.cad.importing_3d import classify_faces_by_bbox, import_cad_3d
    from piginot.geometry.mesh3d import CellType3D, make_brick_tet4_mesh

    step_arg = args.get("step_path")
    if step_arg:
        step_path = server.resolve_path(str(step_arg))
        mesh_size = float(args.get("mesh_size_mm", 5.0))
        el_kind = CellType3D(str(args.get("element_type", "tet4")))
        imported = import_cad_3d(
            step_path,
            mesh_size_mm=mesh_size,
            element_type=el_kind,
            poisson_ratio=float(args.get("poisson_ratio", 0.30)),
        )
        return imported.mesh, str(step_path), classify_faces_by_bbox(imported)

    dims = args.get("brick_dims_mm")
    if isinstance(dims, Mapping):
        lx = float(dims.get("lx", 24.0))
        ly = float(dims.get("ly", 10.0))
        lz = float(dims.get("lz", 8.0))
    else:
        lx, ly, lz = 24.0, 10.0, 8.0
    nx = int(args.get("nx", 4))
    ny = int(args.get("ny", 2))
    nz = int(args.get("nz", 2))
    mesh = make_brick_tet4_mesh(lx=lx, ly=ly, lz=lz, nx=nx, ny=ny, nz=nz)
    groups = {
        "x_min": ["x_min"],
        "x_max": ["x_max"],
        "y_min": ["y_min"],
        "y_max": ["y_max"],
        "z_min": ["z_min"],
        "z_max": ["z_max"],
    }
    return mesh, f"parametric-brick({lx}x{ly}x{lz}mm)", groups


def _build_bcs_from_args(
    groups: Mapping[str, list[str]],
    args: Mapping[str, Any],
) -> tuple[tuple[Any, ...], tuple[Any, ...]]:
    from piginot.fem.backend_3d import DirichletBC3D, TractionBC3D

    clamp_group = str(args.get("clamp_face_group", "x_min"))
    load_group = str(args.get("load_face_group", "x_max"))
    clamp_tags = tuple(groups.get(clamp_group, [clamp_group]))
    load_tags = tuple(groups.get(load_group, [load_group]))

    raw_loads = args.get("loads")
    loads: Mapping[str, Any] = raw_loads if isinstance(raw_loads, Mapping) else {}
    dirichlet = [
        DirichletBC3D(
            name="clamp",
            face_tags=clamp_tags,
            components=("x", "y", "z"),
            values_mm=(0.0, 0.0, 0.0),
        )
    ]
    tractions: list[TractionBC3D] = []
    if "traction_mpa" in loads and isinstance(loads["traction_mpa"], (list, tuple)):
        tvec = loads["traction_mpa"]
        tractions.append(
            TractionBC3D(
                name="load_traction",
                face_tags=load_tags,
                traction_mpa=(float(tvec[0]), float(tvec[1]), float(tvec[2])),
            )
        )
    else:
        ux = float(loads.get("ux_mm", 0.0))
        uy = float(loads.get("uy_mm", -0.25 if ux == 0.0 else 0.0))
        uz = float(loads.get("uz_mm", 0.0))
        dirichlet.append(
            DirichletBC3D(
                name="prescribed_load",
                face_tags=load_tags,
                components=("x", "y", "z"),
                values_mm=(ux, uy, uz),
            )
        )
    return tuple(dirichlet), tuple(tractions)


def build_oracle_tool_specs(server: FormaMechMcpServer) -> tuple[McpToolSpec, ...]:
    """Construct the 5 composable Sensitivity MCP Oracle tool specs bound to ``server``."""
    from piginot.mcp_server import McpToolSpec, ResourceLimitError

    def _tool_verify_cad_physics(args: Mapping[str, Any]) -> dict[str, Any]:
        from piginot.certify.hypercircle_3d_bridge import certify_3d_elasticity_cre
        from piginot.certify.passport import (
            ContextOfUseSpec,
            CredibilityPassport,
            DecisionConsequence,
            ModelInfluence,
        )
        from piginot.certify.receipt import VerificationTier
        from piginot.fem.backend_3d import FemRequest3D, TorchFemBackend3D
        from piginot.harness.circuit_breaker import audit_mesh_3d_pathology
        from piginot.mcp.brep_sensitivity import (
            _face_normals_and_nodes,
            _locate_hotspot_face,
        )
        from piginot.validation.contracts import ExperimentalValidationTier

        e_mpa = float(args.get("youngs_modulus_mpa", 110_000.0))
        nu = float(args.get("poisson_ratio", 0.30))
        allowable_vm = float(args.get("allowable_von_mises_mpa", 350.0))
        risk_tier = str(args.get("risk_tier", "MEDIUM")).upper()
        mesh, source_label, groups = _load_or_build_mesh_3d(server, args)

        dofs = len(mesh.nodes) * 3
        if dofs > server.max_dof_limit:
            raise ResourceLimitError(
                f"3D CAD mesh requires {dofs} DOFs, exceeding max_dof_limit={server.max_dof_limit}"
            )
        # CloakFEM pre-assembly mesh pathology audit
        audit_mesh_3d_pathology(mesh.nodes, mesh.cells)

        dirichlet_bcs, traction_bcs = _build_bcs_from_args(groups, args)
        mat = _neo_hookean_spec(e_mpa, nu)
        req = FemRequest3D(
            request_id="mcp-verify-cad-physics",
            mesh=mesh,
            material=mat,
            dirichlet_bcs=dirichlet_bcs,
            traction_bcs=traction_bcs,
            load_steps=int(args.get("load_steps", 2)),
            solver_tolerance=max(1.0e-9, 1.0e-12 * max(e_mpa, 1.0)),
        )
        res = TorchFemBackend3D().solve(req)
        face_map = _face_normals_and_nodes(mesh)
        hotspot_tag, hotspot_node, hotspot_xyz = _locate_hotspot_face(
            mesh, res.nodal_von_mises_mpa, face_map
        )
        cre = certify_3d_elasticity_cre(
            mesh,
            res.nodal_displacement,
            youngs_modulus_mpa=e_mpa,
            poisson_ratio=nu,
            qoi_name="total_strain_energy",
            qoi_unit="mJ",
        )
        safety_factor = (
            allowable_vm / max(float(res.peak_von_mises_mpa), 1.0e-12)
            if math.isfinite(res.peak_von_mises_mpa)
            else 0.0
        )
        structural_pass = (
            res.converged
            and res.min_det_f > 0.0
            and float(res.peak_von_mises_mpa) <= allowable_vm
        )
        influence = (
            ModelInfluence.HIGH if risk_tier == "HIGH" else ModelInfluence.MEDIUM
        )
        consequence = (
            DecisionConsequence.HIGH
            if risk_tier == "HIGH"
            else DecisionConsequence.MEDIUM
        )
        passport = CredibilityPassport(
            passport_id=f"oracle-{mesh.mesh_id[:12]}",
            artifact_name=source_label,
            artifact_version="2.0.0",
            context_of_use=ContextOfUseSpec(
                intended_use="Autonomous CAD-agent nonlinear structural physics verification.",
                question_of_interest=f"Does peak von Mises stress stay <= {allowable_vm} MPa without element inversion?",
                operational_envelope=f"3D solid {source_label}; E={e_mpa} MPa, nu={nu}.",
                model_influence=influence,
                decision_consequence=consequence,
            ),
            numerical_claim_level="NOT_VERIFIED",
            verification_tier=VerificationTier.HYPERCIRCLE_CERTIFIED
            if cre.bound.passed_tolerance
            else VerificationTier.DISCRETE_FEM_VERIFIED,
            experimental_validation_tier=ExperimentalValidationTier.UNVALIDATED,
            limitations=(
                "Discrete FEM + Tier 1.25 CRE check only; does not establish physical experimental validation.",
            ),
            provenance_digests={
                "mesh_id": mesh.mesh_id,
                "fem_result_hash": res.result_hash,
            },
            deterministic_cre=cre.to_cre_evidence(),
        )
        return {
            "structural_pass": structural_pass,
            "converged": res.converged,
            "dof_count": dofs,
            "peak_von_mises_mpa": float(res.peak_von_mises_mpa),
            "allowable_von_mises_mpa": allowable_vm,
            "safety_factor": float(safety_factor),
            "max_displacement_mm": float(res.max_displacement_mm),
            "total_strain_energy_mj": float(res.total_strain_energy_n_mm),
            "min_det_f": float(res.min_det_f),
            "hotspot_face_tag": hotspot_tag,
            "hotspot_node_index": hotspot_node,
            "hotspot_xyz_mm": list(hotspot_xyz),
            "cre_bound": cre.bound.document(),
            "credibility_passport": passport.document(),
            "passport_sha256": passport.passport_sha256,
        }

    def _tool_compute_brep_sensitivities(args: Mapping[str, Any]) -> dict[str, Any]:
        from piginot.harness.circuit_breaker import audit_mesh_3d_pathology
        from piginot.mcp.brep_sensitivity import compute_3d_face_sensitivities

        e_mpa = float(args.get("youngs_modulus_mpa", 110_000.0))
        nu = float(args.get("poisson_ratio", 0.30))
        objective = str(args.get("objective", "peak_von_mises"))
        density = float(args.get("density_g_per_cm3", 4.43))
        mesh, _, groups = _load_or_build_mesh_3d(server, args)
        dofs = len(mesh.nodes) * 3
        if dofs > server.max_dof_limit:
            raise ResourceLimitError(
                f"3D CAD mesh requires {dofs} DOFs, exceeding max_dof_limit={server.max_dof_limit}"
            )
        audit_mesh_3d_pathology(mesh.nodes, mesh.cells)
        dirichlet_bcs, traction_bcs = _build_bcs_from_args(groups, args)
        raw_faces = args.get("candidate_faces")
        candidate_faces = (
            [str(f) for f in raw_faces]
            if isinstance(raw_faces, list) and raw_faces
            else None
        )
        report = compute_3d_face_sensitivities(
            mesh,
            material=_neo_hookean_spec(e_mpa, nu),
            dirichlet_bcs=dirichlet_bcs,
            traction_bcs=traction_bcs,
            objective=objective,
            density_g_per_cm3=density,
            candidate_face_tags=candidate_faces,
            load_steps=int(args.get("load_steps", 2)),
        )
        return {**report.document(), "receipt_sha256": report.receipt_sha256}

    def _tool_discover_material_from_test(args: Mapping[str, Any]) -> dict[str, Any]:
        # Delegates directly to the sandboxed ASME V&V 10 coupon validation handler
        return server._tool_run_experimental_validation(
            {
                "dataset_path": str(args["dataset_path"]),
                **(
                    {"u_num_mpa": float(args["u_num_mpa"])}
                    if args.get("u_num_mpa") is not None
                    else {}
                ),
            }
        )

    def _tool_export_qualified_twin(args: Mapping[str, Any]) -> dict[str, Any]:
        from piginot.bundle.compat import verify_any_bundle
        from piginot.bundle.fmb_v2 import export_fmb_oci_layout

        bpath = server.resolve_path(str(args["bundle_path"]))
        out_path = server.resolve_path(str(args["output_path"]))
        target = str(args.get("target", "fmb_oci"))
        summary, _ = verify_any_bundle(bpath)

        if target == "fmb_oci":
            idx_doc = export_fmb_oci_layout(bpath, out_path)
            return {
                "exported": True,
                "target": target,
                "output_path": str(out_path),
                "source_manifest_sha256": summary.manifest_sha256,
                "oci_index": idx_doc,
            }
        if target == "fmi3":
            from piginot.export.fmu_export import export_bundle_to_fmu

            fmu_res = export_bundle_to_fmu(bpath, out_path)
            return {"exported": True, "target": target, **fmu_res.document()}
        if target == "webgpu":
            from piginot.export.webgpu_export import export_fmb_for_webgpu

            web_res = export_fmb_for_webgpu(bpath, out_path)
            return {"exported": True, "target": target, **web_res}
        raise ValueError(
            f"unsupported export target {target!r}; expected 'webgpu', 'fmi3', or 'fmb_oci'"
        )

    def _tool_audit_credibility_passport(args: Mapping[str, Any]) -> dict[str, Any]:
        from piginot.certify.passport import (
            load_passport_from_path,
            render_passport_html,
            render_passport_markdown,
            verify_credibility_passport_document,
        )

        target_path = server.resolve_path(str(args["target_path"]))
        doc = load_passport_from_path(target_path)
        ok, errors = verify_credibility_passport_document(doc)
        rendered: dict[str, str] = {}
        if args.get("render_html_path"):
            hpath = server.resolve_path(str(args["render_html_path"]))
            hpath.parent.mkdir(parents=True, exist_ok=True)
            hpath.write_text(render_passport_html(doc), encoding="utf-8")
            rendered["html_path"] = str(hpath)
        if args.get("render_markdown_path"):
            mpath = server.resolve_path(str(args["render_markdown_path"]))
            mpath.parent.mkdir(parents=True, exist_ok=True)
            mpath.write_text(render_passport_markdown(doc), encoding="utf-8")
            rendered["markdown_path"] = str(mpath)
        return {
            "verified": ok,
            "errors": list(errors),
            "passport_id": doc.get("passport_id"),
            "artifact_name": doc.get("artifact_name"),
            "passport_sha256": doc.get("passport_sha256"),
            "epistemic_posture": doc.get("epistemic_posture"),
            "context_of_use": doc.get("context_of_use"),
            **rendered,
        }

    return (
        McpToolSpec(
            name="verify_cad_physics",
            description=(
                "Verify a 3D STEP/parametric CAD solid under loads via CloakFEM-guarded "
                "nonlinear 3D FEM + Tier 1.25 Prager-Synge CRE, returning hotspot face ID "
                "and a signed JSON-LD Credibility Passport."
            ),
            input_schema={
                "type": "object",
                "properties": {
                    "step_path": {"type": "string"},
                    "brick_dims_mm": {"type": "object"},
                    "nx": {"type": "integer", "minimum": 1, "maximum": 32},
                    "ny": {"type": "integer", "minimum": 1, "maximum": 32},
                    "nz": {"type": "integer", "minimum": 1, "maximum": 32},
                    "mesh_size_mm": {"type": "number", "minimum": 0.1},
                    "element_type": {"type": "string", "enum": ["tet4", "tet10"]},
                    "clamp_face_group": {"type": "string"},
                    "load_face_group": {"type": "string"},
                    "loads": {"type": "object"},
                    "youngs_modulus_mpa": {"type": "number", "minimum": 1.0e-3},
                    "poisson_ratio": {
                        "type": "number",
                        "minimum": 0.0,
                        "maximum": 0.49,
                    },
                    "allowable_von_mises_mpa": {"type": "number", "minimum": 1.0e-3},
                    "risk_tier": {"type": "string", "enum": ["LOW", "MEDIUM", "HIGH"]},
                    "load_steps": {"type": "integer", "minimum": 1, "maximum": 12},
                },
                "additionalProperties": False,
            },
            handler=_tool_verify_cad_physics,
        ),
        McpToolSpec(
            name="compute_brep_sensitivities",
            description=(
                "Compute face-anchored 3D normal shape sensitivities (d(peak_vm)/dn, "
                "d(compliance)/dn, d(mass)/dn) and ranked quantitative CAD edit directives."
            ),
            input_schema={
                "type": "object",
                "properties": {
                    "step_path": {"type": "string"},
                    "brick_dims_mm": {"type": "object"},
                    "nx": {"type": "integer", "minimum": 1, "maximum": 32},
                    "ny": {"type": "integer", "minimum": 1, "maximum": 32},
                    "nz": {"type": "integer", "minimum": 1, "maximum": 32},
                    "mesh_size_mm": {"type": "number", "minimum": 0.1},
                    "element_type": {"type": "string", "enum": ["tet4", "tet10"]},
                    "clamp_face_group": {"type": "string"},
                    "load_face_group": {"type": "string"},
                    "loads": {"type": "object"},
                    "objective": {
                        "type": "string",
                        "enum": ["peak_von_mises", "compliance"],
                    },
                    "youngs_modulus_mpa": {"type": "number", "minimum": 1.0e-3},
                    "poisson_ratio": {
                        "type": "number",
                        "minimum": 0.0,
                        "maximum": 0.49,
                    },
                    "density_g_per_cm3": {"type": "number", "minimum": 0.01},
                    "candidate_faces": {"type": "array"},
                    "load_steps": {"type": "integer", "minimum": 1, "maximum": 12},
                },
                "additionalProperties": False,
            },
            handler=_tool_compute_brep_sensitivities,
        ),
        McpToolSpec(
            name="discover_material_from_test",
            description=(
                "Calibrate and validate a constitutive material model from physical coupon "
                "test data under ASME V&V 10 calibration/holdout separation."
            ),
            input_schema={
                "type": "object",
                "required": ["dataset_path"],
                "properties": {
                    "dataset_path": {"type": "string"},
                    "u_num_mpa": {"type": "number", "minimum": 0.0},
                },
                "additionalProperties": False,
            },
            handler=_tool_discover_material_from_test,
        ),
        McpToolSpec(
            name="export_qualified_twin",
            description=(
                "Compile a verified FormaMech bundle into a parity-checked WebGPU, "
                "FMI 3.0, or OCI Image Layout deployment artifact."
            ),
            input_schema={
                "type": "object",
                "required": ["bundle_path", "output_path", "target"],
                "properties": {
                    "bundle_path": {"type": "string"},
                    "output_path": {"type": "string"},
                    "target": {
                        "type": "string",
                        "enum": ["webgpu", "fmi3", "fmb_oci"],
                    },
                },
                "additionalProperties": False,
            },
            handler=_tool_export_qualified_twin,
        ),
        McpToolSpec(
            name="audit_credibility_passport",
            description=(
                "Verify RFC 8785 digest, ASME V&V 40 risk tier, and ASME V&V 10 orthogonality "
                "of a Credibility Passport or .fmb bundle and optionally render HTML/Markdown."
            ),
            input_schema={
                "type": "object",
                "required": ["target_path"],
                "properties": {
                    "target_path": {"type": "string"},
                    "render_html_path": {"type": "string"},
                    "render_markdown_path": {"type": "string"},
                },
                "additionalProperties": False,
            },
            handler=_tool_audit_credibility_passport,
        ),
    )


__all__ = ("ORACLE_TOOL_NAMES", "build_oracle_tool_specs")
