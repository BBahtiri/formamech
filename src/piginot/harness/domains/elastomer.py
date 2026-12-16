"""Elastomer bushing workflow: parametric geometry, twin calibrated on component tests, export.

Three capabilities make one flow that runs on the same 3D workspace as every other analysis:

* ``cad.generate_bushing_3d`` meshes a member of the bushing family into the workspace, with the
  sleeves tagged and default boundary conditions (outer sleeve clamped, inner sleeve driven), so
  the 3D solvers, viewers and exports work on it unchanged;
* ``validate.calibrate_bushing_twin`` fits a component twin on part of a test matrix (the bundled
  Paderborn table or your own CSV), checks it on the runs it did not see, puts split-conformal
  bounds on it, and, on the workspace bushing, derives an FEM-checked Prony card and the
  self-heating field at an operating point;
* ``export.bushing_material`` writes that card for Abaqus and CalculiX (native keywords and a
  compiled-and-checked UMAT) and the twin as a force-element card.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any, Final

import numpy as np

from piginot.harness.contracts import CapabilityDomain, CapabilitySpec, CostClass
from piginot.harness.registry import CapabilityRegistry
from piginot.harness.session import HarnessContext

BUSHING_FILE: Final = "bushing.json"
TWIN_FILE: Final = "bushing_twin.json"
FIELDS_FILE: Final = "latest_bushing_self_heating.npz"
_STATE_KEY: Final = "last_bushing_twin"

_GEOMETRY_PROPS: Final[dict[str, Any]] = {
    "inner_radius_mm": {
        "type": "number",
        "minimum": 1.0,
        "maximum": 200.0,
        "default": 15.0,
    },
    "outer_radius_mm": {
        "type": "number",
        "minimum": 2.0,
        "maximum": 400.0,
        "default": 23.0,
    },
    "length_mm": {"type": "number", "minimum": 2.0, "maximum": 500.0, "default": 60.0},
    "void_half_angle_deg": {
        "title": "Void half angle",
        "type": "number",
        "minimum": 0.0,
        "maximum": 80.0,
        "default": 0.0,
    },
    "void_inner_fraction": {
        "title": "Void starts at (fraction of the wall)",
        "type": "number",
        "minimum": 0.05,
        "maximum": 0.9,
        "default": 0.3,
    },
    "void_outer_fraction": {
        "title": "Void ends at (fraction of the wall)",
        "type": "number",
        "minimum": 0.1,
        "maximum": 0.95,
        "default": 0.8,
    },
    "void_axis": {
        "title": "Voids across axis",
        "type": "string",
        "enum": ["x", "y"],
        "default": "y",
    },
    "n_radial": {
        "title": "Elements through the wall",
        "type": "integer",
        "minimum": 1,
        "maximum": 12,
        "default": 3,
    },
    "n_circumferential": {
        "title": "Elements around (multiple of 4)",
        "type": "integer",
        "minimum": 8,
        "maximum": 96,
        "default": 24,
    },
    "n_axial": {
        "title": "Elements along the length",
        "type": "integer",
        "minimum": 1,
        "maximum": 32,
        "default": 6,
    },
    "drive_mm": {
        "title": "Inner sleeve displacement",
        "type": "number",
        "minimum": -10.0,
        "maximum": 10.0,
        "default": 0.1,
    },
    "drive_axis": {
        "title": "Inner sleeve moves along",
        "type": "string",
        "enum": ["x", "y", "z"],
        "default": "x",
    },
}


def _sha(doc: Mapping[str, Any]) -> str:
    return hashlib.sha256(
        json.dumps(doc, sort_keys=True, default=str).encode()
    ).hexdigest()


def _workspace(
    ctx: HarnessContext, args: Mapping[str, Any], default: str = "study_3d"
) -> Any:
    from piginot.ui.workbench_3d.state_3d import Workbench3DWorkspace

    raw = args.get("workspace_dir", ctx.state_kv.get("last_3d_workspace", default))
    return Workbench3DWorkspace(ctx.resolve_path(str(raw)))


def generate_bushing_into(
    ctx: HarnessContext, ws: Any, args: Mapping[str, Any]
) -> dict[str, Any]:
    """Mesh a bushing into a 3D workspace and record it as the workspace geometry."""
    from piginot.geometry.bushing import (
        BushingGeometry,
        analytic_torsional_stiffness,
        free_surface_area_mm2,
        make_bushing_mesh,
        rubber_volume_mm3,
    )
    from piginot.geometry.mesh3d import CellType3D

    geom = BushingGeometry.from_mapping(args)
    resolution = {
        "n_radial": int(args.get("n_radial", 3)),
        "n_circumferential": int(args.get("n_circumferential", 24)),
        "n_axial": int(args.get("n_axial", 6)),
    }
    mesh = make_bushing_mesh(geom, cell_type=CellType3D.TET10, **resolution)
    ctx.check_dofs(len(mesh.nodes) * 3)
    drive_axis = str(args.get("drive_axis", "x"))
    drive_mm = float(args.get("drive_mm", 0.1))
    doc = {
        **geom.document(),
        "mesh": resolution,
        "cell_type": "tet10",
        "rubber_volume_mm3": rubber_volume_mm3(mesh),
        "free_surface_mm2": free_surface_area_mm2(mesh),
        "torsional_rate_per_mpa_nmm_per_rad": (
            None if geom.has_voids else analytic_torsional_stiffness(geom, 1.0)
        ),
    }
    preview = ws.import_canonical_mesh(
        mesh,
        source="bushing (parametric)",
        fixed_tags=("outer_sleeve",),
        driven={"inner_sleeve": (drive_axis, drive_mm)},
        kinds={"inner_sleeve": "bonded", "outer_sleeve": "bonded", "void": "free"},
        extra_preview={"bushing": doc},
    )
    doc["geometry_id"] = preview["geometry_id"]
    (ws.geometry_dir / BUSHING_FILE).write_text(
        json.dumps(doc, indent=2), encoding="utf-8"
    )
    for p in (ws.mesh_path, ws.preview_path, ws.geometry_dir / BUSHING_FILE):
        ctx.record_artifact(p)
    ctx.state_kv["last_3d_workspace"] = ctx.relative_path(ws.root)
    return {
        "workspace_dir": ctx.relative_path(ws.root),
        "geometry": doc,
        "geometry_id": preview["geometry_id"],
        "node_count": preview["node_count"],
        "cell_count": preview["cell_count"],
        "dof_count": int(preview["node_count"]) * 3,
        "face_tags": [fg["face_tag"] for fg in preview["face_groups"]],
        "boundary_conditions": {
            "outer_sleeve": "fixed",
            "inner_sleeve": f"{drive_mm:g} mm along {drive_axis}",
        },
    }


def _load_points(
    ctx: HarnessContext, args: Mapping[str, Any]
) -> tuple[list[Any], list[Any], list[Any], dict[str, Any]]:
    from piginot.datasets import paderborn_bushings as pb

    split = str(args.get("split", "amplitude-interleaved"))
    csv_raw = args.get("csv_path")
    if isinstance(csv_raw, str) and csv_raw.strip():
        path = ctx.resolve_path(csv_raw)
        points = pb.points_from_csv(path.read_text(encoding="utf-8"))
        specimen = args.get("specimen")
        if specimen and not any(p.specimen == str(specimen) for p in points):
            found = sorted({p.specimen for p in points})
            raise ValueError(f"{path.name} has specimens {found}, not {specimen!r}")
        if specimen and split == "specimen":
            # Calibrate on the named specimen, hold out every other one.
            points = sorted(points, key=lambda p: p.specimen != str(specimen))
        elif specimen:
            points = [p for p in points if p.specimen == str(specimen)]
        direction = args.get("direction")
        if direction:
            points = [p for p in points if p.direction == str(direction)]
        source: dict[str, Any] = {
            "source": "your tests",
            "file": ctx.relative_path(path),
        }
        return points, [], [], source
    doc = pb.load_bundled_characteristics()
    bushing = str(args.get("bushing", "bush1"))
    specs = pb.specimens(doc, bushing)
    specimen = str(args.get("specimen", specs[0]))
    if specimen not in specs:
        raise ValueError(f"{bushing} has specimens {specs}, not {specimen!r}")
    points = pb.characteristic_points(doc, bushing, [specimen])
    directions = sorted({p.direction for p in points})
    direction = str(args.get("direction", directions[0]))
    if split == "specimen":
        # Calibrate on the named specimen and hold out its siblings in the same
        # direction: does one specimen's twin carry over to the rest of the batch?
        others = [s for s in specs if s != specimen]
        points += pb.characteristic_points(doc, bushing, others)
    points = [p for p in points if p.direction == direction]
    if not points:
        raise ValueError(
            f"{bushing} {specimen} has directions {directions}, not {direction!r}"
        )
    dyn = [
        lp
        for lp in pb.loops_for(doc, bushing, specimen, quasi_static=False)
        if lp.get("direction", direction) == direction
    ]
    qs = [
        lp
        for lp in pb.loops_for(doc, bushing, specimen, quasi_static=True)
        if lp.get("direction", direction) == direction
    ]
    source = {
        "source": "Paderborn rubber-metal bushing dataset",
        "doi": pb.DATASET_DOI,
        "licence": pb.LICENSE,
        "attribution": pb.ATTRIBUTION,
        "bushing": bushing,
        "available_specimens": specs,
        "available_directions": directions,
        "displacement_gain": pb.summarize_gains(doc, bushing),
    }
    return points, dyn, qs, source


def _register(reg: CapabilityRegistry) -> None:
    def _generate(ctx: HarnessContext, args: Mapping[str, Any]) -> Mapping[str, Any]:
        ws = _workspace(ctx, args)
        return generate_bushing_into(ctx, ws, args)

    reg.register(
        CapabilitySpec(
            name="cad.generate_bushing_3d",
            domain=CapabilityDomain.CAD,
            summary="Mesh a rubber-metal bushing (sleeve radii, length, optional kidney voids) into the 3D workspace.",
            description=(
                "Builds a structured TET10 mesh of the rubber body between two rigid sleeves, with "
                "face tags inner_sleeve, outer_sleeve, end_front, end_back and void, and seeds the "
                "boundary conditions (outer sleeve fixed, inner sleeve driven). Kidney voids make "
                "the radial rates differ across and along them. Every 3D analysis then runs on it, "
                "and validate.calibrate_bushing_twin uses it for the material card and self-heating."
            ),
            input_schema={
                "type": "object",
                "properties": {"workspace_dir": {"type": "string"}, **_GEOMETRY_PROPS},
                "additionalProperties": False,
            },
            cost_class=CostClass.ZERO_SOLVE,
            tags=("cad", "3d", "elastomer", "bushing", "parametric"),
        ),
        _generate,
    )

    def _calibrate(ctx: HarnessContext, args: Mapping[str, Any]) -> Mapping[str, Any]:
        from piginot.elastomer.flagship import FlagshipOptions, run_bushing_flagship

        ws = _workspace(ctx, args)
        points, dyn, qs, source = _load_points(ctx, args)
        opts = FlagshipOptions(
            split=str(args.get("split", "amplitude-interleaved")),
            hybrid=bool(args.get("hybrid", True)),
            stiffness_target_rel=float(args.get("stiffness_target_rel", 0.05)),
            loss_factor_target_rel=float(args.get("loss_factor_target_rel", 0.10)),
            conformal_level=float(args.get("conformal_level", 0.90)),
            operating_amplitude_mm=float(args.get("operating_amplitude_mm", 0.10)),
            operating_frequency_hz=float(args.get("operating_frequency_hz", 20.0)),
            poisson_ratio=float(args.get("poisson_ratio", 0.495)),
            convection_w_per_mm2_k=float(args.get("convection_w_per_mm2_k", 1.0e-5)),
        )
        mesh = None
        geometry: dict[str, Any] | None = None
        generated = False
        if bool(args.get("with_geometry", True)):
            bushing_doc = ws.geometry_dir / BUSHING_FILE
            preview = ws.load_preview()
            current_id = None if preview is None else preview.get("geometry_id")
            recorded = (
                json.loads(bushing_doc.read_text(encoding="utf-8"))
                if bushing_doc.is_file()
                else None
            )
            if current_id is None:
                # An empty project: build the default bushing so the card has a geometry.
                generate_bushing_into(ctx, ws, {})
                generated = True
            elif recorded is None or recorded.get("geometry_id") != current_id:
                # Never replace the person's own part, and never treat it as a bushing.
                raise ValueError(
                    "the project's 3D part is not a bushing built by cad.generate_bushing_3d: "
                    "build one first (it replaces the current part), use another workspace_dir, "
                    "or set with_geometry to false to calibrate without a material card"
                )
            geometry = json.loads(bushing_doc.read_text(encoding="utf-8"))
            mesh = ws.load_mesh()
            if mesh is None:
                raise FileNotFoundError(f"no 3D mesh in workspace {ws.root}")
            ctx.check_dofs(len(mesh.nodes) * 3)
            # Unit-modulus static cases, six complex solves per card, a steady heat solve.
            ctx.consume_fem_solves(3)
        doc = run_bushing_flagship(
            points,
            options=opts,
            dynamic_loops=dyn,
            quasi_static_loops=qs,
            mesh=mesh,
            geometry=geometry,
            source=source,
        )
        geo = doc.get("geometry")
        if geo is not None:
            fields = geo.pop("fields", {})
            if fields:
                ws.results_dir.mkdir(parents=True, exist_ok=True)
                npz = ws.results_dir / FIELDS_FILE
                np.savez(
                    npz,
                    nodal_temperature_rise_k=np.asarray(
                        fields["nodal_temperature_rise_k"], dtype=np.float64
                    ),
                )
                ctx.record_artifact(npz)
                geo["fields_npz"] = ctx.relative_path(npz)
            geo["generated_default_geometry"] = generated
        ws.materials_dir.mkdir(parents=True, exist_ok=True)
        out = ws.materials_dir / TWIN_FILE
        out.write_text(json.dumps(doc, indent=2, default=float), encoding="utf-8")
        ctx.record_artifact(out)
        ctx.state_kv[_STATE_KEY] = ctx.relative_path(out)
        ctx.state_kv["last_3d_workspace"] = ctx.relative_path(ws.root)
        receipt = _sha(doc)
        ctx.set_receipt(receipt)
        return {**doc, "twin_path": ctx.relative_path(out), "result_sha256": receipt}

    reg.register(
        CapabilitySpec(
            name="validate.calibrate_bushing_twin",
            domain=CapabilityDomain.INGEST_VALIDATE,
            summary="Calibrate a bushing twin on part of a test matrix, check it on the rest, and derive an FEM-checked material card.",
            description=(
                "Fits a component model (spring, Maxwell arms, friction sliders: amplitude and "
                "frequency dependence) plus a bounded correction on part of a dynamic test matrix, "
                "from the bundled Paderborn rubber-metal bushing table (CC BY 4.0) or your own CSV "
                "(amplitude_mm, frequency_hz, dynamic_stiffness_n_per_mm, loss_angle_deg). Reports "
                "dynamic stiffness and loss factor errors on the runs it did not see against the "
                "targets, split-conformal bounds, hysteresis loops, and an operating point. On the "
                "workspace bushing it derives a Prony card checked with 3D complex-modulus FEM and "
                "the steady temperature rise. The claim is calibrated-and-held-out: no geometry-only "
                "prediction; Mullins softening, housing friction and self-heating are not in the data."
            ),
            input_schema={
                "type": "object",
                "properties": {
                    "workspace_dir": {"type": "string"},
                    "bushing": {
                        "type": "string",
                        "enum": ["bush1", "bush2", "bush3", "bush4"],
                        "default": "bush1",
                    },
                    "specimen": {
                        "title": (
                            "Specimen (empty: the first, e.g. DYN1 or DYN1_X); with the "
                            "specimen split, the one calibrated on, the others held out"
                        ),
                        "type": "string",
                    },
                    "direction": {
                        "title": "Load direction (empty: the specimen's own)",
                        "type": "string",
                    },
                    "csv_path": {
                        "title": "Your own tests (CSV), instead of the bundled table",
                        "type": "string",
                    },
                    "split": {
                        "type": "string",
                        "enum": [
                            "amplitude-interleaved",
                            "frequency-interleaved",
                            "specimen",
                        ],
                        "default": "amplitude-interleaved",
                    },
                    "hybrid": {
                        "title": "Add the bounded data correction to the physics model",
                        "type": "boolean",
                        "default": True,
                    },
                    "stiffness_target_rel": {
                        "title": "Dynamic stiffness target (relative error)",
                        "type": "number",
                        "exclusiveMinimum": 0.0,
                        "maximum": 1.0,
                        "default": 0.05,
                    },
                    "loss_factor_target_rel": {
                        "title": "Loss factor target (relative error)",
                        "type": "number",
                        "exclusiveMinimum": 0.0,
                        "maximum": 1.0,
                        "default": 0.10,
                    },
                    "conformal_level": {
                        "title": "Error bound level",
                        "type": "number",
                        "minimum": 0.5,
                        "maximum": 0.99,
                        "default": 0.9,
                    },
                    "operating_amplitude_mm": {
                        "type": "number",
                        "exclusiveMinimum": 0.0,
                        "default": 0.1,
                    },
                    "operating_frequency_hz": {
                        "type": "number",
                        "exclusiveMinimum": 0.0,
                        "default": 20.0,
                    },
                    "poisson_ratio": {
                        "type": "number",
                        "minimum": 0.3,
                        "maximum": 0.4999,
                        "default": 0.495,
                    },
                    "convection_w_per_mm2_k": {
                        "title": "Convection on free rubber (W/(mm²·K))",
                        "type": "number",
                        "exclusiveMinimum": 0.0,
                        "default": 1.0e-5,
                    },
                    "with_geometry": {
                        "title": "Derive the material card and temperature on the project bushing",
                        "type": "boolean",
                        "default": True,
                    },
                },
                "additionalProperties": False,
            },
            cost_class=CostClass.SOLVER_ORACLE,
            default_fem_solves=3,
            idempotent=True,
            tags=(
                "elastomer",
                "bushing",
                "calibration",
                "holdout",
                "conformal",
                "self-heating",
            ),
            epistemic_scope=(
                "Calibrated and held out on component tests of the same specimen: not a blind "
                "validation and not a prediction from geometry and coupons. The geometry of the "
                "Paderborn bushings is not published, so the card holds for the assumed geometry. "
                "Mullins softening, housing friction and the temperature rise cannot be tested "
                "with this data."
            ),
        ),
        _calibrate,
    )

    def _export(ctx: HarnessContext, args: Mapping[str, Any]) -> Mapping[str, Any]:
        from piginot.export.bushing_export import export_bushing

        raw = args.get("twin_path", ctx.state_kv.get(_STATE_KEY))
        if not isinstance(raw, str) or not raw.strip():
            raise FileNotFoundError(
                "no bushing twin yet: run validate.calibrate_bushing_twin first"
            )
        path = ctx.resolve_path(raw)
        flagship = json.loads(Path(path).read_text(encoding="utf-8"))
        out_dir = ctx.resolve_path(str(args.get("output_dir", "exports/bushing")))
        report = export_bushing(
            flagship,
            out_dir,
            name=str(args.get("name", "bushing")),
            verify=bool(args.get("verify", True)),
        )
        files = {k: ctx.relative_path(Path(v)) for k, v in report["files"].items()}
        for f in report["files"].values():
            ctx.record_artifact(Path(f))
        receipt = hashlib.sha256(Path(report["files"]["umat"]).read_bytes()).hexdigest()
        ctx.set_receipt(receipt)
        return {
            **report,
            "files": files,
            "output_dir": ctx.relative_path(out_dir),
            "source_sha256": receipt,
        }

    reg.register(
        CapabilitySpec(
            name="export.bushing_material",
            domain=CapabilityDomain.EXPORT,
            summary="Export the calibrated bushing as an Abaqus Prony card, a checked small-strain UMAT, and a twin card.",
            description=(
                "From the last validate.calibrate_bushing_twin result writes native Abaqus keywords "
                "(neo-Hookean instantaneous moduli and a shear Prony series), the same law as a "
                "small-strain UMAT with a CalculiX deck snippet, and the component twin as JSON for "
                "multibody force elements. With gfortran available the UMAT is compiled and driven "
                "next to FormaMech at a material point."
            ),
            input_schema={
                "type": "object",
                "properties": {
                    "twin_path": {
                        "title": "Bushing twin (empty: the latest calibration)",
                        "type": "string",
                    },
                    "output_dir": {"type": "string", "default": "exports/bushing"},
                    "name": {"type": "string", "default": "bushing"},
                    "verify": {
                        "title": "Compile the UMAT and compare it with FormaMech",
                        "type": "boolean",
                        "default": True,
                    },
                },
                "additionalProperties": False,
            },
            cost_class=CostClass.ZERO_SOLVE,
            tags=(
                "export",
                "umat",
                "abaqus",
                "calculix",
                "elastomer",
                "bushing",
                "interop",
            ),
            epistemic_scope=(
                "The parity check compares generated Fortran with FormaMech at a material point; it "
                "is not a run inside Abaqus or CalculiX. The card is amplitude matched and valid "
                "over the calibrated frequency band only."
            ),
        ),
        _export,
    )


def register_capabilities(reg: CapabilityRegistry) -> None:
    """Register the elastomer bushing workflow capabilities."""
    _register(reg)


__all__ = ("generate_bushing_into", "register_capabilities")
