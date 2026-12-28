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
import math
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
    for p in (
        ws.mesh_path,
        ws.preview_path,
        ws.state_path,
        ws.geometry_dir / BUSHING_FILE,
    ):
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


def _recorded_bushing(ctx: HarnessContext, file: Path) -> dict[str, Any] | None:
    """What cad.generate_bushing_3d wrote beside the part, or ``None`` when it is another part."""
    if not file.is_file():
        return None
    ctx.record_input(file)
    doc: dict[str, Any] = json.loads(file.read_text(encoding="utf-8"))
    return doc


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
            recorded = _recorded_bushing(ctx, bushing_doc)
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
                "targets, plain interpolation of the calibration runs on the same ones as a "
                "baseline, split-conformal bounds, hysteresis loops, and an operating point (the "
                "data correction is not applied outside the calibrated range). On the "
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


DESIGN_DIR: Final = "bushing_design"
DESIGN_FILE: Final = "design.json"
# Each search also keeps its own copy, named by its receipt, so a result shown
# later (in the Workbench, from an agent's run) still adopts the search it shows.
DESIGN_RUNS_DIR: Final = "runs"
ADOPTED_FILE: Final = "bushing_design.json"
ADOPTED_SCHEMA: Final = "formamech.bushing-design-adopted-v1"
_DESIGN_STATE_KEY: Final = "last_bushing_design"
_RANGE: Final[dict[str, Any]] = {
    "type": "array",
    "items": {"type": "number", "exclusiveMinimum": 0.0},
    "minItems": 2,
    "maxItems": 2,
}


def _design_receipt(doc: Mapping[str, Any]) -> str:
    return _sha({k: v for k, v in doc.items() if k != "receipt_sha256"})


def _flagship_doc(ctx: HarnessContext, ws: Any) -> dict[str, Any]:
    raw = ctx.state_kv.get(_STATE_KEY)
    path = (
        ctx.resolve_path(str(raw))
        if isinstance(raw, str) and raw.strip()
        else ws.materials_dir / TWIN_FILE
    )
    if not path.is_file():
        raise FileNotFoundError(
            "no calibrated bushing twin in this project: run "
            "validate.calibrate_bushing_twin first, or use the bundled compounds and type "
            "the targets in"
        )
    doc = json.loads(path.read_text(encoding="utf-8"))
    if doc.get("twin") is None:
        raise ValueError(
            f"{ctx.relative_path(path)} is not a calibrated twin (it holds no twin)"
        )
    return dict(doc)


def _design(ctx: HarnessContext, args: Mapping[str, Any]) -> Mapping[str, Any]:
    import time

    from piginot.elastomer.compound import (
        BUNDLED_COMPOUNDS,
        bundled_compound,
        bundled_twin,
        compound_from_flagship,
        compound_record,
    )
    from piginot.elastomer.hysteresis_design import (
        DesignOptions,
        DesignSpace,
        HysteresisTarget,
        design_bushing_for_hysteresis,
        targets_from_twin,
    )
    from piginot.elastomer.twin import BushingTwin

    started = time.monotonic()
    ws = _workspace(ctx, args)
    cache = ws.materials_dir / "compounds"
    amplitude = float(args.get("amplitude_mm", 0.1))
    source_kind = str(args.get("target_source", "typed"))
    target_twin = None
    if source_kind == "typed":
        raw_targets = list(args.get("targets") or [])
        if not raw_targets:
            raise ValueError(
                "no targets: give targets (frequency_hz, dynamic_stiffness_n_per_mm and "
                "optionally loss_factor and case), or set target_source to bundled_twin or "
                "project_twin to read them off a measured bushing"
            )
        targets = [HysteresisTarget.from_mapping(t) for t in raw_targets]
        target_source: dict[str, Any] = {"source": "typed in"}
    else:
        freqs = [
            float(f) for f in (args.get("target_frequencies_hz") or [5.0, 20.0, 60.0])
        ]
        case = str(args.get("target_case", "radial_x"))
        if source_kind == "bundled_twin":
            name = str(args.get("target_bushing", "bush1"))
            target_twin, src = bundled_twin(name)
            target_source = {"source": "bundled_twin", **src}
        elif source_kind == "project_twin":
            flagship = _flagship_doc(ctx, ws)
            target_twin = BushingTwin.from_document(dict(flagship["twin"]))
            target_source = {
                "source": "project_twin",
                "data": flagship.get("data"),
                "claim_level": (flagship.get("claim") or {}).get("level"),
            }
        else:
            raise ValueError(
                "target_source must be typed, bundled_twin or project_twin"
            )
        targets = targets_from_twin(
            target_twin,
            amplitude_mm=amplitude,
            frequencies_hz=freqs,
            case=case,
            with_loss_factor=bool(args.get("match_loss_factor", True)),
        )
        target_source["frequencies_hz"] = freqs

    opts = DesignOptions(
        amplitude_mm=amplitude,
        stiffness_tolerance_rel=float(args.get("stiffness_tolerance_rel", 0.05)),
        loss_factor_tolerance_rel=float(args.get("loss_factor_tolerance_rel", 0.10)),
        scale_range=tuple(args.get("scale_range", (0.5, 2.0))),
        n_screen=int(args.get("n_screen", 10)),
        n_refine=int(args.get("n_refine", 5)),
        n_verify=int(args.get("n_verify", 3)),
        max_compounds=int(args.get("max_compounds", 2)),
        rank_by=str(args.get("rank_by", "lowest_strain")),  # type: ignore[arg-type]
        poisson_ratio=float(args.get("poisson_ratio", 0.495)),
    )
    space = DesignSpace(
        inner_radius_mm=tuple(args.get("inner_radius_range_mm", (15.0, 15.0))),
        outer_radius_mm=tuple(args.get("outer_radius_range_mm", (19.0, 30.0))),
        length_mm=tuple(args.get("length_range_mm", (30.0, 70.0))),
        max_void_half_angle_deg=float(args.get("max_void_half_angle_deg", 0.0)),
        min_wall_mm=float(args.get("min_wall_mm", 3.0)),
    )
    names = [str(c) for c in (args.get("compounds") or list(BUNDLED_COMPOUNDS))]
    if len(set(names)) != len(names):
        raise ValueError("each compound may be listed once")
    compounds = []
    for name in names:
        # What an earlier search worked out for this compound, if there was one.
        ctx.record_input(cache / f"{name}.json")
        if name == "project":
            compounds.append(
                compound_from_flagship(
                    _flagship_doc(ctx, ws),
                    poisson_ratio=opts.poisson_ratio,
                    cache_dir=cache,
                )
            )
        else:
            compounds.append(bundled_compound(name, opts.poisson_ratio, None, cache))
    if any(not c.from_cache for c in compounds):
        ctx.consume_fem_solves(
            1
        )  # inferring a compound: a few solves on its reference part
    deadline = started + 0.85 * ctx.harness.budget.max_call_wall_time_s
    doc = design_bushing_for_hysteresis(
        targets,
        compounds,
        space=space,
        options=opts,
        target_twin=target_twin,
        target_source=target_source,
        charge=ctx.consume_fem_solves,
        deadline=deadline,
    )
    doc["compound_records"] = [compound_record(c) for c in compounds]
    doc["receipt_sha256"] = _design_receipt(doc)
    out_dir = ws.root / DESIGN_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    text = json.dumps(doc, indent=2, default=float)
    latest = out_dir / DESIGN_FILE
    latest.write_text(text, encoding="utf-8")
    out = out_dir / DESIGN_RUNS_DIR / f"{str(doc['receipt_sha256'])[:16]}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text, encoding="utf-8")
    csv = out_dir / "candidates.csv"
    csv.write_text(_candidates_csv(doc), encoding="utf-8")
    for p in (out, latest, csv, *sorted(cache.glob("*.json"))):
        ctx.record_artifact(p)
    ctx.state_kv[_DESIGN_STATE_KEY] = ctx.relative_path(out)
    ctx.state_kv["last_3d_workspace"] = ctx.relative_path(ws.root)
    ctx.set_receipt(str(doc["receipt_sha256"]))
    result = {k: v for k, v in doc.items() if k != "compound_records"}
    return {
        **result,
        "design_path": ctx.relative_path(out),
        "csv_path": ctx.relative_path(csv),
        "workspace_dir": ctx.relative_path(ws.root),
    }


def _candidates_csv(doc: Mapping[str, Any]) -> str:
    cols = (
        "candidate_id",
        "stage",
        "verdict",
        "inner_radius_mm",
        "outer_radius_mm",
        "length_mm",
        "void_half_angle_deg",
        "compound",
        "scale",
        "stiffness_error_max_rel",
        "loss_factor_error_max_rel",
        "nominal_shear_strain",
        "rubber_volume_mm3",
    )
    lines = [",".join(cols)]
    for row in [*doc.get("verified", []), *doc.get("candidates", [])]:
        g = row["geometry"]
        vals = {**row, **{k: g[k] for k in cols if k in g}}
        lines.append(
            ",".join("" if vals.get(c) is None else str(vals.get(c)) for c in cols)
        )
    return "\n".join(lines) + "\n"


def _adopt_design(ctx: HarnessContext, args: Mapping[str, Any]) -> Mapping[str, Any]:
    from piginot.elastomer.compound import compound_from_record
    from piginot.elastomer.flagship import _shear_modulus
    from piginot.elastomer.hysteresis_design import (
        DESIGN_RESOLUTION,
        DESIGN_SCHEMA,
        as_meshed_voids,
        design_material_card,
    )
    from piginot.fem.bushing_stiffness_3d import (
        assemble_bushing_operators,
        bushing_stiffness_3d,
        complex_bushing_stiffness,
        steady_self_heating,
    )
    from piginot.geometry.bushing import BushingGeometry

    ws = _workspace(ctx, args)
    raw = args.get("design_path", ctx.state_kv.get(_DESIGN_STATE_KEY))
    path = (
        ctx.resolve_path(str(raw))
        if isinstance(raw, str) and raw.strip()
        else ws.root / DESIGN_DIR / DESIGN_FILE
    )
    if not path.is_file():
        raise FileNotFoundError(
            "no bushing design to take a part from: run design.bushing_for_hysteresis first"
        )
    design = json.loads(path.read_text(encoding="utf-8"))
    if design.get("schema") != DESIGN_SCHEMA:
        raise ValueError("that file is not a bushing hysteresis design")
    if _design_receipt(design) != design.get("receipt_sha256"):
        raise ValueError(
            "the design file was changed after it was made (its receipt does not match)"
        )
    expected = args.get("design_receipt_sha256")
    if expected and str(expected) != design.get("receipt_sha256"):
        raise ValueError(
            f"{ctx.relative_path(path)} holds another search than the one asked for "
            f"(receipt {str(design.get('receipt_sha256'))[:12]}, not {str(expected)[:12]}): "
            "give the design_path of that search"
        )
    verified = list(design.get("verified") or [])
    if not verified:
        raise ValueError("the design has no verified candidate to take")
    cid = args.get("candidate_id")
    row = (
        verified[0]
        if not cid
        else next((r for r in verified if r["candidate_id"] == str(cid)), None)
    )
    if row is None:
        ids = ", ".join(r["candidate_id"] for r in verified)
        raise ValueError(
            f"only verified candidates can be taken; this design verified {ids}"
        )

    # Same rule as the calibration: replace a bushing, never the person's own part.
    preview = ws.load_preview()
    bushing_doc = ws.geometry_dir / BUSHING_FILE
    if preview is not None and preview.get("geometry_id") is not None:
        recorded = _recorded_bushing(ctx, bushing_doc)
        if recorded is None or recorded.get("geometry_id") != preview.get(
            "geometry_id"
        ):
            raise ValueError(
                "the project's 3D part is not a bushing built by cad.generate_bushing_3d, and "
                "taking the design would replace it: give another workspace_dir"
            )

    geom = BushingGeometry.from_mapping(row["geometry"])
    amplitude = float(design["requirements"]["amplitude_mm"])
    main_case = str(design["requirements"]["targets"][0]["case"])
    nr, nt, nz = DESIGN_RESOLUTION
    built = generate_bushing_into(
        ctx,
        ws,
        {
            **geom.document(),
            "n_radial": nr,
            "n_circumferential": nt,
            "n_axial": nz,
            "drive_mm": amplitude,
            "drive_axis": {"radial_x": "x", "radial_y": "y", "axial": "z"}[main_case],
        },
    )
    mesh = ws.load_mesh()
    if mesh is None:
        raise FileNotFoundError("the designed bushing could not be meshed")
    ctx.consume_fem_solves(2)  # card check against the targets, and the heat solve
    records = {r["name"]: r for r in design.get("compound_records", [])}
    if row["compound"] not in records:
        raise ValueError(
            f"the design file holds no record of compound {row['compound']!r}"
        )
    compound = compound_from_record(records[row["compound"]])
    scale = float(row["scale"])
    ops = assemble_bushing_operators(mesh)
    stiff = bushing_stiffness_3d(
        mesh,
        shear_modulus_mpa=1.0,
        poisson_ratio=compound.poisson_ratio,
        operators=ops,
    )
    card = design_material_card(
        compound,
        scale=scale,
        geometry=geom,
        amplitude_mm=amplitude,
        shape_factor_mm=stiff.shape_factors()[
            "radial_y" if main_case == "radial_y" else "radial_x"
        ],
    )
    bulk = float(card["bulk_modulus_mpa"])
    card_rows: list[dict[str, Any]] = []
    tk = float(design["options"]["stiffness_tolerance_rel"])
    tl = float(design["options"]["loss_factor_tolerance_rel"])
    for t in design["requirements"]["targets"]:
        f = float(t["frequency_hz"])
        k = complex_bushing_stiffness(
            mesh,
            frequencies_hz=[f],
            shear_moduli_mpa=[_shear_modulus(card, f)],
            bulk_modulus_mpa=bulk,
            case=str(t["case"]),
            operators=ops,
        ).stiffness_n_per_mm[0]
        eta = k.imag / k.real
        card_rows.append(
            {
                "case": t["case"],
                "frequency_hz": f,
                "target_dynamic_stiffness_n_per_mm": t["dynamic_stiffness_n_per_mm"],
                "card_dynamic_stiffness_n_per_mm": abs(k),
                "stiffness_error_rel": abs(k) / float(t["dynamic_stiffness_n_per_mm"])
                - 1.0,
                "target_loss_factor": t.get("loss_factor"),
                "card_loss_factor": eta,
                "loss_factor_error_rel": None
                if t.get("loss_factor") is None
                else eta / float(t["loss_factor"]) - 1.0,
            }
        )
    card_ok = all(
        abs(r["stiffness_error_rel"]) <= tk
        and (
            r["loss_factor_error_rel"] is None or abs(r["loss_factor_error_rel"]) <= tl
        )
        for r in card_rows
    )
    f_op = float(design["requirements"]["targets"][0]["frequency_hz"])
    k_abs = float(card_rows[0]["card_dynamic_stiffness_n_per_mm"])
    eta_op = float(card_rows[0]["card_loss_factor"])
    k_loss = k_abs * eta_op / math.sqrt(1.0 + eta_op**2)
    power_w = math.pi * amplitude**2 * k_loss * f_op * 1.0e-3  # mJ per cycle x Hz -> W
    heat = steady_self_heating(
        mesh,
        heat_power_w=power_w,
        frequency_hz=f_op,
        shear_modulus_mpa=_shear_modulus(card, f_op),
        bulk_modulus_mpa=bulk,
        case=str(design["requirements"]["targets"][0]["case"]),
        operators=ops,
    )
    ws.results_dir.mkdir(parents=True, exist_ok=True)
    npz = ws.results_dir / FIELDS_FILE
    np.savez(
        npz, nodal_temperature_rise_k=np.asarray(heat.nodal_rise_k, dtype=np.float64)
    )
    ctx.record_artifact(npz)

    step_doc: dict[str, Any]
    if bool(args.get("with_step", True)):
        from piginot.cad._errors import CadImportError
        from piginot.cad.bushing_step import write_bushing_step

        try:
            info = write_bushing_step(
                ws.geometry_dir / "bushing_design.step",
                inner_radius_mm=geom.inner_radius_mm,
                outer_radius_mm=geom.outer_radius_mm,
                length_mm=geom.length_mm,
                voids=as_meshed_voids(geom),
            )
            ctx.record_artifact(Path(info["path"]))
            mesh_vol = float(built["geometry"]["rubber_volume_mm3"])
            step_doc = {
                "written": True,
                "path": ctx.relative_path(Path(info["path"])),
                "sha256": info["sha256"],
                "volume_mm3": info["volume_mm3"],
                "mesh_volume_mm3": mesh_vol,
                "volume_difference_rel": info["volume_mm3"] / mesh_vol - 1.0,
                "note": (
                    "The STEP has true cylinders; the FEM mesh has 24 straight sides around, "
                    "so its volume is about 1 % smaller. Voids are written as the mesh cut them."
                ),
            }
        except CadImportError as exc:
            step_doc = {"written": False, "reason": str(exc)}
    else:
        step_doc = {"written": False, "reason": "with_step=false"}

    targets_met = row["verdict"] == "PASS"
    statement = (
        f"Designed bushing {row['candidate_id']} ({row['verdict']}) is now the project's part: "
        f"{geom.inner_radius_mm:.1f}/{geom.outer_radius_mm:.1f} mm radius, "
        f"{geom.length_mm:.1f} mm long, compound {row['compound']} scaled by {scale:.2f}."
    )
    card_warning = (
        None
        if card_ok
        else (
            "The exported Prony card reproduces the targets only to "
            f"{100 * max(abs(r['stiffness_error_rel']) for r in card_rows):.1f} % in stiffness "
            "and "
            + (
                f"{100 * max(abs(r['loss_factor_error_rel']) for r in card_rows if r['loss_factor_error_rel'] is not None):.1f} %"
                if any(r["loss_factor_error_rel"] is not None for r in card_rows)
                else "n/a"
            )
            + " in loss factor, outside the windows. A Prony series cannot carry the "
            "rate-independent (friction-like) part of the compound's damping, which the design "
            "search uses in full: the design meets the targets, a linear viscoelastic model of it "
            "in another solver only this closely."
        )
    )
    adopted = {
        "schema": ADOPTED_SCHEMA,
        "claim": {
            "level": design["claim"]["level"],
            "statement": statement,
            "meets_targets": bool(targets_met and card_ok),
            "cannot_test": list(design["claim"]["cannot_test"]),
            "scope": design["claim"]["scope"],
        },
        "twin": None,
        "data": {
            "source": "designed part (not tested)",
            "compound": row["compound"],
            "compound_source": records[row["compound"]].get("source"),
            "design_path": ctx.relative_path(path),
            "design_receipt_sha256": design["receipt_sha256"],
        },
        "design": {
            "candidate": row,
            "requirements": design["requirements"],
        },
        "geometry": {
            "assumed": False,
            "designed": True,
            "parameters": geom.document(),
            "as_meshed_voids": as_meshed_voids(geom),
            "rubber_volume_mm3": built["geometry"]["rubber_volume_mm3"],
            "shape_factors": stiff.shape_factors(),
            "shape_factor_units": stiff.units,
            "material_card": card,
            "card_check": {
                "rows": card_rows,
                "within_targets": card_ok,
                "warning": card_warning,
                "what": (
                    "3D complex-modulus FEM of the designed bushing with the exported Prony card "
                    "(direct solver), against the targets."
                ),
            },
            "self_heating": {
                **heat.document(),
                "what": (
                    "Steady temperature rise at the first target (frequency and amplitude), with "
                    "the heat the card dissipates there, the sleeves at ambient and convection "
                    "on the free rubber. A prediction."
                ),
            },
            "fields_npz": ctx.relative_path(npz),
            "step": step_doc,
        },
    }
    ws.materials_dir.mkdir(parents=True, exist_ok=True)
    out = ws.materials_dir / ADOPTED_FILE
    out.write_text(json.dumps(adopted, indent=2, default=float), encoding="utf-8")
    ctx.record_artifact(out)
    # The export step picks the material card of the designed part from here.
    ctx.state_kv[_STATE_KEY] = ctx.relative_path(out)
    receipt = _sha(adopted)
    ctx.set_receipt(receipt)
    return {
        **adopted,
        "adopted_path": ctx.relative_path(out),
        "workspace_dir": ctx.relative_path(ws.root),
        "geometry_id": built["geometry_id"],
        "result_sha256": receipt,
    }


def _register_design(reg: CapabilityRegistry) -> None:
    target_item = {
        "type": "object",
        "required": ["frequency_hz", "dynamic_stiffness_n_per_mm"],
        "properties": {
            "frequency_hz": {"type": "number", "exclusiveMinimum": 0.0},
            "dynamic_stiffness_n_per_mm": {"type": "number", "exclusiveMinimum": 0.0},
            "loss_factor": {
                "title": "Loss factor (empty: no target)",
                "type": "number",
                "exclusiveMinimum": 0.0,
                "maximum": 2.0,
            },
            "case": {
                "type": "string",
                "enum": ["radial_x", "radial_y", "axial"],
                "default": "radial_x",
            },
        },
        "additionalProperties": False,
    }
    reg.register(
        CapabilitySpec(
            name="design.bushing_for_hysteresis",
            domain=CapabilityDomain.OPTIMIZE,
            summary="Find bushings (radii, length, voids, compound) with a target dynamic stiffness and loss factor.",
            description=(
                "The inverse of the bushing calibration: give the dynamic stiffness and loss factor "
                "a bushing must have at an amplitude and some frequencies (typed in, or read off a "
                "measured bushing's twin: the bundled Paderborn bushings or the project's own "
                "calibration), and the space it must fit in. The search draws geometries of the "
                "parametric bushing family (inner and outer radius, length, kidney voids), pairs "
                "them with rubber compounds inferred from calibrated twins (scaled within a "
                "hardness range and plausible shear moduli), solves each with 3D complex-modulus "
                "FEM, and verifies the leaders on a finer mesh. Candidates are PASS when every "
                "target is inside its window, NEAR_MISS within twice, FAIL otherwise; ranked by "
                "strain, rubber volume or closeness. Writes bushing_design/design.json (with a "
                "receipt) and candidates.csv. design.adopt_bushing_design makes one the project's "
                "part with its material card and STEP."
            ),
            input_schema={
                "type": "object",
                "properties": {
                    "workspace_dir": {"type": "string"},
                    "target_source": {
                        "title": "Targets from",
                        "type": "string",
                        "enum": ["typed", "bundled_twin", "project_twin"],
                        "default": "typed",
                    },
                    "targets": {
                        "title": "Targets (for typed)",
                        "type": "array",
                        "items": target_item,
                        "maxItems": 8,
                    },
                    "target_bushing": {
                        "title": "Measured bushing to match (for bundled_twin)",
                        "type": "string",
                        "enum": ["bush1", "bush2", "bush3", "bush4"],
                        "default": "bush1",
                    },
                    "target_frequencies_hz": {
                        "title": "Frequencies to match (for a twin)",
                        "type": "array",
                        "items": {"type": "number", "exclusiveMinimum": 0.0},
                        "minItems": 1,
                        "maxItems": 6,
                        "default": [5.0, 20.0, 60.0],
                    },
                    "target_case": {
                        "title": "Direction to match (for a twin)",
                        "type": "string",
                        "enum": ["radial_x", "radial_y"],
                        "default": "radial_x",
                    },
                    "match_loss_factor": {
                        "title": "Match the twin's loss factor too",
                        "type": "boolean",
                        "default": True,
                    },
                    "amplitude_mm": {
                        "type": "number",
                        "exclusiveMinimum": 0.0,
                        "maximum": 2.0,
                        "default": 0.1,
                    },
                    "stiffness_tolerance_rel": {
                        "title": "Dynamic stiffness window (relative)",
                        "type": "number",
                        "exclusiveMinimum": 0.0,
                        "maximum": 0.5,
                        "default": 0.05,
                    },
                    "loss_factor_tolerance_rel": {
                        "title": "Loss factor window (relative)",
                        "type": "number",
                        "exclusiveMinimum": 0.0,
                        "maximum": 0.5,
                        "default": 0.10,
                    },
                    "inner_radius_range_mm": {**_RANGE, "default": [15.0, 15.0]},
                    "outer_radius_range_mm": {**_RANGE, "default": [19.0, 30.0]},
                    "length_range_mm": {**_RANGE, "default": [30.0, 70.0]},
                    "max_void_half_angle_deg": {
                        "title": "Largest kidney void half angle (0: no voids; 15 degree steps)",
                        "type": "number",
                        "minimum": 0.0,
                        "maximum": 75.0,
                        "default": 0.0,
                    },
                    "min_wall_mm": {
                        "title": "Thinnest rubber wall",
                        "type": "number",
                        "exclusiveMinimum": 0.0,
                        "default": 3.0,
                    },
                    "compounds": {
                        "title": "Rubber compounds to try",
                        "type": "array",
                        "items": {
                            "type": "string",
                            "enum": ["bush1", "bush2", "bush3", "bush4", "project"],
                        },
                        "minItems": 1,
                        "maxItems": 5,
                        "default": ["bush1", "bush2", "bush3", "bush4"],
                    },
                    "scale_range": {
                        "title": "Compound hardness scale range",
                        "type": "array",
                        "items": {"type": "number", "exclusiveMinimum": 0.0},
                        "minItems": 2,
                        "maxItems": 2,
                        "default": [0.5, 2.0],
                    },
                    "max_compounds": {
                        "title": "Compounds searched (best on the centre geometry)",
                        "type": "integer",
                        "minimum": 1,
                        "maximum": 5,
                        "default": 2,
                    },
                    "rank_by": {
                        "type": "string",
                        "enum": ["lowest_strain", "least_rubber", "closest"],
                        "default": "lowest_strain",
                    },
                    "n_screen": {
                        "title": "Geometries to screen (coarse mesh)",
                        "type": "integer",
                        "minimum": 1,
                        "maximum": 24,
                        "default": 10,
                    },
                    "n_refine": {
                        "title": "Geometries to refine around the best",
                        "type": "integer",
                        "minimum": 0,
                        "maximum": 12,
                        "default": 5,
                    },
                    "n_verify": {
                        "title": "Parts to verify on the design mesh",
                        "type": "integer",
                        "minimum": 1,
                        "maximum": 5,
                        "default": 3,
                    },
                    "poisson_ratio": {
                        "title": "Rubber Poisson ratio (sets the assumed bulk modulus)",
                        "type": "number",
                        "minimum": 0.3,
                        "maximum": 0.4999,
                        "default": 0.495,
                    },
                },
                "additionalProperties": False,
            },
            cost_class=CostClass.SOLVER_ORACLE,
            default_fem_solves=6,
            idempotent=True,
            tags=(
                "elastomer",
                "bushing",
                "design",
                "inverse",
                "hysteresis",
                "loss-factor",
                "dynamic-stiffness",
            ),
            epistemic_scope=(
                "A numerical design: 3D FEM of geometries that have not been built, with rubber "
                "inferred from calibrated component tests on an assumed reference geometry (the "
                "Paderborn data give no dimensions). Scaling a compound keeps its loss factor and "
                "amplitude dependence. Mullins softening, housing friction and temperature are not "
                "searched. Not a test of the part."
            ),
        ),
        _design,
    )
    reg.register(
        CapabilitySpec(
            name="design.adopt_bushing_design",
            domain=CapabilityDomain.OPTIMIZE,
            summary="Make a designed bushing the project's part, with its material card, temperature field and STEP.",
            description=(
                "Takes a verified candidate of design.bushing_for_hysteresis (the best by default), "
                "meshes it into the project's 3D workspace (outer sleeve fixed, inner sleeve driven "
                "at the design amplitude), fits the Prony material card of its scaled compound and "
                "checks that card against the targets with 3D complex-modulus FEM, computes the "
                "steady temperature rise at the first target, and writes the rubber body as STEP "
                "(with formamech[cad-gpl]). export.bushing_material then exports its card."
            ),
            input_schema={
                "type": "object",
                "properties": {
                    "workspace_dir": {"type": "string"},
                    "design_path": {
                        "title": "Design (empty: the latest)",
                        "type": "string",
                    },
                    "candidate_id": {
                        "title": "Candidate (empty: the best verified one)",
                        "type": "string",
                    },
                    "design_receipt_sha256": {
                        "title": "Receipt of the search (refuses another one)",
                        "type": "string",
                        "pattern": "^[0-9a-f]{64}$",
                    },
                    "with_step": {
                        "title": "Write the rubber body as STEP",
                        "type": "boolean",
                        "default": True,
                    },
                },
                "additionalProperties": False,
            },
            cost_class=CostClass.SOLVER_ORACLE,
            default_fem_solves=2,
            tags=("elastomer", "bushing", "design", "step", "material-card"),
            epistemic_scope=(
                "Sets up the designed part and its card. Every number is FEM with an inferred "
                "compound; the part has not been built or tested."
            ),
        ),
        _adopt_design,
    )


def register_capabilities(reg: CapabilityRegistry) -> None:
    """Register the elastomer bushing workflow capabilities."""
    _register(reg)
    _register_design(reg)


__all__ = ("generate_bushing_into", "register_capabilities")
