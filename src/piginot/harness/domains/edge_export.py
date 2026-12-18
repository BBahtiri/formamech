"""Put a project surrogate on a controller: the C99 edge runtime as a harness capability."""

from __future__ import annotations

import hashlib
import math
import re
from collections.abc import Mapping
from typing import Any

from piginot.harness.contracts import CapabilityDomain, CapabilitySpec, CostClass
from piginot.harness.registry import CapabilityRegistry
from piginot.harness.session import HarnessContext

_DEFAULT_OUTPUTS = ("peak_von_mises_mpa", "max_displacement_mm")


def _export_c99_edge_runtime(
    ctx: HarnessContext, args: Mapping[str, Any]
) -> Mapping[str, Any]:
    from piginot.export.c99_edge_distill import distill_surrogate_to_c99
    from piginot.export.efmi_export import EfmiTargetProfile
    from piginot.training.parametric_3d_bundle_info import (
        RedTeamReportInvalid,
        inspect_parametric_3d_bundle,
        is_parametric_3d_bundle,
    )
    from piginot.training.parametric_3d_engine import (
        load_parametric_3d_bundle,
        predict_parametric_3d,
    )

    bdir = ctx.resolve_path(str(args["bundle_path"]))
    if not is_parametric_3d_bundle(bdir):
        raise FileNotFoundError(
            f"{ctx.relative_path(bdir)} is not a parametric 3D surrogate bundle; train one "
            "with surrogate.train_parametric_3d"
        )
    info = inspect_parametric_3d_bundle(bdir)
    if info["red_team_invalid"]:
        # Fences unknown: exporting would hide that nothing about the bundle is verified.
        raise RedTeamReportInvalid(str(info["red_team_note"]))
    bundle = load_parametric_3d_bundle(bdir)
    outputs = [str(o) for o in args.get("outputs", _DEFAULT_OUTPUTS)]
    name = str(args.get("name", "formamech_edge"))
    if not re.fullmatch(r"[A-Za-z][A-Za-z0-9_]{0,31}", name):
        raise ValueError(
            "name must start with a letter and hold up to 32 letters, digits or _"
        )
    out_dir = ctx.resolve_path(str(args.get("output_dir", f"exports/c99/{name}")))
    rate_hz = float(args.get("control_rate_hz", 1000.0))
    clock_mhz = float(args.get("target_clock_mhz", 400.0))
    if not (
        math.isfinite(rate_hz)
        and rate_hz > 0
        and math.isfinite(clock_mhz)
        and clock_mhz > 0
    ):
        raise ValueError("control_rate_hz and target_clock_mhz must be positive")
    profile = EfmiTargetProfile(clock_mhz=clock_mhz, cycle_budget_us=1.0e6 / rate_hz)

    def predict(params: Mapping[str, float]) -> dict[str, float | str | None]:
        rep = predict_parametric_3d(bundle, params, mode="fast", emit_receipt=False)
        if not rep.accepted:
            return {"refusal_reason": rep.reason}
        return {o: getattr(rep, o) for o in outputs}

    guard = args.get("guard_limit")
    manifest = distill_surrogate_to_c99(
        predict,
        parameters=[
            (str(p["name"]), float(p["lower"]), float(p["upper"]))
            for p in info["envelope"]["parameters"]
        ],
        outputs=outputs,
        parameter_units={
            str(p["name"]): str(p["unit"]) for p in info["envelope"]["parameters"]
        },
        output_dir=out_dir,
        name=name,
        samples=int(args.get("samples", 160)),
        calibration=int(args.get("calibration", 60)),
        hidden=int(args.get("hidden", 16)),
        coverage=float(args.get("coverage", 0.95)),
        guard_limit=None if guard is None else float(guard),
        precision=str(args.get("precision", "double")),
        efmi=bool(args.get("efmi", True)),
        profile=profile,
        bundle_manifest_sha256=str(info["manifest_sha256"]),
        claim_level=str(info["claim_level"]),
        measure_latency=bool(args.get("measure_latency", True)),
    )
    manifest_path = out_dir / f"{manifest['name']}.edge.json"
    for f in manifest["files"]:
        ctx.record_artifact(out_dir / f["path"])
    ctx.record_artifact(manifest_path)
    ctx.set_receipt(str(manifest["manifest_sha256"]))
    return {
        **manifest,
        "bundle_path": ctx.relative_path(bdir),
        "output_dir": ctx.relative_path(out_dir),
        "manifest_path": ctx.relative_path(manifest_path),
        "manifest_file_sha256": hashlib.sha256(manifest_path.read_bytes()).hexdigest(),
        "qualification": info["qualification"],
    }


def register_edge_export_capabilities(reg: CapabilityRegistry) -> None:
    """Register ``export.c99_edge_runtime``."""
    reg.register(
        CapabilitySpec(
            name="export.c99_edge_runtime",
            domain=CapabilityDomain.EXPORT,
            summary=(
                "Put a trained 3D surrogate on a controller: a heap-free C99 head with a "
                "conformal margin, OOD guard and HOCBF filter, timed in microseconds."
            ),
            description=(
                "Distils the chosen outputs of a parametric 3D surrogate into a small network over "
                "its parameter box (surrogate fast path only, no FEM), calibrates a simultaneous "
                "split-conformal margin, emits heap-free C99 (and an eFMI production code "
                "container), compiles it when gcc or clang is present, checks parity with the "
                "distilled network, and measures eval and eval+filter latency on this machine. "
                "The margin covers distillation error with respect to the surrogate; the claim "
                "level is the surrogate's own. Designs the surrogate refuses are counted, and so "
                "are those of them the C guard still admits."
            ),
            input_schema={
                "type": "object",
                "required": ["bundle_path"],
                "properties": {
                    "bundle_path": {
                        "type": "string",
                        "description": "Folder of a trained parametric 3D surrogate.",
                    },
                    "outputs": {
                        "type": "array",
                        "items": {
                            "type": "string",
                            "enum": [
                                "peak_von_mises_mpa",
                                "max_displacement_mm",
                                "compliance_n_mm",
                                "volume_mm3",
                            ],
                        },
                        "minItems": 1,
                        "maxItems": 4,
                        "uniqueItems": True,
                        "default": list(_DEFAULT_OUTPUTS),
                        "description": "Outputs to compute on the controller. The first is the one the safety filter guards.",
                    },
                    "guard_limit": {
                        "type": "number",
                        "description": "Limit the safety filter keeps the first output under, in its unit (MPa for stress, mm for displacement). Leave empty for no filter action.",
                    },
                    "name": {
                        "type": "string",
                        "pattern": r"^[A-Za-z][A-Za-z0-9_]{0,31}$",
                        "default": "formamech_edge",
                        "description": "C symbol prefix and file name.",
                    },
                    "output_dir": {
                        "type": "string",
                        "description": "Where to write the files (default exports/c99/<name>).",
                    },
                    "samples": {
                        "type": "integer",
                        "minimum": 16,
                        "maximum": 2048,
                        "default": 160,
                    },
                    "calibration": {
                        "type": "integer",
                        "minimum": 20,
                        "maximum": 1024,
                        "default": 60,
                    },
                    "hidden": {
                        "type": "integer",
                        "minimum": 4,
                        "maximum": 64,
                        "default": 16,
                    },
                    "coverage": {
                        "type": "number",
                        "minimum": 0.5,
                        "maximum": 0.99,
                        "default": 0.95,
                    },
                    "precision": {
                        "type": "string",
                        "enum": ["double", "float"],
                        "default": "double",
                    },
                    "efmi": {"type": "boolean", "default": True},
                    "control_rate_hz": {
                        "type": "number",
                        "exclusiveMinimum": 0,
                        "default": 1000,
                        "description": "Controller rate in Hz; sets the eFMI timing budget.",
                    },
                    "target_clock_mhz": {
                        "type": "number",
                        "exclusiveMinimum": 0,
                        "default": 400,
                        "description": "Target CPU clock in MHz for the eFMI time estimate.",
                    },
                    "measure_latency": {"type": "boolean", "default": True},
                },
                "additionalProperties": False,
            },
            cost_class=CostClass.SURROGATE,
            epistemic_scope=(
                "Distilled from the surrogate; the margin bounds distillation error with respect "
                "to the surrogate at the stated coverage. Claim level is the surrogate's. Latency "
                "measured on the export machine. Numerical verification, not experimental "
                "validation."
            ),
            tags=("export", "c99", "efmi", "edge", "controller", "hocbf", "robotics"),
        ),
        _export_c99_edge_runtime,
    )
