"""Identify loads and fields of a 3D part from its sensor readings.

``identify.simulate_sensor_readings_3d`` places strain gages or displacement
sensors on the part and writes the readings its design brief would give, with
noise, so a sensor layout can be tried before anything is bonded.
``identify.reconstruct_from_sensors_3d`` takes real (or simulated) readings and
returns the loads that explain them, the full stress field with its spread and
a verdict: ``IDENTIFIED``, ``AMBIGUOUS`` or ``REFUSED``. An identified result
becomes the workspace's latest field, so export, the viewer and the surrogate
capabilities use it like any solve, and comes with a proposed design brief that
``cad.set_design_brief_3d`` accepts as is. ``cad.propose_brief_from_text`` reads
a load case written in words into the same proposed brief.
"""

from __future__ import annotations

import dataclasses
import json
import math
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from piginot.harness.artifacts import ArtifactKind
from piginot.harness.contracts import CapabilityDomain, CapabilitySpec, CostClass
from piginot.harness.domains.part_brief import _MATERIAL, _workspace
from piginot.harness.registry import CapabilityRegistry
from piginot.harness.session import HarnessContext
from piginot.identify.replay import MAX_FRAMES as _REPLAY_MAX_FRAMES
from piginot.identify.replay import REPLAY_SCOPE as REPLAY_SCOPE_TEXT

_REPORT_NAME = "sensor_twin_report.json"
_CALIBRATION_NAME = "sensor_twin_calibration.json"
_FIELDS_NAME = "sensor_twin_fields.npz"
_MAX_CANDIDATE_FACES = 30
_REPLAY_NAME = "sensor_log_replay.json"
_REPLAY_CSV_NAME = "sensor_log_replay.csv"
_REPLAY_PEAK_NAME = "sensor_log_replay_peak_readings.csv"
_REPLAY_TIME_SHARE = 0.85
# With load tracking, the per-moment replay stops here and tracking gets the rest.
_REPLAY_TIME_SHARE_WITH_TRACKING = 0.5
_TRACK_CSV_NAME = "sensor_log_tracking.csv"

_FACE_LIST: dict[str, Any] = {
    "type": "array",
    "items": {"type": "string"},
    "minItems": 1,
}


_SUPPORT_LIST: dict[str, Any] = {
    "type": "array",
    "items": {
        "anyOf": [
            {"type": "string"},
            {
                "type": "object",
                "properties": {
                    "face_tag": {"type": "string"},
                    "fixed": {"type": "array", "items": {"enum": ["x", "y", "z"]}},
                },
                "required": ["face_tag", "fixed"],
            },
        ]
    },
    "minItems": 1,
}


_RECONSTRUCT_PROPERTIES: dict[str, Any] = {
    "workspace_dir": {"type": "string"},
    "readings_path": {
        "type": "string",
        "description": "Sensor file in the project: gage table, DIC points or fibre line CSV, or observation JSON.",
    },
    "clamped_faces": _FACE_LIST,
    "supported_faces": {
        **_SUPPORT_LIST,
        "description": (
            "Pins and rollers: faces held only in some directions, "
            "as 'face-0051:yz' or {face_tag, fixed: ['y', 'z']}."
        ),
    },
    "alternative_supports": {
        "type": "array",
        "items": _SUPPORT_LIST,
        "maxItems": 3,
        "description": (
            "Other ways the part may be held, each a list of faces: a "
            "plain tag is clamped, 'tag:yz' holds only y and z."
        ),
    },
    "candidate_load_faces": {
        **_FACE_LIST,
        "maxItems": _MAX_CANDIDATE_FACES,
    },
    "max_loaded_faces": {
        "type": "integer",
        "minimum": 1,
        "maximum": 3,
        "default": 2,
    },
    "material": _MATERIAL,
    "allowable_von_mises_mpa": {"type": "number", "minimum": 0.001},
    "noise_sigma_microstrain": {
        "type": "number",
        "exclusiveMinimum": 0,
    },
    "noise_sigma_mm": {"type": "number", "exclusiveMinimum": 0},
    "model_error_fraction": {
        "type": "number",
        "minimum": 0,
        "maximum": 0.2,
        "description": (
            "Share of each reading added to its noise for the error of the FEM model "
            "itself (mesh, geometry, clamp). Leave it out to use the error measured by "
            "the part's calibration, or 2% without one; a value given here replaces "
            "the measured one."
        ),
    },
    "folds": {
        "type": "integer",
        "minimum": 2,
        "maximum": 10,
        "default": 5,
    },
    "draws": {
        "type": "integer",
        "minimum": 20,
        "maximum": 2000,
        "default": 200,
    },
    "seed": {"type": "integer", "minimum": 0, "default": 0},
    "use_calibration": {
        "type": "boolean",
        "default": True,
        "description": (
            "Use the calibration of this part from "
            "identify.calibrate_sensor_twin_3d when there is one: its "
            "response scale, and its model error unless "
            "model_error_fraction is given."
        ),
    },
}


def _load_context(
    ctx: HarnessContext, args: Mapping[str, Any]
) -> tuple[Any, Any, Any, Any]:
    """Workspace, mesh, the brief (or ``None``) and its document."""
    from piginot.ui.workbench_3d.brief_3d import load_design_brief

    ws = _workspace(ctx, args)
    mesh = ws.load_mesh()
    if mesh is None:
        raise FileNotFoundError(
            "no 3D mesh in this workspace; call cad.import_3d or cad.generate_sample_3d first"
        )
    loaded = load_design_brief(ws)
    brief, brief_doc = (None, None) if loaded is None else loaded
    if brief is not None and any(f.pin for f in brief.faces):
        from piginot.ui.workbench_3d.brief_3d import BriefError

        # Loads are read from sensors by adding up even pushes, and what a pin
        # presses on changes with the direction, so it does not add up like that.
        raise BriefError(
            "the sensor tools cannot read a pin load yet; take pin off the loaded face "
            "in the design brief to use them"
        )
    return ws, mesh, brief, brief_doc


def _material(args: Mapping[str, Any], brief: Any) -> Any:
    from piginot.ui.workbench_3d.brief_3d import BriefError, MaterialBrief

    raw = args.get("material")
    if isinstance(raw, Mapping):
        return MaterialBrief.from_document(raw)
    if brief is not None:
        return brief.material
    raise BriefError(
        "the material is needed to turn strains into loads; pass material (a preset such "
        "as 'steel-s355' or the numbers) or save a design brief first"
    )


def _faces(raw: Any, what: str, mesh: Any) -> tuple[str, ...]:
    from piginot.ui.workbench_3d.brief_3d import BriefError

    if not isinstance(raw, Sequence) or isinstance(raw, str):
        raise BriefError(f"{what} must be a list of face tags")
    tags = tuple(dict.fromkeys(str(t) for t in raw))
    unknown = sorted(set(tags) - set(mesh.semantic_face_tags))
    if unknown:
        raise BriefError(
            f"{what}: unknown face(s) {', '.join(unknown)}; see cad.list_faces_3d"
        )
    return tags


def _brief_supports(brief: Any) -> tuple[str, ...]:
    """The held faces of a brief as support specs: ``tag`` (clamped) or ``tag:yz``."""
    if brief is None:
        return ()
    out: list[str] = []
    for f in brief.faces:
        if f.role == "clamped":
            out.append(f.face_tag)
        elif f.role == "supported":
            out.append(f"{f.face_tag}:{''.join(f.fixed or ())}")
    return tuple(out)


def _supports(raw: Any, what: str, mesh: Any) -> tuple[str, ...]:
    """Support specs from ``["face", "face:yz", {"face_tag": ..., "fixed": [...]}]``."""
    from piginot.identify.response import parse_support
    from piginot.ui.workbench_3d.brief_3d import BriefError

    if not isinstance(raw, Sequence) or isinstance(raw, str):
        raise BriefError(f"{what} must be a list of faces")
    specs: list[str] = []
    for item in raw:
        if isinstance(item, Mapping):
            tag = str(item.get("face_tag", ""))
            fixed = item.get("fixed", "xyz")
            held = "".join(str(c).strip().lower() for c in fixed)
            spec = tag if sorted(held) == ["x", "y", "z"] else f"{tag}:{held}"
        else:
            spec = str(item)
        tag, comps = parse_support(spec)
        if ":" in spec and len(comps) == 3 and not spec.endswith(":xyz"):
            raise BriefError(
                f"{what}: {spec!r} must name the held directions as x, y and z, "
                "such as 'face-0051:yz'"
            )
        if tag not in mesh.semantic_face_tags:
            raise BriefError(f"{what}: unknown face {tag!r}; see cad.list_faces_3d")
        specs.append(tag if len(comps) == 3 else f"{tag}:{''.join(comps)}")
    if not specs:
        raise BriefError(f"{what} must name at least one face")
    return tuple(dict.fromkeys(specs))


def _load_calibration(ws: Any, material: Any) -> dict[str, Any] | None:
    """The part's calibration, when it was made for this geometry and this modulus."""
    path = ws.root / "identification" / _CALIBRATION_NAME
    preview = ws.load_preview()
    if not path.is_file() or preview is None:
        return None
    doc = json.loads(path.read_text(encoding="utf-8"))
    if str(doc.get("geometry_id")) != str(preview["geometry_id"]):
        return None
    e_cal = float(doc.get("youngs_modulus_mpa", 0.0))
    if not math.isclose(e_cal, float(material.youngs_modulus_mpa), rel_tol=1.0e-9):
        return None
    return dict(doc)


def _known_loads(raw: Any, brief: Any, scale: float, mesh: Any) -> list[Any]:
    """Loaded faces of a calibration case as brief face roles."""
    from piginot.ui.workbench_3d.brief_3d import BriefError, FaceRole

    if raw is None:
        if brief is None:
            raise BriefError(
                "say what the known loads were: pass loads for each case or save a "
                "design brief whose loads the test applied"
            )
        roles = [f for f in brief.faces if f.role == "loaded"]
    else:
        if not isinstance(raw, Sequence) or isinstance(raw, str) or not raw:
            raise BriefError(
                "loads must be a list of {face_tag, force_n | pressure_mpa}"
            )
        roles = [
            FaceRole.from_document({**dict(item), "role": "loaded"}) for item in raw
        ]
    out = []
    for f in roles:
        if f.face_tag not in mesh.semantic_face_tags:
            raise BriefError(
                f"loads: unknown face {f.face_tag!r}; see cad.list_faces_3d"
            )
        out.append(
            FaceRole(
                face_tag=f.face_tag,
                role="loaded",
                force_n=None
                if f.force_n is None
                else (
                    scale * f.force_n[0],
                    scale * f.force_n[1],
                    scale * f.force_n[2],
                ),
                pressure_mpa=None if f.pressure_mpa is None else scale * f.pressure_mpa,
            )
        )
    return out


def _twin_setup(
    ctx: HarnessContext,
    args: Mapping[str, Any],
    mesh: Any,
    brief: Any,
    ws: Any,
    material: Any,
) -> tuple[list[tuple[str, ...]], list[Any], Any, dict[str, Any] | None, float]:
    """Supports, hypotheses, settings and calibration shared by every twin read."""
    from piginot.identify.response import parse_support
    from piginot.identify.sensor_twin import (
        TwinSettings,
        calibrated_settings,
        enumerate_hypotheses,
    )
    from piginot.ui.workbench_3d.brief_3d import BriefError

    brief_clamped = _brief_supports(brief)
    brief_loaded = (
        ()
        if brief is None
        else tuple(f.face_tag for f in brief.faces if f.role == "loaded")
    )
    if "clamped_faces" in args or "supported_faces" in args:
        clamped = _supports(
            [*args.get("clamped_faces", []), *args.get("supported_faces", [])],
            "clamped_faces and supported_faces",
            mesh,
        )
    elif brief_clamped:
        clamped = brief_clamped
        ctx.record_resolved_argument("clamped_faces", list(clamped))
    else:
        raise BriefError(
            "say which faces are held: pass clamped_faces (and supported_faces for "
            "pins and rollers) or save a design brief first"
        )
    supports: list[tuple[str, ...]] = [clamped]
    for alt in args.get("alternative_supports", []) or []:
        alt_tags = _supports(alt, "alternative_supports", mesh)
        if alt_tags not in supports:
            supports.append(alt_tags)

    max_faces = int(args.get("max_loaded_faces", 2))
    if "candidate_load_faces" in args:
        candidates = _faces(args["candidate_load_faces"], "candidate_load_faces", mesh)
    elif brief_loaded:
        candidates = brief_loaded
        ctx.record_resolved_argument("candidate_load_faces", list(candidates))
    else:
        held = {parse_support(t)[0] for s in supports for t in s}
        candidates = tuple(sorted(t for t in mesh.semantic_face_tags if t not in held))
        if len(candidates) > _MAX_CANDIDATE_FACES:
            raise BriefError(
                f"the part has {len(candidates)} free faces; name the faces that may "
                "carry the load in candidate_load_faces"
            )
        if len(candidates) > 6:
            max_faces = 1
        ctx.record_resolved_argument("candidate_load_faces", list(candidates))
        ctx.record_resolved_argument("max_loaded_faces", max_faces)
    hypotheses = enumerate_hypotheses(supports, candidates, max_faces=max_faces)

    allowable = float(
        args.get("allowable_von_mises_mpa", material.allowable_von_mises_mpa)
    )
    settings = TwinSettings(
        folds=int(args.get("folds", 5)),
        draws=int(args.get("draws", 200)),
        seed=int(args.get("seed", 0)),
        noise_sigma_strain=(
            None
            if args.get("noise_sigma_microstrain") is None
            else float(args["noise_sigma_microstrain"]) * 1.0e-6
        ),
        noise_sigma_mm=(
            None
            if args.get("noise_sigma_mm") is None
            else float(args["noise_sigma_mm"])
        ),
        model_error_fraction=float(args.get("model_error_fraction", 0.02)),
    )
    calibration = None
    if bool(args.get("use_calibration", True)):
        calibration = _load_calibration(ws, material)
    if calibration is not None and "model_error_fraction" in args:
        # A stated model error replaces the measured ones; only the scale stays.
        settings = dataclasses.replace(
            settings, response_scale=float(calibration["response_scale"])
        )
    elif calibration is not None:
        learned = calibrated_settings(calibration)
        settings = dataclasses.replace(
            settings,
            response_scale=learned.response_scale,
            model_error_fraction=learned.model_error_fraction,
            model_error_by_sensor=learned.model_error_by_sensor,
            influence=learned.influence,
            influence_error_by_sensor=learned.influence_error_by_sensor,
            between_test_scale=learned.between_test_scale,
            calibration_warning=learned.calibration_warning,
        )
        ctx.record_resolved_argument(
            "model_error_fraction", settings.model_error_fraction
        )
    return supports, list(hypotheses), settings, calibration, allowable


def _calibration_summary(
    ctx: HarnessContext,
    ws: Any,
    calibration: dict[str, Any] | None,
    settings: Any,
    args: Mapping[str, Any],
) -> dict[str, Any] | None:
    return (
        None
        if calibration is None
        else {
            "path": ctx.relative_path(ws.root / "identification" / _CALIBRATION_NAME),
            "receipt_sha256": calibration["receipt_sha256"],
            "response_scale": calibration["response_scale"],
            "model_error_fraction": calibration["model_error_fraction"],
            "cases": calibration["cases"],
            "tests": calibration.get("tests", 1),
            "learned_influences": sum(
                len(item.get("factors", {}))
                for item in calibration.get("influence", [])
            ),
            "between_test_scale": settings.between_test_scale,
            "between_test_scale_source": calibration.get("between_test_scale_source"),
            "used_as_measured": "model_error_fraction" not in args,
        }
    )


def _track_log(
    *,
    args: Mapping[str, Any],
    frames: Sequence[Mapping[str, Any]],
    hypotheses: Sequence[Any],
    models: Sequence[Any],
    operator: Any,
    plans: Sequence[Any],
    log: Any,
    settings: Any,
    summary: Mapping[str, Any],
    references: Sequence[Any],
    deadline: float,
) -> tuple[dict[str, Any], list[dict[str, Any]], list[dict[str, Any]], Any]:
    """Track the loads of the whole window with the explanation the twin chose most.

    Returns the tracking document, its frames at the replayed moments, the
    reference comparison on the smoothed loads, and the full result (or
    ``None`` when tracking was refused) for the CSV.
    """
    import time
    from collections import Counter

    import numpy as np

    from piginot.identify.replay import compare_references
    from piginot.identify.response import von_mises_from_voigt
    from piginot.identify.sensor_twin import (
        hypothesis_design,
        learned_rows,
        model_error_fractions,
    )
    from piginot.identify.tracking import (
        TRACKING_SCHEMA,
        TRACKING_SCOPE,
        TrackerModel,
        reference_frames,
        summarize_tracking,
        track_loads,
        track_rows,
        tracking_frames,
    )

    base: dict[str, Any] = {
        "schema": TRACKING_SCHEMA,
        "epistemic_scope": TRACKING_SCOPE,
    }
    chosen = Counter(
        str(fr["selected"])
        for fr in frames
        if fr["verdict"] == "IDENTIFIED" and fr.get("selected")
    )
    if not chosen:
        return (
            {
                **base,
                "status": "REFUSED",
                "reason": (
                    "no moment of the log was identified, so there is no explanation of "
                    "the readings to track; see the per-moment reasons"
                ),
            },
            [],
            [],
            None,
        )
    hyp_id, votes = chosen.most_common(1)[0]
    h = next(x for x in hypotheses if x.hypothesis_id == hyp_id)
    model = models[h.support_index]
    ids = [p.reading.sensor_id for p in plans]
    missing_noise = [p.reading.sensor_id for p in plans if p.sigma is None]
    if missing_noise:
        return (
            {
                **base,
                "status": "REFUSED",
                "reason": (
                    "tracking needs the noise of every channel and these have none: "
                    + ", ".join(missing_noise[:6])
                    + "; state noise_sigma_microstrain or noise_sigma_mm"
                ),
            },
            [],
            [],
            None,
        )
    learned = learned_rows(models, ids, h, settings)
    g, open_part = hypothesis_design(
        models, operator, ids, h, settings, learned=learned
    )
    largest = dict(summary.get("largest_load_n") or {})
    scale = []
    for c in h.columns:
        force = max(float(largest.get(c.face_tag, 0.0)), 0.01 * settings.prior_force_n)
        scale.append(
            force if c.kind == "force" else force / model.face_area_mm2(c.face_tag)
        )
    tracker = TrackerModel(
        g=g,
        noise_sigma=np.array([float(p.sigma) for p in plans]),
        model_error_fraction=model_error_fractions(ids, settings, learned),
        open_part=open_part,
        scale=np.asarray(scale, dtype=np.float64),
        kinds=np.array([p.reading.kind for p in plans]),
        sensor_ids=tuple(ids),
    )
    times = log.times_s
    keep = np.ones(times.size, dtype=bool)
    if args.get("start_s") is not None:
        keep &= times >= float(args["start_s"])
    if args.get("end_s") is not None:
        keep &= times <= float(args["end_s"])
    window = np.nonzero(keep)[0][:: int(args.get("every", 1))]
    rows = track_rows(times, window)
    y = np.stack(
        [
            np.asarray(log.columns[p.column], dtype=np.float64)[rows] * p.scale
            - p.offset
            for p in plans
        ],
        axis=1,
    )
    try:
        result = track_loads(
            tracker,
            y,
            np.asarray(times[rows], dtype=np.float64),
            false_alarm=float(args.get("fault_false_alarm", 1.0e-3)),
            deadline=deadline,
            clock=time.monotonic,
        )
    except TimeoutError:
        return (
            {
                **base,
                "status": "STOPPED",
                "reason": (
                    "tracking stopped at the call's time limit; narrow the window, "
                    "thin it with every, or replay fewer moments first"
                ),
            },
            [],
            [],
            None,
        )
    s_basis = np.stack([model.response(c)[1] for c in h.columns], axis=0)

    def peak_of(theta: Any) -> float:
        return float(von_mises_from_voigt(np.einsum("p,pnk->nk", theta, s_basis)).max())

    # Report at the replayed moments, so both answers line up on one time axis.
    pos = {int(r): k for k, r in enumerate(rows)}
    at = [pos[int(fr["row"])] for fr in frames if int(fr["row"]) in pos]
    sub = type(result)(
        times_s=result.times_s[at],
        filtered_mean=result.filtered_mean[at],
        filtered_cov=result.filtered_cov[at],
        smoothed_mean=result.smoothed_mean[at],
        smoothed_cov=result.smoothed_cov[at],
        steps=tuple(result.steps[k] for k in at),
        rate_share=result.rate_share,
        rate_per_step=result.rate_per_step,
        log_likelihood=result.log_likelihood,
        rate_grid=result.rate_grid,
        false_alarm=result.false_alarm,
        standardized_innovation=result.standardized_innovation[at],
    )
    t_frames = tracking_frames(
        sub,
        [int(rows[k]) for k in at],
        h.columns,
        model.face_area_mm2,
        model.face_normal,
        ids,
        peak_of,
    )
    track_summary = summarize_tracking(result, ids)
    for item in track_summary["consistency"]["biased_channels"]:
        item["sensor_id"] = ids[int(item["channel"])]
    if t_frames:
        worst = max(t_frames, key=lambda fr: fr["peak_von_mises_mpa"] or 0.0)
        k = t_frames.index(worst)
        rng = np.random.default_rng(int(args.get("seed", 0)))
        draws = rng.multivariate_normal(
            sub.smoothed_mean[k], sub.smoothed_cov[k], size=100, method="cholesky"
        )
        peaks = von_mises_from_voigt(np.einsum("dp,pnk->dnk", draws, s_basis)).max(
            axis=1
        )
        p05, p95 = (float(v) for v in np.percentile(peaks, [5.0, 95.0]))
        track_summary["highest_peak_von_mises"] = {
            "row": worst["row"],
            "t_s": worst["t_s"],
            "mean": worst["peak_von_mises_mpa"],
            "p05": p05,
            "p95": p95,
        }
    comparison = compare_references(reference_frames(t_frames), log, references)
    consistent = bool(track_summary["consistency"]["consistent"])
    doc = {
        **base,
        "status": "TRACKED" if consistent else "INCONSISTENT",
        "reason": None
        if consistent
        else (
            "the readings disagree with the stated noise and the random-walk load model "
            "more often than they should (see consistency); the bands are too narrow "
            "or a channel or the model is off"
        ),
        "explanation": {
            "hypothesis_id": h.hypothesis_id,
            "label": h.label(),
            "moments_choosing_it": int(votes),
            "moments_identified": int(sum(chosen.values())),
        },
        "rows_tracked": int(rows.size),
        "rows_in_window": int(window.size),
        "summary": track_summary,
        "references": comparison,
    }
    return doc, t_frames, comparison, result


def _tracking_csv(
    result: Any,
    tracking: Mapping[str, Any],
    models: Sequence[Any],
    hypotheses: Sequence[Any],
    plans: Sequence[Any],
) -> str:
    """Every tracked row: verdict, left-out sensors, smoothed load with its band, filtered load."""
    import csv
    import io

    from piginot.identify.tracking import face_loads

    hyp_id = tracking["explanation"]["hypothesis_id"]
    h = next(x for x in hypotheses if x.hypothesis_id == hyp_id)
    model = models[h.support_index]
    ids = [p.reading.sensor_id for p in plans]
    faces = list(dict.fromkeys(c.face_tag for c in h.columns))
    buf = io.StringIO()
    w = csv.writer(buf, lineterminator="\n")
    head = ["t_s", "verdict", "left_out"]
    for f in faces:
        head += [
            f"{f}_magnitude_n",
            f"{f}_magnitude_p05_n",
            f"{f}_magnitude_p95_n",
            f"{f}_filtered_magnitude_n",
        ]
    w.writerow(head)
    for k, st in enumerate(result.steps):
        sm = {
            ld["face_tag"]: ld
            for ld in face_loads(
                h.columns,
                result.smoothed_mean[k],
                result.smoothed_cov[k],
                model.face_area_mm2,
                model.face_normal,
            )
        }
        fi = {
            ld["face_tag"]: ld
            for ld in face_loads(
                h.columns,
                result.filtered_mean[k],
                result.filtered_cov[k],
                model.face_area_mm2,
                model.face_normal,
            )
        }
        line: list[Any] = [
            f"{float(result.times_s[k]):.9g}",
            st.verdict,
            " ".join(ids[j] for j in st.excluded),
        ]
        for f in faces:
            lo, hi = sm[f]["magnitude_90_n"]
            line += [
                f"{sm[f]['magnitude_n']:.6g}",
                f"{lo:.6g}",
                f"{hi:.6g}",
                f"{fi[f]['magnitude_n']:.6g}",
            ]
        w.writerow(line)
    return buf.getvalue()


def _tracking_note(tracking: Mapping[str, Any]) -> str:
    status = tracking["status"]
    if status in ("REFUSED", "STOPPED"):
        return f"Load tracking was not done: {tracking['reason']}."
    s = tracking["summary"]
    counts = s["verdicts"]
    faults = s["channel_faults"]
    text = (
        f"Load tracking over {tracking['rows_tracked']} rows: "
        f"{counts.get('TRACKED', 0) + counts.get('TRACKED_WITHOUT', 0)} tracked, "
        f"{counts.get('REFUSED', 0)} refused."
    )
    if faults:
        text += (
            " Sensors left out: "
            + ", ".join(
                f"{f['sensor_id']} ({f['moments_left_out']} moments"
                + (", from then on" if f["persistent"] else "")
                + ")"
                for f in faults[:4]
            )
            + "."
        )
    if status == "INCONSISTENT":
        text += " " + str(tracking["reason"]).capitalize() + "."
    biased = s["consistency"]["biased_channels"]
    if biased:
        text += (
            " Systematic offset against the model on "
            + ", ".join(str(b.get("sensor_id")) for b in biased[:4])
            + "; a calibration with known loads would measure it."
        )
    return text


def _register(reg: CapabilityRegistry) -> None:
    def _reconstruct(ctx: HarnessContext, args: Mapping[str, Any]) -> Mapping[str, Any]:
        from piginot.contracts import canonical_json_bytes
        from piginot.identify.response import (
            LinearPartModel,
            build_sensor_operator,
        )
        from piginot.identify.sensor_twin import (
            reconstruct,
        )
        from piginot.identify.sensors import read_sensor_file

        ws, mesh, brief, brief_doc = _load_context(ctx, args)
        readings_path = ctx.resolve_path(str(args["readings_path"]))
        obs = read_sensor_file(readings_path)
        material = _material(args, brief)
        supports, hypotheses, settings, calibration, allowable = _twin_setup(
            ctx, args, mesh, brief, ws, material
        )

        ctx.check_dofs(len(mesh.nodes) * 3)
        ctx.check_mesh_3d(mesh)
        # One factorization per support set; every unit load is a back-substitution on it.
        ctx.consume_fem_solves(len(supports))
        models = [
            LinearPartModel(
                mesh, material.youngs_modulus_mpa, material.poisson_ratio, s
            )
            for s in supports
        ]
        operator = build_sensor_operator(mesh, obs.readings)
        outcome = reconstruct(
            models,
            operator,
            obs,
            hypotheses,
            allowable_von_mises_mpa=allowable,
            settings=settings,
        )
        report = dict(outcome.report)
        report["part"] = {
            "workspace_dir": ctx.relative_path(ws.root),
            "geometry_id": None if brief is None else brief.geometry_id,
            "brief_sha256": None
            if brief_doc is None
            else str(brief_doc.get("brief_sha256")),
            "material": material.document(),
            "nodes": len(mesh.nodes),
        }
        report["readings_path"] = ctx.relative_path(readings_path)
        report["calibration"] = _calibration_summary(
            ctx, ws, calibration, settings, args
        )

        out_dir = ws.root / "identification"
        out_dir.mkdir(parents=True, exist_ok=True)
        report_path = out_dir / _REPORT_NAME
        report_path.write_bytes(canonical_json_bytes(report) + b"\n")
        ctx.record_artifact(report_path)

        ws.results_dir.mkdir(parents=True, exist_ok=True)
        fields_path = ws.results_dir / _FIELDS_NAME
        f = outcome.fields
        np.savez(
            fields_path,
            nodal_displacement=f["nodal_displacement"],
            nodal_von_mises_mpa=f["nodal_von_mises_mpa"],
            nodal_von_mises_std_mpa=f["nodal_von_mises_std_mpa"],
            nodal_displacement_std_mm=f["nodal_displacement_std_mm"],
            nodal_data_informed=f["nodal_data_informed"],
        )
        ctx.record_artifact(fields_path)
        latest = None
        if outcome.verdict.value == "IDENTIFIED":
            # Export, the viewer and the surrogate capabilities read the latest field.
            latest = ws.results_dir / "latest_fem_3d.npz"
            np.savez(
                latest,
                nodal_displacement=outcome.fields["nodal_displacement"],
                nodal_von_mises_mpa=outcome.fields["nodal_von_mises_mpa"],
            )
            ctx.record_artifact(latest)

        proposed = None
        if outcome.proposed_brief is not None:
            proposed = {
                "workspace_dir": ctx.relative_path(ws.root),
                "faces": outcome.proposed_brief["faces"],
                "material": material.document(),
                "safety_factor_target": (
                    1.5 if brief is None else float(brief.safety_factor_target)
                ),
                **(
                    {}
                    if brief is None or brief.load_cycles is None
                    else {"load_cycles": brief.load_cycles.as_stated()}
                ),
            }
        ctx.state_kv["last_3d_workspace"] = ctx.relative_path(ws.root)
        ctx.set_receipt(str(report["receipt_sha256"]))
        verdict = report["verdict"]
        if verdict == "IDENTIFIED":
            note = (
                "The field is now the workspace's latest result. To check the part against "
                "these loads, pass proposed_brief to cad.set_design_brief_3d and run "
                "certify.check_part_3d."
            )
        elif verdict == "AMBIGUOUS":
            note = (
                "Several explanations fit equally well, so nothing was written as the "
                "latest result. The reasons say which sensor would tell them apart."
            )
        else:
            note = "Nothing was written as the latest result. The reasons say what to change."
        return {
            **report,
            "workspace_dir": ctx.relative_path(ws.root),
            "report_path": ctx.relative_path(report_path),
            "fields_npz": ctx.relative_path(fields_path),
            "latest_fields_npz": None if latest is None else ctx.relative_path(latest),
            "proposed_brief": proposed,
            "note": note,
        }

    reg.register(
        CapabilitySpec(
            name="identify.reconstruct_from_sensors_3d",
            domain=CapabilityDomain.INGEST_VALIDATE,
            summary="Find the loads and the full stress field of a 3D part from a few sensor readings.",
            description=(
                "Reads strain gages, DIC points or a fibre line (CSV, or an observation "
                "JSON) and fits every candidate explanation, which face is loaded and "
                "whether by a force or a pressure, with exact linear FEM responses of the "
                "part. Explanations are compared on readings they did not see; the simplest "
                "of the equally good ones wins. Returns IDENTIFIED with the loads, their "
                "spread, the stress everywhere with its uncertainty and a proposed design "
                "brief; AMBIGUOUS when several explanations fit equally; or REFUSED with the "
                "reason (too few readings, a load the sensors cannot see, a misfit beyond the "
                "noise, or a result beyond yield or small strain). Clamped faces and "
                "candidate load faces default to the design brief."
            ),
            input_schema={
                "type": "object",
                "required": ["readings_path"],
                "properties": {
                    **_RECONSTRUCT_PROPERTIES,
                },
                "additionalProperties": False,
            },
            cost_class=CostClass.SOLVER_ORACLE,
            default_fem_solves=1,
            tags=("identify", "3d", "sensors", "digital-twin", "inverse", "brief"),
            epistemic_scope=(
                "Numerical inference under a linear-elastic FEM model of the part with the "
                "stated supports and material: the loads and field that best explain the "
                "readings, with their spread. Not a measurement of the field and not an "
                "experimental validation. Holds only in the elastic, small-strain range "
                "and only for the explanations that were tested."
            ),
        ),
        _reconstruct,
    )

    def _replay(ctx: HarnessContext, args: Mapping[str, Any]) -> Mapping[str, Any]:
        import csv
        import io
        import time

        from piginot.contracts import canonical_json_bytes
        from piginot.identify.contracts import identification_receipt
        from piginot.identify.replay import (
            REPLAY_SCHEMA,
            REPLAY_SCOPE,
            ReferenceLoad,
            compare_references,
            frame_observation,
            plan_channels,
            read_sensor_log,
            replay,
            select_frames,
            summarize,
        )
        from piginot.identify.response import LinearPartModel, build_sensor_operator
        from piginot.identify.sensor_twin import reconstruct
        from piginot.identify.sensors import read_sensor_file, write_gage_table

        started = time.monotonic()
        ws, mesh, brief, brief_doc = _load_context(ctx, args)
        layout_path = ctx.resolve_path(str(args["layout_path"]))
        log_path = ctx.resolve_path(str(args["log_path"]))
        layout = read_sensor_file(layout_path)
        log = read_sensor_log(log_path)
        material = _material(args, brief)
        supports, hypotheses, settings, calibration, allowable = _twin_setup(
            ctx,
            {**args, "draws": int(args.get("draws", 100))},
            mesh,
            brief,
            ws,
            material,
        )
        references = [
            ReferenceLoad(
                face_tag=str(r["face_tag"]),
                column=str(r["column"]),
                unit=str(r.get("unit", "N")),
                component=str(r.get("component", "magnitude")),
            )
            for r in args.get("reference_loads", []) or []
        ]
        for ref in references:
            ref.scale_to_n()
            _faces([ref.face_tag], "reference_loads face_tag", mesh)
        rows, in_window = select_frames(
            log.times_s,
            start_s=args.get("start_s"),
            end_s=args.get("end_s"),
            every=int(args.get("every", 1)),
            max_frames=int(args.get("max_frames", 200)),
        )
        plans = plan_channels(
            layout,
            log,
            strain_unit=str(args.get("strain_unit", "microstrain")),
            displacement_unit=str(args.get("displacement_unit", "mm")),
            zero_at_start=bool(args.get("zero_at_start", False)),
            noise_sigma_strain=None
            if args.get("noise_sigma_microstrain") is None
            else float(args["noise_sigma_microstrain"]) * 1.0e-6,
            noise_sigma_mm=None
            if args.get("noise_sigma_mm") is None
            else float(args["noise_sigma_mm"]),
        )

        ctx.check_dofs(len(mesh.nodes) * 3)
        ctx.check_mesh_3d(mesh)
        # One factorization per support set, shared by every moment of the log.
        ctx.consume_fem_solves(len(supports))
        models = [
            LinearPartModel(
                mesh, material.youngs_modulus_mpa, material.poisson_ratio, s
            )
            for s in supports
        ]
        operator = build_sensor_operator(mesh, tuple(p.reading for p in plans))

        def _one(obs: Any) -> Mapping[str, Any]:
            return reconstruct(
                models,
                operator,
                obs,
                hypotheses,
                allowable_von_mises_mpa=allowable,
                settings=settings,
            ).report

        track = bool(args.get("track_loads", False))
        limit_s = float(ctx.harness.budget.max_call_wall_time_s)
        deadline = started + limit_s * (
            _REPLAY_TIME_SHARE_WITH_TRACKING if track else _REPLAY_TIME_SHARE
        )
        frames, stopped = replay(
            plans, log, [int(r) for r in rows], _one, deadline=deadline
        )
        summary = summarize(frames)
        comparison = compare_references(frames, log, references)
        tracking: dict[str, Any] | None = None
        track_result: Any = None
        if track:
            tracking, tracking_frames_, _, track_result = _track_log(
                args=args,
                frames=frames,
                hypotheses=hypotheses,
                models=models,
                operator=operator,
                plans=plans,
                log=log,
                settings=settings,
                summary=summary,
                references=references,
                deadline=started + _REPLAY_TIME_SHARE * limit_s,
            )
            tracking["frames"] = tracking_frames_

        out_dir = ws.root / "identification"
        out_dir.mkdir(parents=True, exist_ok=True)
        peak_path = None
        peak = summary["highest_peak_von_mises"]
        when = (
            ""
            if peak is None
            else f"row {peak['row']}"
            if log.time_column is None
            else f"t = {peak['t_s']:g} s (row {peak['row']})"
        )
        if peak is not None:
            obs = frame_observation(plans, log, int(peak["row"]))
            if obs is not None:
                peak_path = out_dir / _REPLAY_PEAK_NAME
                write_gage_table(
                    peak_path,
                    obs.readings,
                    comment=(
                        f"Readings of {log.source.get('file', 'the log')} at "
                        f"{when}, the moment of the "
                        "highest identified stress, from identify.replay_sensor_log_3d."
                    ),
                )
                ctx.record_artifact(peak_path)

        doc: dict[str, Any] = {
            "schema": REPLAY_SCHEMA,
            "part": {
                "workspace_dir": ctx.relative_path(ws.root),
                "geometry_id": None if brief is None else brief.geometry_id,
                "brief_sha256": None
                if brief_doc is None
                else str(brief_doc.get("brief_sha256")),
                "material": material.document(),
                "nodes": len(mesh.nodes),
            },
            "layout_path": ctx.relative_path(layout_path),
            "log": {
                **dict(log.source),
                "path": ctx.relative_path(log_path),
                "rows": log.rows,
                "time_column": log.time_column,
                "columns": sorted(log.columns),
            },
            "window": {
                "start_s": args.get("start_s"),
                "end_s": args.get("end_s"),
                "every": int(args.get("every", 1)),
                "max_frames": int(args.get("max_frames", 200)),
                "rows_in_window": in_window,
                "moments_selected": len(rows),
                "moments_replayed": len(frames),
                "stopped_at_time_limit": stopped,
            },
            "channels": [
                {
                    "sensor_id": p.reading.sensor_id,
                    "column": p.column,
                    "kind": p.reading.kind,
                    "zero_offset": p.offset,
                    "sigma": p.sigma,
                    "sigma_source": p.sigma_source,
                }
                for p in plans
            ],
            "supports": [list(s) for s in supports],
            "explanations_tested": len(hypotheses),
            "allowable_von_mises_mpa": allowable,
            "calibration": _calibration_summary(ctx, ws, calibration, settings, args),
            "summary": summary,
            "warnings": [w for w in (settings.calibration_warning,) if w is not None],
            "references": comparison,
            "frames": frames,
            "peak_readings_path": None
            if peak_path is None
            else ctx.relative_path(peak_path),
            "epistemic_scope": REPLAY_SCOPE,
            "experimental_validation": False,
        }
        if tracking is not None:
            doc["tracking"] = tracking
        doc["receipt_sha256"] = identification_receipt(doc)
        json_path = out_dir / _REPLAY_NAME
        json_path.write_bytes(canonical_json_bytes(doc) + b"\n")
        ctx.record_artifact(json_path)

        faces = sorted({ld["face_tag"] for fr in frames for ld in fr["loads"]})
        buf = io.StringIO()
        w = csv.writer(buf, lineterminator="\n")
        head = ["t_s", "row", "verdict"]
        for f in faces:
            head += [f"{f}_fx_n", f"{f}_fy_n", f"{f}_fz_n", f"{f}_magnitude_n"]
        head += [
            "peak_von_mises_mpa",
            "peak_von_mises_p95_mpa",
            "safety_factor",
            "reason",
        ]
        w.writerow(head)
        for fr in frames:
            line: list[Any] = [fr["t_s"], fr["row"], fr["verdict"]]
            by_face = {ld["face_tag"]: ld for ld in fr["loads"]}
            for f in faces:
                ld = by_face.get(f)
                vec = None if ld is None else ld.get("force_n")
                line += ["", "", ""] if vec is None else [f"{v:.6g}" for v in vec]
                mag = None if ld is None else ld.get("magnitude_n")
                line.append("" if mag is None else f"{mag:.6g}")
            pv = fr["peak_von_mises_mpa"] or {}
            sf = fr.get("safety_factor")
            line += [
                "" if pv.get("mean") is None else f"{pv['mean']:.6g}",
                "" if pv.get("p95") is None else f"{pv['p95']:.6g}",
                "" if sf is None else f"{sf:.6g}",
                fr.get("reason") or "",
            ]
            w.writerow(line)
        csv_path = out_dir / _REPLAY_CSV_NAME
        csv_path.write_text(buf.getvalue(), encoding="utf-8")
        ctx.record_artifact(csv_path)
        track_csv_path = None
        if track_result is not None and tracking is not None:
            track_csv_path = out_dir / _TRACK_CSV_NAME
            track_csv_path.write_text(
                _tracking_csv(track_result, tracking, models, hypotheses, plans),
                encoding="utf-8",
            )
            ctx.record_artifact(track_csv_path)
            tracking["csv_path"] = ctx.relative_path(track_csv_path)

        ctx.state_kv["last_3d_workspace"] = ctx.relative_path(ws.root)
        ctx.set_receipt(str(doc["receipt_sha256"]))
        counts = summary["verdicts"]
        parts = [f"{n} {v.lower()}" for v, n in sorted(counts.items())]
        note = f"{len(frames)} moments replayed: {', '.join(parts) or 'none'}."
        if stopped:
            note += (
                f" The call stopped at its time limit after {len(frames)} of {len(rows)} "
                "moments; narrow the window or lower max_frames to replay the rest."
            )
        if tracking is not None:
            note += " " + _tracking_note(tracking)
        if peak_path is not None:
            note += (
                f" The highest stress was at {when}. To see that moment's "
                "field and check the part against it, pass peak_readings_path as "
                "readings_path to identify.reconstruct_from_sensors_3d."
            )
        return {
            **{k: v for k, v in doc.items() if k != "frames"},
            "frames": frames,
            "workspace_dir": ctx.relative_path(ws.root),
            "report_path": ctx.relative_path(json_path),
            "csv_path": ctx.relative_path(csv_path),
            "note": note,
        }

    _schema: dict[str, Any] = {
        "type": "object",
        "required": ["layout_path", "log_path"],
        "properties": {
            "workspace_dir": {"type": "string"},
            "layout_path": {
                "type": "string",
                "description": (
                    "Sensor file in the project that says where each sensor sits (gage "
                    "table, DIC points, fibre line or observation JSON). Its values are "
                    "not used; the log gives them."
                ),
            },
            "log_path": {
                "type": "string",
                "description": (
                    "CSV in the project with one row per moment: an optional time column "
                    "(t_s, time_s, time or t) and one column per sensor id of the layout. "
                    "Other columns, such as load cells, may be named in reference_loads."
                ),
            },
            "strain_unit": {
                "type": "string",
                "enum": ["microstrain", "ue", "strain", "mm/m", "%"],
                "default": "microstrain",
            },
            "displacement_unit": {
                "type": "string",
                "enum": ["mm", "m", "um", "µm", "micron", "in"],
                "default": "mm",
            },
            "zero_at_start": {
                "type": "boolean",
                "default": False,
                "description": "Subtract each channel's first reading, for logs that start loaded at an offset.",
            },
            "start_s": {"type": "number"},
            "end_s": {"type": "number"},
            "every": {"type": "integer", "minimum": 1, "default": 1},
            "max_frames": {
                "type": "integer",
                "minimum": 1,
                "maximum": _REPLAY_MAX_FRAMES,
                "default": 200,
                "description": "Moments to replay at most; a longer window is thinned evenly.",
            },
            "track_loads": {
                "type": "boolean",
                "default": False,
                "description": (
                    "Also track the loads across the whole log with a Kalman filter and "
                    "smoother: neighbouring moments inform each other, the load-change "
                    "rate is fitted to the log, and a sensor that disagrees with the "
                    "others is left out for that moment and flagged. Uses the "
                    "explanation the per-moment twin chose most often."
                ),
            },
            "fault_false_alarm": {
                "type": "number",
                "minimum": 1.0e-6,
                "maximum": 0.1,
                "default": 0.001,
                "description": (
                    "With track_loads: the chance that a healthy moment is taken for a "
                    "disagreement (the chi-square test's level)."
                ),
            },
            "reference_loads": {
                "type": "array",
                "maxItems": 6,
                "description": (
                    "Log columns that measured a load, such as a load cell, compared "
                    "with the identified load on a face after the replay. The twin "
                    "never sees them."
                ),
                "items": {
                    "type": "object",
                    "required": ["face_tag", "column"],
                    "properties": {
                        "face_tag": {"type": "string"},
                        "column": {"type": "string"},
                        "unit": {
                            "type": "string",
                            "enum": ["N", "kN", "MN", "lbf"],
                            "default": "N",
                        },
                        "component": {
                            "type": "string",
                            "enum": ["magnitude", "x", "y", "z"],
                            "default": "magnitude",
                        },
                    },
                    "additionalProperties": False,
                },
            },
        },
        "additionalProperties": False,
    }
    for key in (
        "clamped_faces",
        "supported_faces",
        "alternative_supports",
        "candidate_load_faces",
        "max_loaded_faces",
        "material",
        "allowable_von_mises_mpa",
        "noise_sigma_microstrain",
        "noise_sigma_mm",
        "model_error_fraction",
        "folds",
        "draws",
        "seed",
        "use_calibration",
    ):
        _schema["properties"][key] = _RECONSTRUCT_PROPERTIES[key]
    _schema["properties"]["draws"] = {
        **_RECONSTRUCT_PROPERTIES["draws"],
        "default": 100,
    }

    reg.register(
        CapabilitySpec(
            name="identify.replay_sensor_log_3d",
            domain=CapabilityDomain.INGEST_VALIDATE,
            summary="Replay a sensor log over time through the Sensor Twin: the loads and stress at every moment.",
            description=(
                "Takes a log of the part's sensors over time (one CSV row per moment, one "
                "column per sensor of a layout file) and reads every selected moment with "
                "the same twin as identify.reconstruct_from_sensors_3d, on one FEM "
                "factorization, with the calibration of the part when there is one. "
                "Returns, for each moment, IDENTIFIED with the loads and their 90% band, "
                "AMBIGUOUS or REFUSED with the reason, the peak stress over time, and an "
                "optional comparison with load-cell columns the twin never saw. Writes a "
                "JSON report, a CSV of the loads over time and the readings of the "
                "highest-stress moment, ready for identify.reconstruct_from_sensors_3d. "
                "With track_loads, also reads the whole log together (Kalman filter and "
                "smoother with a fitted load-change rate), leaves out a sensor that "
                "disagrees with the others and names it, and checks the noise model."
            ),
            input_schema=_schema,
            cost_class=CostClass.SOLVER_ORACLE,
            default_fem_solves=1,
            tags=(
                "identify",
                "3d",
                "sensors",
                "digital-twin",
                "inverse",
                "time-series",
                "monitoring",
            ),
            epistemic_scope=REPLAY_SCOPE_TEXT,
        ),
        _replay,
    )

    def _calibrate(ctx: HarnessContext, args: Mapping[str, Any]) -> Mapping[str, Any]:
        from piginot.contracts import canonical_json_bytes
        from piginot.identify.response import LinearPartModel, LoadColumn
        from piginot.identify.sensor_twin import (
            KnownLoadCase,
            calibrate,
            short_calibration_warning,
        )
        from piginot.identify.sensors import is_simulated, read_sensor_file
        from piginot.ui.workbench_3d.brief_3d import BriefError

        ws, mesh, brief, brief_doc = _load_context(ctx, args)
        material = _material(args, brief)
        default_support = _brief_supports(brief)
        raw_cases = args["cases"]
        models: dict[tuple[str, ...], Any] = {}
        specs: list[tuple[Any, tuple[str, ...], list[Any], str, str]] = []
        for i, case in enumerate(raw_cases):
            if "clamped_faces" in case or "supported_faces" in case:
                support = _supports(
                    [*case.get("clamped_faces", []), *case.get("supported_faces", [])],
                    f"cases[{i}] supports",
                    mesh,
                )
            elif default_support:
                support = default_support
            else:
                raise BriefError(
                    f"cases[{i}]: say how the part was held, or save a design brief first"
                )
            path = ctx.resolve_path(str(case["readings_path"]))
            ctx.record_input(path, ArtifactKind.SENSOR_READINGS)
            obs = read_sensor_file(path)
            loads = _known_loads(
                case.get("loads"), brief, float(case.get("load_scale", 1.0)), mesh
            )
            specs.append(
                (
                    obs,
                    support,
                    loads,
                    ctx.relative_path(path),
                    str(case.get("test", "")),
                )
            )
            models.setdefault(support, None)
        ctx.check_dofs(len(mesh.nodes) * 3)
        ctx.check_mesh_3d(mesh)
        ctx.consume_fem_solves(len(models))
        for support in models:
            models[support] = LinearPartModel(
                mesh, material.youngs_modulus_mpa, material.poisson_ratio, support
            )
        cases: list[KnownLoadCase] = []
        provenance: list[dict[str, Any]] = []
        for obs, support, loads, rel, test in specs:
            model = models[support]
            cols: list[LoadColumn] = []
            amps: list[float] = []
            for f in loads:
                if f.force_n is not None:
                    for comp, val in zip("xyz", f.force_n, strict=True):
                        cols.append(LoadColumn(f.face_tag, "force", comp))
                        amps.append(float(val))
                else:
                    cols.append(LoadColumn(f.face_tag, "pressure"))
                    amps.append(float(f.pressure_mpa or 0.0))
            cases.append(KnownLoadCase(obs, model, tuple(cols), tuple(amps), test))
            provenance.append(
                {
                    "readings_path": rel,
                    # Only a measurement says something about the real part.
                    "simulated": is_simulated(ctx.resolve_path(rel)),
                    "test": test,
                    "observation_sha256": obs.observation_sha256,
                    "held_faces": list(support),
                    "loads": [
                        {k: v for k, v in f.document().items() if v is not None}
                        for f in loads
                    ],
                }
            )
        doc = calibrate(cases)
        preview = ws.load_preview()
        doc.pop("receipt_sha256")
        doc.update(
            {
                "geometry_id": None if preview is None else str(preview["geometry_id"]),
                "brief_sha256": None
                if brief_doc is None
                else str(brief_doc.get("brief_sha256")),
                "youngs_modulus_mpa": float(material.youngs_modulus_mpa),
                "poisson_ratio": float(material.poisson_ratio),
                "known_load_cases": provenance,
                "experimental_validation": False,
            }
        )
        from piginot.identify.contracts import identification_receipt

        doc["receipt_sha256"] = identification_receipt(doc)
        out_dir = ws.root / "identification"
        out_dir.mkdir(parents=True, exist_ok=True)
        path = out_dir / _CALIBRATION_NAME
        path.write_bytes(canonical_json_bytes(doc) + b"\n")
        ctx.record_artifact(path)
        ctx.state_kv["last_3d_workspace"] = ctx.relative_path(ws.root)
        ctx.set_receipt(str(doc["receipt_sha256"]))
        scale = float(doc["response_scale"])
        pairs = sum(len(item["factors"]) for item in doc["influence"])
        between = 100.0 * float(doc["between_test_scale"])
        between_how = (
            "measured"
            if str(doc["between_test_scale_source"]).startswith("measured")
            else "assumed until a second test on the same supports measures it"
        )
        short = short_calibration_warning(doc)
        return {
            **doc,
            "warnings": [] if short is None else [short],
            "workspace_dir": ctx.relative_path(ws.root),
            "calibration_path": ctx.relative_path(path),
            "note": (
                f"The part reads {scale:.3f} times what the model predicts, and the model "
                f"is off by about {100 * float(doc['model_error_fraction']):.1f}% of a "
                f"reading after that. The test also showed how its loads reach the "
                f"sensors ({pairs} load-sensor pairs), leaving "
                f"{100 * float(doc['influence_error_fraction']):.1f}% of a reading. The "
                f"bands allow {between:.1f}% for a change of the whole response from one "
                f"test to the next ({between_how}). identify.reconstruct_from_sensors_3d "
                "now uses all of this for this part."
            ),
        }

    reg.register(
        CapabilitySpec(
            name="identify.calibrate_sensor_twin_3d",
            domain=CapabilityDomain.INGEST_VALIDATE,
            summary="Measure how far the part's model is from the part, from readings under known loads.",
            description=(
                "Takes one or more readings files taken while known loads acted on the "
                "part (a proof-load or lab test with load cells) and compares them with "
                "the model's prediction for those loads. Returns one response scale (the "
                "part reads this many times what the model predicts) and the model error "
                "left after it, as a share of each reading; where the test varied a load "
                "enough, how that load reaches each sensor; and how much the whole "
                "response may change from one test to the next (measured when two or "
                "more tests share the supports, assumed otherwise). The sensor twin of "
                "this part then uses all of it, so its bands carry the real model error "
                "instead of an assumed 2%. Loads default to the design brief's, times "
                "load_scale. Load the faces one after another in the test (as with "
                "jacks), so the twin can learn each one."
            ),
            input_schema={
                "type": "object",
                "required": ["cases"],
                "properties": {
                    "workspace_dir": {"type": "string"},
                    "cases": {
                        "type": "array",
                        "minItems": 1,
                        "maxItems": 500,
                        "items": {
                            "type": "object",
                            "required": ["readings_path"],
                            "properties": {
                                "readings_path": {"type": "string"},
                                "loads": {
                                    "type": "array",
                                    "items": {
                                        "type": "object",
                                        "required": ["face_tag"],
                                        "properties": {
                                            "face_tag": {"type": "string"},
                                            "force_n": {
                                                "type": "array",
                                                "items": {"type": "number"},
                                                "minItems": 3,
                                                "maxItems": 3,
                                            },
                                            "pressure_mpa": {"type": "number"},
                                        },
                                    },
                                    "description": "The known loads; the brief's loads when left out.",
                                },
                                "load_scale": {
                                    "type": "number",
                                    "default": 1.0,
                                    "description": "Factor on the brief's loads, for a test at part of the design load.",
                                },
                                "clamped_faces": _FACE_LIST,
                                "supported_faces": _SUPPORT_LIST,
                                "test": {
                                    "type": "string",
                                    "description": (
                                        "Name of the test this case was read in. Two or "
                                        "more tests on the same supports measure how much "
                                        "the part changes from one test to the next."
                                    ),
                                },
                            },
                            "additionalProperties": False,
                        },
                    },
                    "material": _MATERIAL,
                },
                "additionalProperties": False,
            },
            cost_class=CostClass.SOLVER_ORACLE,
            default_fem_solves=1,
            tags=("identify", "3d", "sensors", "digital-twin", "calibration"),
            epistemic_scope=(
                "A comparison of readings with the linear-elastic model of the part under "
                "the stated loads and supports. It sizes the model error for the sensor "
                "twin; it is not an experimental validation of the model."
            ),
        ),
        _calibrate,
    )

    def _simulate(ctx: HarnessContext, args: Mapping[str, Any]) -> Mapping[str, Any]:
        from piginot.identify.response import (
            LinearPartModel,
            LoadColumn,
            build_sensor_operator,
        )
        from piginot.identify.sensor_twin import place_sensors, simulate_readings
        from piginot.identify.sensors import SIMULATED, write_gage_table
        from piginot.ui.workbench_3d.brief_3d import BriefError

        ws, mesh, brief, _ = _load_context(ctx, args)
        if brief is None:
            raise FileNotFoundError(
                "simulated readings follow the design brief; call cad.set_design_brief_3d first"
            )
        clamped = _brief_supports(brief)
        loaded = [f for f in brief.faces if f.role == "loaded"]
        if not clamped or not loaded:
            raise BriefError(
                "the design brief needs a held face (clamped or supported) and a loaded face"
            )
        scale = float(args.get("load_scale", 1.0))
        columns: list[LoadColumn] = []
        amplitudes: list[float] = []
        truth: list[dict[str, Any]] = []
        for f in loaded:
            if f.force_n is not None:
                for comp, val in zip("xyz", f.force_n, strict=True):
                    columns.append(LoadColumn(f.face_tag, "force", comp))
                    amplitudes.append(scale * float(val))
                truth.append(
                    {
                        "face_tag": f.face_tag,
                        "force_n": [scale * float(v) for v in f.force_n],
                    }
                )
            else:
                columns.append(LoadColumn(f.face_tag, "pressure"))
                amplitudes.append(scale * float(f.pressure_mpa or 0.0))
                truth.append(
                    {
                        "face_tag": f.face_tag,
                        "pressure_mpa": scale * float(f.pressure_mpa or 0.0),
                    }
                )

        kind = str(args.get("kind", "strain"))
        count = int(args.get("count", 12))
        seed = int(args.get("seed", 0))
        exclude = list(clamped)
        if not bool(args.get("allow_on_loaded_faces", False)):
            exclude += [f.face_tag for f in loaded]
        ctx.check_dofs(len(mesh.nodes) * 3)
        ctx.check_mesh_3d(mesh)
        ctx.consume_fem_solves(1)
        model = LinearPartModel(
            mesh,
            brief.material.youngs_modulus_mpa,
            brief.material.poisson_ratio,
            clamped,
        )
        placed = place_sensors(
            model,
            columns,
            amplitudes,
            count=count,
            kind=kind,
            exclude_faces=exclude,
            gage_length_mm=float(args.get("gage_length_mm", 5.0)),
            seed=seed,
        )
        operator = build_sensor_operator(mesh, placed)
        clean = simulate_readings(model, operator, columns, amplitudes)
        sigma = (
            float(args.get("noise_sigma_microstrain", 2.0)) * 1.0e-6
            if kind == "strain"
            else float(args.get("noise_sigma_mm", 0.001))
        )
        rng = np.random.default_rng(seed)
        noisy = clean + rng.normal(size=clean.size) * sigma
        state_sigma = bool(args.get("state_sigma", True))
        readings = [
            dataclasses.replace(r, value=float(v), sigma=sigma if state_sigma else None)
            for r, v in zip(placed, noisy, strict=True)
        ]
        out_raw = args.get("output_path")
        out_path = (
            ctx.resolve_path(str(out_raw))
            if isinstance(out_raw, str) and out_raw.strip()
            else ws.root / "identification" / "simulated_readings.csv"
        )
        if out_path.suffix.lower() != ".csv":
            raise BriefError("output_path must end in .csv")
        out_path.parent.mkdir(parents=True, exist_ok=True)
        loads_text = "; ".join(
            f"{t['face_tag']}: "
            + (
                f"force {', '.join(f'{v:.4g}' for v in t['force_n'])} N"
                if "force_n" in t
                else f"pressure {t['pressure_mpa']:.4g} MPa"
            )
            for t in truth
        )
        write_gage_table(
            Path(out_path),
            readings,
            comment=(
                f"{SIMULATED} Made by "
                "identify.simulate_sensor_readings_3d from the design brief.\n"
                f"Loads used: {loads_text}\n"
                f"Noise: {sigma:.3g} {'strain' if kind == 'strain' else 'mm'} (seed {seed})"
            ),
        )
        ctx.record_artifact(out_path)
        ctx.state_kv["last_3d_workspace"] = ctx.relative_path(ws.root)
        return {
            "workspace_dir": ctx.relative_path(ws.root),
            "readings_path": ctx.relative_path(out_path),
            "count": len(readings),
            "requested": count,
            "warnings": (
                []
                if len(readings) >= count
                else [
                    f"only {len(readings)} of {count} sensors fit on the free faces, clear "
                    "of the held faces; a finer mesh or a larger part leaves more room"
                ]
            ),
            "kind": kind,
            "noise_sigma": sigma,
            "loads_used": truth,
            "sensors": [
                {
                    "sensor_id": r.sensor_id,
                    "position_mm": list(r.position_mm),
                    "direction": list(r.direction),
                    "value": r.value,
                }
                for r in readings
            ],
            "simulated": True,
            "note": (
                "These readings come from the model, not from the part. Run "
                "identify.reconstruct_from_sensors_3d on them to see whether this sensor "
                "layout is enough to recover the loads."
            ),
        }

    reg.register(
        CapabilitySpec(
            name="identify.simulate_sensor_readings_3d",
            domain=CapabilityDomain.INGEST_VALIDATE,
            summary="Place sensors on the 3D part and write the readings its design brief would give.",
            description=(
                "Spreads strain gages (or displacement sensors) over the free faces, each "
                "along the direction the briefed load strains it most, and writes the "
                "readings with noise to a gage-table CSV. Use it to try a sensor layout "
                "before bonding anything, or to see the sensor twin work without hardware. "
                "The file says it is simulated."
            ),
            input_schema={
                "type": "object",
                "properties": {
                    "workspace_dir": {"type": "string"},
                    "count": {
                        "type": "integer",
                        "minimum": 1,
                        "maximum": 200,
                        "default": 12,
                    },
                    "kind": {
                        "type": "string",
                        "enum": ["strain", "displacement"],
                        "default": "strain",
                    },
                    "gage_length_mm": {
                        "type": "number",
                        "minimum": 0,
                        "maximum": 100,
                        "default": 5.0,
                    },
                    "noise_sigma_microstrain": {
                        "type": "number",
                        "minimum": 0,
                        "default": 2.0,
                    },
                    "noise_sigma_mm": {
                        "type": "number",
                        "minimum": 0,
                        "default": 0.001,
                    },
                    "state_sigma": {
                        "type": "boolean",
                        "default": True,
                        "description": "Write the noise level into the file, as a calibrated gage would state it.",
                    },
                    "load_scale": {
                        "type": "number",
                        "exclusiveMinimum": 0,
                        "default": 1.0,
                    },
                    "allow_on_loaded_faces": {"type": "boolean", "default": False},
                    "seed": {"type": "integer", "minimum": 0, "default": 0},
                    "output_path": {"type": "string"},
                },
                "additionalProperties": False,
            },
            cost_class=CostClass.SOLVER_ORACLE,
            default_fem_solves=1,
            tags=("identify", "3d", "sensors", "simulate", "sensor-layout"),
            epistemic_scope=(
                "Synthetic data from the linear-elastic model of the briefed part. Not a "
                "measurement; a reconstruction from it shows only that the layout can "
                "recover the loads under the same model."
            ),
        ),
        _simulate,
    )


def _unknown_wear(proposed: Mapping[str, Any]) -> str | None:
    """What to ask when the load comes again and the material's S-N curve is not known."""
    from piginot.ui.workbench_3d.brief_3d import BriefError, MaterialBrief, cycles_from

    if "load_cycles" not in proposed or "material" not in proposed:
        return None
    try:
        cycles_from(
            proposed["load_cycles"], MaterialBrief.from_document(proposed["material"])
        )
    except BriefError as exc:
        return f"The load cycles were left out. {exc}"
    return None


def _register_statement(reg: CapabilityRegistry) -> None:
    def _propose(ctx: HarnessContext, args: Mapping[str, Any]) -> Mapping[str, Any]:
        from piginot.identify.requirement_text import blank, read_requirements
        from piginot.identify.statement import read_statement
        from piginot.ui.workbench_3d.brief_3d import describe_faces, load_design_brief

        ws = _workspace(ctx, args)
        if ws.load_preview() is None:
            raise FileNotFoundError(
                "no 3D geometry in this workspace; call cad.import_3d or "
                "cad.generate_sample_3d first"
            )
        faces = describe_faces(ws)
        text = str(args["text"])
        # Requirements first: "stiffness 180-220 N/mm" is a window, not a line load,
        # so its words are blanked (offsets kept) before the load case is read.
        wanted = read_requirements(text)
        doc = read_statement(blank(text, wanted["blank_spans"]), faces)
        proposed = dict(doc["proposed_brief"])
        current = load_design_brief(ws)
        kept: list[str] = []
        if current is not None and bool(args.get("keep_current_brief", True)):
            brief = current[0]
            faces_out = list(proposed.get("faces", []))
            if not any(f["role"] == "clamped" for f in faces_out):
                loaded_now = {f["face_tag"] for f in faces_out}
                held = [
                    f.face_tag
                    for f in brief.faces
                    if f.role == "clamped" and f.face_tag not in loaded_now
                ]
                if held:
                    faces_out = [
                        {"face_tag": t, "role": "clamped"} for t in held
                    ] + faces_out
                    kept.append(
                        "the clamped faces were kept from the current brief: "
                        + ", ".join(held)
                    )
            if not any(f["role"] == "loaded" for f in faces_out):
                old_loads = [f.document() for f in brief.faces if f.role == "loaded"]
                faces_out += [
                    {k: v for k, v in f.items() if v is not None} for f in old_loads
                ]
                if old_loads:
                    kept.append("the loads were kept from the current brief")
            # A pin belongs to the hole, not to the size of the force that is said anew.
            pinned = {f.face_tag for f in brief.faces if f.pin}
            said = [
                f
                for f in faces_out
                if f["face_tag"] in pinned and "force_n" in f and not f.get("pin")
            ]
            if said:
                faces_out = [{**f, "pin": True} if f in said else f for f in faces_out]
                kept.append(
                    "a pin still gives the force on "
                    + ", ".join(f["face_tag"] for f in said)
                )
            proposed["faces"] = faces_out
            if "material" not in proposed:
                proposed["material"] = brief.material.document()
                kept.append(
                    f"the material was kept from the current brief ({brief.material.name})"
                )
            if "safety_factor_target" not in proposed:
                proposed["safety_factor_target"] = float(brief.safety_factor_target)
            if "load_cycles" not in proposed and brief.load_cycles is not None:
                proposed["load_cycles"] = brief.load_cycles.as_stated()
                kept.append("the load cycles were kept from the current brief")
        if kept:
            covered = {"clamped faces", "loads", "material"}
            doc["missing"] = [m for m in doc["missing"] if m not in covered]
            doc["assumptions"] = [*doc["assumptions"], *kept]
            doc["questions"] = [
                q
                for q in doc["questions"]
                if not q.startswith(
                    (
                        "Which face of the part is held",
                        "What is the part made of",
                        "Which face carries the load",
                    )
                )
            ]
            if not doc["missing"]:
                doc["status"] = "NEEDS_CONFIRMATION"
        if (unknown := _unknown_wear(proposed)) is not None:
            del proposed["load_cycles"]
            doc["questions"] = [*doc["questions"], unknown]
            if doc["status"] == "COMPLETE":
                doc["status"] = "NEEDS_CONFIRMATION"
        ready = doc["status"] != "INSUFFICIENT"
        ctx.state_kv["last_3d_workspace"] = ctx.relative_path(ws.root)
        contract_reqs = list(wanted["requirements"])
        sf = proposed.get("safety_factor_target")
        if (
            contract_reqs
            and isinstance(sf, (int, float))
            and not any(r["qoi"] == "safety_factor" for r in contract_reqs)
        ):
            # A stated safety factor is part of what the part must achieve, so the
            # contract holds it too (the brief's verdict uses the same number).
            contract_reqs.append(
                {
                    "id": "safety-factor",
                    "qoi": "safety_factor",
                    "min": float(sf),
                    "max": None,
                    "evidence": "FEM_HELD_OUT",
                }
            )
        planned = (proposed.get("load_cycles") or {}).get("planned_cycles")
        if (
            contract_reqs
            and planned is not None
            and not any(r["qoi"] == "cycles_until_crack" for r in contract_reqs)
        ):
            contract_reqs.append(
                {
                    "id": "life-to-crack",
                    "qoi": "cycles_until_crack",
                    "min": float(planned),
                    "max": None,
                    "evidence": "FEM_HELD_OUT",
                }
            )
        proposed_contract = (
            {
                "workspace_dir": ctx.relative_path(ws.root),
                "statement": text[:4000],
                "requirements": [
                    {k: v for k, v in r.items() if v is not None} for r in contract_reqs
                ],
            }
            if contract_reqs
            else None
        )
        return {
            **doc,
            "proposed_contract": proposed_contract,
            "contract_findings": wanted["findings"],
            "contract_assumptions": wanted["assumptions"],
            "workspace_dir": ctx.relative_path(ws.root),
            "proposed_brief": {"workspace_dir": ctx.relative_path(ws.root), **proposed}
            if ready
            else None,
            "draft_brief": proposed,
            "applied": False,
            "note": (
                "Nothing was changed. Check the findings, then pass proposed_brief to "
                "cad.set_design_brief_3d"
                + (
                    " and proposed_contract to cad.set_requirement_contract_3d."
                    if proposed_contract
                    else "."
                )
                if ready
                else "Nothing was changed. Answer the questions and read the statement again."
            ),
        }

    reg.register(
        CapabilitySpec(
            name="cad.propose_brief_from_text",
            domain=CapabilityDomain.CAD,
            summary="Read a load case written in words into a proposed design brief for the 3D part.",
            description=(
                "Reads a statement such as 'S355 bracket bolted at the left end, 2 kN down at "
                "the free end, safety factor 2' against the faces of the imported part and "
                "returns the arguments for cad.set_design_brief_3d, the words each value came "
                "from, the assumptions it made and the questions it could not answer. Status "
                "COMPLETE, NEEDS_CONFIRMATION or INSUFFICIENT. Every number with a unit is "
                "either used or listed as unused. Windows the part must meet ('stiffness "
                "180-220 N/mm', 'deflect at most 0.5 mm', 'under 150 g') come back as "
                "proposed_contract for cad.set_requirement_contract_3d. Nothing is "
                "applied. Supports, loads and "
                "material missing from the text are kept from the current brief, so a short "
                "edit such as 'now 3 kN down at the right end' works."
            ),
            input_schema={
                "type": "object",
                "required": ["text"],
                "properties": {
                    "workspace_dir": {"type": "string"},
                    "text": {"type": "string", "minLength": 1, "maxLength": 20000},
                    "keep_current_brief": {"type": "boolean", "default": True},
                },
                "additionalProperties": False,
            },
            cost_class=CostClass.ZERO_SOLVE,
            tags=("cad", "3d", "brief", "text", "statement"),
            epistemic_scope=(
                "A reading of the words, not a result. Directions follow the part's frame "
                "(left/right = x, front/back = y, bottom/top = z). Nothing is solved or "
                "applied until cad.set_design_brief_3d is called."
            ),
        ),
        _propose,
    )


def register_capabilities(reg: CapabilityRegistry) -> None:
    """Register the identify capabilities into ``reg``."""
    _register(reg)
    _register_statement(reg)


__all__ = ("register_capabilities",)
