"""Your robot's drives: plan an identification run, try it in simulation, fit the drives.

A robot file carries rigid joints with an armature, a damping and a friction loss at best. Real
drives add a friction that changes with speed, a rotor the motor turns through a gearbox, and a
transmission that winds up (harmonic drives stiffen with torque and some have free play). These
capabilities fit those to a logged run and write them back to the project robot:

* ``robotics.design_joint_excitation`` plans the run: a periodic multi-sine per joint inside the
  joint and speed limits, with the joints whose transmission is to be measured centred where
  gravity hardly loads them. It writes the trajectory as a CSV for the robot's own controller.
* ``robotics.simulate_joint_log`` runs that trajectory on the robot with a set of drives (a drives
  file, or made-up example drives) and writes the log a real run would give, with sensor noise:
  the fit can then be tried, and checked against a known answer, before any hardware time.
* ``robotics.identify_joint_drives`` fits each joint's drive to a log, says per joint whether the
  log fixes it (IDENTIFIED, AMBIGUOUS, REFUSED, with the reasons), saves the drives as
  ``robots/<name>.drives.json`` and, for identified joints, writes their rotor inertia, viscous
  and Coulomb friction into the robot file, so the controllers and exports use them.
"""

from __future__ import annotations

import hashlib
import json
import math
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from piginot.harness.contracts import CapabilityDomain, CapabilitySpec, CostClass
from piginot.harness.domains.robotics_robots import (
    _FREE,
    _LOCKED,
    _ROBOT_ARG,
    _TOOL_LINK,
    _apply_locks,
    _load_model,
    _save_model,
)
from piginot.harness.registry import CapabilityRegistry
from piginot.harness.session import HarnessContext

EXCITATION_SCHEMA = "formamech.joint-excitation-v1"
SIMULATED_LOG_SCHEMA = "formamech.simulated-joint-log-v1"
DRIVE_FIT_SCHEMA = "formamech.joint-drives-fit-v1"
_TIME_SHARE = 0.8
_PREVIEW_POINTS = 240
_JOINT_NAMES = {
    "type": "array",
    "items": {"type": "string", "maxLength": 128},
    "maxItems": 64,
}


def _stem(robot_path: Path) -> str:
    name = robot_path.name
    return (
        name[: -len(".robot.json")] if name.endswith(".robot.json") else robot_path.stem
    )


def _sibling(ctx: HarnessContext, robot_path: Path, suffix: str) -> Path:
    return ctx.resolve_path(
        f"{ctx.relative_path(robot_path.parent)}/{_stem(robot_path)}.{suffix}"
    )


def _seal(ctx: HarnessContext, doc: dict[str, Any]) -> dict[str, Any]:
    from piginot.contracts.canonical import canonical_json_bytes

    doc["receipt_sha256"] = hashlib.sha256(canonical_json_bytes(doc)).hexdigest()
    ctx.set_receipt(str(doc["receipt_sha256"]))
    return doc


def _write_json(ctx: HarnessContext, path: Path, doc: Mapping[str, Any]) -> str:
    from piginot.contracts.canonical import canonical_json_bytes

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(canonical_json_bytes(dict(doc)))
    return ctx.record_artifact(path)


def _write_text(ctx: HarnessContext, path: Path, text: str) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8", newline="\n")
    return ctx.record_artifact(path)


def _display(kind: str) -> tuple[str, float]:
    """The unit a joint's positions are shown in, and the factor from SI to it."""
    return ("mm", 1000.0) if kind == "prismatic" else ("deg", 180.0 / math.pi)


def _torque_unit(kind: str) -> str:
    return "N" if kind == "prismatic" else "N m"


def _preview(
    t: NDArray[np.float64], series: NDArray[np.float64], scale: Sequence[float]
) -> dict[str, Any]:
    idx = np.unique(
        np.linspace(0, t.size - 1, min(_PREVIEW_POINTS, t.size)).astype(int)
    )
    return {
        "time_s": [float(v) for v in t[idx]],
        "values": [
            [float(series[i, k] * scale[k]) for i in idx]
            for k in range(series.shape[1])
        ],
    }


def _deadline(ctx: HarnessContext, started: float) -> float:
    return started + _TIME_SHARE * float(ctx.harness.budget.max_call_wall_time_s)


def _excitation_settings(args: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "period_s": float(args.get("period_s", 10.0)),
        "periods": int(args.get("periods", 2)),
        "amplitude_fraction": float(args.get("amplitude_fraction", 0.3)),
        "max_velocity_fraction": float(args.get("max_velocity_fraction", 0.5)),
        "sample_rate_hz": float(args.get("sample_rate_hz", 500.0)),
        "unload_joints": [str(n) for n in args.get("unload_joints", [])],
        "tool_link": args.get("tool_link"),
    }


def _build_excitation(model: Any, settings: Mapping[str, Any]) -> Any:
    from piginot.robotics.drivetrain import design_excitation

    return design_excitation(
        model,
        amplitude_fraction=float(settings["amplitude_fraction"]),
        max_velocity_fraction=float(settings["max_velocity_fraction"]),
        period_s=float(settings["period_s"]),
        periods=int(settings["periods"]),
        sample_rate_hz=float(settings["sample_rate_hz"]),
        unload=list(settings["unload_joints"]),
        tool_link=settings.get("tool_link"),
    )


def _lock_args(doc: Mapping[str, Any]) -> dict[str, Any]:
    """Rebuild the locked_joints and free_joints arguments a run was planned with."""
    locked = {
        str(r["joint"]): float(r["position"]) for r in doc.get("locked_joints") or []
    }
    out: dict[str, Any] = {}
    if locked:
        out["locked_joints"] = locked
        out["free_joints"] = list(doc["joint_names"])
    return out


def _example_or_file_drives(
    ctx: HarnessContext, args: Mapping[str, Any], model: Any
) -> tuple[list[Any], str, str | None]:
    from piginot.robotics.drivetrain import drives_from_document, example_drives

    raw = args.get("drives_path")
    if raw:
        path = ctx.resolve_path(str(raw))
        if not path.is_file():
            raise FileNotFoundError(
                f"drives file {raw!r} not found; robotics.identify_joint_drives writes one, "
                "or give harmonic_drive_joints to use example drives"
            )
        drives = drives_from_document(json.loads(path.read_text(encoding="utf-8")))
        names = {j.name for j in model.moving_joints}
        drives = [d for d in drives if d.joint in names]
        return drives, "file", ctx.relative_path(path)
    joints = [str(n) for n in args.get("harmonic_drive_joints", [])]
    return example_drives(model, joints), "example", None


def _drive_row(d: Any, kind: str) -> dict[str, Any]:
    f = d.friction
    row: dict[str, Any] = {
        "joint": d.joint,
        "rotor_inertia_kgm2": d.rotor_inertia_kgm2,
        "coulomb_nm": f.coulomb_nm,
        "static_nm": f.static_nm,
        "viscous_nms": f.viscous_nms,
        "stribeck_rad_s": f.stribeck_rad_s,
        "torque_unit": _torque_unit(kind),
        "compliance": None,
    }
    if d.compliance is not None:
        c = d.compliance
        row["compliance"] = {
            "kind": c.kind,
            "stiffness_nm_per_rad": list(c.stiffness_nm_per_rad),
            "knee_torques_nm": list(c.knee_torques_nm),
            "damping_nms": c.damping_nms,
            "backlash_rad": c.backlash_rad,
            "hysteresis_nm": c.hysteresis_nm,
        }
    return row


def _known_answer(
    report: Mapping[str, Any], truth: Mapping[str, Any]
) -> list[dict[str, Any]]:
    """Fitted against true values, per joint, for a log FormaMech simulated."""
    by = {r["joint"]: r for r in truth.get("drives", [])}
    rows: list[dict[str, Any]] = []

    def rel(fit: float | None, true: float) -> float | None:
        if fit is None or true == 0.0:
            return None
        return float((fit - true) / abs(true))

    for r in report["joints"]:
        t = by.get(r["joint"])
        fr = (r.get("friction") or {}).get("estimate")
        if t is None or fr is None:
            continue
        tf = t["friction"]
        row: dict[str, Any] = {
            "joint": r["joint"],
            "values": [
                {
                    "name": label,
                    "true": float(true),
                    "fitted": float(fr[key]["value"]),
                    "relative_error": rel(float(fr[key]["value"]), float(true)),
                }
                for label, key, true in (
                    ("rotor inertia", "rotor_inertia_kgm2", t["rotor_inertia_kgm2"]),
                    ("viscous friction", "viscous_nms", tf["viscous_nms"]),
                    ("Coulomb friction", "coulomb_nm", tf["coulomb_nm"]),
                )
            ],
        }
        comp = (r.get("compliance") or {}).get("estimate")
        if comp is not None and t.get("compliance"):
            true_k = t["compliance"]["stiffness_nm_per_rad"]
            fit_k = [v["value"] for v in comp["stiffness_nm_per_rad"]]
            for i, k in enumerate(fit_k[: len(true_k)]):
                row["values"].append(
                    {
                        "name": f"stiffness {i + 1}",
                        "true": float(true_k[i]),
                        "fitted": float(k),
                        "relative_error": rel(float(k), float(true_k[i])),
                    }
                )
        rows.append(row)
    return rows


def drive_export_notes(
    ctx: HarnessContext, model: Any, robot_path: Path | None
) -> list[str]:
    """What the robot exports leave out of the drives identified for this robot."""
    from piginot.robotics.drivetrain import drives_from_document

    if robot_path is None:
        return []
    path = _sibling(ctx, robot_path, "drives.json")
    if not path.is_file():
        return []
    try:
        drives = drives_from_document(json.loads(path.read_text(encoding="utf-8")))
    except (ValueError, KeyError, TypeError) as exc:
        return [
            f"{ctx.relative_path(path)} could not be read ({exc}); no drives are noted"
        ]
    rel = ctx.relative_path(path)
    names = {j.name for j in model.moving_joints}
    notes: list[str] = []
    for d in drives:
        if d.joint not in names:
            continue
        left = []
        if d.friction.static_nm > d.friction.coulomb_nm:
            left.append(
                f"its Stribeck friction (static {d.friction.static_nm:.3g} against Coulomb "
                f"{d.friction.coulomb_nm:.3g})"
            )
        if d.compliance is not None:
            left.append(
                f"its transmission compliance ({d.compliance.kind.replace('_', ' ')}, "
                f"stiffness from {d.compliance.stiffness_nm_per_rad[0]:.4g})"
            )
        if left:
            notes.append(
                f"joint {d.joint}: the files carry the identified rotor inertia, viscous and "
                f"Coulomb friction, but not {' or '.join(left)}, since their joints are "
                f"rigid; those stay in {rel}"
            )
    return notes


def register_drive_capabilities(reg: CapabilityRegistry) -> None:
    def _design(ctx: HarnessContext, args: Mapping[str, Any]) -> Mapping[str, Any]:
        import torch

        from piginot.robotics.rigid_body import KinematicTree

        saved, path = _load_model(ctx, args)
        model, locked = _apply_locks(saved, args)
        settings = _excitation_settings(args)
        ex = _build_excitation(model, settings)
        moving = model.moving_joints
        units = ["mm" if j.kind == "prismatic" else "rad" for j in moving]
        csv_text = ex.csv_text(units)
        csv_sha = hashlib.sha256(csv_text.encode("utf-8")).hexdigest()
        tree = KinematicTree(
            model, payload_link=settings["tool_link"] or model.default_tool_link()
        )
        sample = np.unique(np.linspace(0, ex.time_s.size - 1, 400).astype(int))
        with torch.no_grad():
            g = tree.gravity_torques(torch.from_numpy(ex.q_ref[sample])).numpy()
        rows = []
        for k, j in enumerate(moving):
            unit, scale = _display(j.kind)
            mine = [h + k for h in ex.harmonics]
            lo, hi = float(g[:, k].min()), float(g[:, k].max())
            rows.append(
                {
                    "joint": j.name,
                    "unit": unit,
                    "centre": float(ex.centre[k] * scale),
                    "amplitude": float(ex.amplitude[k] * scale),
                    "peak_speed": float(np.max(np.abs(ex.qd_ref[:, k])) * scale),
                    "speed_limit": None
                    if j.velocity_limit is None
                    else float(j.velocity_limit * scale),
                    "frequencies_hz": [h / ex.period_s for h in mine],
                    "gravity_torque_range": [lo, hi],
                    "torque_unit": _torque_unit(j.kind),
                    "gravity_crosses_zero": lo < 0.0 < hi,
                    "unloaded": j.name in settings["unload_joints"],
                }
            )
        csv_rel = _write_text(ctx, _sibling(ctx, path, "excitation.csv"), csv_text)
        doc: dict[str, Any] = {
            "schema": EXCITATION_SCHEMA,
            "robot_file": ctx.relative_path(path),
            "model_sha256": saved.model_sha256,
            "joint_names": [j.name for j in moving],
            "locked_joints": locked,
            "settings": settings,
            "duration_s": float(ex.time_s[-1]),
            "samples": int(ex.time_s.size),
            "excitation_file": csv_rel,
            "excitation_sha256": csv_sha,
            "joints": rows,
            "preview": _preview(
                ex.time_s, ex.q_ref, [_display(j.kind)[1] for j in moving]
            ),
            "how_to_record": (
                "Run the CSV's positions on the robot with its own position controller (they "
                "are in rad, or m for sliders, at the sample rate shown). Log, at the same "
                "rate or faster, each joint's link-side position as q_<joint>_<rad|deg|m|mm> "
                "and its drive torque as tau_<joint>_<nm|n> (from the motor current times the "
                "torque constant and gear ratio, or a torque sensor), plus "
                "motor_<joint>_<unit> (the motor encoder divided by the gear ratio) for each "
                "joint whose transmission compliance is to be fitted, with a time_s column."
            ),
            "next_steps": [
                "robotics.simulate_joint_log",
                "robotics.identify_joint_drives",
            ],
        }
        settings_rel = _write_json(
            ctx,
            _sibling(ctx, path, "excitation.json"),
            {k: v for k, v in doc.items() if k != "preview"},
        )
        doc["settings_file"] = settings_rel
        ctx.state_kv["last_joint_excitation"] = settings_rel
        return _seal(ctx, doc)

    reg.register(
        CapabilitySpec(
            name="robotics.design_joint_excitation",
            domain=CapabilityDomain.ROBOTICS,
            summary="Plan a run of your robot that reveals its drives' friction and stiffness.",
            description=(
                "A periodic multi-sine trajectory per joint (Schroeder phases, each joint on its "
                "own harmonics so the joints can be told apart) inside the joint limits and "
                "below a share of each speed limit, fading in and out. Joints named in "
                "unload_joints are centred where gravity hardly loads them, so their "
                "transmission torque crosses zero during the run: that is where free play and "
                "the softest range of a harmonic drive show. Writes the trajectory as "
                "robots/<name>.excitation.csv for the robot's own position controller and its "
                "settings as robots/<name>.excitation.json; the result says what to log. "
                "Kinematic planning only: it does not check collisions with the robot's "
                "surroundings."
            ),
            input_schema={
                "type": "object",
                "properties": {
                    "robot": _ROBOT_ARG,
                    "unload_joints": {
                        **_JOINT_NAMES,
                        "description": (
                            "Joints whose transmission stiffness is to be measured: centred "
                            "where gravity hardly loads them."
                        ),
                    },
                    "period_s": {
                        "type": "number",
                        "minimum": 2,
                        "maximum": 60,
                        "default": 10,
                        "description": "Period of the multi-sine, s.",
                    },
                    "periods": {
                        "type": "integer",
                        "minimum": 1,
                        "maximum": 10,
                        "default": 2,
                    },
                    "amplitude_fraction": {
                        "type": "number",
                        "minimum": 0.05,
                        "maximum": 0.5,
                        "default": 0.3,
                        "description": "Amplitude as a share of each joint's range.",
                    },
                    "max_velocity_fraction": {
                        "type": "number",
                        "minimum": 0.05,
                        "maximum": 1,
                        "default": 0.5,
                        "description": "Peak speed as a share of each joint's speed limit.",
                    },
                    "sample_rate_hz": {
                        "type": "number",
                        "minimum": 100,
                        "maximum": 2000,
                        "default": 500,
                        "description": "Sample rate of the trajectory and of the log, Hz.",
                    },
                    "tool_link": _TOOL_LINK,
                    "locked_joints": _LOCKED,
                    "free_joints": _FREE,
                },
                "additionalProperties": False,
            },
            cost_class=CostClass.ZERO_SOLVE,
            tags=("robotics", "identification", "drives", "friction", "harmonic-drive"),
        ),
        _design,
    )

    def _simulate(ctx: HarnessContext, args: Mapping[str, Any]) -> Mapping[str, Any]:
        from piginot.identify.joint_drives import joint_log_csv
        from piginot.mcp_server import ResourceLimitError
        from piginot.robotics.drivetrain import (
            SimulationOutOfTime,
            drives_document,
            simulate_drives,
            tracking_controller,
        )

        started = time.monotonic()
        raw = args.get("excitation_path") or ctx.state_kv.get("last_joint_excitation")
        if not raw:
            raise FileNotFoundError(
                "no excitation planned yet: run robotics.design_joint_excitation first"
            )
        ex_path = ctx.resolve_path(str(raw))
        if not ex_path.is_file():
            raise FileNotFoundError(
                f"excitation file {raw!r} not found; run robotics.design_joint_excitation"
            )
        planned = json.loads(ex_path.read_text(encoding="utf-8"))
        if planned.get("schema") != EXCITATION_SCHEMA:
            raise ValueError(
                f"{raw!r} is not an excitation from robotics.design_joint_excitation"
            )
        saved, path = _load_model(ctx, {"robot": planned["robot_file"]})
        if saved.model_sha256 != planned["model_sha256"]:
            raise ValueError(
                "the robot changed since the excitation was planned (its model hash differs); "
                "plan it again with robotics.design_joint_excitation"
            )
        model, _ = _apply_locks(saved, _lock_args(planned))
        ex = _build_excitation(model, planned["settings"])
        drives, source, drives_file = _example_or_file_drives(ctx, args, model)
        payload = float(args.get("payload_kg", 0.0))
        tool = planned["settings"].get("tool_link")
        ctl = tracking_controller(model, ex, drives=drives, tool_link=tool)
        try:
            run = simulate_drives(
                model,
                drives,
                ctl,
                q0=ex.q_ref[0],
                duration_s=float(ex.time_s[-1]),
                dt_s=float(ex.time_s[1] - ex.time_s[0]),
                payload_kg=payload,
                tool_link=tool,
                deadline=_deadline(ctx, started),
            )
        except SimulationOutOfTime as exc:
            raise ResourceLimitError(
                f"{exc}. Plan a shorter run (fewer periods or a shorter period), or move "
                "fewer joints at a time with free_joints"
            ) from exc
        rng = np.random.default_rng(int(args.get("seed", 0)))
        enc = float(args.get("encoder_noise_rad", 2.0e-5))
        menc = float(args.get("motor_encoder_noise_rad", 2.0e-6))
        tn = float(args.get("torque_noise_nm", 0.05))
        q = run.q + rng.normal(0.0, enc, run.q.shape)
        tau = run.tau_in + rng.normal(0.0, tn, run.tau_in.shape)
        moving = model.moving_joints
        motor = {
            moving[k].name: run.motor[:, k] + rng.normal(0.0, menc, run.time_s.size)
            for k, d in enumerate(drives)
            if d.compliance is not None
        }
        text = joint_log_csv([j.name for j in moving], run.time_s, q, tau, motor)
        log_rel = _write_text(ctx, _sibling(ctx, path, "simulated_log.csv"), text)
        truth = drives_document(model, drives) | {
            "source": source,
            "source_file": drives_file,
            "note": (
                "made-up example drives, not any real drive's values"
                if source == "example"
                else "the drives of the file named"
            ),
        }
        truth_rel = _write_json(
            ctx, _sibling(ctx, path, "simulated_drives.json"), truth
        )
        log_sha = hashlib.sha256(text.encode("utf-8")).hexdigest()
        ctx.state_kv["last_joint_log"] = log_rel
        ctx.state_kv["simulated_joint_logs"] = {
            **dict(ctx.state_kv.get("simulated_joint_logs") or {}),
            log_sha: truth_rel,
        }
        err = np.max(np.abs(run.q - ex.q_ref[: run.q.shape[0]]), axis=0)
        kinds = {j.name: j.kind for j in moving}
        doc: dict[str, Any] = {
            "schema": SIMULATED_LOG_SCHEMA,
            "robot_file": ctx.relative_path(path),
            "model_sha256": saved.model_sha256,
            "excitation_file": ctx.relative_path(ex_path),
            "joint_names": [j.name for j in moving],
            "log_file": log_rel,
            "log_sha256": log_sha,
            "drives_file": truth_rel,
            "drives_source": source,
            "drives": [_drive_row(d, kinds[d.joint]) for d in drives],
            "noise": {
                "encoder_rad": enc,
                "motor_encoder_rad": menc,
                "torque_nm": tn,
                "seed": int(args.get("seed", 0)),
            },
            "payload_kg": payload,
            "duration_s": float(run.time_s[-1]),
            "samples": int(run.time_s.size),
            "tracking": [
                {
                    "joint": j.name,
                    "unit": _display(j.kind)[0],
                    "max_error": float(err[k] * _display(j.kind)[1]),
                }
                for k, j in enumerate(moving)
            ],
            "torque_preview": _preview(run.time_s, run.tau_in, [1.0] * len(moving)),
            "wall_time_s": time.monotonic() - started,
            "epistemic_scope": (
                "A simulated log: FormaMech's own drive models on the robot's rigid-body "
                "model, with the noise shown. It tests the identification against a known "
                "answer; it says nothing about the real robot."
            ),
            "next_steps": ["robotics.identify_joint_drives"],
        }
        return _seal(ctx, doc)

    reg.register(
        CapabilitySpec(
            name="robotics.simulate_joint_log",
            domain=CapabilityDomain.ROBOTICS,
            summary="Try the drive fit without hardware: simulate the planned run with known drives.",
            description=(
                "Runs the excitation from robotics.design_joint_excitation on the robot with "
                "drives that are known: a joint-drives file (one robotics.identify_joint_drives "
                "wrote, or your datasheet values in the same format), or made-up example drives "
                "(LuGre friction on every joint and a harmonic drive on the joints named in "
                "harmonic_drive_joints). The robot's own position controller is stood in for by "
                "gravity and inertia feed-forward with PID on the motor side. Each transmission "
                "is a spring between motor and link with the link's rigid-body dynamics on the "
                "other side. Writes the log a real run would give (link and motor encoders and "
                "drive torque, with the noise given) as robots/<name>.simulated_log.csv and the "
                "true drives beside it, so the fit can be checked against a known answer. "
                "About 40 s for a six-joint arm and an 18 s run; a run that would not finish "
                "within the call's time is stopped with a budget error and a shorter plan."
            ),
            input_schema={
                "type": "object",
                "properties": {
                    "excitation_path": {
                        "type": "string",
                        "description": (
                            "Project path of the excitation's settings "
                            "(robots/<name>.excitation.json). Default: the one planned last."
                        ),
                    },
                    "drives_path": {
                        "type": "string",
                        "description": (
                            "Project path of a formamech.joint-drives-v1 file. Default: example "
                            "drives."
                        ),
                    },
                    "harmonic_drive_joints": {
                        **_JOINT_NAMES,
                        "description": (
                            "With example drives: the joints that get a harmonic drive (and "
                            "a motor encoder in the log)."
                        ),
                    },
                    "payload_kg": {
                        "type": "number",
                        "minimum": 0,
                        "maximum": 1000,
                        "default": 0,
                    },
                    "encoder_noise_rad": {
                        "type": "number",
                        "minimum": 0,
                        "maximum": 0.01,
                        "default": 2e-5,
                        "description": "Link-side encoder noise (standard deviation), rad.",
                    },
                    "motor_encoder_noise_rad": {
                        "type": "number",
                        "minimum": 0,
                        "maximum": 0.01,
                        "default": 2e-6,
                        "description": "Motor encoder noise on the joint side, rad.",
                    },
                    "torque_noise_nm": {
                        "type": "number",
                        "minimum": 0,
                        "maximum": 100,
                        "default": 0.05,
                        "description": "Drive torque noise (standard deviation), N m.",
                    },
                    "seed": {
                        "type": "integer",
                        "minimum": 0,
                        "maximum": 2**31 - 1,
                        "default": 0,
                    },
                },
                "additionalProperties": False,
            },
            cost_class=CostClass.ZERO_SOLVE,
            tags=(
                "robotics",
                "identification",
                "drives",
                "simulation",
                "harmonic-drive",
            ),
        ),
        _simulate,
    )

    def _identify(ctx: HarnessContext, args: Mapping[str, Any]) -> Mapping[str, Any]:
        from piginot.identify.joint_drives import (
            DriveFitConfig,
            identified_drives,
            identify_joint_drives,
            read_joint_log,
        )
        from piginot.robotics.drivetrain import (
            drives_document,
            with_rigid_equivalents,
        )

        raw = args.get("log_path") or ctx.state_kv.get("last_joint_log")
        if not raw:
            raise FileNotFoundError(
                "no joint log: upload a CSV of a run (see robotics.design_joint_excitation for "
                "the columns) and give log_path, or simulate one with robotics.simulate_joint_log"
            )
        log_path = ctx.resolve_path(str(raw))
        if not log_path.is_file():
            raise FileNotFoundError(f"joint log {raw!r} not found in the project")
        text = log_path.read_text(encoding="utf-8")
        log = read_joint_log(text, source={"file": ctx.relative_path(log_path)})
        validation = None
        if args.get("validation_log_path"):
            vpath = ctx.resolve_path(str(args["validation_log_path"]))
            if not vpath.is_file():
                raise FileNotFoundError(
                    f"validation log {args['validation_log_path']!r} not found in the project"
                )
            validation = read_joint_log(
                vpath.read_text(encoding="utf-8"),
                source={"file": ctx.relative_path(vpath)},
            )
        saved, path = _load_model(ctx, args)
        lock_args = dict(args)
        names = {j.name for j in saved.moving_joints}
        if not args.get("free_joints") and not args.get("locked_joints"):
            # A log of some joints only: the others were held, at home unless told.
            if set(log.joints) < names:
                lock_args["free_joints"] = list(log.joints)
        model, locked = _apply_locks(saved, lock_args)
        defaults = DriveFitConfig()
        cfg = DriveFitConfig(
            smoothing_s=float(args.get("smoothing_s", defaults.smoothing_s))
        )
        report = identify_joint_drives(
            log,
            robot=model,
            payload_kg=float(args.get("payload_kg", 0.0)),
            tool_link=args.get("tool_link"),
            gear_ratios={
                str(k): float(v) for k, v in (args.get("gear_ratios") or {}).items()
            },
            joints=[str(n) for n in args["joints"]] if args.get("joints") else None,
            validation_log=validation,
            config=cfg,
        )
        report_rel = _write_json(ctx, _sibling(ctx, path, "drives.report.json"), report)
        drives = identified_drives(report)
        out: dict[str, Any] = {
            "schema": DRIVE_FIT_SCHEMA,
            "report": report,
            "report_file": report_rel,
            "robot_file": ctx.relative_path(path),
            "locked_joints": locked,
            "drives_file": None,
            "applied": None,
            "known_answer": None,
        }
        if drives:
            out["drives_file"] = _write_json(
                ctx,
                _sibling(ctx, path, "drives.json"),
                drives_document(saved, drives)
                | {"identification_receipt_sha256": report["receipt_sha256"]},
            )
            if bool(args.get("apply_to_robot", True)):
                previous = saved.model_sha256
                saved_new = _save_model(
                    ctx, with_rigid_equivalents(saved, drives), path
                )
                out["applied"] = {
                    "joints": [d.joint for d in drives],
                    "previous_model_sha256": previous,
                    "model_sha256": saved_new["model_sha256"],
                    "what": (
                        "rotor inertia as armature, viscous friction as damping and Coulomb "
                        "friction as friction loss, for the identified joints; the pose check, "
                        "MPC and the URDF/MJCF/USD exports use them. Stribeck friction and "
                        "transmission compliance stay in the drives file, since rigid joints "
                        "cannot hold them."
                    ),
                }
        truth_rel = (ctx.state_kv.get("simulated_joint_logs") or {}).get(log.csv_sha256)
        if truth_rel:
            truth_path = ctx.resolve_path(str(truth_rel))
            if truth_path.is_file():
                ctx.record_input(truth_path)
                out["known_answer"] = {
                    "drives_file": truth_rel,
                    "joints": _known_answer(
                        report, json.loads(truth_path.read_text(encoding="utf-8"))
                    ),
                }
        out["next_steps"] = [
            "robotics.robot_pose",
            "control.robot_mpc_track",
            "export.robot_model",
            "robotics.simulate_joint_log",
        ]
        return _seal(ctx, out)

    reg.register(
        CapabilitySpec(
            name="robotics.identify_joint_drives",
            domain=CapabilityDomain.ROBOTICS,
            summary="Fit your robot's drives (friction, rotor inertia, gearbox stiffness) to a logged run.",
            description=(
                "Reads a joint log CSV (time_s, q_<joint>_<unit>, tau_<joint>_<unit>, and "
                "motor_<joint>_<unit> for joints with a motor encoder) and fits per joint: "
                "rotor inertia with viscous and Coulomb friction, or a Stribeck friction, and "
                "the LuGre bristle stiffness when the log resolves it; and, where a motor "
                "encoder is logged, the transmission: a linear spring, a two-stage spring or a "
                "three-stage harmonic drive, each with or without free play and hysteresis. "
                "The torque the link needs comes from the robot's rigid-body model. Each "
                "candidate is compared on held-out fifths of the log and the simplest that "
                "predicts as well as the best is kept; one the log cannot speak for (a "
                "stiffness range it never loads, free play while the torque never changes "
                "sign) or one that is not physical is not chosen, and the joint is AMBIGUOUS "
                "when it would have predicted better. Writes the report, the drives of the "
                "IDENTIFIED joints as robots/<name>.drives.json and, unless apply_to_robot is "
                "false, their rotor inertia, viscous and Coulomb friction into the robot file. "
                "A log of some joints only is fitted with the others held, at home unless "
                "locked_joints says where. A validation log gives the misfit on another run. "
                "On a log from "
                "robotics.simulate_joint_log the fitted values are set against the true ones. "
                "A calibration on one run, not a validation."
            ),
            input_schema={
                "type": "object",
                "properties": {
                    "robot": _ROBOT_ARG,
                    "log_path": {
                        "type": "string",
                        "description": (
                            "Project path of the joint log CSV. Default: the log simulated last."
                        ),
                    },
                    "validation_log_path": {
                        "type": "string",
                        "description": "Project path of a second run's log, to test the fit on.",
                    },
                    "payload_kg": {
                        "type": "number",
                        "minimum": 0,
                        "maximum": 1000,
                        "default": 0,
                    },
                    "tool_link": _TOOL_LINK,
                    "gear_ratios": {
                        "type": "object",
                        "additionalProperties": {
                            "type": "number",
                            "exclusiveMinimum": 0,
                        },
                        "maxProperties": 64,
                        "description": (
                            "Gear ratio per joint, by name, to report the rotor inertia on the "
                            "motor side too."
                        ),
                    },
                    "joints": {
                        **_JOINT_NAMES,
                        "description": "Fit only these joints. Default: every joint in the log.",
                    },
                    "smoothing_s": {
                        "type": "number",
                        "minimum": 0.005,
                        "maximum": 0.5,
                        "default": 0.04,
                        "description": (
                            "Window of the zero-phase smoothing that gives speeds and "
                            "accelerations, s."
                        ),
                    },
                    "apply_to_robot": {
                        "type": "boolean",
                        "default": True,
                        "description": (
                            "Write the identified joints' rotor inertia and friction into the "
                            "robot file."
                        ),
                    },
                    "locked_joints": _LOCKED,
                    "free_joints": _FREE,
                },
                "additionalProperties": False,
            },
            cost_class=CostClass.ZERO_SOLVE,
            tags=(
                "robotics",
                "identification",
                "drives",
                "friction",
                "harmonic-drive",
                "calibration",
            ),
        ),
        _identify,
    )


__all__ = ("register_drive_capabilities",)
