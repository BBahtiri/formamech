"""How much of its life the part on the robot has used: ``robotics.part_life_used``.

``robotics.part_life`` says before the robot works how long a part should last. This counts what the
robot did: each joint log, of a simulated run or of the real robot, adds the damage it did to the part
(:mod:`piginot.robotics.part_life_used`) to a record beside the part
(:mod:`piginot.robotics.part_life_record`). It takes the part, its design brief and its S-N curve
from the project, like the part check of a run.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any, Final

from piginot.harness.contracts import CapabilityDomain, CapabilitySpec, CostClass
from piginot.harness.domains.part_inputs import ONLY_WITH_KEY
from piginot.harness.domains.robotics_drives import _write_json
from piginot.harness.domains.robotics_part_health import (
    SHARED_SETTINGS,
    MountedPartFiles,
    mounted_part,
    part_health_models,
)
from piginot.harness.domains.robotics_robots import _ROBOT_ARG, _VEC3, _load_model
from piginot.harness.registry import CapabilityRegistry
from piginot.harness.session import HarnessContext

if TYPE_CHECKING:
    from piginot.identify.joint_drives import JointLog
    from piginot.robotics.part_health import PartHealthModel
    from piginot.robotics.robot_model import RobotModel

LIFE_USED_SCHEMA: Final = "formamech.part-life-used-v1"
_LOGS_FOLDER: Final = "part_life_logs"
_PASSPORT: Final = "certification_3d/credibility_passport.json"
_ADD, _SHOW, _FORGET, _NEW_PART = "add", "show", "forget", "new_part"
_TO_ADD: Final = {ONLY_WITH_KEY: {"action": [_ADD]}}
_NO_LOG = (
    "no joint log yet: run control.humanoid_walk, control.humanoid_stand or "
    "control.robot_mpc_track, or upload a log of the real robot (time_s and "
    "q_<joint>_rad columns, and imu_gyro_<x|y|z>_rad_s and imu_accel_<x|y|z>_m_s2 if it walks) "
    "and name it as log_path"
)


def _record_path(ctx: HarnessContext, part: MountedPartFiles) -> Path:
    from piginot.robotics.part_life_record import RECORD_FILE

    return ctx.resolve_path(f"{part.workspace_dir}/{RECORD_FILE}")


def _saved_record(ctx: HarnessContext, part: MountedPartFiles) -> dict[str, Any] | None:
    from piginot.robotics.part_life_record import intact

    path = _record_path(ctx, part)
    if not path.is_file():
        return None
    ctx.record_input(path)
    record: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
    if not intact(record):
        raise ValueError(
            f"{ctx.relative_path(path)} was changed by hand or is damaged, so its sum cannot be "
            "trusted: put the saved file back, or remove it and count the logs again"
        )
    return record


def _log_text(ctx: HarnessContext, rel: str) -> str:
    path = ctx.resolve_path(rel)
    if not path.is_file():
        raise FileNotFoundError(f"joint log {rel!r} not found in the project")
    ctx.record_input(path)
    return path.read_text(encoding="utf-8")


def _payload(
    args: Mapping[str, Any], log: JointLog, part: MountedPartFiles
) -> dict[str, Any] | None:
    """What the part carried in the run: what the call says, else what a simulated log says."""
    from piginot.robotics.robot_runs import PART_LINK_NAME

    given = args.get("payload")
    if given is None:
        noted = log.note.get("payload") or {}
        given = noted if noted.get("link") == PART_LINK_NAME else {}
    mass = float(given.get("mass_kg") or 0.0)
    if mass <= 0.0:
        return None
    if not part.carries:
        raise ValueError(
            "the part carries a payload on the loaded faces of its design brief, and it has none: "
            "mark the face on the Geometry page"
        )
    at = given.get("offset_mm") or part.middle_of_loaded_faces()
    return {"mass_kg": mass, "offset_mm": [float(v) for v in at]}


def _how(args: Mapping[str, Any], log: JointLog, model: RobotModel) -> dict[str, Any]:
    """How the log says what the part's link did, or why it cannot."""
    from piginot.robotics.part_life_used import STEPPED
    from piginot.robotics.robot_model import feet_named

    fixed = bool(args.get("base_is_fixed", False))
    simulated = log.note.get("steps") == STEPPED
    if (
        log.gyro_rad_s is None
        and not fixed
        and not simulated
        and feet_named([link.name for link in model.links]) is not None
    ):
        raise ValueError(
            "the log has no IMU, and this robot stands on its feet, so nothing says how its base "
            "moved: log the IMU of the base (imu_gyro_x_rad_s to imu_accel_z_m_s2), or say "
            "base_is_fixed if the robot hung on a stand"
        )
    how: dict[str, Any] = {
        "place": _place(model),
        "stepped": simulated,
        "held_joints": dict(log.note.get("held_joints") or {}),
    }
    if args.get("imu_link"):
        model.link(str(args["imu_link"]))
        how["imu_link"] = str(args["imu_link"])
    return how


def _place(model: RobotModel) -> dict[str, Any]:
    """Where the part sits: its motion in a log depends on that."""
    from piginot.robotics.robot_runs import PART_LINK_NAME

    joint = next(j for j in model.joints if j.child == PART_LINK_NAME)
    return {
        "robot": model.name,
        "link": joint.parent,
        "origin": joint.origin.document(),
    }


def _entry(
    log: JointLog,
    model: RobotModel,
    part: PartHealthModel,
    *,
    named: Mapping[str, Any],
    how: Mapping[str, Any],
    times: float,
    payload: Mapping[str, Any] | None,
) -> dict[str, Any]:
    from piginot.robotics.part_life_record import run_entry
    from piginot.robotics.part_life_used import (
        other_readings,
        part_loads,
        run_damage,
    )
    from piginot.robotics.robot_runs import PART_LINK_NAME

    read: dict[str, Any] = {
        "held": how["held_joints"],
        "imu_link": how.get("imu_link"),
    }
    stepped = bool(how["stepped"])
    loads = part_loads(log, model, PART_LINK_NAME, stepped=stepped, **read)
    others = () if stepped else other_readings(log, model, PART_LINK_NAME, **read)
    run = run_damage(part, loads, others)
    if not run.resolved:
        raise ValueError(
            f"the stress at the part's hotspot is not resolved in {named['file']}: the elements "
            f"that meet there differ by {100.0 * run.stress_jump_rel:.0f}%. Refine the mesh there, "
            "or round a sharp corner, and mount the part again"
        )
    return run_entry(run, loads, log=named, times=times, payload=payload, how=how)


def _judged_by(part: MountedPartFiles, model: PartHealthModel) -> dict[str, Any]:
    """Everything of the part and its brief that the damage of a run depends on."""
    return {
        "mesh_sha256": part.mesh_sha256,
        "mount_faces": list(model.basis.mount_faces),
        "loaded_faces": list(model.basis.tool_faces),
        "material": {
            "name": model.material.name,
            "youngs_modulus_mpa": model.material.youngs_modulus_mpa,
            "poisson_ratio": model.material.poisson_ratio,
            "density_kg_m3": model.material.density_kg_m3,
        },
        "interface_band_mm": model.interface_band_mm,
        "allowable_von_mises_mpa": model.spec.allowable_von_mises_mpa,
        "fatigue_material": model.spec.fatigue.document(),
    }


def _solved(
    ctx: HarnessContext,
    part: MountedPartFiles,
    payloads: Sequence[Mapping[str, Any] | None],
) -> list[PartHealthModel]:
    """The part's stress model for each payload, with one FEM solve for each place they sit at."""
    out: dict[int, PartHealthModel] = {}
    places: dict[tuple[float, ...] | None, list[int]] = {}
    for k, load in enumerate(payloads):
        places.setdefault(
            None if load is None else tuple(load["offset_mm"]), []
        ).append(k)
    empty = places.pop(None, [])
    for at, rows in places.items():
        masses = [float((payloads[k] or {})["mass_kg"]) for k in rows]
        # The empty part needs no solve of its own.
        models = part_health_models(
            ctx,
            part,
            counted="step",
            payloads_kg=[*masses, *(0.0 for _ in empty)],
            payload_point_mm=at,
        )
        out |= dict(zip([*rows, *empty], models, strict=True))
        empty = []
    if empty:
        models = part_health_models(
            ctx,
            part,
            counted="step",
            payloads_kg=[0.0],
            payload_point_mm=None,
        )
        out |= {k: models[0] for k in empty}
    return [out[k] for k in range(len(payloads))]


def _kept_log(
    ctx: HarnessContext, part: MountedPartFiles, rel: str, text: str, log: JointLog
) -> dict[str, Any]:
    """Which log it is. The next run writes over a simulated one, so the part keeps a copy."""
    source = str(log.note.get("source") or "")
    if source:
        copy = ctx.resolve_path(
            f"{part.workspace_dir}/{_LOGS_FOLDER}/{log.csv_sha256[:16]}.csv"
        )
        copy.parent.mkdir(parents=True, exist_ok=True)
        copy.write_text(text, encoding="utf-8", newline="\n")
        rel = ctx.record_artifact(copy)
    return {
        "file": rel,
        "sha256": log.csv_sha256,
        "source": "simulated" if source else "measured",
        "run": source or None,
    }


def _add(
    ctx: HarnessContext,
    args: Mapping[str, Any],
    record: dict[str, Any] | None,
    part: MountedPartFiles,
    model: RobotModel,
    rel: str,
    text: str,
) -> tuple[dict[str, Any], int, list[str]]:
    """The record with this log in it, the entry's number, and what to tell."""
    from piginot.identify.joint_drives import read_joint_log

    log = read_joint_log(text, needs_torque=False)
    old = [] if record is None else list(record["entries"])
    at = next(
        (k for k, e in enumerate(old) if e["log"]["sha256"] == log.csv_sha256), None
    )
    known = None if at is None else old[at]
    times = args.get("times")
    if times is None:
        times = 1.0 if known is None else known["times"]
    payload = _payload(args, log, part)
    how = _how(args, log, model)
    notes = []
    was = log.note.get("model_sha256")
    if was and was != model.model_sha256:
        notes.append(
            "The robot file changed since this run was made (a part mounted, drives fitted). The "
            "log is read with the robot as it is now."
        )

    kept = [e for e in old if e["log"]["sha256"] != log.csv_sha256]
    (solved,) = _solved(ctx, part, [payload])
    judged_by = _judged_by(part, solved)
    if kept and record is not None and record["judged_by"] != judged_by:
        logs = [_same_log(ctx, e, model) for e in kept]
        parts = _solved(ctx, part, [e["payload"] for e in kept])
        kept = [
            _entry(
                before,
                model,
                by,
                named=e["log"],
                how=e["how"],
                times=e["times"],
                payload=e["payload"],
            )
            for e, before, by in zip(kept, logs, parts, strict=True)
        ]
        notes.append(
            "The design brief or the S-N curve changed, so all logs were counted again."
        )
    entry = _entry(
        log,
        model,
        solved,
        named=_kept_log(ctx, part, rel, text, log),
        how=how,
        times=float(times),
        payload=payload,
    )
    at = len(kept) if at is None else at
    kept.insert(at, entry)
    if payload is None and part.carries:
        notes.append(
            "The part is counted as empty in this run. If it carried something, give its payload."
        )
    from piginot.robotics.part_life_used import life_spread

    new: dict[str, Any] = {
        "part": {
            "workspace_dir": part.workspace_dir,
            "mesh_sha256": part.mesh_sha256,
            "mounted_on": part.record.parent_link,
            "robot": model.name,
        },
        "settings": dict(part.settings),
        "judged_by": judged_by,
        "spread": life_spread(solved.spec.fatigue).document(),
        "entries": kept,
        "earlier_parts": [] if record is None else record["earlier_parts"],
    }
    return new, at + 1, notes


def _same_log(
    ctx: HarnessContext, entry: Mapping[str, Any], model: RobotModel
) -> JointLog:
    """The log of an entry, to count it again."""
    from piginot.identify.joint_drives import read_joint_log

    rel = str(entry["log"]["file"])
    if entry["how"]["place"] != _place(model):
        raise ValueError(
            f"the design brief or the S-N curve changed, so every log has to be counted again, "
            f"and in {rel} the part sat elsewhere, on {entry['how']['place']['link']} of "
            f"{entry['how']['place']['robot']}: mount it there again first, forget its entry "
            "(action forget), or start the record again (action new_part)"
        )
    path = ctx.resolve_path(rel)
    text = _log_text(ctx, rel) if path.is_file() else ""
    if hashlib.sha256(text.encode("utf-8")).hexdigest() != entry["log"]["sha256"]:
        raise ValueError(
            f"the design brief or the S-N curve changed, so every log has to be counted again, "
            f"and {rel} is not in the project any more as it was: put it back, forget its entry "
            "(action forget), or start the record again (action new_part)"
        )
    return read_joint_log(text, needs_torque=False)


def _with_life(record: dict[str, Any]) -> dict[str, Any]:
    from piginot.robotics.part_life_record import RECORD_SCHEMA, sealed, totals

    return sealed(
        {
            **record,
            "schema": RECORD_SCHEMA,
            "life": totals(
                record["entries"],
                record["spread"],
                record["judged_by"]["allowable_von_mises_mpa"],
            ),
        }
    )


def _part_life_used(ctx: HarnessContext, args: Mapping[str, Any]) -> Mapping[str, Any]:
    from piginot.identify.joint_drives import read_log_note
    from piginot.robotics.part_life_record import retired

    action = str(args.get("action", _ADD))
    rel = text = ""
    own = dict(args)
    if action == _ADD:
        rel = str(args.get("log_path") or ctx.state_kv.get("last_joint_run") or "")
        if not rel:
            raise FileNotFoundError(_NO_LOG)
        text = _log_text(ctx, rel)
        named = read_log_note(text).get("robot_file")
        if not own.get("robot") and named and ctx.resolve_path(str(named)).is_file():
            own["robot"] = str(named)
    model, path = _load_model(ctx, own)
    part = mounted_part(ctx, model, args.get("part_health_settings"))
    record = _saved_record(ctx, part)
    if record is not None and args.get("part_health_settings") is None:
        part = mounted_part(ctx, model, record["settings"])
    if record is None and action != _ADD:
        raise FileNotFoundError(
            "nothing is counted for this part yet: add a joint log first (action add)"
        )
    changed = record is not None and record["part"]["mesh_sha256"] != part.mesh_sha256
    counted: int | None = None
    notes: list[str] = []
    if action == _NEW_PART and record is not None:
        record = {
            **record,
            "part": {**record["part"], "mesh_sha256": part.mesh_sha256},
            "entries": [],
            "earlier_parts": [*record["earlier_parts"], retired(record)],
        }
    elif changed:
        raise ValueError(
            "the part on the robot is not the one that was counted: its mesh changed. If the robot "
            "has the new part now, start again at zero with action new_part"
        )
    elif action == _ADD:
        record, counted, notes = _add(ctx, args, record, part, model, rel, text)
    elif action == _FORGET and record is not None:
        k = int(args.get("entry") or 0)
        if not 1 <= k <= len(record["entries"]):
            raise ValueError(
                f"entry must be from 1 to {len(record['entries'])}, the number of the log to forget"
            )
        rest = [e for n, e in enumerate(record["entries"], 1) if n != k]
        record = {**record, "entries": rest}
    assert record is not None
    if action != _SHOW:
        record = _with_life(record)
        _write_json(ctx, _record_path(ctx, part), record)
    return _report(ctx, record, part, path, model, action, counted, notes)


def _report(
    ctx: HarnessContext,
    record: Mapping[str, Any],
    part: MountedPartFiles,
    path: Path,
    model: RobotModel,
    action: str,
    counted: int | None,
    notes: Sequence[str],
) -> dict[str, Any]:
    from piginot.contracts.canonical import canonical_json_bytes

    passport = ctx.resolve_path(f"{part.workspace_dir}/{_PASSPORT}")
    # Named, not read: a new passport changes nothing here.
    has_passport = passport.is_file()
    doc: dict[str, Any] = {
        "schema": LIFE_USED_SCHEMA,
        "action": action,
        "robot_file": ctx.relative_path(path),
        "model_sha256": model.model_sha256,
        "part": record["part"],
        "judged_by": record["judged_by"],
        "spread": record["spread"],
        "life": record["life"],
        "entries": record["entries"],
        "counted_entry": counted,
        "earlier_parts": record["earlier_parts"],
        "warnings": [*notes, *_reading_warnings(record["entries"], counted)],
        "narrower": narrower(record),
        "record_file": ctx.relative_path(_record_path(ctx, part)),
        "record_sha256": record["record_sha256"],
        "passport_file": ctx.relative_path(passport) if has_passport else None,
        "claim_level": "discrete FEM verification",
        "scope": (
            "The damage that starts a crack in a part without a flaw, below yield, from the motion "
            "in the logs and linear-elastic FEM of the part held rigidly at its mount. The range "
            "has what the reading of a log leaves open and the scatter that tests of metal parts "
            "show: eight of ten parts lie in it. It does not find a crack, and knocks, corrosion, "
            "loose screws and motions without a log are not in it. Not a validation against a "
            "physical test."
        ),
    }
    doc["receipt_sha256"] = hashlib.sha256(canonical_json_bytes(doc)).hexdigest()
    ctx.set_receipt(doc["receipt_sha256"])
    return doc


def _reading_warnings(
    entries: Sequence[Mapping[str, Any]], counted: int | None
) -> list[str]:
    if counted is None:
        return []
    entry = entries[counted - 1]
    reading, out = entry["reading"], []
    if reading["noisy"]:
        out.append(
            f"The log is noisy: over {1000.0 * reading['longest_window_s']:.0f} ms, "
            f"{', '.join(reading['noisy'])} still shake more than they should. That adds damage "
            "that the part did not see."
        )
    if reading["not_logged"]:
        out.append(
            f"{', '.join(reading['not_logged'])} move the part and are not in the log, so they "
            "are taken as standing still at their home position."
        )
    return out


def narrower(record: Mapping[str, Any]) -> list[dict[str, Any]]:
    """What takes the short end of the life down, by how much, and what to do about it."""
    entries = record["entries"]
    if not entries:
        return []
    worst = max(entries, key=lambda e: float(e["times"] * e["damage_range"][1]))
    spread = record["spread"]
    surface = 1.0 / float(spread["unknown_surface_life_factor"])
    tests = 1.0 / float(spread["eight_of_ten_within"][0]) / surface
    estimated = str(record["judged_by"]["fatigue_material"]["source"]).startswith(
        "estimate"
    )
    enough = math.ceil(worst["reading"]["enough_hz"] / 10.0) * 10
    advice = {
        "slow_log": f"log {enough} times a second or more, so that no shock is missed",
        "noisy_log": "log faster, or with an IMU that has less noise"
        if worst["reading"]["imu"] == "part"
        else "put an IMU on the part's link and name it (imu_link), which needs no joint angles",
        "softer_mount": "stiffen the part or its mount, so that it does not ring with its load",
        "unknown_surface": "give the roughness of the part's surface (surface_roughness_rz_um)",
        "strength_scatter": "give the S-N curve of a test of your material"
        if estimated
        else "nothing narrows this: equal parts do not last equally long",
    }
    causes: list[dict[str, Any]] = [
        *worst["range_from"],
        {"what": "unknown_surface", "times": float(f"{surface:.4g}")},
        {"what": "strength_scatter", "times": float(f"{tests:.4g}")},
    ]
    return [
        {**c, "do": advice[c["what"]]}
        for c in sorted(causes, key=lambda c: -float(c["times"]))
        if c["times"] > 1.05
    ]


def register_part_life_used_capability(reg: CapabilityRegistry) -> None:
    reg.register(
        CapabilitySpec(
            name="robotics.part_life_used",
            domain=CapabilityDomain.ROBOTICS,
            summary="How much of its life has the part on your robot used up, and how long is left?",
            description=(
                "Adds a joint log, of the real robot or of a simulated run, to the record of the "
                "part mounted with robotics.mount_part_on_robot. The log's joint angles give the "
                "motion of the part's link, with the IMU of the base for a robot on legs; the "
                "design brief gives how the part is held, its material and its S-N curve. Says how "
                "much of its life the part has used in all logs together, how many hours are left "
                "when the robot goes on like that, the range that eight of ten such parts lie in, "
                "what makes that range wide and what would narrow it. The state is fine, unsure "
                "(only a better log can tell), plan (replace it at the next service), replace, or "
                "inspect when a run took the part over its allowable stress. times is how often the "
                "robot did the run; adding a log again only changes that. action show reads the "
                "record, forget takes a log out (entry), new_part starts at zero after the part was "
                "replaced and keeps what the old one did. One FEM solve to add a log."
            ),
            input_schema={
                "type": "object",
                "properties": {
                    "robot": _ROBOT_ARG,
                    "action": {
                        "type": "string",
                        "enum": [_ADD, _SHOW, _FORGET, _NEW_PART],
                        "default": _ADD,
                        "title": "What to do",
                    },
                    "log_path": {
                        **_TO_ADD,
                        "type": "string",
                        "title": "Joint log",
                        "description": (
                            "Project path of a CSV with time_s and q_<joint>_rad (or _deg, _m, "
                            "_mm), and for a robot on legs its base's IMU: imu_gyro_x_rad_s, _y_, "
                            "_z_ and imu_accel_x_m_s2, _y_, _z_. Torques are not needed. Default: "
                            "the last simulated run."
                        ),
                    },
                    "times": {
                        **_TO_ADD,
                        "type": "number",
                        "exclusiveMinimum": 0.0,
                        "maximum": 1.0e12,
                        "title": "How often the robot did this run (default: once)",
                    },
                    "payload": {
                        **_TO_ADD,
                        "type": "object",
                        "title": "What the part carried",
                        "description": (
                            "Default: what a simulated run carried on the part, else nothing."
                        ),
                        "properties": {
                            "mass_kg": {
                                "type": "number",
                                "minimum": 0.0,
                                "maximum": 1000.0,
                                "title": "Mass (kg)",
                            },
                            "offset_mm": {
                                **_VEC3,
                                "title": "Where on the part (mm; default: the middle of its loaded faces)",
                            },
                        },
                        "required": ["mass_kg"],
                        "additionalProperties": False,
                    },
                    "imu_link": {
                        **_TO_ADD,
                        "type": "string",
                        "maxLength": 128,
                        "title": "Link the IMU sits on (default: the base)",
                        "description": (
                            "The part's own link formamech_part, or the one it is mounted on, tells "
                            "most: then the joint angles do not matter."
                        ),
                    },
                    "base_is_fixed": {
                        **_TO_ADD,
                        "type": "boolean",
                        "default": False,
                        "title": "The robot stood fixed (a robot on legs without an IMU)",
                    },
                    "entry": {
                        ONLY_WITH_KEY: {"action": [_FORGET]},
                        "type": "integer",
                        "minimum": 1,
                        "title": "Number of the log to forget",
                    },
                    "part_health_settings": {
                        **_TO_ADD,
                        "type": "object",
                        "title": "The part's material data",
                        "description": (
                            "Leave a field out for the design brief's value. What was given once is "
                            "kept with the record."
                        ),
                        "properties": {
                            k: v
                            for k, v in SHARED_SETTINGS.items()
                            if k in _MATERIAL_DATA
                        },
                        "additionalProperties": False,
                    },
                },
                "additionalProperties": False,
            },
            cost_class=CostClass.SOLVER_ORACLE,
            default_fem_solves=1,
            fem_solve_estimate=lambda _ctx, a: int(a.get("action", _ADD) == _ADD),
            tags=(
                *("robotics", "part-health", "fatigue", "life", "digital-twin", "log"),
                *("maintenance", "remaining-life", "fem"),
            ),
            epistemic_scope=(
                "Miner damage from logged motion and linear FEM of the part, with the published "
                "scatter of fatigue tests. It does not find cracks, and nothing here is an "
                "experiment on the part."
            ),
        ),
        _part_life_used,
    )


#: The settings of a part check that the damage depends on.
_MATERIAL_DATA: Final = (
    "allowable_von_mises_mpa",
    "ultimate_tensile_mpa",
    "alloy_family",
    "fatigue_strength_coeff_mpa",
    "fatigue_strength_exp",
    "endurance_limit_mpa",
    "surface_roughness_rz_um",
    "interface_band_mm",
    "workspace_dir",
)

__all__ = ("LIFE_USED_SCHEMA", "narrower", "register_part_life_used_capability")
