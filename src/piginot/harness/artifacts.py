"""What each capability needs and produces, as typed project artefacts.

A capability that checks a part needs a meshed part and a design brief in its
workspace; one that sets the brief produces it. Declaring this on
:class:`~piginot.harness.contracts.CapabilitySpec` (``needs`` and ``produces``)
turns the registry into a small typed graph: a plan of several calls can be
checked before any solve is spent (:mod:`piginot.harness.plan`), a dry run can
say which inputs are missing and which capability makes them, and the next
steps offered after a call follow from what it produced.

Artefacts live at fixed places in a 3D part workspace (the layout of
:class:`~piginot.ui.workbench_3d.state_3d.Workbench3DWorkspace`), beside the
robot they belong to (``robots/<name>.drives.json``), or at a path an argument
names. Built-in capabilities declare theirs in
:data:`BUILTIN_ARTIFACT_IO`, applied when the default registry is built; a
plugin declares its own on its spec.
"""

from __future__ import annotations

import json
import re
from collections.abc import Callable, Mapping
from dataclasses import dataclass, replace
from enum import StrEnum
from pathlib import Path
from typing import TYPE_CHECKING, Any, Final

if TYPE_CHECKING:
    from piginot.harness.registry import CapabilityRegistry


class ArtifactKind(StrEnum):
    """Project artefacts that capabilities hand to each other."""

    PART_MESH = "part_mesh"
    CAD_FILE = "cad_file"
    DESIGN_BRIEF = "design_brief"
    REQUIREMENT_CONTRACT = "requirement_contract"
    PART_CHECK = "part_check"
    CONTRACT_CLOSURE = "contract_closure"
    CANDIDATE_RANKING = "candidate_ranking"
    FEM_RESULT_3D = "fem_result_3d"
    SENSOR_READINGS = "sensor_readings"
    SENSOR_LAYOUT = "sensor_layout"
    SENSOR_LOG = "sensor_log"
    SENSOR_TWIN = "sensor_twin"
    LOAD_RECONSTRUCTION = "load_reconstruction"
    SENSOR_LOG_REPLAY = "sensor_log_replay"
    HYSTERESIS_TEST = "hysteresis_test"
    BUSHING_TWIN = "bushing_twin"
    BUSHING_DESIGN_SEARCH = "bushing_design_search"
    ADOPTED_BUSHING = "adopted_bushing"
    SURROGATE_BUNDLE_3D = "surrogate_bundle_3d"
    ROBOT_DESCRIPTION = "robot_description"
    ROBOT = "robot"
    PART_STIFFNESS = "part_stiffness"
    FLEXIBLE_PART = "flexible_part"
    DRIVE_TEST_PLAN = "drive_test_plan"
    JOINT_LOG = "joint_log"
    JOINT_DRIVES = "joint_drives"
    FINGERTIP_PAD = "fingertip_pad"
    SOLE_PAD = "sole_pad"
    ROBOT_RUN = "robot_run"
    ROBOT_GUARD = "robot_guard"
    WARM_UP_LOG = "warm_up_log"
    MOTOR_VALUES = "motor_values"
    CONTACT_CHECK = "contact_check"
    TOOL_PAD_DESIGN = "tool_pad_design"
    CONTACT_WRENCH_LOG = "contact_wrench_log"


@dataclass(frozen=True, slots=True)
class KindInfo:
    """Where an artefact kind lives and how to name it to a person."""

    label: str
    #: File inside the part workspace, or None for files only an argument names.
    workspace_file: str | None
    #: The kind is a folder; ``marker`` is the file that shows it is complete.
    marker: str | None = None
    #: Session key that remembers the current one (``bundle_dir`` defaults to it).
    session_key: str | None = None
    #: Depends on the part's geometry: a new mesh in the workspace makes it stale.
    follows_geometry: bool = False
    #: File at a fixed place in the project, whatever part workspace is in use.
    project_file: str | None = None
    #: File beside the robot it belongs to: ``robots/<name>`` plus this ending.
    beside_robot: str | None = None
    #: Holds for the robot as it was: a changed robot makes it stale.
    follows_robot: bool = False


KIND_INFO: Final[Mapping[ArtifactKind, KindInfo]] = {
    ArtifactKind.PART_MESH: KindInfo("meshed part", "geometry_3d/preview_3d.json"),
    ArtifactKind.CAD_FILE: KindInfo("CAD file (STEP)", None),
    ArtifactKind.DESIGN_BRIEF: KindInfo(
        "design brief", "design_brief_3d.json", follows_geometry=True
    ),
    ArtifactKind.REQUIREMENT_CONTRACT: KindInfo(
        "requirement contract", "requirement_contract_3d.json"
    ),
    ArtifactKind.PART_CHECK: KindInfo(
        "part check", "certification_3d/part_check.json", follows_geometry=True
    ),
    ArtifactKind.CONTRACT_CLOSURE: KindInfo(
        "closed contract",
        "certification_3d/contract_closure.json",
        follows_geometry=True,
    ),
    ArtifactKind.CANDIDATE_RANKING: KindInfo(
        "candidate ranking", "candidates_3d/ranking.json", follows_geometry=True
    ),
    ArtifactKind.FEM_RESULT_3D: KindInfo(
        "3D FEM result", "results_3d/latest_fem_3d.npz", follows_geometry=True
    ),
    ArtifactKind.SENSOR_READINGS: KindInfo(
        "sensor readings", "identification/simulated_readings.csv"
    ),
    ArtifactKind.SENSOR_LAYOUT: KindInfo("sensor layout file", None),
    ArtifactKind.SENSOR_LOG: KindInfo("sensor log", None),
    ArtifactKind.SENSOR_TWIN: KindInfo(
        "sensor twin calibration",
        "identification/sensor_twin_calibration.json",
        follows_geometry=True,
    ),
    ArtifactKind.LOAD_RECONSTRUCTION: KindInfo(
        "loads read from sensors",
        "identification/sensor_twin_report.json",
        follows_geometry=True,
    ),
    ArtifactKind.SENSOR_LOG_REPLAY: KindInfo(
        "sensor log replay",
        "identification/sensor_log_replay.json",
        follows_geometry=True,
    ),
    ArtifactKind.HYSTERESIS_TEST: KindInfo("hysteresis test table (CSV)", None),
    ArtifactKind.BUSHING_TWIN: KindInfo(
        "calibrated bushing twin", "materials/bushing_twin.json"
    ),
    ArtifactKind.BUSHING_DESIGN_SEARCH: KindInfo(
        "bushing design search", "bushing_design/design.json"
    ),
    ArtifactKind.ADOPTED_BUSHING: KindInfo(
        "adopted bushing design", "materials/bushing_design.json"
    ),
    ArtifactKind.SURROGATE_BUNDLE_3D: KindInfo(
        "3D surrogate bundle",
        None,
        marker="bundle.json",
        session_key="active_parametric_bundle_3d",
    ),
    ArtifactKind.ROBOT_DESCRIPTION: KindInfo("robot file (URDF or MJCF)", None),
    ArtifactKind.ROBOT: KindInfo("robot", None, session_key="last_robot"),
    ArtifactKind.PART_STIFFNESS: KindInfo(
        "part stiffness",
        None,
        project_file="robots/part_stiffness.json",
        follows_geometry=True,
    ),
    ArtifactKind.FLEXIBLE_PART: KindInfo(
        "flexible body of the part",
        None,
        project_file="robots/part_flexible.json",
        follows_geometry=True,
    ),
    ArtifactKind.DRIVE_TEST_PLAN: KindInfo(
        "planned drive test",
        None,
        session_key="last_joint_excitation",
        beside_robot=".excitation.json",
    ),
    ArtifactKind.JOINT_LOG: KindInfo(
        "joint log",
        None,
        session_key="last_joint_log",
        beside_robot=".simulated_log.csv",
    ),
    ArtifactKind.JOINT_DRIVES: KindInfo(
        "set of fitted joint drives", None, beside_robot=".drives.json"
    ),
    ArtifactKind.FINGERTIP_PAD: KindInfo(
        "measured fingertip", None, beside_robot=".fingertip.json"
    ),
    ArtifactKind.SOLE_PAD: KindInfo(
        "measured sole pad", None, beside_robot=".sole.json"
    ),
    ArtifactKind.ROBOT_RUN: KindInfo(
        "recorded robot run",
        None,
        session_key="last_joint_run",
        beside_robot=".run.csv",
        follows_robot=True,
    ),
    ArtifactKind.ROBOT_GUARD: KindInfo(
        "tested safety filter", None, beside_robot=".guard.json", follows_robot=True
    ),
    ArtifactKind.WARM_UP_LOG: KindInfo(
        "warm-up log",
        None,
        session_key="last_warm_up_log",
        beside_robot=".warmup_log.csv",
    ),
    ArtifactKind.MOTOR_VALUES: KindInfo(
        "set of motor values", None, beside_robot=".motors.json"
    ),
    ArtifactKind.CONTACT_CHECK: KindInfo(
        "contact pressure check",
        None,
        project_file="robots/contact_pressure_check.json",
        follows_geometry=True,
    ),
    ArtifactKind.TOOL_PAD_DESIGN: KindInfo(
        "tool pad design",
        None,
        project_file="robots/contact_pad_design.json",
        follows_geometry=True,
    ),
    ArtifactKind.CONTACT_WRENCH_LOG: KindInfo("contact-wrench log", None),
}

ROBOTS_DIR: Final = "robots"
ROBOT_SUFFIX: Final = ".robot.json"


def beside_robot(robot_file: str, ending: str) -> str:
    """``robots/arm.robot.json`` and ``.drives.json`` give ``robots/arm.drives.json``."""
    return robot_file.removesuffix(ROBOT_SUFFIX) + ending


def saved_robots(workspace_root: Path) -> list[str]:
    """Every robot saved in the project, as project paths."""
    return sorted(
        f"{ROBOTS_DIR}/{p.name}"
        for p in (workspace_root / ROBOTS_DIR).glob(f"*{ROBOT_SUFFIX}")
    )


#: Finds a file that the arguments do not name: (arguments, project folder, robot file) -> path.
PathFinder = Callable[[Mapping[str, Any], Path, "str | None"], "str | None"]


@dataclass(frozen=True, slots=True)
class ArtifactNeed:
    """One input a capability reads.

    ``path_arg`` names the argument that points at the file (or folder); when
    the call gives it, that path is checked instead of the workspace default.
    ``optional`` needs are only checked when ``path_arg`` is given. ``when``
    limits the need to calls whose arguments match (for example a bushing search
    aimed at the project's own twin). ``if_present`` marks a file the call uses
    when the project has it and does without otherwise. ``find`` names the file
    where neither the arguments nor the kind's usual place do (the mesh of the
    part a robot carries).
    """

    kind: ArtifactKind
    path_arg: str | None = None
    optional: bool = False
    when: Callable[[Mapping[str, Any]], bool] | None = None
    if_present: bool = False
    find: PathFinder | None = None

    def applies(self, args: Mapping[str, Any]) -> bool:
        if self.when is not None and not self.when(args):
            return False
        if self.optional:
            raw = None if self.path_arg is None else args.get(self.path_arg)
            return isinstance(raw, str) and bool(raw.strip())
        return True


@dataclass(frozen=True, slots=True)
class ArtifactOutput:
    """One artefact a successful call writes.

    ``path_arg`` and ``default_path`` place artefacts that are not in the part
    workspace (a surrogate bundle's folder); ``workspace_arg`` names the
    argument of the workspace it is written into when that is not the call's
    own ``workspace_dir`` (adopting a candidate into another folder). ``when``
    limits it to calls whose arguments match, and ``find`` names the file where
    the arguments decide its name.
    """

    kind: ArtifactKind
    path_arg: str | None = None
    default_path: str | None = None
    workspace_arg: str | None = None
    when: Callable[[Mapping[str, Any]], bool] | None = None
    find: PathFinder | None = None

    def applies(self, args: Mapping[str, Any]) -> bool:
        return self.when is None or self.when(args)


def needs(*items: ArtifactKind | ArtifactNeed) -> tuple[ArtifactNeed, ...]:
    return tuple(i if isinstance(i, ArtifactNeed) else ArtifactNeed(i) for i in items)


def produces(*items: ArtifactKind | ArtifactOutput) -> tuple[ArtifactOutput, ...]:
    return tuple(
        i if isinstance(i, ArtifactOutput) else ArtifactOutput(i) for i in items
    )


K = ArtifactKind


def _given(name: str) -> Callable[[Mapping[str, Any]], bool]:
    return lambda a: bool(a.get(name))


def _lacks(*names: str) -> Callable[[Mapping[str, Any]], bool]:
    """The call leaves at least one of these to the design brief."""
    return lambda a: any(a.get(n) is None for n in names)


_ROBOT_NAME = re.compile(
    r"<(?:robot|mujoco)\b[^>]*?\b(?:name|model)\s*=\s*[\"']([^\"']+)"
)


def _imported_robot(
    args: Mapping[str, Any], root: Path, _robot: str | None
) -> str | None:
    """Where an import saves the robot: named by the call, or by the robot file itself."""
    name = args.get("name")
    if not name:
        from piginot.robotics.robot_import import builtin_robot_path

        raw = args.get("robot_path")
        try:
            file = (
                root / str(raw) if raw else builtin_robot_path(str(args.get("builtin")))
            )
            found = _ROBOT_NAME.search(
                file.read_text(encoding="utf-8", errors="replace")
            )
        except (OSError, ValueError):
            return None
        name = found.group(1) if found else "robot"
    safe = re.sub(r"[^A-Za-z0-9_-]", "_", str(name))[:64].strip("_") or "robot"
    return f"{ROBOTS_DIR}/{safe}{ROBOT_SUFFIX}"


def _mounted_part(kind: ArtifactKind) -> PathFinder:
    """A file of the part the robot carries, in the workspace it was mounted from."""

    def find(args: Mapping[str, Any], root: Path, robot: str | None) -> str | None:
        settings = args.get("part_health_settings")
        folder = (
            settings.get("workspace_dir") if isinstance(settings, Mapping) else None
        )
        if not folder and robot is not None:
            try:
                doc = json.loads((root / robot).read_text(encoding="utf-8"))
                parts = doc.get("mounted_parts") or []
                folder = parts[0].get("workspace_dir") if parts else None
            except (OSError, ValueError, AttributeError):
                return None
        return f"{folder}/{KIND_INFO[kind].workspace_file}" if folder else None

    return find


_ROBOT = ArtifactNeed(K.ROBOT, path_arg="robot")
_DRIVES = ArtifactNeed(K.JOINT_DRIVES, if_present=True)
_MOTORS = ArtifactNeed(K.MOTOR_VALUES, if_present=True)
_FACES_AND_MATERIAL = ("youngs_modulus_mpa", "poisson_ratio")
_SAVED_ROBOT = ArtifactOutput(K.ROBOT, path_arg="robot")

#: What the robotics capabilities read and write. The saved robot is the hub: a part mounted on
#: it or a drive fitted to it changes that one file, and every later step reads it.
ROBOT_ARTIFACT_IO: Final[
    Mapping[str, tuple[tuple[ArtifactNeed, ...], tuple[ArtifactOutput, ...]]]
] = {
    "robotics.robot_status": (
        needs(ArtifactNeed(K.ROBOT, path_arg="robot", if_present=True)),
        produces(),
    ),
    "robotics.import_robot": (
        needs(ArtifactNeed(K.ROBOT_DESCRIPTION, path_arg="robot_path", optional=True)),
        produces(ArtifactOutput(K.ROBOT, find=_imported_robot)),
    ),
    "robotics.robot_pose": (needs(_ROBOT), produces()),
    "robotics.robot_effective_mass": (needs(_ROBOT), produces()),
    "control.robot_reach_clik": (needs(_ROBOT), produces()),
    # The part on the robot
    "robotics.part_interface_stiffness": (
        needs(
            K.PART_MESH,
            ArtifactNeed(
                K.DESIGN_BRIEF,
                when=lambda a: (
                    _lacks(*_FACES_AND_MATERIAL)(a)
                    or not (a.get("held_faces") and a.get("interface_faces"))
                ),
            ),
        ),
        produces(K.PART_STIFFNESS),
    ),
    "robotics.reduce_flexible_part": (
        needs(
            K.PART_MESH,
            ArtifactNeed(
                K.DESIGN_BRIEF,
                when=lambda a: (
                    _lacks(*_FACES_AND_MATERIAL, "density_kg_m3")(a)
                    or not (a.get("held_faces") and a.get("interface_faces"))
                ),
            ),
        ),
        produces(K.FLEXIBLE_PART),
    ),
    "robotics.mount_part_on_robot": (
        needs(
            _ROBOT,
            K.PART_MESH,
            ArtifactNeed(K.DESIGN_BRIEF, when=_lacks("density_kg_m3")),
            ArtifactNeed(K.PART_STIFFNESS, when=_given("compliant")),
        ),
        produces(_SAVED_ROBOT),
    ),
    # The drives
    "robotics.design_joint_excitation": (needs(_ROBOT), produces(K.DRIVE_TEST_PLAN)),
    "robotics.simulate_joint_log": (
        needs(
            _ROBOT,
            ArtifactNeed(K.DRIVE_TEST_PLAN, path_arg="excitation_path"),
            ArtifactNeed(K.JOINT_DRIVES, path_arg="drives_path", optional=True),
        ),
        produces(K.JOINT_LOG),
    ),
    "robotics.identify_joint_drives": (
        needs(
            _ROBOT,
            ArtifactNeed(K.JOINT_LOG, path_arg="log_path"),
            ArtifactNeed(K.JOINT_LOG, path_arg="validation_log_path", optional=True),
        ),
        produces(
            K.JOINT_DRIVES,
            ArtifactOutput(
                K.ROBOT,
                path_arg="robot",
                when=lambda a: a.get("apply_to_robot", True) is not False,
            ),
        ),
    ),
    # Runs of the robot
    "control.robot_mpc_track": (
        needs(_ROBOT),
        produces(
            K.ROBOT_RUN,
            ArtifactOutput(
                K.ROBOT_GUARD,
                when=lambda a: (
                    a.get("filter_type") == "fast"
                    and a.get("safety_filter", True) is not False
                    and not (a.get("locked_joints") or a.get("free_joints"))
                ),
            ),
        ),
    ),
    "robotics.fingertip_pad": (
        needs(
            _ROBOT,
            K.PART_MESH,
            ArtifactNeed(
                K.DESIGN_BRIEF,
                when=lambda a: (
                    _lacks(*_FACES_AND_MATERIAL)(a)
                    or not (a.get("held_faces") and a.get("interface_faces"))
                ),
            ),
        ),
        produces(K.FINGERTIP_PAD),
    ),
    "robotics.robot_grasp_check": (
        needs(
            _ROBOT,
            ArtifactNeed(K.FINGERTIP_PAD, when=_given("own_fingertip")),
            ArtifactNeed(
                K.DESIGN_BRIEF,
                when=lambda a: bool(
                    a.get("tactile")
                    and a.get("pad_from_design_brief")
                    and not a.get("own_fingertip")
                ),
            ),
        ),
        produces(),
    ),
    "robotics.sole_pad": (
        needs(
            _ROBOT, ArtifactNeed(K.DESIGN_BRIEF, when=_given("pad_from_design_brief"))
        ),
        produces(K.SOLE_PAD),
    ),
    "control.humanoid_stand": (
        needs(_ROBOT, ArtifactNeed(K.SOLE_PAD, when=_given("soft_soles"))),
        produces(K.ROBOT_RUN),
    ),
    "control.humanoid_walk": (
        needs(
            _ROBOT,
            ArtifactNeed(K.SOLE_PAD, when=_given("soft_soles")),
            ArtifactNeed(
                K.PART_MESH,
                when=_given("part_health"),
                find=_mounted_part(K.PART_MESH),
            ),
            ArtifactNeed(
                K.DESIGN_BRIEF,
                when=_given("part_health"),
                find=_mounted_part(K.DESIGN_BRIEF),
            ),
        ),
        produces(K.ROBOT_RUN),
    ),
    # The motors
    "robotics.motor_heat": (
        needs(_ROBOT, ArtifactNeed(K.ROBOT_RUN, path_arg="log_path"), _DRIVES, _MOTORS),
        produces(ArtifactOutput(K.MOTOR_VALUES, when=_given("motors"))),
    ),
    "robotics.simulate_motor_temperature_log": (
        needs(_ROBOT, ArtifactNeed(K.ROBOT_RUN, path_arg="log_path"), _DRIVES, _MOTORS),
        produces(K.WARM_UP_LOG),
    ),
    "robotics.identify_motor_thermal": (
        needs(
            _ROBOT,
            ArtifactNeed(K.WARM_UP_LOG, path_arg="log_path"),
            ArtifactNeed(K.WARM_UP_LOG, path_arg="validation_log_path", optional=True),
            _DRIVES,
            _MOTORS,
        ),
        produces(K.MOTOR_VALUES),
    ),
    # Contact with a person
    "robotics.contact_pressure_check": (
        needs(
            K.PART_MESH,
            ArtifactNeed(K.DESIGN_BRIEF, when=_lacks("contact_face")),
            ArtifactNeed(
                K.ROBOT, path_arg="robot", when=_lacks("robot_effective_mass_kg")
            ),
        ),
        produces(K.CONTACT_CHECK),
    ),
    "robotics.contact_pad_redesign": (
        needs(K.CONTACT_CHECK),
        produces(K.TOOL_PAD_DESIGN),
    ),
    # Handing the robot on
    "export.robot_model": (
        needs(
            ArtifactNeed(
                K.ROBOT, path_arg="robot", when=lambda a: not a.get("part_only")
            ),
            ArtifactNeed(K.PART_MESH, when=_given("part_only")),
            ArtifactNeed(
                K.DESIGN_BRIEF,
                when=lambda a: (
                    bool(a.get("part_only")) and a.get("density_kg_m3") is None
                ),
            ),
            ArtifactNeed(
                K.PART_STIFFNESS,
                when=lambda a: bool(a.get("part_only") and a.get("compliant")),
            ),
            ArtifactNeed(K.FLEXIBLE_PART, when=_given("flexible")),
            _DRIVES,
        ),
        produces(),
    ),
    "export.ros2_robot_safety_package": (
        needs(
            _ROBOT,
            ArtifactNeed(
                K.ROBOT_GUARD,
                if_present=True,
                when=lambda a: a.get("tested_filter", True) is not False,
            ),
        ),
        produces(),
    ),
    # Logs and built-in plants that need no robot
    "robotics.import_wrench_trace": (
        needs(ArtifactNeed(K.CONTACT_WRENCH_LOG, path_arg="input_path")),
        produces(),
    ),
    "robotics.contact_log_check": (
        needs(
            ArtifactNeed(K.CONTACT_WRENCH_LOG, path_arg="input_path"),
            # The log counts for the project's robot when there is one.
            ArtifactNeed(K.ROBOT, path_arg="robot", if_present=True),
            ArtifactNeed(K.FINGERTIP_PAD, when=_given("own_fingertip")),
        ),
        produces(),
    ),
    "robotics.rollout_newton": (
        needs(
            ArtifactNeed(K.PART_MESH, when=lambda a: a.get("scene") == "project_part")
        ),
        produces(),
    ),
}

#: Built-in capabilities' inputs and outputs: the four main chains (statement,
#: brief, contract, check and closure; hysteresis to bushing; sensors to field;
#: CAD to surrogate) and the steps around them. A capability that is not listed
#: is "undeclared": a plan check says so instead of assuming it is ready.
BUILTIN_ARTIFACT_IO: Final[
    Mapping[str, tuple[tuple[ArtifactNeed, ...], tuple[ArtifactOutput, ...]]]
] = {
    # Part geometry
    "cad.generate_sample_3d": (needs(), produces(K.PART_MESH)),
    "cad.import_3d": (
        needs(ArtifactNeed(K.CAD_FILE, path_arg="step_path")),
        produces(K.PART_MESH),
    ),
    "cad.generate_bushing_3d": (needs(), produces(K.PART_MESH)),
    "cad.list_faces_3d": (needs(K.PART_MESH), produces()),
    # Statement, brief, contract, check, closure
    "cad.propose_brief_from_text": (needs(K.PART_MESH), produces()),
    "cad.set_design_brief_3d": (needs(K.PART_MESH), produces(K.DESIGN_BRIEF)),
    "cad.set_requirement_contract_3d": (
        needs(K.DESIGN_BRIEF),
        produces(K.REQUIREMENT_CONTRACT),
    ),
    "certify.check_part_3d": (
        needs(K.PART_MESH, K.DESIGN_BRIEF),
        produces(K.PART_CHECK),
    ),
    "certify.evaluate_contract_3d": (
        needs(
            K.REQUIREMENT_CONTRACT,
            K.DESIGN_BRIEF,
            ArtifactNeed(K.PART_CHECK, path_arg="report_path"),
        ),
        produces(),
    ),
    "certify.close_contract_3d": (
        needs(
            K.REQUIREMENT_CONTRACT,
            K.DESIGN_BRIEF,
            ArtifactNeed(K.PART_CHECK, path_arg="report_path"),
        ),
        produces(K.CONTRACT_CLOSURE),
    ),
    "design.rank_candidates_3d": (
        needs(K.PART_MESH, K.DESIGN_BRIEF),
        produces(K.CANDIDATE_RANKING),
    ),
    "design.adopt_candidate_3d": (
        needs(ArtifactNeed(K.CANDIDATE_RANKING, path_arg="ranking_path")),
        produces(
            ArtifactOutput(K.PART_MESH, workspace_arg="target_workspace_dir"),
            ArtifactOutput(K.DESIGN_BRIEF, workspace_arg="target_workspace_dir"),
        ),
    ),
    # Analysis and export of the part
    "fem.solve_3d_solid": (needs(K.PART_MESH), produces(K.FEM_RESULT_3D)),
    "multiphysics.solve_modal_3d": (needs(K.PART_MESH), produces()),
    "export.vtu_or_glb_3d": (needs(K.PART_MESH, K.FEM_RESULT_3D), produces()),
    # Sensors to loads and field
    "identify.simulate_sensor_readings_3d": (
        needs(K.PART_MESH, K.DESIGN_BRIEF),
        produces(ArtifactOutput(K.SENSOR_READINGS, path_arg="output_path")),
    ),
    "identify.reconstruct_from_sensors_3d": (
        needs(K.PART_MESH, ArtifactNeed(K.SENSOR_READINGS, path_arg="readings_path")),
        produces(K.LOAD_RECONSTRUCTION),
    ),
    "identify.calibrate_sensor_twin_3d": (needs(K.PART_MESH), produces(K.SENSOR_TWIN)),
    "identify.replay_sensor_log_3d": (
        needs(
            K.PART_MESH,
            ArtifactNeed(K.SENSOR_LAYOUT, path_arg="layout_path"),
            ArtifactNeed(K.SENSOR_LOG, path_arg="log_path"),
        ),
        produces(K.SENSOR_LOG_REPLAY),
    ),
    # Hysteresis to bushing
    "validate.calibrate_bushing_twin": (
        needs(ArtifactNeed(K.HYSTERESIS_TEST, path_arg="csv_path", optional=True)),
        produces(K.BUSHING_TWIN),
    ),
    "export.bushing_material": (
        needs(ArtifactNeed(K.BUSHING_TWIN, path_arg="twin_path")),
        produces(),
    ),
    "design.bushing_for_hysteresis": (
        needs(
            ArtifactNeed(
                K.BUSHING_TWIN,
                when=lambda a: a.get("target_source") == "project_twin",
            )
        ),
        produces(K.BUSHING_DESIGN_SEARCH),
    ),
    "design.adopt_bushing_design": (
        needs(ArtifactNeed(K.BUSHING_DESIGN_SEARCH, path_arg="design_path")),
        produces(K.PART_MESH, K.ADOPTED_BUSHING),
    ),
    # CAD to surrogate
    "surrogate.train_parametric_3d": (
        needs(
            ArtifactNeed(
                K.SURROGATE_BUNDLE_3D, path_arg="base_bundle_dir", optional=True
            )
        ),
        produces(
            ArtifactOutput(
                K.SURROGATE_BUNDLE_3D,
                path_arg="output_dir",
                default_path="parametric_3d_bundle",
            )
        ),
    ),
    "surrogate.predict_parametric_3d": (
        needs(ArtifactNeed(K.SURROGATE_BUNDLE_3D, path_arg="bundle_dir")),
        produces(),
    ),
    "surrogate.red_team_3d": (
        needs(ArtifactNeed(K.SURROGATE_BUNDLE_3D, path_arg="bundle_dir")),
        produces(),
    ),
    "surrogate.check_discretization_3d": (
        needs(ArtifactNeed(K.SURROGATE_BUNDLE_3D, path_arg="bundle_dir")),
        produces(),
    ),
    **ROBOT_ARTIFACT_IO,
}


def apply_builtin_artifact_io(reg: CapabilityRegistry) -> None:
    """Attach :data:`BUILTIN_ARTIFACT_IO` to the registered built-in specs.

    A spec that already declares its own ``needs`` or ``produces`` keeps them.
    A name in the table that is not registered is an error, so a renamed
    capability cannot silently lose its declaration.
    """
    for name, (need, out) in BUILTIN_ARTIFACT_IO.items():
        if not reg.has(name):
            raise KeyError(f"artifact declaration for unknown capability {name!r}")
        spec, handler = reg.get(name)
        if spec.needs is not None or spec.produces is not None:
            continue
        reg.register(replace(spec, needs=need, produces=out), handler, overwrite=True)


def consumers_of(
    reg: CapabilityRegistry, kinds: frozenset[ArtifactKind]
) -> list[tuple[str, tuple[ArtifactNeed, ...]]]:
    """Declared capabilities that read any of ``kinds``, by name."""
    out: list[tuple[str, tuple[ArtifactNeed, ...]]] = []
    for name in reg.names():
        spec, _ = reg.get(name)
        if spec.needs and any(n.kind in kinds for n in spec.needs):
            out.append((name, spec.needs))
    return out


def producers_of(reg: CapabilityRegistry, kind: ArtifactKind) -> list[str]:
    """Declared capabilities that write ``kind``, by name."""
    return [
        name
        for name in reg.names()
        if any(o.kind is kind for o in (reg.get(name)[0].produces or ()))
    ]


def artifact_io_descriptor(
    need: tuple[ArtifactNeed, ...] | None, out: tuple[ArtifactOutput, ...] | None
) -> dict[str, Any] | None:
    """The ``artifacts`` block of a capability descriptor, or None when undeclared."""
    if need is None and out is None:
        return None
    return {
        "needs": [
            {
                "kind": n.kind.value,
                "label": KIND_INFO[n.kind].label,
                **({"path_arg": n.path_arg} if n.path_arg else {}),
                **({"optional": True} if n.optional else {}),
                **({"conditional": True} if n.when is not None else {}),
                **({"if_present": True} if n.if_present else {}),
            }
            for n in (need or ())
        ],
        "produces": [
            {
                "kind": o.kind.value,
                "label": KIND_INFO[o.kind].label,
                **({"conditional": True} if o.when is not None else {}),
            }
            for o in (out or ())
        ],
    }


__all__ = (
    "BUILTIN_ARTIFACT_IO",
    "KIND_INFO",
    "ROBOTS_DIR",
    "ROBOT_ARTIFACT_IO",
    "ROBOT_SUFFIX",
    "ArtifactKind",
    "ArtifactNeed",
    "ArtifactOutput",
    "KindInfo",
    "PathFinder",
    "apply_builtin_artifact_io",
    "artifact_io_descriptor",
    "beside_robot",
    "consumers_of",
    "needs",
    "produces",
    "producers_of",
    "saved_robots",
)
