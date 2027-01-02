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

The same declarations decide which files a run's ledger entry lists as read, so
they must name every project file a call opens, not only the ones it cannot do
without: ``side_input`` marks the others. A file that only another file names
(the base bundle of a retrained one) is reported by the call itself with
:meth:`~piginot.harness.session.HarnessContext.record_input`.
"""

from __future__ import annotations

import json
import re
from collections.abc import Callable, Iterable, Mapping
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
    LOAD_ENVELOPE = "load_envelope"
    FAILURE_REGRESSION_SUITE = "failure_regression_suite"
    REGRESSION_REPLAY = "regression_replay"
    CONTRACT_CLOSURE = "contract_closure"
    CANDIDATE_RANKING = "candidate_ranking"
    FEM_RESULT_3D = "fem_result_3d"
    POST_BUCKLING = "post_buckling"
    PAST_YIELD = "past_yield"
    BREAKING_LOAD = "breaking_load"
    FATIGUE_LIFE = "fatigue_life"
    UNDER_PRESSURE = "under_pressure"
    RUBBER_CYCLES = "rubber_cycles"
    TOOL_CONTACT = "tool_contact"
    SUDDEN_LOAD = "sudden_load"
    TAUGHT_SOLVER = "taught_solver"
    PART_ANSWERS = "part_answers"
    METHOD_CHOICE = "method_choice"
    ANSWER_CHECKS = "answer_checks"
    ANSWERED_LOADS = "answered_loads"
    HEATING_MAP = "heating_map"
    HEATING_CHECKS = "heating_checks"
    ANSWERED_HEATING = "answered_heating"
    DESIGN_JUDGE = "design_judge"
    JUDGED_DESIGNS = "judged_designs"
    DECISION_CONTRACT = "decision_contract"
    DECISION_REPORT = "decision_report"
    DECISION_BENCHMARK = "decision_benchmark"
    SENSOR_READINGS = "sensor_readings"
    SENSOR_LAYOUT = "sensor_layout"
    SENSOR_LOG = "sensor_log"
    SENSOR_TWIN = "sensor_twin"
    LOAD_RECONSTRUCTION = "load_reconstruction"
    SENSOR_LOG_REPLAY = "sensor_log_replay"
    ACTIVE_TWIN_REQUEST = "active_twin_request"
    BAND_IDENTIFIABILITY_AUDIT = "band_identifiability_audit"
    ACTIVE_TWIN_BENCHMARK = "active_twin_benchmark"
    INSPECTION_SCAN = "inspection_scan"
    AS_BUILT_REPORT = "as_built_report"
    SPECIMEN_TWIN_RECORD = "specimen_twin_record"
    AS_BUILT_BENCHMARK = "as_built_benchmark"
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
    PART_LIFE_RECORD = "part_life_record"
    ROBOT_GUARD = "robot_guard"
    ROBOT_EVIDENCE = "robot_evidence"
    HUMANOID_CONTROLLER = "humanoid_controller"
    WARM_UP_LOG = "warm_up_log"
    MOTOR_VALUES = "motor_values"
    CONTACT_CHECK = "contact_check"
    TOOL_PAD_DESIGN = "tool_pad_design"
    CONTACT_WRENCH_LOG = "contact_wrench_log"
    LOADS_AND_SUPPORTS = "loads_and_supports"
    IDENTIFIED_MATERIAL = "identified_material"
    SURROGATE_BUNDLE = "surrogate_bundle"
    SURROGATE_QUALIFICATION = "surrogate_qualification"
    RED_TEAM_REPORT = "red_team_report"
    ERROR_BANDS = "error_bands"
    DISCRETIZATION_CHECK = "discretization_check"
    MODEL_CHECKPOINT = "model_checkpoint"
    MESH_DATASET = "mesh_dataset"
    SERVING_LEDGER = "serving_ledger"
    SIGNOFF_LEDGER = "signoff_ledger"
    TRUST_RECEIPT = "trust_receipt"
    CREDIBILITY_PASSPORT = "credibility_passport"
    COUPON_TESTS = "coupon_tests"
    COMPONENT_TESTS = "component_tests"
    SPECIMEN_OBSERVATIONS = "specimen_observations"
    FULL_FIELD_FRAMES = "full_field_frames"
    IDENTIFICATION_OPERATOR = "identification_operator"
    SURROGATE_PREDICTIONS = "surrogate_predictions"
    MODEL_TEST = "model_test"
    OUTSIDE_MODEL_CHECK = "outside_model_check"
    CAE_ARCHIVE = "cae_archive"
    SOLVED_FALLBACKS = "solved_fallbacks"
    SHADOW_EVALUATION = "shadow_evaluation"
    SIGNOFF = "signoff"


@dataclass(frozen=True, slots=True)
class KindInfo:
    """Where an artefact kind lives and how to name it to a person."""

    label: str
    #: File inside the part workspace, or None for files only an argument names.
    workspace_file: str | None
    #: The kind is a folder; ``marker`` is the file that shows it is complete.
    marker: str | None = None
    #: Session key that remembers the current one (``bundle_dir`` defaults to it). It goes
    #: before ``workspace_file``, as it does in the calls.
    session_key: str | None = None
    #: Depends on the part's geometry: a new mesh in the workspace makes it stale.
    follows_geometry: bool = False
    #: File at a fixed place in the project, whatever part workspace is in use.
    project_file: str | None = None
    #: File beside the robot it belongs to: ``robots/<name>`` plus this ending.
    beside_robot: str | None = None
    #: Holds for the robot as it was: a changed robot makes it stale.
    follows_robot: bool = False
    #: Files beside it that are part of the same artefact (a bundle's weights).
    with_files: tuple[str, ...] = ()
    #: Files of the same artefact that its own content names, beside it.
    named_files: Callable[[Path], Iterable[str]] | None = None


def _material_weights(manifest: Path) -> Iterable[str]:
    """The weights file an identified material's JSON manifest points at."""
    if manifest.suffix.lower() != ".json":
        return ()
    weights = json.loads(manifest.read_text(encoding="utf-8")).get("weights_relpath")
    return (str(weights),) if weights else ()


def _history(label: str, name: str, *states: str) -> KindInfo:
    """A part taken through a load history: its document and the fields it names."""
    return KindInfo(
        label,
        f"results_3d/{name}.json",
        follows_geometry=True,
        with_files=tuple(f"{name}_{state}.npz" for state in states),
    )


KIND_INFO: Final[Mapping[ArtifactKind, KindInfo]] = {
    ArtifactKind.PART_MESH: KindInfo(
        "meshed part", "geometry_3d/preview_3d.json", with_files=("mesh_3d.json",)
    ),
    ArtifactKind.CAD_FILE: KindInfo("CAD file (STEP or STL)", None),
    ArtifactKind.DESIGN_BRIEF: KindInfo(
        "design brief", "design_brief_3d.json", follows_geometry=True
    ),
    ArtifactKind.REQUIREMENT_CONTRACT: KindInfo(
        "requirement contract", "requirement_contract_3d.json"
    ),
    ArtifactKind.PART_CHECK: KindInfo(
        "part check", "certification_3d/part_check.json", follows_geometry=True
    ),
    ArtifactKind.LOAD_ENVELOPE: KindInfo(
        "load envelope", "certification_3d/load_envelope.json", follows_geometry=True
    ),
    ArtifactKind.FAILURE_REGRESSION_SUITE: KindInfo(
        "failure regression suite",
        "certification_3d/failure_regression_cases.json",
        follows_geometry=True,
    ),
    ArtifactKind.REGRESSION_REPLAY: KindInfo(
        "regression replay",
        "certification_3d/regression_replay.json",
        follows_geometry=True,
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
    ArtifactKind.POST_BUCKLING: KindInfo(
        "buckling path",
        "results_3d/post_buckling.json",
        follows_geometry=True,
        with_files=("post_buckling_end.npz", "post_buckling_limit.npz"),
    ),
    ArtifactKind.BREAKING_LOAD: _history(
        "breaking load", "breaking_load", "highest_load", "cracking", "broken", "last"
    ),
    ArtifactKind.FATIGUE_LIFE: _history(
        "fatigue life",
        "fatigue_life",
        "crack_starts",
        "before_breaking",
        "broken",
        "loaded",
        "last",
    ),
    ArtifactKind.PAST_YIELD: _history(
        "loading past yield", "past_yield", "loaded", "unloaded", "stopped"
    ),
    ArtifactKind.UNDER_PRESSURE: _history(
        "part under pressure", "under_pressure", "loaded", "stopped"
    ),
    ArtifactKind.RUBBER_CYCLES: _history(
        "rubber under repeated load",
        "rubber_cycles",
        "first_peak",
        "last_peak",
        "unloaded",
        "stopped",
    ),
    ArtifactKind.TOOL_CONTACT: _history(
        "tool pressed into the part", "tool_contact", "pressed", "lifted", "stopped"
    ),
    ArtifactKind.SUDDEN_LOAD: _history(
        "part under a sudden load", "sudden_load", "farthest", "end", "stopped"
    ),
    ArtifactKind.MODEL_TEST: KindInfo(
        "load cases for a model of your own",
        "model_test/test.json",
        marker="test.json",
        follows_geometry=True,
        with_files=("cases.npz", "practice.npz"),
    ),
    ArtifactKind.OUTSIDE_MODEL_CHECK: KindInfo(
        "check of a model of your own",
        "model_test/latest_check.json",
        follows_geometry=True,
    ),
    ArtifactKind.TAUGHT_SOLVER: KindInfo(
        "what the solver was taught about the part",
        "part_model_3d/report.json",
        with_files=("model.npz",),
    ),
    ArtifactKind.PART_ANSWERS: KindInfo(
        "quick answers for the part, with their error bands",
        "part_answers_3d/answer_bands.json",
        follows_geometry=True,
        with_files=("model.npz", "report.json"),
    ),
    ArtifactKind.METHOD_CHOICE: KindInfo(
        "choice of how to answer many loads",
        "part_answers_3d/method_choice.json",
        follows_geometry=True,
    ),
    ArtifactKind.ANSWER_CHECKS: KindInfo(
        "later checks of the error bands of quick answers",
        "part_answers_3d/band_checks.json",
        follows_geometry=True,
    ),
    ArtifactKind.ANSWERED_LOADS: KindInfo(
        "what other loads do to the part",
        "results_3d/answered_loads.json",
        follows_geometry=True,
        with_files=("answered_load.npz",),
    ),
    ArtifactKind.HEATING_MAP: KindInfo(
        "map of how warm the part gets under repeated load",
        "heating_map_3d/heating_map.json",
        follows_geometry=True,
        with_files=("heating_map.npz",),
    ),
    ArtifactKind.HEATING_CHECKS: KindInfo(
        "later checks of the error bands of the heating map",
        "heating_map_3d/band_checks.json",
        follows_geometry=True,
    ),
    ArtifactKind.ANSWERED_HEATING: KindInfo(
        "how warm other repeated loads make the part",
        "results_3d/answered_self_heating.json",
        follows_geometry=True,
        with_files=("answered_self_heating.npz",),
    ),
    ArtifactKind.DESIGN_JUDGE: KindInfo(
        "judge of designs, with its error band",
        "design_judge_3d/judge.json",
        with_files=("network.safetensors",),
    ),
    ArtifactKind.JUDGED_DESIGNS: KindInfo(
        "designs ranked by the load at which they break",
        "results_3d/design_judgements.json",
    ),
    ArtifactKind.DECISION_CONTRACT: KindInfo(
        "decision contract", "decision_contract_3d.json"
    ),
    ArtifactKind.DECISION_REPORT: KindInfo(
        "decision selection report", "results_3d/decision_report_3d.json"
    ),
    ArtifactKind.DECISION_BENCHMARK: KindInfo(
        "decision-quality benchmark", "results_3d/decision_benchmark_3d.json"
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
    ArtifactKind.ACTIVE_TWIN_REQUEST: KindInfo(
        "active digital twin measurement request",
        "identification/active_twin_request.json",
        follows_geometry=True,
    ),
    ArtifactKind.BAND_IDENTIFIABILITY_AUDIT: KindInfo(
        "band-width and torque identifiability audit",
        "identification/band_identifiability_audit.json",
    ),
    ArtifactKind.ACTIVE_TWIN_BENCHMARK: KindInfo(
        "active digital twin benchmark",
        "benchmarks/active_twin_benchmark.json",
    ),
    ArtifactKind.INSPECTION_SCAN: KindInfo("as-built inspection scan", None),
    ArtifactKind.AS_BUILT_REPORT: KindInfo(
        "as-built specimen inspection report",
        None,
        follows_geometry=True,
    ),
    ArtifactKind.SPECIMEN_TWIN_RECORD: KindInfo(
        "specimen twin evidence ledger",
        None,
        follows_geometry=True,
    ),
    ArtifactKind.AS_BUILT_BENCHMARK: KindInfo(
        "as-built specimen benchmark",
        "benchmarks/as_built_benchmark.json",
    ),
    ArtifactKind.HYSTERESIS_TEST: KindInfo("hysteresis test table (CSV)", None),
    ArtifactKind.BUSHING_TWIN: KindInfo(
        "calibrated bushing twin",
        "materials/bushing_twin.json",
        session_key="last_bushing_twin",
    ),
    ArtifactKind.BUSHING_DESIGN_SEARCH: KindInfo(
        "bushing design search",
        "bushing_design/design.json",
        session_key="last_bushing_design",
    ),
    # Adopting a design makes its material card the project's current one.
    ArtifactKind.ADOPTED_BUSHING: KindInfo(
        "adopted bushing design",
        "materials/bushing_design.json",
        session_key="last_bushing_twin",
    ),
    ArtifactKind.SURROGATE_BUNDLE_3D: KindInfo(
        "3D surrogate bundle",
        None,
        marker="bundle.json",
        session_key="active_parametric_bundle_3d",
        with_files=("weights.safetensors", "neural_material.safetensors"),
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
    ArtifactKind.PART_LIFE_RECORD: KindInfo(
        "record of the part's used life", "part_life_used.json", follows_geometry=True
    ),
    ArtifactKind.ROBOT_GUARD: KindInfo(
        "tested safety filter", None, beside_robot=".guard.json", follows_robot=True
    ),
    ArtifactKind.HUMANOID_CONTROLLER: KindInfo(
        "tested stand or walk",
        None,
        beside_robot=".controller.json",
        follows_robot=True,
    ),
    ArtifactKind.ROBOT_EVIDENCE: KindInfo(
        "evidence package", None, beside_robot=".evidence.json", follows_robot=True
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
    ArtifactKind.LOADS_AND_SUPPORTS: KindInfo(
        "set of loads and supports", "state_3d.json", follows_geometry=True
    ),
    ArtifactKind.IDENTIFIED_MATERIAL: KindInfo(
        "identified material",
        None,
        session_key="active_material_artifact",
        named_files=_material_weights,
    ),
    ArtifactKind.SURROGATE_BUNDLE: KindInfo("surrogate bundle", None),
    # Reports kept in the folder of the 3D bundle they are about.
    ArtifactKind.SURROGATE_QUALIFICATION: KindInfo(
        "surrogate qualification", None, marker="qualification.json"
    ),
    ArtifactKind.RED_TEAM_REPORT: KindInfo(
        "red-team report", None, marker="red_team.json"
    ),
    ArtifactKind.ERROR_BANDS: KindInfo(
        "set of calibrated error bands", None, marker="error_bands.json"
    ),
    ArtifactKind.DISCRETIZATION_CHECK: KindInfo(
        "mesh refinement check", None, marker="discretization_check.json"
    ),
    ArtifactKind.MODEL_CHECKPOINT: KindInfo("model checkpoint", None),
    ArtifactKind.MESH_DATASET: KindInfo(
        "3D training dataset", None, project_file="dataset-3d"
    ),
    ArtifactKind.SERVING_LEDGER: KindInfo(
        "serving ledger", None, project_file="audit-ledger.jsonl"
    ),
    ArtifactKind.SIGNOFF_LEDGER: KindInfo(
        "sign-off ledger", None, project_file="hitl-audit-ledger.jsonl"
    ),
    ArtifactKind.TRUST_RECEIPT: KindInfo("trust receipt", None),
    ArtifactKind.CREDIBILITY_PASSPORT: KindInfo(
        "credibility passport",
        "certification_3d/credibility_passport.json",
        follows_geometry=True,
        with_files=("credibility_passport.html",),
    ),
    ArtifactKind.COUPON_TESTS: KindInfo("coupon test file", None),
    ArtifactKind.COMPONENT_TESTS: KindInfo("component test file", None),
    ArtifactKind.SPECIMEN_OBSERVATIONS: KindInfo("specimen observation file", None),
    ArtifactKind.FULL_FIELD_FRAMES: KindInfo("full-field measurement", None),
    ArtifactKind.IDENTIFICATION_OPERATOR: KindInfo(
        "trained identification operator", None
    ),
    ArtifactKind.SURROGATE_PREDICTIONS: KindInfo("surrogate prediction file", None),
    ArtifactKind.CAE_ARCHIVE: KindInfo("folder of CAE results", None),
    ArtifactKind.SOLVED_FALLBACKS: KindInfo("solved fallback file", None),
    ArtifactKind.SHADOW_EVALUATION: KindInfo("shadow evaluation file", None),
    ArtifactKind.SIGNOFF: KindInfo("sign-off file", None),
}


def companion_files(root: Path, path: str, kind: str | None) -> list[str]:
    """The other files of the artefact at ``path``, as project paths that exist.

    A meshed part is its preview and its mesh, a 3D bundle its manifest and its
    weights: a run that reads one reads both, and a changed mesh under an unchanged
    preview must show.
    """
    if kind is None:
        return []
    info = KIND_INFO[ArtifactKind(kind)]
    target = (root / path).resolve()
    names = list(info.with_files)
    if info.named_files is not None:
        try:
            names += info.named_files(target)
        except (OSError, ValueError, AttributeError):
            pass  # An unreadable manifest names nothing; the call itself refuses it.
    out: list[str] = []
    for name in names:
        file = (target.parent / name).resolve()
        if file.is_relative_to(root.resolve()) and file.is_file():
            out.append(file.relative_to(root.resolve()).as_posix())
    return out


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


@dataclass(frozen=True, slots=True)
class ProjectAt:
    """The project as one step finds it: what a file that no argument names depends on."""

    root: Path
    #: The part workspace the step works in, as a project path.
    workspace: str
    #: The robot the step works on, or None.
    robot: str | None
    #: Session keys that point at files (the last robot, the active material).
    session: Mapping[str, str]


#: Finds a file that the arguments do not name: (arguments, project) -> project path.
PathFinder = Callable[[Mapping[str, Any], ProjectAt], "str | None"]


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
    part a robot carries). ``given`` limits the need by what the project holds
    (a folder that is a 3D bundle, not a 2D one).

    ``side_input`` marks a file the call also reads when it is there and copes
    with when it is missing or made for something else (the last FEM result as a
    starting guess, an earlier report it replaces). It never blocks a plan; it is
    declared so that the run's ledger entry names everything it read.
    """

    kind: ArtifactKind
    path_arg: str | None = None
    optional: bool = False
    when: Callable[[Mapping[str, Any]], bool] | None = None
    if_present: bool = False
    find: PathFinder | None = None
    given: Callable[[Mapping[str, Any], ProjectAt], bool] | None = None
    side_input: bool = False

    def applies(self, args: Mapping[str, Any], project: ProjectAt) -> bool:
        if self.when is not None and not self.when(args):
            return False
        if self.given is not None and not self.given(args, project):
            return False
        if self.optional:
            raw = None if self.path_arg is None else args.get(self.path_arg)
            return isinstance(raw, str) and bool(raw.strip())
        return True


@dataclass(frozen=True, slots=True)
class ArtifactOutput:
    """One artefact a successful call writes.

    ``path_arg`` and ``default_path`` place artefacts that are not in the part
    workspace (a surrogate bundle's folder). ``when`` limits it to calls whose
    arguments match, and ``find`` names the file where the arguments decide its
    name or its workspace (adopting a candidate into another folder). ``current``
    is off for a file the session does not go on with by itself.
    """

    kind: ArtifactKind
    path_arg: str | None = None
    default_path: str | None = None
    when: Callable[[Mapping[str, Any]], bool] | None = None
    find: PathFinder | None = None
    current: bool = True

    def applies(self, args: Mapping[str, Any]) -> bool:
        return self.when is None or self.when(args)


def needs(*items: ArtifactKind | ArtifactNeed) -> tuple[ArtifactNeed, ...]:
    return tuple(i if isinstance(i, ArtifactNeed) else ArtifactNeed(i) for i in items)


def produces(*items: ArtifactKind | ArtifactOutput) -> tuple[ArtifactOutput, ...]:
    return tuple(
        i if isinstance(i, ArtifactOutput) else ArtifactOutput(i) for i in items
    )


K = ArtifactKind


def _on_part(*required: ArtifactNeed) -> tuple[ArtifactNeed, ...]:
    """``required`` by a call that names a part. Without one it runs on a test piece."""

    def also(
        when: Callable[[Mapping[str, Any]], bool] | None,
    ) -> Callable[[Mapping[str, Any]], bool]:
        return lambda a: bool(a.get("workspace_dir")) and (when is None or when(a))

    return tuple(replace(n, when=also(n.when)) for n in required)


def _given(name: str) -> Callable[[Mapping[str, Any]], bool]:
    return lambda a: bool(a.get(name))


def _unless_given(name: str, need: ArtifactNeed) -> ArtifactNeed:
    """``need``, for the calls that do not give ``name``."""
    first = need.when
    return replace(need, when=lambda a: not a.get(name) and (first is None or first(a)))


def _lacks(*names: str) -> Callable[[Mapping[str, Any]], bool]:
    """The call leaves at least one of these to the design brief."""
    return lambda a: any(a.get(n) is None for n in names)


def _of_other_loads(args: Mapping[str, Any]) -> bool:
    """The quick answers that a call is about when it does not say."""
    return str(args.get("bands_of", "other_loads")) == "other_loads"


def _of_self_heating(args: Mapping[str, Any]) -> bool:
    return not _of_other_loads(args)


def _inside(project: ProjectAt, rel: str) -> Path:
    """``rel`` in the project; a ``ValueError`` when it leads out of it."""
    file = (project.root / rel).resolve()
    file.relative_to(project.root.resolve())
    return file


def _read_json(project: ProjectAt, rel: str) -> dict[str, Any]:
    """A small JSON object of the project, or an empty one when it cannot be read."""
    try:
        doc = json.loads(_inside(project, rel).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return doc if isinstance(doc, dict) else {}


def _in_workspace(project: ProjectAt, name: str) -> str:
    return name if project.workspace in ("", ".") else f"{project.workspace}/{name}"


_ACTIVE_MATERIAL: Final = "active_material.json"
_MATERIAL_KEY: Final = "active_material_artifact"
_BUNDLE_KEY: Final = "active_parametric_bundle_3d"
_BUNDLE_3D_SCHEMA: Final = "formamech.parametric-3d-bundle-v1"


def _workspace_material(args: Mapping[str, Any], project: ProjectAt) -> str | None:
    """The material identified for this part, unless the call names another."""
    own = _in_workspace(project, _ACTIVE_MATERIAL)
    if args.get("material_artifact") or not (project.root / own).is_file():
        return None
    return own


def _session_material(default: bool) -> PathFinder:
    """The session's identified material, for a call that names none."""

    def find(args: Mapping[str, Any], project: ProjectAt) -> str | None:
        if args.get("material_artifact") or not args.get(
            "use_active_material", default
        ):
            return None
        return project.session.get(_MATERIAL_KEY)

    return find


def _part_material(args: Mapping[str, Any], project: ProjectAt) -> str | None:
    """What fem.solve_3d_solid falls back to: the part's own material, else the session's."""
    if not args.get("use_active_material", True):
        return None
    return _workspace_material(args, project) or _session_material(True)(args, project)


def _snap_material(args: Mapping[str, Any], project: ProjectAt) -> str | None:
    if args.get("workspace_dir"):
        return _workspace_material(args, project)
    return _session_material(False)(args, project)


def _made_material(arg: str, default: str) -> PathFinder:
    """Where an identified material is kept: with the part if there is one, else as named."""

    def find(args: Mapping[str, Any], project: ProjectAt) -> str | None:
        if (project.root / project.workspace).is_dir():
            return _in_workspace(project, _ACTIVE_MATERIAL)
        return str(args.get(arg) or default)

    return find


def _check_of_test(args: Mapping[str, Any], project: ProjectAt) -> str:
    folder = args.get("test_dir")
    if folder:
        return f"{folder}/latest_check.json"
    return _in_workspace(project, "model_test/latest_check.json")


def _is_3d_bundle(arg: str) -> Callable[[Mapping[str, Any], ProjectAt], bool]:
    def given(args: Mapping[str, Any], project: ProjectAt) -> bool:
        doc = _read_json(project, f"{args.get(arg)}/bundle.json")
        return doc.get("schema") == _BUNDLE_3D_SCHEMA

    return given


def _bundle_either_way(arg: str) -> tuple[ArtifactNeed, ...]:
    """A bundle folder that may hold a 3D bundle or a 2D one."""
    is_3d = _is_3d_bundle(arg)
    return (
        ArtifactNeed(K.SURROGATE_BUNDLE_3D, path_arg=arg, given=is_3d),
        ArtifactNeed(
            K.SURROGATE_BUNDLE, path_arg=arg, given=lambda a, p: not is_3d(a, p)
        ),
    )


def _in_current_bundle(kind: ArtifactKind) -> PathFinder:
    def find(args: Mapping[str, Any], project: ProjectAt) -> str | None:
        folder = project.session.get(_BUNDLE_KEY)
        return f"{folder}/{KIND_INFO[kind].marker}" if folder else None

    return find


def _bundle_reports(arg: str, *kinds: ArtifactKind) -> tuple[ArtifactNeed, ...]:
    """The reports a call looks for in the folder of its 3D bundle."""
    return tuple(
        ArtifactNeed(k, path_arg=arg, find=_in_current_bundle(k), side_input=True)
        for k in kinds
    )


def _bundle_report(kind: ArtifactKind) -> ArtifactOutput:
    return ArtifactOutput(kind, path_arg="bundle_dir", find=_in_current_bundle(kind))


def _judged_part(kind: ArtifactKind) -> PathFinder:
    """A file of the part that a judged design becomes."""

    def find(args: Mapping[str, Any], project: ProjectAt) -> str | None:
        from piginot.harness.domains.part_judging import judged_design_folder

        if not args.get("design"):
            return None
        return f"{judged_design_folder(args)}/{KIND_INFO[kind].workspace_file}"

    return find


def _adopted(kind: ArtifactKind) -> PathFinder:
    """A file of the workspace a design candidate is taken into."""

    def find(args: Mapping[str, Any], project: ProjectAt) -> str | None:
        from piginot.harness.domains.candidates import candidate_workspace

        return f"{candidate_workspace(args)}/{KIND_INFO[kind].workspace_file}"

    return find


def _revised(kind: ArtifactKind) -> PathFinder:
    """A file of the folder that a new version of a part goes into."""

    def find(args: Mapping[str, Any], project: ProjectAt) -> str | None:
        from piginot.harness.domains.revision import revision_folder

        # Not project.workspace: a plan has moved on by the second file it asks for.
        workspace = str(args.get("workspace_dir") or project.workspace)
        folder = revision_folder(args, project.root, workspace)
        return f"{folder}/{KIND_INFO[kind].workspace_file}"

    return find


def _checked_part(args: Mapping[str, Any], project: ProjectAt) -> str | None:
    """The part the saved contact check was made on."""
    check = _read_json(project, str(KIND_INFO[K.CONTACT_CHECK].project_file))
    folder = check.get("workspace_dir")
    return f"{folder}/{KIND_INFO[K.PART_MESH].workspace_file}" if folder else None


def _planned_robot(args: Mapping[str, Any], project: ProjectAt) -> str | None:
    """The robot a drive test was planned for."""
    plan = args.get("excitation_path") or project.session.get("last_joint_excitation")
    named = _read_json(project, str(plan)).get("robot_file") if plan else None
    return str(named) if named else project.robot


def _robot_in_log(session_key: str) -> PathFinder:
    """The robot a motor-heat call works on: the one it names, its log's, or the last one."""

    def find(args: Mapping[str, Any], project: ProjectAt) -> str | None:
        from piginot.identify.joint_drives import read_log_note

        log = args.get("log_path") or project.session.get(session_key)
        if args.get("robot") or not log:
            return project.robot
        try:
            with _inside(project, str(log)).open(encoding="utf-8") as file:
                named = read_log_note(file.readline()).get("robot_file")
            if named and _inside(project, str(named)).is_file():
                return str(named)
        except (OSError, ValueError):
            pass  # A log that cannot be read names no robot; the call refuses it itself.
        return project.robot

    return find


def _beside(robot: PathFinder, kind: ArtifactKind) -> PathFinder:
    def find(args: Mapping[str, Any], project: ProjectAt) -> str | None:
        found = robot(args, project)
        ending = KIND_INFO[kind].beside_robot
        return beside_robot(found, ending) if found and ending else None

    return find


_ROBOT_NAME = re.compile(
    r"<(?:robot|mujoco)\b[^>]*?\b(?:name|model)\s*=\s*[\"']([^\"']+)"
)


def _imported_robot(args: Mapping[str, Any], project: ProjectAt) -> str | None:
    """Where an import saves the robot: named by the call, or by the robot file itself."""
    name = args.get("name")
    if not name:
        from piginot.robotics.robot_import import builtin_robot_path

        raw = args.get("robot_path")
        try:
            file = (
                project.root / str(raw)
                if raw
                else builtin_robot_path(str(args.get("builtin")))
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

    def find(args: Mapping[str, Any], project: ProjectAt) -> str | None:
        settings = args.get("part_health_settings")
        folder = (
            settings.get("workspace_dir") if isinstance(settings, Mapping) else None
        )
        if not folder and project.robot is not None:
            try:
                doc = json.loads(
                    (project.root / project.robot).read_text(encoding="utf-8")
                )
                parts = doc.get("mounted_parts") or []
                folder = parts[0].get("workspace_dir") if parts else None
            except (OSError, ValueError, AttributeError):
                return None
        return f"{folder}/{KIND_INFO[kind].workspace_file}" if folder else None

    return find


def _in_folder(arg: str, kind: ArtifactKind) -> PathFinder:
    """A file of another part, in the folder that ``arg`` names."""
    name = _ACTIVE_MATERIAL if kind is K.IDENTIFIED_MATERIAL else None

    def find(args: Mapping[str, Any], project: ProjectAt) -> str | None:
        folder = str(args.get(arg) or "").strip("/")
        return f"{folder}/{name or KIND_INFO[kind].workspace_file}" if folder else None

    return find


def _band_audit_output(args: Mapping[str, Any], _project: ProjectAt) -> str | None:
    raw_out = args.get("output_path")
    if isinstance(raw_out, str) and raw_out.strip():
        return raw_out.strip()
    name = str(KIND_INFO[K.BAND_IDENTIFIABILITY_AUDIT].workspace_file)
    ws = str(args.get("workspace_dir") or "").strip("/")
    return f"{ws}/{name}" if ws and ws != "." else name


def _benchmark_output(args: Mapping[str, Any], _project: ProjectAt) -> str | None:
    raw = args.get("output_dir")
    cleaned = raw.strip().strip("/") if isinstance(raw, str) else ""
    folder = cleaned or "benchmarks"
    filename = Path(str(KIND_INFO[K.ACTIVE_TWIN_BENCHMARK].workspace_file)).name
    return f"{folder}/{filename}" if folder != "." else filename


_SERIAL_RE: Final[re.Pattern[str]] = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}\Z")


def _safe_serial(raw: object) -> str | None:
    if not isinstance(raw, str):
        return None
    if not raw or raw != raw.strip():
        return None
    if ".." in raw or "/" in raw or "\\" in raw:
        return None
    if not _SERIAL_RE.fullmatch(raw):
        return None
    return raw


def _specimen_file(name: str) -> PathFinder:
    def find(args: Mapping[str, Any], project: ProjectAt) -> str | None:
        serial = _safe_serial(args.get("serial_number"))
        if serial is None:
            return None
        raw_ws = args.get("workspace_dir")
        ws = (
            raw_ws.strip()
            if isinstance(raw_ws, str) and raw_ws.strip()
            else (project.workspace or "study_3d")
        )
        rel = f"specimens/{serial}/{name}"
        if ws == ".":
            return rel
        base = ws.rstrip("/")
        return f"{base}/{rel}" if base else f"/{rel}"

    return find


_specimen_report_output = _specimen_file("as_built_report.json")
_specimen_twin_output = _specimen_file("specimen_twin.json")
_specimen_twin_input = _specimen_file("specimen_twin.json")


def _as_built_benchmark_output(
    args: Mapping[str, Any], _project: ProjectAt
) -> str | None:
    raw = args.get("output_dir")
    folder = raw.strip() if isinstance(raw, str) and raw.strip() else "benchmarks"
    filename = Path(str(KIND_INFO[K.AS_BUILT_BENCHMARK].workspace_file)).name
    if folder == ".":
        return filename
    base = folder.rstrip("/")
    return f"{base}/{filename}" if base else f"/{filename}"


_ROBOT = ArtifactNeed(K.ROBOT, path_arg="robot")
_FACES_AND_MATERIAL = ("youngs_modulus_mpa", "poisson_ratio")
_SAVED_ROBOT = ArtifactOutput(K.ROBOT, path_arg="robot")

# Read when they are there; the call also works without them.
_LOADS = ArtifactNeed(K.LOADS_AND_SUPPORTS, side_input=True)
_ANY_BRIEF = ArtifactNeed(K.DESIGN_BRIEF, side_input=True)
_ANY_PART = ArtifactNeed(K.PART_MESH, side_input=True)
_ANY_CHECK = ArtifactNeed(K.PART_CHECK, side_input=True)
#: What a credibility table cites beside the part check.
_EVIDENCE = tuple(
    ArtifactNeed(k, side_input=True)
    for k in (K.PART_ANSWERS, K.ANSWER_CHECKS, K.SENSOR_TWIN, K.PART_LIFE_RECORD)
)
_ANY_CONTRACT = ArtifactNeed(K.REQUIREMENT_CONTRACT, side_input=True)
_TAUGHT_SOLVER = ArtifactNeed(
    K.TAUGHT_SOLVER,
    when=lambda a: a.get("trained_start") != "off",
    side_input=True,
)
_TAUGHT_SOLVER_BOOL = ArtifactNeed(
    K.TAUGHT_SOLVER,
    when=lambda a: a.get("use_taught_solver", True) is not False,
    side_input=True,
)


# The part with its supports, loads and material, as its analyses read it.
_LOADED_PART = (
    ArtifactNeed(K.PART_MESH),
    ArtifactNeed(K.IDENTIFIED_MATERIAL, path_arg="material_artifact", optional=True),
    _LOADS,
    ArtifactNeed(K.IDENTIFIED_MATERIAL, find=_part_material, side_input=True),
    # The brief's material, when neither the call nor the part has one.
    ArtifactNeed(
        K.DESIGN_BRIEF,
        when=lambda a: (
            not a.get("material_artifact")
            and all(n not in a for n in _FACES_AND_MATERIAL)
        ),
        given=lambda a, p: _part_material(a, p) is None,
        side_input=True,
    ),
)
# The brief also states the yield stress, the density and the allowable stress.
_PART_OR_TEST_PIECE = _on_part(
    *_LOADED_PART, ArtifactNeed(K.DESIGN_BRIEF, side_input=True)
)


def _motor_heat_inputs(session_key: str) -> tuple[ArtifactNeed, ...]:
    """The robot of a log, with the drives and motors saved beside it."""
    robot = _robot_in_log(session_key)
    return (
        ArtifactNeed(K.ROBOT, path_arg="robot", find=robot),
        *(
            ArtifactNeed(k, if_present=True, find=_beside(robot, k))
            for k in (K.JOINT_DRIVES, K.MOTOR_VALUES)
        ),
    )


def _adds_a_log(args: Mapping[str, Any]) -> bool:
    return str(args.get("action", "add")) == "add"


#: The mounted part's mesh and brief, for a run that checks the part.
_PART_CHECK: Final = tuple(
    ArtifactNeed(kind, when=_given("part_health"), find=_mounted_part(kind))
    for kind in (K.PART_MESH, K.DESIGN_BRIEF)
)

#: The same for one that looks at the part unless told not to.
_MOUNTED_PART_CHECK: Final = tuple(
    ArtifactNeed(
        kind,
        when=lambda a: a.get("check_part", True) is not False,
        if_present=True,
        find=_mounted_part(kind),
    )
    for kind in (K.PART_MESH, K.DESIGN_BRIEF)
)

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
            ArtifactNeed(K.ROBOT, find=_planned_robot),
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
        needs(_ROBOT, *_PART_CHECK),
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
        needs(
            _ROBOT,
            ArtifactNeed(K.SOLE_PAD, when=_given("soft_soles")),
            *_PART_CHECK,
        ),
        produces(K.ROBOT_RUN, K.HUMANOID_CONTROLLER),
    ),
    "robotics.part_life": (
        needs(
            _ROBOT,
            ArtifactNeed(K.SOLE_PAD, when=_given("soft_soles")),
            ArtifactNeed(K.PART_MESH, find=_mounted_part(K.PART_MESH)),
            ArtifactNeed(K.DESIGN_BRIEF, find=_mounted_part(K.DESIGN_BRIEF)),
        ),
        produces(),
    ),
    "robotics.working_limits": (
        needs(
            _ROBOT,
            ArtifactNeed(K.SOLE_PAD, when=_given("soft_soles")),
            *(
                ArtifactNeed(k, if_present=True)
                for k in (K.JOINT_DRIVES, K.MOTOR_VALUES)
            ),
            *_MOUNTED_PART_CHECK,
        ),
        produces(),
    ),
    "robotics.run_band": (
        needs(
            _ROBOT,
            ArtifactNeed(K.ROBOT_RUN, path_arg="run_path"),
            ArtifactNeed(K.JOINT_LOG, path_arg="log_path", optional=True),
            ArtifactNeed(K.JOINT_DRIVES, if_present=True),
            *_MOUNTED_PART_CHECK,
        ),
        produces(),
    ),
    "robotics.part_life_used": (
        needs(
            ArtifactNeed(K.ROBOT_RUN, path_arg="log_path", when=_adds_a_log),
            ArtifactNeed(
                K.ROBOT, path_arg="robot", find=_robot_in_log("last_joint_run")
            ),
            ArtifactNeed(K.PART_MESH, find=_mounted_part(K.PART_MESH)),
            ArtifactNeed(K.DESIGN_BRIEF, find=_mounted_part(K.DESIGN_BRIEF)),
            ArtifactNeed(
                K.PART_LIFE_RECORD,
                find=_mounted_part(K.PART_LIFE_RECORD),
                side_input=True,
            ),
        ),
        produces(
            ArtifactOutput(K.PART_LIFE_RECORD, when=lambda a: a.get("action") != "show")
        ),
    ),
    "control.humanoid_walk": (
        needs(
            _ROBOT,
            ArtifactNeed(K.SOLE_PAD, when=_given("soft_soles")),
            *_PART_CHECK,
        ),
        produces(K.ROBOT_RUN, K.HUMANOID_CONTROLLER),
    ),
    # The motors
    "robotics.motor_heat": (
        needs(
            ArtifactNeed(K.ROBOT_RUN, path_arg="log_path"),
            *_motor_heat_inputs("last_joint_run"),
        ),
        produces(ArtifactOutput(K.MOTOR_VALUES, when=_given("motors"))),
    ),
    "robotics.simulate_motor_temperature_log": (
        needs(
            ArtifactNeed(K.ROBOT_RUN, path_arg="log_path"),
            *_motor_heat_inputs("last_joint_run"),
        ),
        produces(K.WARM_UP_LOG),
    ),
    "robotics.identify_motor_thermal": (
        needs(
            ArtifactNeed(K.WARM_UP_LOG, path_arg="log_path"),
            ArtifactNeed(K.WARM_UP_LOG, path_arg="validation_log_path", optional=True),
            *_motor_heat_inputs("last_warm_up_log"),
        ),
        produces(K.MOTOR_VALUES),
    ),
    # Contact with a person
    "robotics.contact_pressure_check": (
        needs(
            K.PART_MESH,
            ArtifactNeed(K.DESIGN_BRIEF, when=_lacks("contact_face")),
            ArtifactNeed(K.DESIGN_BRIEF, when=_given("contact_face"), side_input=True),
            ArtifactNeed(
                K.ROBOT, path_arg="robot", when=_lacks("robot_effective_mass_kg")
            ),
        ),
        produces(K.CONTACT_CHECK),
    ),
    "robotics.contact_pad_redesign": (
        needs(
            K.CONTACT_CHECK,
            ArtifactNeed(K.PART_MESH, find=_checked_part, side_input=True),
            # A search that ran out of time goes on where it stopped.
            ArtifactNeed(
                K.TOOL_PAD_DESIGN,
                when=lambda a: not a.get("start_over"),
                side_input=True,
            ),
        ),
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
            ArtifactNeed(
                K.JOINT_DRIVES, if_present=True, when=lambda a: not a.get("part_only")
            ),
            # The surface of the part the robot carries.
            ArtifactNeed(
                K.PART_MESH,
                when=lambda a: not a.get("part_only"),
                find=_mounted_part(K.PART_MESH),
                side_input=True,
            ),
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
    "export.humanoid_controller_c99": (
        needs(_ROBOT, K.HUMANOID_CONTROLLER),
        produces(),
    ),
    "export.robot_evidence_package": (
        needs(
            _ROBOT,
            # The requirements of the last package.
            ArtifactNeed(
                K.ROBOT_EVIDENCE,
                when=_lacks("requirements", "intended_use"),
                side_input=True,
            ),
            # What the part on the robot shows for itself.
            *(
                ArtifactNeed(k, find=_mounted_part(k), side_input=True)
                for k in (
                    *(K.PART_MESH, K.DESIGN_BRIEF),
                    *(K.REQUIREMENT_CONTRACT, K.PART_CHECK),
                )
            ),
        ),
        produces(K.ROBOT_EVIDENCE),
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

_BUNDLE = ArtifactNeed(K.SURROGATE_BUNDLE_3D, path_arg="bundle_dir")
_REPORTS = (
    K.SURROGATE_QUALIFICATION,
    K.RED_TEAM_REPORT,
    K.ERROR_BANDS,
    K.DISCRETIZATION_CHECK,
)
_CALIBRATION = ArtifactNeed(
    K.SENSOR_TWIN,
    when=lambda a: a.get("use_calibration", True) is not False,
    side_input=True,
)
_SERVING_LEDGER = ArtifactNeed(
    K.SERVING_LEDGER, path_arg="ledger_path", if_present=True
)
_DATASET = ArtifactNeed(K.MESH_DATASET, path_arg="dataset_dir", if_present=True)

#: Every built-in capability's inputs and outputs. ``(needs(), produces())`` says that it reads
#: no project file and writes none another step picks up, which is not the same as saying
#: nothing: a plugin capability without a declaration is reported as undeclared, and the trails
#: of its runs as possibly incomplete.
BUILTIN_ARTIFACT_IO: Final[
    Mapping[str, tuple[tuple[ArtifactNeed, ...], tuple[ArtifactOutput, ...]]]
] = {
    # What FormaMech can do and what the project holds
    "discover.capabilities": (needs(), produces()),
    "discover.describe": (needs(), produces()),
    "discover.backends": (needs(), produces()),
    "discover.state_machines": (needs(), produces()),
    "discover.workspace_tree": (needs(), produces()),
    "discover.check_plan": (needs(), produces()),
    # Part geometry
    "cad.generate_sample_2d": (needs(), produces()),
    "cad.generate_sample_3d": (needs(), produces(K.PART_MESH, K.LOADS_AND_SUPPORTS)),
    "cad.import_3d": (
        # The part it replaces, whose brief is kept when it fits the new one.
        needs(
            ArtifactNeed(K.CAD_FILE, path_arg="step_path"),
            _ANY_PART,
            _ANY_BRIEF,
            _LOADS,
            ArtifactNeed(K.FAILURE_REGRESSION_SUITE, side_input=True),
        ),
        produces(K.PART_MESH, K.LOADS_AND_SUPPORTS),
    ),
    "cad.generate_bushing_3d": (needs(), produces(K.PART_MESH, K.LOADS_AND_SUPPORTS)),
    "cad.list_faces_3d": (needs(K.PART_MESH, _ANY_BRIEF, _LOADS), produces()),
    "cad.parametric_3d_sample": (needs(), produces()),
    "cad.synthesize_brep_3d": (needs(), produces()),
    "cad.connector_generate": (needs(), produces()),
    # Statement, brief, contract, check, closure
    "cad.propose_brief_from_text": (needs(K.PART_MESH, _ANY_BRIEF), produces()),
    "cad.set_design_brief_3d": (
        needs(K.PART_MESH, _LOADS),
        produces(K.DESIGN_BRIEF, K.LOADS_AND_SUPPORTS),
    ),
    "cad.set_requirement_contract_3d": (
        needs(
            K.DESIGN_BRIEF,
            _ANY_PART,
            _ANY_CONTRACT,
            ArtifactNeed(K.PART_CHECK, side_input=True),
        ),
        produces(K.REQUIREMENT_CONTRACT),
    ),
    "certify.check_part_3d": (
        needs(
            K.PART_MESH,
            K.DESIGN_BRIEF,
            _LOADS,
            _ANY_CONTRACT,
            _TAUGHT_SOLVER,
            *_EVIDENCE,
        ),
        produces(K.PART_CHECK, K.CREDIBILITY_PASSPORT),
    ),
    "certify.hunt_worst_load_3d": (
        needs(
            K.PART_MESH,
            K.DESIGN_BRIEF,
            _LOADS,
            _TAUGHT_SOLVER_BOOL,
            ArtifactNeed(
                K.FAILURE_REGRESSION_SUITE,
                side_input=True,
                when=lambda a: (
                    bool(a.get("save_failures_as_regression", True))
                    and not bool(a.get("replace_regression_suite", False))
                ),
            ),
        ),
        produces(
            K.LOAD_ENVELOPE,
            ArtifactOutput(
                K.FAILURE_REGRESSION_SUITE,
                when=lambda a: bool(a.get("save_failures_as_regression", True)),
            ),
        ),
    ),
    "certify.replay_regression_loads_3d": (
        needs(
            K.PART_MESH,
            K.DESIGN_BRIEF,
            _LOADS,
            _TAUGHT_SOLVER_BOOL,
            K.FAILURE_REGRESSION_SUITE,
        ),
        produces(K.REGRESSION_REPLAY),
    ),
    "certify.evaluate_contract_3d": (
        needs(
            K.REQUIREMENT_CONTRACT,
            K.DESIGN_BRIEF,
            ArtifactNeed(K.PART_CHECK, path_arg="report_path"),
            _ANY_PART,
            ArtifactNeed(K.CONTRACT_CLOSURE, side_input=True),
        ),
        produces(),
    ),
    "certify.close_contract_3d": (
        needs(
            K.REQUIREMENT_CONTRACT,
            K.DESIGN_BRIEF,
            ArtifactNeed(K.PART_CHECK, path_arg="report_path"),
            _ANY_PART,
        ),
        produces(K.CONTRACT_CLOSURE),
    ),
    "certify.check_revision_3d": (
        needs(
            K.PART_MESH,
            K.DESIGN_BRIEF,
            _LOADS,
            ArtifactNeed(K.CAD_FILE, path_arg="step_path"),
            _ANY_CONTRACT,
            ArtifactNeed(K.PART_CHECK, side_input=True),
            ArtifactNeed(K.FATIGUE_LIFE, side_input=True),
            ArtifactNeed(K.BREAKING_LOAD, side_input=True),
            ArtifactNeed(K.METHOD_CHOICE, side_input=True),
            ArtifactNeed(K.SENSOR_TWIN, side_input=True),
            ArtifactNeed(K.FAILURE_REGRESSION_SUITE, side_input=True),
            ArtifactNeed(K.REGRESSION_REPLAY, side_input=True),
        ),
        produces(
            *(
                ArtifactOutput(k, find=_revised(k))
                for k in (K.PART_MESH, K.DESIGN_BRIEF, K.PART_CHECK)
            )
        ),
    ),
    "design.rank_candidates_3d": (
        needs(K.PART_MESH, K.DESIGN_BRIEF, _LOADS, _TAUGHT_SOLVER),
        produces(K.CANDIDATE_RANKING),
    ),
    "design.lighten_part_3d": (
        needs(K.PART_MESH, K.DESIGN_BRIEF, _LOADS, _TAUGHT_SOLVER),
        produces(K.CANDIDATE_RANKING),
    ),
    "design.reshape_part_3d": (
        needs(K.PART_MESH, K.DESIGN_BRIEF, _ANY_CHECK, _LOADS, _TAUGHT_SOLVER),
        produces(K.CANDIDATE_RANKING),
    ),
    "design.round_corners_3d": (
        needs(
            K.PART_MESH,
            ArtifactNeed(K.PART_CHECK, when=lambda a: not a.get("corners")),
            _ANY_BRIEF,
            _LOADS,
            ArtifactNeed(K.FAILURE_REGRESSION_SUITE, side_input=True),
        ),
        produces(
            K.PART_MESH,
            K.LOADS_AND_SUPPORTS,
            ArtifactOutput(K.DESIGN_BRIEF, when=lambda a: not a.get("corners")),
        ),
    ),
    "design.adopt_candidate_3d": (
        # The part of the ranking says where its supports and loads are.
        needs(
            ArtifactNeed(K.CANDIDATE_RANKING, path_arg="ranking_path"),
            _ANY_PART,
            _ANY_BRIEF,
        ),
        produces(
            *(
                ArtifactOutput(k, find=_adopted(k))
                for k in (K.PART_MESH, K.DESIGN_BRIEF, K.LOADS_AND_SUPPORTS)
            )
        ),
    ),
    # Analysis and export of the part
    "fem.solve_3d_solid": (
        needs(
            *_LOADED_PART,
            # The last converged fields are the starting guess.
            ArtifactNeed(
                K.FEM_RESULT_3D,
                when=lambda a: a.get("snap_mode") != "off",
                side_input=True,
            ),
            _TAUGHT_SOLVER,
        ),
        produces(K.FEM_RESULT_3D),
    ),
    "surrogate.teach_solver_3d": (
        needs(*_LOADED_PART),
        produces(K.TAUGHT_SOLVER),
    ),
    "surrogate.calibrate_part_3d": (
        needs(
            *_LOADED_PART,
            K.TAUGHT_SOLVER,
            ArtifactNeed(K.ANSWER_CHECKS, side_input=True),
        ),
        produces(K.PART_ANSWERS),
    ),
    "surrogate.choose_method_3d": (
        needs(
            # About the part's loads, unless a bundle is named.
            *(_unless_given("bundle_dir", n) for n in _LOADED_PART),
            ArtifactNeed(K.TAUGHT_SOLVER, when=_lacks("bundle_dir"), side_input=True),
            ArtifactNeed(K.PART_ANSWERS, when=_lacks("bundle_dir"), side_input=True),
            ArtifactNeed(K.ANSWER_CHECKS, when=_lacks("bundle_dir"), side_input=True),
            ArtifactNeed(
                K.SURROGATE_BUNDLE_3D, path_arg="bundle_dir", when=_given("bundle_dir")
            ),
            *(
                replace(n, when=_given("bundle_dir"))
                for n in _bundle_reports("bundle_dir", K.ERROR_BANDS)
            ),
        ),
        produces(
            ArtifactOutput(K.METHOD_CHOICE, when=_lacks("bundle_dir")),
            # The model it keeps. With few loads it keeps none.
            ArtifactOutput(K.PART_ANSWERS, when=_lacks("bundle_dir")),
        ),
    ),
    "surrogate.predict_part_3d": (
        needs(
            *_LOADED_PART,
            _TAUGHT_SOLVER,
            ArtifactNeed(K.PART_ANSWERS, side_input=True),
            ArtifactNeed(K.METHOD_CHOICE, side_input=True),
            ArtifactNeed(K.ANSWER_CHECKS, side_input=True),
            # The allowed stress and the safety factor.
            _ANY_BRIEF,
        ),
        produces(K.ANSWERED_LOADS),
    ),
    "surrogate.map_self_heating_3d": (
        needs(K.PART_MESH, ArtifactNeed(K.HEATING_CHECKS, side_input=True)),
        produces(K.HEATING_MAP),
    ),
    "surrogate.predict_self_heating_3d": (
        needs(
            K.PART_MESH,
            K.HEATING_MAP,
            ArtifactNeed(K.HEATING_CHECKS, side_input=True),
        ),
        produces(K.ANSWERED_HEATING),
    ),
    "surrogate.teach_design_judge_3d": (
        needs(*_LOADED_PART),
        produces(K.DESIGN_JUDGE),
    ),
    "surrogate.judge_designs_3d": (
        needs(
            ArtifactNeed(K.DESIGN_JUDGE, when=lambda a: not a.get("judge_dir")),
            # Without files, it is about the part of the project.
            ArtifactNeed(K.PART_MESH, when=lambda a: not a.get("designs")),
        ),
        produces(
            K.JUDGED_DESIGNS, ArtifactOutput(K.DESIGN_JUDGE, when=_given("judge_dir"))
        ),
    ),
    "design.adopt_judged_design_3d": (
        needs(K.JUDGED_DESIGNS, K.DESIGN_JUDGE),
        produces(
            *(
                ArtifactOutput(k, find=_judged_part(k))
                for k in (
                    K.PART_MESH,
                    K.DESIGN_BRIEF,
                    K.LOADS_AND_SUPPORTS,
                    K.DESIGN_JUDGE,
                )
            )
        ),
    ),
    "design.set_decision_contract_3d": (
        needs(
            ArtifactNeed(K.JUDGED_DESIGNS, side_input=True),
            ArtifactNeed(K.DESIGN_BRIEF, side_input=True),
            ArtifactNeed(K.DECISION_CONTRACT, side_input=True),
        ),
        produces(K.DECISION_CONTRACT),
    ),
    "design.select_candidate_3d": (
        needs(
            K.DECISION_CONTRACT,
            ArtifactNeed(K.DESIGN_BRIEF, side_input=True),
            ArtifactNeed(K.JUDGED_DESIGNS, side_input=True),
            ArtifactNeed(K.DECISION_REPORT, side_input=True),
        ),
        produces(K.DECISION_REPORT),
    ),
    "design.benchmark_selection_policies": (
        needs(),
        produces(K.DECISION_BENCHMARK),
    ),
    "surrogate.recheck_bands_3d": (
        needs(
            *_LOADED_PART,
            ArtifactNeed(K.PART_ANSWERS, when=_of_other_loads),
            ArtifactNeed(K.ANSWER_CHECKS, when=_of_other_loads, side_input=True),
            ArtifactNeed(K.HEATING_MAP, when=_of_self_heating),
            ArtifactNeed(K.HEATING_CHECKS, when=_of_self_heating, side_input=True),
        ),
        produces(
            ArtifactOutput(K.ANSWER_CHECKS, when=_of_other_loads),
            ArtifactOutput(K.HEATING_CHECKS, when=_of_self_heating),
        ),
    ),
    "fem.solve_post_buckling_3d": (needs(*_LOADED_PART), produces(K.POST_BUCKLING)),
    "fem.solve_follower_pressure_3d": (
        needs(*_PART_OR_TEST_PIECE),
        produces(ArtifactOutput(K.UNDER_PRESSURE, when=_given("workspace_dir"))),
    ),
    "fem.solve_sdf_contact_3d": (
        needs(
            *_PART_OR_TEST_PIECE,
            # Another part of the project that is pressed into this one.
            *(
                ArtifactNeed(
                    kind,
                    when=_given("tool_part_dir"),
                    find=_in_folder("tool_part_dir", kind),
                    side_input=kind is not K.PART_MESH,
                )
                for kind in (
                    K.PART_MESH,
                    K.LOADS_AND_SUPPORTS,
                    K.IDENTIFIED_MATERIAL,
                    K.DESIGN_BRIEF,
                )
            ),
        ),
        produces(ArtifactOutput(K.TOOL_CONTACT, when=_given("workspace_dir"))),
    ),
    "fem.solve_visco_hysteresis_3d": (
        needs(*_PART_OR_TEST_PIECE),
        produces(ArtifactOutput(K.RUBBER_CYCLES, when=_given("workspace_dir"))),
    ),
    "multiphysics.solve_stateful_j2_3d": (
        needs(*_PART_OR_TEST_PIECE),
        produces(ArtifactOutput(K.PAST_YIELD, when=_given("workspace_dir"))),
    ),
    "multiphysics.solve_phase_field_fracture_3d": (
        needs(
            *_PART_OR_TEST_PIECE,
            # It says where to look for the crack.
            ArtifactNeed(
                K.DESIGN_JUDGE,
                when=lambda a: (
                    bool(a.get("workspace_dir")) and a.get("judged_start") != "off"
                ),
                side_input=True,
            ),
        ),
        produces(ArtifactOutput(K.BREAKING_LOAD, when=_given("workspace_dir"))),
    ),
    "multiphysics.solve_fatigue_life_3d": (
        needs(*_LOADED_PART, ArtifactNeed(K.DESIGN_BRIEF, side_input=True)),
        produces(K.FATIGUE_LIFE),
    ),
    "multiphysics.solve_transient_dynamics_3d": (
        needs(*_PART_OR_TEST_PIECE),
        produces(ArtifactOutput(K.SUDDEN_LOAD, when=_given("workspace_dir"))),
    ),
    "fem.solve_snap_3d": (
        needs(
            ArtifactNeed(K.PART_MESH, when=_given("workspace_dir")),
            ArtifactNeed(
                K.IDENTIFIED_MATERIAL, path_arg="material_artifact", optional=True
            ),
            ArtifactNeed(K.IDENTIFIED_MATERIAL, find=_snap_material, side_input=True),
        ),
        produces(),
    ),
    "multiphysics.solve_modal_3d": (needs(K.PART_MESH), produces()),
    "multiphysics.solve_thermo_mechanical_3d": (needs(K.PART_MESH), produces()),
    "multiphysics.solve_cyclic_self_heating_3d": (needs(K.PART_MESH), produces()),
    "export.vtu_or_glb_3d": (
        needs(K.PART_MESH, ArtifactNeed(K.FEM_RESULT_3D, path_arg="fields_npz")),
        produces(),
    ),
    "export.usd_3d": (
        needs(
            K.PART_MESH,
            ArtifactNeed(K.FEM_RESULT_3D, path_arg="fields_npz", side_input=True),
        ),
        produces(),
    ),
    # Analyses and searches on geometry their arguments describe
    "fem.solve_linear_buckling_3d": (needs(), produces()),
    "fem.solve_shell_plate_3d": (needs(), produces()),
    "fem.solve_tendon_continuum_3d": (needs(), produces()),
    "fem.solve_timoshenko_beam_3d": (needs(), produces()),
    "multiphysics.evaluate_fatigue_rainflow": (needs(), produces()),
    "multiphysics.solve_electro_thermal_3d": (needs(), produces()),
    "optimize.ffd_shape_3d": (needs(), produces()),
    "optimize.topology_simp_3d": (needs(), produces()),
    "verify.surface_3d_scaling_benchmark": (needs(), produces()),
    # Sensors to loads and field
    "identify.simulate_sensor_readings_3d": (
        needs(K.PART_MESH, K.DESIGN_BRIEF),
        produces(ArtifactOutput(K.SENSOR_READINGS, path_arg="output_path")),
    ),
    "identify.reconstruct_from_sensors_3d": (
        needs(
            K.PART_MESH,
            ArtifactNeed(K.SENSOR_READINGS, path_arg="readings_path"),
            _ANY_BRIEF,
            _CALIBRATION,
        ),
        produces(K.LOAD_RECONSTRUCTION),
    ),
    "identify.calibrate_sensor_twin_3d": (
        needs(K.PART_MESH, _ANY_BRIEF),
        produces(K.SENSOR_TWIN),
    ),
    "identify.replay_sensor_log_3d": (
        needs(
            K.PART_MESH,
            ArtifactNeed(K.SENSOR_LAYOUT, path_arg="layout_path"),
            ArtifactNeed(K.SENSOR_LOG, path_arg="log_path"),
            _ANY_BRIEF,
            _CALIBRATION,
        ),
        produces(K.SENSOR_LOG_REPLAY),
    ),
    "identify.recommend_next_measurement_3d": (
        needs(
            K.PART_MESH,
            ArtifactNeed(K.SENSOR_READINGS, path_arg="readings_path"),
            ArtifactNeed(
                K.SENSOR_LAYOUT, path_arg="candidate_sensors_path", optional=True
            ),
            _ANY_BRIEF,
            _CALIBRATION,
        ),
        produces(K.ACTIVE_TWIN_REQUEST),
    ),
    "identify.audit_band_identifiability": (
        needs(
            ArtifactNeed(K.TRUST_RECEIPT, path_arg="report_path", optional=True),
            ArtifactNeed(K.JOINT_LOG, path_arg="joint_log_path", optional=True),
        ),
        produces(ArtifactOutput(K.BAND_IDENTIFIABILITY_AUDIT, find=_band_audit_output)),
    ),
    # Material models
    "identify.amortized_material": (
        needs(
            ArtifactNeed(K.IDENTIFICATION_OPERATOR, path_arg="operator_path"),
            ArtifactNeed(K.FULL_FIELD_FRAMES, path_arg="observation_path"),
        ),
        produces(
            ArtifactOutput(
                K.IDENTIFIED_MATERIAL,
                path_arg="output_path",
                when=_given("output_path"),
                current=False,
            )
        ),
    ),
    "validate.discover_neural_femu": (
        needs(
            ArtifactNeed(K.PART_MESH, when=_given("use_workspace_mesh")),
            ArtifactNeed(
                K.SPECIMEN_OBSERVATIONS, path_arg="observations_path", optional=True
            ),
        ),
        produces(
            ArtifactOutput(
                K.IDENTIFIED_MATERIAL,
                find=_made_material("material_relpath", "discovered_pann.safetensors"),
            )
        ),
    ),
    "materials.admit_neural_pann": (
        needs(
            ArtifactNeed(
                K.IDENTIFIED_MATERIAL, path_arg="artifact_path", optional=True
            ),
            ArtifactNeed(
                K.IDENTIFIED_MATERIAL, when=_lacks("artifact_path"), side_input=True
            ),
        ),
        produces(
            ArtifactOutput(
                K.IDENTIFIED_MATERIAL,
                find=_made_material("save_relpath", "neural_pann.safetensors"),
            )
        ),
    ),
    "validate.identify_constitutive_pano": (needs(), produces()),
    "export.umat": (
        needs(ArtifactNeed(K.IDENTIFIED_MATERIAL, path_arg="material_path")),
        produces(),
    ),
    # Hysteresis to bushing
    "validate.calibrate_bushing_twin": (
        needs(
            ArtifactNeed(K.HYSTERESIS_TEST, path_arg="csv_path", optional=True),
            ArtifactNeed(
                K.PART_MESH,
                when=lambda a: a.get("with_geometry", True) is not False,
                side_input=True,
            ),
        ),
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
                when=lambda a: (
                    a.get("target_source") == "project_twin"
                    or "project" in (a.get("compounds") or ())
                ),
            )
        ),
        produces(K.BUSHING_DESIGN_SEARCH),
    ),
    "design.adopt_bushing_design": (
        needs(ArtifactNeed(K.BUSHING_DESIGN_SEARCH, path_arg="design_path"), _ANY_PART),
        produces(K.PART_MESH, K.LOADS_AND_SUPPORTS, K.ADOPTED_BUSHING),
    ),
    # CAD to surrogate
    "surrogate.train_parametric_3d": (
        needs(
            ArtifactNeed(
                K.SURROGATE_BUNDLE_3D, path_arg="base_bundle_dir", optional=True
            ),
            ArtifactNeed(
                K.IDENTIFIED_MATERIAL, path_arg="material_artifact", optional=True
            ),
            ArtifactNeed(
                K.IDENTIFIED_MATERIAL,
                when=_lacks("base_bundle_dir"),
                find=_session_material(True),
                side_input=True,
            ),
        ),
        produces(
            ArtifactOutput(
                K.SURROGATE_BUNDLE_3D,
                path_arg="output_dir",
                default_path="parametric_3d_bundle",
            )
        ),
    ),
    "surrogate.qualify_parametric_3d": (
        needs(_BUNDLE),
        produces(_bundle_report(K.SURROGATE_QUALIFICATION)),
    ),
    "surrogate.calibrate_bands_3d": (
        needs(_BUNDLE),
        produces(_bundle_report(K.ERROR_BANDS)),
    ),
    "surrogate.check_discretization_3d": (
        needs(_BUNDLE, *_bundle_reports("bundle_dir", K.SURROGATE_QUALIFICATION)),
        produces(_bundle_report(K.DISCRETIZATION_CHECK)),
    ),
    "surrogate.red_team_3d": (
        needs(
            _BUNDLE,
            *_bundle_reports(
                "bundle_dir", K.SURROGATE_QUALIFICATION, K.RED_TEAM_REPORT
            ),
        ),
        produces(_bundle_report(K.RED_TEAM_REPORT)),
    ),
    "surrogate.predict_parametric_3d": (
        needs(
            _BUNDLE,
            *_bundle_reports(
                "bundle_dir",
                K.SURROGATE_QUALIFICATION,
                K.RED_TEAM_REPORT,
                K.ERROR_BANDS,
            ),
        ),
        produces(),
    ),
    "surrogate.inspect_bundle": (
        needs(
            *_bundle_either_way("bundle_path"),
            *_bundle_reports("bundle_path", *_REPORTS),
        ),
        produces(),
    ),
    "surrogate.predict_verified": (
        needs(ArtifactNeed(K.SURROGATE_BUNDLE, path_arg="bundle_path")),
        produces(),
    ),
    "surrogate.adapt_foundation_lora_3d": (
        needs(
            K.PART_MESH,
            ArtifactNeed(K.MODEL_CHECKPOINT, path_arg="checkpoint_dir", optional=True),
        ),
        produces(),
    ),
    "surrogate.check_regime_guards_3d": (needs(), produces()),
    "surrogate.estimate_archive_breakeven": (needs(), produces()),
    "export.fmu": (
        needs(
            *_bundle_either_way("bundle_path"),
            *_bundle_reports("bundle_path", K.SURROGATE_QUALIFICATION),
        ),
        produces(),
    ),
    "export.c99_edge_runtime": (
        needs(
            ArtifactNeed(K.SURROGATE_BUNDLE_3D, path_arg="bundle_path"),
            *_bundle_reports("bundle_path", *_REPORTS),
        ),
        produces(),
    ),
    # Measurements against the model
    "ingest.screen_cae_archive": (
        needs(ArtifactNeed(K.CAE_ARCHIVE, path_arg="archive_dir")),
        produces(),
    ),
    "validate.experimental_vv10": (
        needs(ArtifactNeed(K.COUPON_TESTS, path_arg="dataset_path")),
        produces(),
    ),
    "validate.ground_surrogate_with_tests": (
        needs(ArtifactNeed(K.COMPONENT_TESTS, path_arg="dataset_json")),
        produces(),
    ),
    "active.recommend_physical_test": (
        needs(ArtifactNeed(K.COMPONENT_TESTS, path_arg="dataset_json")),
        produces(),
    ),
    "validate.qualify_external_picp": (
        needs(
            ArtifactNeed(K.SURROGATE_PREDICTIONS, path_arg="input_path", optional=True)
        ),
        produces(),
    ),
    "validate.prepare_model_test_3d": (
        needs(*_LOADED_PART),
        produces(ArtifactOutput(K.MODEL_TEST, path_arg="test_dir")),
    ),
    "validate.check_outside_model_3d": (
        needs(
            *_LOADED_PART,
            ArtifactNeed(K.MODEL_TEST, path_arg="test_dir"),
            ArtifactNeed(K.SURROGATE_PREDICTIONS, path_arg="predictions_path"),
        ),
        produces(ArtifactOutput(K.OUTSIDE_MODEL_CHECK, find=_check_of_test)),
    ),
    "validate.list_reference_solvers": (needs(), produces()),
    "validate.select_reference_solver": (needs(), produces()),
    "validate.inspect_as_built_specimen_3d": (
        needs(
            K.PART_MESH,
            K.DESIGN_BRIEF,
            _LOADS,
            ArtifactNeed(K.INSPECTION_SCAN, path_arg="scan_path"),
            ArtifactNeed(K.INSPECTION_SCAN, path_arg="metadata_path", optional=True),
            ArtifactNeed(K.PART_CHECK, side_input=True),
            ArtifactNeed(K.LOAD_ENVELOPE, side_input=True),
            ArtifactNeed(K.FAILURE_REGRESSION_SUITE, side_input=True),
            ArtifactNeed(K.REQUIREMENT_CONTRACT, side_input=True),
            ArtifactNeed(
                K.SPECIMEN_TWIN_RECORD,
                find=_specimen_twin_input,
                when=lambda a: bool(a.get("update_ledger", True)),
                side_input=True,
            ),
        ),
        produces(
            ArtifactOutput(K.AS_BUILT_REPORT, find=_specimen_report_output),
            ArtifactOutput(
                K.SPECIMEN_TWIN_RECORD,
                find=_specimen_twin_output,
                when=lambda a: bool(a.get("update_ledger", True)),
            ),
        ),
    ),
    "validate.get_specimen_twin_record": (
        needs(ArtifactNeed(K.SPECIMEN_TWIN_RECORD, find=_specimen_twin_input)),
        produces(
            ArtifactOutput(
                K.SPECIMEN_TWIN_RECORD,
                find=_specimen_twin_output,
                when=lambda a: a.get("record_physical_test") is not None,
            )
        ),
    ),
    # Records and governance
    "governance.verify_receipt": (
        needs(ArtifactNeed(K.TRUST_RECEIPT, path_arg="receipt_path", optional=True)),
        produces(),
    ),
    "governance.verify_credibility_passport": (
        needs(ArtifactNeed(K.CREDIBILITY_PASSPORT, path_arg="target_path")),
        produces(),
    ),
    "governance.credibility_table_3d": (
        needs(
            *_LOADED_PART,
            K.DESIGN_BRIEF,
            ArtifactNeed(K.PART_CHECK, path_arg="report_path"),
            *_EVIDENCE,
            ArtifactNeed(K.SIGNOFF_LEDGER, side_input=True),
        ),
        produces(K.CREDIBILITY_PASSPORT),
    ),
    "governance.verify_fmb_v2": (
        needs(ArtifactNeed(K.SURROGATE_BUNDLE, path_arg="bundle_path")),
        produces(),
    ),
    # The session's own ledger is not a project file: each entry holds the hash of the one before.
    "governance.verify_session_ledger": (needs(), produces()),
    "governance.export_lineage": (
        needs(
            *(
                ArtifactNeed(k, when=_lacks("audit_ledgers"), side_input=True)
                for k in (K.SERVING_LEDGER, K.SIGNOFF_LEDGER)
            )
        ),
        produces(),
    ),
    "governance.record_hitl_signoff": (
        needs(ArtifactNeed(K.SIGNOFF_LEDGER, side_input=True)),
        produces(K.SIGNOFF_LEDGER),
    ),
    "governance.continual_status": (
        needs(_SERVING_LEDGER, _DATASET),
        produces(),
    ),
    "governance.continual_query_fallbacks": (needs(_SERVING_LEDGER), produces()),
    "governance.continual_run_cycle": (
        needs(
            ArtifactNeed(K.MODEL_CHECKPOINT, path_arg="active_checkpoint_dir"),
            ArtifactNeed(
                K.MODEL_CHECKPOINT, path_arg="shadow_candidate_dir", optional=True
            ),
            ArtifactNeed(
                K.MESH_DATASET, path_arg="fallback_dataset_dir", optional=True
            ),
            ArtifactNeed(
                K.SOLVED_FALLBACKS, path_arg="solved_fallbacks_path", optional=True
            ),
            ArtifactNeed(
                K.SHADOW_EVALUATION, path_arg="shadow_evaluation_path", optional=True
            ),
            ArtifactNeed(K.SIGNOFF, path_arg="hitl_signoff_path", optional=True),
            _SERVING_LEDGER,
            _DATASET,
        ),
        produces(
            ArtifactOutput(K.SERVING_LEDGER, path_arg="ledger_path"),
            ArtifactOutput(K.MESH_DATASET, path_arg="dataset_dir"),
            ArtifactOutput(
                K.MODEL_CHECKPOINT,
                find=lambda a, p: (
                    f"{a.get('workdir') or 'clpm-workdir'}/shadow-{a.get('cycle_id')}"
                ),
            ),
        ),
    ),
    "governance.decide_reuse": (needs(), produces()),
    "governance.fleet_submit_3d": (needs(), produces()),
    "governance.run_benchmarks_3d": (needs(), produces()),
    "governance.run_industry_benchmarks": (needs(), produces()),
    "governance.run_active_twin_benchmark": (
        needs(),
        produces(ArtifactOutput(K.ACTIVE_TWIN_BENCHMARK, find=_benchmark_output)),
    ),
    "governance.run_as_built_benchmark": (
        needs(),
        produces(ArtifactOutput(K.AS_BUILT_BENCHMARK, find=_as_built_benchmark_output)),
    ),
    # Controllers and exports that work on built-in plants
    "control.filter_rollout_cbf": (needs(), produces()),
    "control.mpc_track": (needs(), produces()),
    "control.soft_finger_self_check": (needs(), produces()),
    "control.steer_tendon_arm_clik": (needs(), produces()),
    "control.tactile_slip_sweep": (needs(), produces()),
    "export.mujoco_compliance": (needs(), produces()),
    "export.ros2_safety_node": (needs(), produces()),
    **ROBOT_ARTIFACT_IO,
}


def apply_builtin_artifact_io(reg: CapabilityRegistry) -> None:
    """Attach :data:`BUILTIN_ARTIFACT_IO` to the registered built-in specs.

    A spec that already declares its own ``needs`` or ``produces`` keeps them.
    A name in the table that is not registered is an error, so a renamed
    capability cannot silently lose its declaration; a built-in capability that
    is missing from the table fails ``tests/harness/test_declared_reads.py``.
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
        if spec.needs and any(n.kind in kinds and not n.side_input for n in spec.needs):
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
                **({"conditional": True} if n.when or n.given else {}),
                **({"if_present": True} if n.if_present else {}),
                **({"side_input": True} if n.side_input else {}),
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
    "ProjectAt",
    "apply_builtin_artifact_io",
    "artifact_io_descriptor",
    "beside_robot",
    "companion_files",
    "consumers_of",
    "needs",
    "produces",
    "producers_of",
    "saved_robots",
)
