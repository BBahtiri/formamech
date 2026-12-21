"""What each capability needs and produces, as typed project artefacts.

A capability that checks a part needs a meshed part and a design brief in its
workspace; one that sets the brief produces it. Declaring this on
:class:`~piginot.harness.contracts.CapabilitySpec` (``needs`` and ``produces``)
turns the registry into a small typed graph: a plan of several calls can be
checked before any solve is spent (:mod:`piginot.harness.plan`), a dry run can
say which inputs are missing and which capability makes them, and the next
steps offered after a call follow from what it produced.

Artefacts live at fixed places in a 3D part workspace (the layout of
:class:`~piginot.ui.workbench_3d.state_3d.Workbench3DWorkspace`), or at a path
an argument names. Built-in capabilities declare theirs in
:data:`BUILTIN_ARTIFACT_IO`, applied when the default registry is built; a
plugin declares its own on its spec.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass, replace
from enum import StrEnum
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
}


@dataclass(frozen=True, slots=True)
class ArtifactNeed:
    """One input a capability reads.

    ``path_arg`` names the argument that points at the file (or folder); when
    the call gives it, that path is checked instead of the workspace default.
    ``optional`` needs are only checked when ``path_arg`` is given. ``when``
    limits the need to calls whose arguments match (for example a bushing search
    aimed at the project's own twin).
    """

    kind: ArtifactKind
    path_arg: str | None = None
    optional: bool = False
    when: Callable[[Mapping[str, Any]], bool] | None = None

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
    own ``workspace_dir`` (adopting a candidate into another folder).
    """

    kind: ArtifactKind
    path_arg: str | None = None
    default_path: str | None = None
    workspace_arg: str | None = None


def needs(*items: ArtifactKind | ArtifactNeed) -> tuple[ArtifactNeed, ...]:
    return tuple(i if isinstance(i, ArtifactNeed) else ArtifactNeed(i) for i in items)


def produces(*items: ArtifactKind | ArtifactOutput) -> tuple[ArtifactOutput, ...]:
    return tuple(
        i if isinstance(i, ArtifactOutput) else ArtifactOutput(i) for i in items
    )


K = ArtifactKind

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
            }
            for n in (need or ())
        ],
        "produces": [
            {"kind": o.kind.value, "label": KIND_INFO[o.kind].label}
            for o in (out or ())
        ],
    }


__all__ = (
    "BUILTIN_ARTIFACT_IO",
    "KIND_INFO",
    "ArtifactKind",
    "ArtifactNeed",
    "ArtifactOutput",
    "KindInfo",
    "apply_builtin_artifact_io",
    "artifact_io_descriptor",
    "consumers_of",
    "needs",
    "produces",
    "producers_of",
)
