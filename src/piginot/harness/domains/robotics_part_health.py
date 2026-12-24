"""The part you mounted on the robot, in a run: its stress, its life and its limit in the filter.

``control.humanoid_walk`` and ``control.robot_mpc_track`` both take ``part_health``. This module
reads what they need from the project (the mounted part's mesh and its design brief) and builds the
part's stress model for them (:mod:`piginot.robotics.part_health`), so both judge the same part by
the same limits.
"""

from __future__ import annotations

import hashlib
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal

from piginot.harness.session import HarnessContext

_SHARED_SETTINGS: dict[str, Any] = {
    "max_damage": {
        "type": "number",
        "exclusiveMinimum": 0.0,
        "maximum": 1.0,
        "default": 0.5,
        "title": "Fatigue damage allowed over that life (Miner sum)",
    },
    "allowable_von_mises_mpa": {
        "type": "number",
        "exclusiveMinimum": 0.0,
        "title": "Allowable stress (MPa; default: the design brief's)",
    },
    "safety_factor": {
        "type": "number",
        "minimum": 1.0,
        "title": "Safety factor (default: the design brief's)",
    },
    "interface_band_mm": {
        "type": "number",
        "minimum": 0.0,
        "title": "Band around the mount and tool faces left out of the verdict (mm)",
        "description": "Default: the part's smallest overall dimension.",
    },
    "ultimate_tensile_mpa": {
        "type": "number",
        "exclusiveMinimum": 0.0,
        "title": "Tensile strength R_m (MPa; default: the brief's preset material)",
    },
    "alloy_family": {
        "type": "string",
        "enum": ["steel", "aluminium", "titanium"],
        "title": "Alloy family for the fatigue estimate",
    },
    "fatigue_strength_coeff_mpa": {
        "type": "number",
        "exclusiveMinimum": 0.0,
        "title": "Measured S-N law: sigma_f' (MPa)",
    },
    "fatigue_strength_exp": {
        "type": "number",
        "exclusiveMaximum": 0.0,
        "minimum": -0.5,
        "title": "Measured S-N law: exponent b",
    },
    "endurance_limit_mpa": {
        "type": "number",
        "minimum": 0.0,
        "title": "Endurance limit (MPa; default: none)",
    },
    "workspace_dir": {
        "type": "string",
        "title": "3D workspace of the part (default: where it was mounted from)",
    },
}

_FATIGUE_KEYS = (
    "ultimate_tensile_mpa",
    "alloy_family",
    "fatigue_strength_coeff_mpa",
    "fatigue_strength_exp",
    "endurance_limit_mpa",
)


def part_health_settings_arg(counted: Literal["step", "cycle"]) -> dict[str, Any]:
    """The ``part_health_settings`` argument of a walk (steps) or an arm run (moves)."""
    if counted == "step":
        own: dict[str, Any] = {
            "service_steps": {
                "type": "number",
                "minimum": 1.0,
                "default": 1.0e7,
                "title": "Steps over the part's service life",
                "description": "About 1.25 years of 4 hours' walking a day at 1.5 steps per second.",
            },
            "stop_when_overstressed": {
                "type": "boolean",
                "default": True,
                "title": "Stop the walk when the part is overstressed",
            },
        }
    else:
        own = {
            "service_cycles": {
                "type": "number",
                "minimum": 1.0,
                "default": 1.0e7,
                "title": "Moves there and back over the part's service life",
                "description": "About 3 years of 8 hours a day at 3 seconds each.",
            },
            "hold_in_filter": {
                "type": "boolean",
                "default": True,
                "title": "Let the fast filter keep the part within its stress limit",
                "description": (
                    "The filter then slows the robot rather than overstress the part, and is "
                    "saved with that limit for the ROS 2 node. Off: only check it."
                ),
            },
            "filter_margin": {
                "type": "number",
                "minimum": 0.0,
                "maximum": 0.8,
                "default": 0.15,
                "title": "Share of the stress limit the filter leaves unused",
                "description": (
                    "The robot follows its targets with small errors that shake the part a "
                    "little more, and the part's own vibration comes on top."
                ),
            },
        }
    return {
        "type": "object",
        "title": "Part check settings",
        "description": (
            "Limits and fatigue data for the part check when part_health is on; leave a field out "
            "for the design brief's value or the default."
        ),
        "properties": {**own, **_SHARED_SETTINGS},
        "additionalProperties": False,
    }


@dataclass(frozen=True)
class MountedPartFiles:
    """The mounted part as the project knows it: its mesh, its brief and the settings of the run."""

    record: Any  # MountedPart
    mesh: Any
    mesh_sha256: str
    workspace_dir: str
    brief: Any
    settings: Mapping[str, Any]

    def faces(self, *roles: str) -> list[str]:
        return sorted(f.face_tag for f in self.brief.faces if f.role in roles)

    @property
    def carries(self) -> bool:
        """Whether the brief says where a load sits on the part."""
        return bool(self.faces("loaded"))


def mounted_part(ctx: HarnessContext, model: Any, settings: Any) -> MountedPartFiles:
    """Read the part ``model`` carries from the workspace it was mounted from."""
    from piginot.robotics.robot_runs import PART_LINK_NAME
    from piginot.ui.workbench_3d.brief_3d import load_design_brief
    from piginot.ui.workbench_3d.state_3d import Workbench3DWorkspace

    opts: Mapping[str, Any] = settings if isinstance(settings, Mapping) else {}
    if settings is not None and not isinstance(settings, Mapping):
        raise ValueError("part_health_settings must be an object")
    part = next((p for p in model.mounted_parts if p.link == PART_LINK_NAME), None)
    if part is None:
        raise ValueError(
            "no part is mounted on this robot: mesh it on the Geometry page and mount it with "
            "robotics.mount_part_on_robot, or switch part_health off"
        )
    ws = Workbench3DWorkspace(
        ctx.resolve_path(str(opts.get("workspace_dir") or part.workspace_dir))
    )
    mesh = ws.load_mesh()
    if mesh is None or not ws.mesh_path.is_file():
        raise FileNotFoundError(
            f"the mounted part's mesh is not in {ctx.relative_path(ws.root)}: mesh it on the "
            "Geometry page again"
        )
    mesh_sha = hashlib.sha256(ws.mesh_path.read_bytes()).hexdigest()
    if part.mesh_sha256 and mesh_sha != part.mesh_sha256:
        raise ValueError(
            "the part's mesh changed since it was mounted, so the robot carries another part's "
            "mass: mount it again with robotics.mount_part_on_robot"
        )
    loaded = load_design_brief(ws)
    if loaded is None:
        raise ValueError(
            "the part check needs the part's design brief (which faces hold it, which carry a "
            "load, its material): state it on the Geometry page (cad.set_design_brief_3d)"
        )
    return MountedPartFiles(
        record=part,
        mesh=mesh,
        mesh_sha256=mesh_sha,
        workspace_dir=ctx.relative_path(ws.root),
        brief=loaded[0],
        settings=opts,
    )


def _analysis_dofs(mesh: Any) -> int:
    """Degrees of freedom of the part's stress model: a TET4 mesh gains a node per edge."""
    import numpy as np

    n = len(mesh.nodes)
    if mesh.cell_type.value != "tet4":
        return 3 * n
    cells = np.asarray(mesh.cells, dtype=np.int64)
    pairs = np.concatenate(
        [
            np.sort(cells[:, [a, b]], axis=1)
            for a, b in ((0, 1), (1, 2), (2, 0), (0, 3), (1, 3), (2, 3))
        ]
    )
    return 3 * (n + int(np.unique(pairs, axis=0).shape[0]))


def part_health_models(
    ctx: HarnessContext,
    part: MountedPartFiles,
    *,
    counted: Literal["step", "cycle"],
    payloads_kg: Sequence[float],
    payload_point_mm: Sequence[float] | None,
) -> tuple[Any, ...]:
    """The part's stress model for each mass it carries, for one FEM factorisation.

    ``payload_point_mm`` is where that mass sits in the part's frame; None puts it at the centre of
    the faces the brief loads.
    """
    from piginot.robotics.part_health import (
        PartHealthSpec,
        PartMaterial,
        build_part_health_models,
        fatigue_spec_for,
    )

    brief, opts, mesh = part.brief, part.settings, part.mesh
    notes = []
    if part.faces("supported"):
        notes.append(
            "Faces the brief supports in some directions only are held in all three here, as "
            "part of the rigid mount."
        )
    if part.carries:
        notes.append(
            "The brief's loads on the loaded faces are not applied: in a run the part is loaded "
            "by its motion, and by a payload the "
            + ("walk" if counted == "step" else "arm")
            + " carries on the part."
        )
    material = brief.material
    spec = PartHealthSpec(
        allowable_von_mises_mpa=float(
            opts.get("allowable_von_mises_mpa", material.allowable_von_mises_mpa)
        ),
        safety_factor=float(opts.get("safety_factor", brief.safety_factor_target)),
        fatigue=fatigue_spec_for(
            material.name, {k: opts[k] for k in _FATIGUE_KEYS if k in opts}
        ),
        service_steps=float(opts.get(f"service_{counted}s", 1.0e7)),
        max_damage=float(opts.get("max_damage", 0.5)),
        stop_when_overstressed=bool(opts.get("stop_when_overstressed", True)),
    )
    ctx.check_mesh_3d(mesh)
    ctx.check_dofs(_analysis_dofs(mesh))
    ctx.consume_fem_solves(1)
    return build_part_health_models(
        mesh,
        material=PartMaterial(
            name=material.name,
            youngs_modulus_mpa=float(material.youngs_modulus_mpa),
            poisson_ratio=float(material.poisson_ratio),
            density_kg_m3=float(part.record.density_kg_m3),
        ),
        spec=spec,
        mount_faces=part.faces("clamped", "supported"),
        tool_faces=part.faces("loaded"),
        payloads_kg=payloads_kg,
        payload_point_mm=payload_point_mm,
        interface_band_mm=None
        if opts.get("interface_band_mm") is None
        else float(opts["interface_band_mm"]),
        provenance={
            "mesh_sha256": part.mesh_sha256,
            "brief_sha256": str(brief.brief_sha256),
            "workspace_dir": part.workspace_dir,
            "mounted_on": part.record.parent_link,
        },
        notes=notes,
    )


__all__ = (
    "MountedPartFiles",
    "mounted_part",
    "part_health_models",
    "part_health_settings_arg",
)
