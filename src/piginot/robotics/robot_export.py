"""Write a robot (and the FormaMech part mounted on it) as URDF, MJCF and OpenUSD with physics.

The robot model imported in :mod:`piginot.robotics.robot_import`, with a part mounted by
:func:`piginot.robotics.robot_runs.mount_part`, goes back out to the tools a robotics team runs:

* **URDF** for ROS 2 and MoveIt: links with full inertia tensors, joints with limits, damping and
  friction. URDF has no joint springs, so a compliant part mount is written as a fixed joint and
  the manifest says so.
* **MJCF** for MuJoCo and MJWarp: the same tree as nested bodies with ``fullinertia``, joint
  ranges, damping, armature and friction loss, a ``motor`` per actuated joint with the effort limit
  as force range, gravity 9.80665 m/s^2, and ``inertiafromgeom="false"`` so the drawing shapes add
  no mass. A compliant part hangs on three slide and three hinge springs at its elastic centre,
  along the principal axes of its FEM compliance, and the time step is chosen from the stiffest
  spring.
* **OpenUSD** (``.usda``) for Isaac Sim and Newton: ``UsdPhysics`` rigid bodies with mass, centre
  of mass, principal inertia, revolute, prismatic and fixed joints with limits, an articulation
  root, and a six-axis drive joint for a compliant part. Links joined by fixed joints are merged
  into one rigid body, the way a physics engine would treat them.

Every URDF and MJCF file is read back with FormaMech's own importer and its mass matrix and gravity
torques are compared with the model's at sampled configurations, so the manifest states how
faithfully the file carries the dynamics. Shapes are for drawing and contact only; the mass comes
from the inertial data.
"""

from __future__ import annotations

import hashlib
import math
import struct
import xml.etree.ElementTree as ET
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final

import numpy as np
from numpy.typing import NDArray

from piginot.contracts.canonical import canonical_json_bytes
from piginot.robotics.robot_model import (
    Inertial,
    Joint,
    Link,
    LinkGeometry,
    MountedPart,
    PartCompliance,
    RobotModel,
    Transform,
    matrix_to_rpy,
)

FloatArray = NDArray[np.float64]

ROBOT_EXPORT_SCHEMA: Final = "formamech.robot-export-v1"
EXPORT_FORMATS: Final = ("urdf", "mjcf", "usd")
GRAVITY_M_S2: Final = 9.80665
DEFAULT_TIMESTEP_S: Final = 0.002
TINY_MASS_KG: Final = 1.0e-6
TINY_INERTIA_KG_M2: Final = 1.0e-12
_AXIS_LABELS: Final = ("x", "y", "z")


def _f(value: float) -> str:
    return f"{float(value):.12g}"


def _v(values: Sequence[float] | FloatArray) -> str:
    return " ".join(_f(v) for v in np.asarray(values, dtype=np.float64).reshape(-1))


def quat_wxyz(rotation: FloatArray) -> FloatArray:
    """Unit quaternion (w, x, y, z) of a proper rotation matrix, with w >= 0."""
    r = np.asarray(rotation, dtype=np.float64)
    tr = float(np.trace(r))
    if tr > 0.0:
        s = 2.0 * math.sqrt(tr + 1.0)
        q = [
            0.25 * s,
            (r[2, 1] - r[1, 2]) / s,
            (r[0, 2] - r[2, 0]) / s,
            (r[1, 0] - r[0, 1]) / s,
        ]
    elif r[0, 0] > r[1, 1] and r[0, 0] > r[2, 2]:
        s = 2.0 * math.sqrt(1.0 + r[0, 0] - r[1, 1] - r[2, 2])
        q = [
            (r[2, 1] - r[1, 2]) / s,
            0.25 * s,
            (r[0, 1] + r[1, 0]) / s,
            (r[0, 2] + r[2, 0]) / s,
        ]
    elif r[1, 1] > r[2, 2]:
        s = 2.0 * math.sqrt(1.0 + r[1, 1] - r[0, 0] - r[2, 2])
        q = [
            (r[0, 2] - r[2, 0]) / s,
            (r[0, 1] + r[1, 0]) / s,
            0.25 * s,
            (r[1, 2] + r[2, 1]) / s,
        ]
    else:
        s = 2.0 * math.sqrt(1.0 + r[2, 2] - r[0, 0] - r[1, 1])
        q = [
            (r[1, 0] - r[0, 1]) / s,
            (r[0, 2] + r[2, 0]) / s,
            (r[1, 2] + r[2, 1]) / s,
            0.25 * s,
        ]
    out = np.asarray(q, dtype=np.float64)
    out /= np.linalg.norm(out)
    if out[0] < 0.0:
        out = -out
    return out


def _align_x_to(axis: Sequence[float]) -> FloatArray:
    """A proper rotation whose first column is ``axis`` (USD joints move about X)."""
    a = np.asarray(axis, dtype=np.float64)
    a = a / np.linalg.norm(a)
    helper = np.array([0.0, 0.0, 1.0]) if abs(a[2]) < 0.9 else np.array([0.0, 1.0, 0.0])
    b = np.cross(helper, a)
    b /= np.linalg.norm(b)
    c = np.cross(a, b)
    return np.stack([a, b, c], axis=1)


def _principal_inertia(inertia: FloatArray) -> tuple[FloatArray, FloatArray]:
    """Principal moments and the rotation (columns = principal axes, det +1)."""
    vals, vecs = np.linalg.eigh(0.5 * (inertia + inertia.T))
    if np.linalg.det(vecs) < 0.0:
        vecs[:, 2] = -vecs[:, 2]
    return np.maximum(vals, 0.0), vecs


def boundary_stl(nodes_m: FloatArray, triangles: NDArray[np.int64], name: str) -> bytes:
    """Binary STL of a surface triangulation (metres)."""
    pts = np.asarray(nodes_m, dtype=np.float64)
    tris = np.asarray(triangles, dtype=np.int64).reshape(-1, 3)
    header = f"FormaMech {name}".encode("ascii", "replace")[:80].ljust(80, b" ")
    out = bytearray(header)
    out += struct.pack("<I", len(tris))
    for a, b, c in tris:
        p0, p1, p2 = pts[a], pts[b], pts[c]
        n = np.cross(p1 - p0, p2 - p0)
        norm = float(np.linalg.norm(n))
        n = n / norm if norm > 0.0 else n
        out += struct.pack("<12fH", *n, *p0, *p1, *p2, 0)
    return bytes(out)


@dataclass(frozen=True, slots=True)
class PartSurface:
    """The mounted part's surface, for the exported drawing and contact shapes (part frame, mm)."""

    nodes_mm: FloatArray
    triangles: NDArray[np.int64]


# ----------------------------------------------------------------------------------------------
# The compliant part mount as springs
# ----------------------------------------------------------------------------------------------


def _inertia_about(inertial: Inertial, point: FloatArray) -> FloatArray:
    d = np.asarray(inertial.com_m, dtype=np.float64) - point
    i_com = np.asarray(inertial.inertia_kg_m2, dtype=np.float64)
    out: FloatArray = i_com + inertial.mass_kg * (
        float(d @ d) * np.eye(3) - np.outer(d, d)
    )
    return out


@dataclass(frozen=True, slots=True)
class SpringSet:
    """The six springs of a compliant mount, with damping and the step a simulator needs."""

    slide_axes: FloatArray  # rows
    slide_k: FloatArray  # N/m
    slide_c: FloatArray  # N s/m
    hinge_axes: FloatArray  # rows
    hinge_k: FloatArray  # N m/rad
    hinge_c: FloatArray  # N m s/rad
    center_m: FloatArray
    highest_frequency_hz: float
    timestep_s: float


def spring_set(
    compliance: PartCompliance, inertial: Inertial, damping_ratio: float
) -> SpringSet:
    """Damping from ``damping_ratio`` of each spring's own mass or inertia, and a stable step."""
    center = np.asarray(compliance.elastic_center_m, dtype=np.float64)
    slide_axes = np.asarray(compliance.translation_axes, dtype=np.float64)
    hinge_axes = np.asarray(compliance.rotation_axes, dtype=np.float64)
    slide_k = np.asarray(compliance.translation_stiffness_n_per_m, dtype=np.float64)
    hinge_k = np.asarray(compliance.rotation_stiffness_nm_per_rad, dtype=np.float64)
    mass = max(inertial.mass_kg, TINY_MASS_KG)
    i_center = _inertia_about(inertial, center)
    hinge_i = np.array(
        [max(float(a @ i_center @ a), TINY_INERTIA_KG_M2) for a in hinge_axes]
    )
    omega = np.concatenate([np.sqrt(slide_k / mass), np.sqrt(hinge_k / hinge_i)])
    w_max = float(np.max(omega))
    # Semi-implicit Euler is stable for omega dt < 2; keep a factor of two.
    step = min(DEFAULT_TIMESTEP_S, 1.0 / w_max)
    return SpringSet(
        slide_axes=slide_axes,
        slide_k=slide_k,
        slide_c=2.0 * damping_ratio * np.sqrt(slide_k * mass),
        hinge_axes=hinge_axes,
        hinge_k=hinge_k,
        hinge_c=2.0 * damping_ratio * np.sqrt(hinge_k * hinge_i),
        center_m=center,
        highest_frequency_hz=w_max / (2.0 * math.pi),
        timestep_s=step,
    )


def _compliant_part(model: RobotModel) -> tuple[MountedPart, PartCompliance] | None:
    for part in model.mounted_parts:
        if part.compliance is not None:
            return part, part.compliance
    return None


# ----------------------------------------------------------------------------------------------
# URDF
# ----------------------------------------------------------------------------------------------


def _urdf_geometry(
    parent: ET.Element, geom: LinkGeometry, mesh_files: Mapping[str, str]
) -> bool:
    g = ET.SubElement(parent, "geometry")
    s = geom.size_m
    if geom.kind == "box":
        ET.SubElement(g, "box", {"size": _v(s[:3])})
    elif geom.kind == "sphere":
        ET.SubElement(g, "sphere", {"radius": _f(s[0])})
    elif geom.kind in ("cylinder", "capsule"):
        # URDF has no capsule; the straight part is written as a cylinder.
        ET.SubElement(g, "cylinder", {"radius": _f(s[0]), "length": _f(s[1])})
    elif geom.kind == "ellipsoid":
        ET.SubElement(g, "sphere", {"radius": _f(max(s[:3]))})
    else:
        filename = mesh_files.get(geom.mesh_file, geom.mesh_file)
        if not filename:
            return False
        ET.SubElement(
            g, "mesh", {"filename": filename, "scale": _v(s[:3] or (1, 1, 1))}
        )
    return True


def _origin_el(parent: ET.Element, tf: Transform) -> None:
    ET.SubElement(
        parent, "origin", {"xyz": _v(tf.translation), "rpy": _v(matrix_to_rpy(tf.r))}
    )


def write_urdf(
    model: RobotModel, *, mesh_files: Mapping[str, str] | None = None
) -> tuple[bytes, list[str]]:
    """URDF document of ``model`` and the notes on what URDF cannot carry."""
    files = dict(mesh_files or {})
    notes: list[str] = []
    root = ET.Element("robot", {"name": model.name})
    for link in model.links:
        el = ET.SubElement(root, "link", {"name": link.name})
        if link.inertial.is_massive:
            inert = ET.SubElement(el, "inertial")
            ET.SubElement(
                inert, "origin", {"xyz": _v(link.inertial.com_m), "rpy": "0 0 0"}
            )
            ET.SubElement(inert, "mass", {"value": _f(link.inertial.mass_kg)})
            i = np.asarray(link.inertial.inertia_kg_m2, dtype=np.float64)
            ET.SubElement(
                inert,
                "inertia",
                {
                    "ixx": _f(i[0, 0]),
                    "ixy": _f(i[0, 1]),
                    "ixz": _f(i[0, 2]),
                    "iyy": _f(i[1, 1]),
                    "iyz": _f(i[1, 2]),
                    "izz": _f(i[2, 2]),
                },
            )
        for geom in link.geometry:
            for tag in ("visual", "collision"):
                shape = ET.Element(tag)
                _origin_el(shape, geom.origin)
                if _urdf_geometry(shape, geom, files):
                    el.append(shape)
            if geom.kind in ("capsule", "ellipsoid"):
                notes.append(
                    f"link {link.name}: URDF has no {geom.kind}; written as a "
                    f"{'cylinder' if geom.kind == 'capsule' else 'bounding sphere'} "
                    "(drawing and contact only, the inertia is exact)"
                )
    for joint in model.joints:
        el = ET.SubElement(root, "joint", {"name": joint.name, "type": joint.kind})
        _origin_el(el, joint.origin)
        ET.SubElement(el, "parent", {"link": joint.parent})
        ET.SubElement(el, "child", {"link": joint.child})
        if joint.kind == "fixed":
            continue
        ET.SubElement(el, "axis", {"xyz": _v(joint.axis)})
        limit: dict[str, str] = {}
        if joint.kind in ("revolute", "prismatic"):
            limit["lower"] = _f(joint.lower if joint.lower is not None else 0.0)
            limit["upper"] = _f(joint.upper if joint.upper is not None else 0.0)
        limit["effort"] = _f(joint.effort_limit or 0.0)
        limit["velocity"] = _f(joint.velocity_limit or 0.0)
        if joint.effort_limit is None or joint.velocity_limit is None:
            notes.append(
                f"joint {joint.name}: the source has no "
                + " or ".join(
                    w
                    for w, v in (
                        ("effort limit", joint.effort_limit),
                        ("velocity limit", joint.velocity_limit),
                    )
                    if v is None
                )
                + "; URDF requires one, written as 0"
            )
        ET.SubElement(el, "limit", limit)
        if joint.damping or joint.friction:
            ET.SubElement(
                el,
                "dynamics",
                {"damping": _f(joint.damping), "friction": _f(joint.friction)},
            )
        if joint.armature:
            notes.append(
                f"joint {joint.name}: URDF has no armature (rotor inertia "
                f"{joint.armature:g}); it is left out"
            )
    found = _compliant_part(model)
    if found is not None:
        notes.append(
            f"{found[0].link}: URDF has no joint springs, so the part's elastic mount is "
            "written as a fixed joint (rigid). Use the MJCF or USD file for its compliance."
        )
    ET.indent(root, space="  ")
    data = ET.tostring(root, encoding="utf-8", xml_declaration=True)
    return data + b"\n", notes


# ----------------------------------------------------------------------------------------------
# MJCF
# ----------------------------------------------------------------------------------------------


def _mj_geom(
    body: ET.Element, geom: LinkGeometry, name: str, mesh_assets: Mapping[str, str]
) -> bool:
    attrs = {
        "name": name,
        "pos": _v(geom.origin.translation),
        "quat": _v(quat_wxyz(geom.origin.r)),
    }
    s = geom.size_m
    if geom.kind == "box":
        attrs.update(type="box", size=_v(0.5 * np.asarray(s[:3])))
    elif geom.kind == "sphere":
        attrs.update(type="sphere", size=_f(s[0]))
    elif geom.kind in ("cylinder", "capsule"):
        attrs.update(type=geom.kind, size=f"{_f(s[0])} {_f(0.5 * s[1])}")
    elif geom.kind == "ellipsoid":
        attrs.update(type="ellipsoid", size=_v(s[:3]))
    else:
        asset = mesh_assets.get(geom.mesh_file)
        if asset is None:
            return False
        attrs.update(type="mesh", mesh=asset)
    ET.SubElement(body, "geom", attrs)
    return True


def write_mjcf(
    model: RobotModel,
    *,
    mesh_files: Mapping[str, str] | None = None,
    damping_ratio: float = 0.05,
) -> tuple[bytes, list[str], SpringSet | None]:
    """MJCF document of ``model``, notes, and the springs of a compliant part (if any)."""
    files = dict(mesh_files or {})
    notes: list[str] = []
    root = ET.Element("mujoco", {"model": model.name})
    ET.SubElement(
        root,
        "compiler",
        {"angle": "radian", "autolimits": "true", "inertiafromgeom": "false"},
    )
    option = ET.SubElement(
        root,
        "option",
        {"gravity": f"0 0 {_f(-GRAVITY_M_S2)}", "timestep": _f(DEFAULT_TIMESTEP_S)},
    )
    assets: dict[str, str] = {}
    if files:
        asset_el = ET.SubElement(root, "asset")
        for i, (key, filename) in enumerate(sorted(files.items())):
            name = f"mesh{i}"
            ET.SubElement(asset_el, "mesh", {"name": name, "file": filename})
            assets[key] = name
    world = ET.SubElement(root, "worldbody")
    children: dict[str, list[Joint]] = {}
    for joint in model.joints:
        children.setdefault(joint.parent, []).append(joint)
    compliant = _compliant_part(model)
    springs: SpringSet | None = None
    actuated: list[Joint] = []

    def add_body(parent_el: ET.Element, link_name: str, joint: Joint | None) -> None:
        nonlocal springs
        link = model.link(link_name)
        if joint is None and link_name == "world":
            # MuJoCo's own world body: the base's shapes and children go straight into it.
            body = parent_el
        else:
            attrs = {"name": link_name}
            if joint is not None:
                attrs.update(
                    pos=_v(joint.origin.translation), quat=_v(quat_wxyz(joint.origin.r))
                )
            body = ET.SubElement(parent_el, "body", attrs)
        if link.inertial.is_massive and body is not parent_el:
            i = np.asarray(link.inertial.inertia_kg_m2, dtype=np.float64)
            ET.SubElement(
                body,
                "inertial",
                {
                    "pos": _v(link.inertial.com_m),
                    "mass": _f(link.inertial.mass_kg),
                    "fullinertia": " ".join(
                        _f(x)
                        for x in (i[0, 0], i[1, 1], i[2, 2], i[0, 1], i[0, 2], i[1, 2])
                    ),
                },
            )
        if joint is not None and joint.kind != "fixed":
            jattrs = {
                "name": joint.name,
                "type": "slide" if joint.kind == "prismatic" else "hinge",
                "axis": _v(joint.axis),
            }
            if (
                joint.kind != "continuous"
                and joint.lower is not None
                and joint.upper is not None
            ):
                jattrs["range"] = f"{_f(joint.lower)} {_f(joint.upper)}"
            if joint.damping:
                jattrs["damping"] = _f(joint.damping)
            if joint.armature:
                jattrs["armature"] = _f(joint.armature)
            if joint.friction:
                jattrs["frictionloss"] = _f(joint.friction)
            ET.SubElement(body, "joint", jattrs)
            if joint.effort_limit is not None:
                actuated.append(joint)
        if (
            compliant is not None
            and joint is not None
            and compliant[0].link == link_name
        ):
            springs = spring_set(compliant[1], link.inertial, damping_ratio)
            for k, label in enumerate(_AXIS_LABELS):
                ET.SubElement(
                    body,
                    "joint",
                    {
                        "name": f"{link_name}_flex_t{label}",
                        "type": "slide",
                        "pos": _v(springs.center_m),
                        "axis": _v(springs.slide_axes[k]),
                        "stiffness": _f(springs.slide_k[k]),
                        "damping": _f(springs.slide_c[k]),
                    },
                )
            for k, label in enumerate(_AXIS_LABELS):
                ET.SubElement(
                    body,
                    "joint",
                    {
                        "name": f"{link_name}_flex_r{label}",
                        "type": "hinge",
                        "pos": _v(springs.center_m),
                        "axis": _v(springs.hinge_axes[k]),
                        "stiffness": _f(springs.hinge_k[k]),
                        "damping": _f(springs.hinge_c[k]),
                    },
                )
        for gi, geom in enumerate(link.geometry):
            if not _mj_geom(body, geom, f"{link_name}_geom{gi}", assets):
                notes.append(
                    f"link {link_name}: mesh {geom.mesh_file!r} is not exported with the "
                    "model, so its shape is left out of the MJCF (the inertia is kept)"
                )
        for child in children.get(link_name, []):
            add_body(body, child.child, child)

    add_body(world, model.base_link, None)
    if springs is not None:
        option.set("timestep", _f(springs.timestep_s))
    if actuated:
        act = ET.SubElement(root, "actuator")
        for joint in actuated:
            limit = float(joint.effort_limit or 0.0)
            ET.SubElement(
                act,
                "motor",
                {
                    "name": f"{joint.name}_motor",
                    "joint": joint.name,
                    "ctrlrange": f"{_f(-limit)} {_f(limit)}",
                    "forcerange": f"{_f(-limit)} {_f(limit)}",
                },
            )
    ET.indent(root, space="  ")
    data = ET.tostring(root, encoding="utf-8", xml_declaration=True)
    return data + b"\n", notes, springs


# ----------------------------------------------------------------------------------------------
# OpenUSD (usda)
# ----------------------------------------------------------------------------------------------


def _usd_ident(name: str, used: set[str]) -> str:
    base = "".join(ch if ch.isalnum() or ch == "_" else "_" for ch in name) or "prim"
    if base[0].isdigit():
        base = "_" + base
    ident, n = base, 1
    while ident in used:
        n += 1
        ident = f"{base}_{n}"
    used.add(ident)
    return ident


def _usd_vec(values: Sequence[float] | FloatArray) -> str:
    return (
        "("
        + ", ".join(_f(v) for v in np.asarray(values, dtype=np.float64).reshape(-1))
        + ")"
    )


@dataclass(slots=True)
class _UsdBody:
    link: str
    ident: str
    pose: Transform  # world pose at the home configuration
    inertial: Inertial
    shapes: list[tuple[Transform, LinkGeometry]]  # in the body frame


def _home_poses(model: RobotModel) -> dict[str, Transform]:
    poses = {model.base_link: Transform()}
    for joint in model.joint_order:
        poses[joint.child] = poses[joint.parent].compose(joint.origin)
    return poses


def _usd_shape(
    lines: list[str],
    ident: str,
    tf: Transform,
    geom: LinkGeometry,
    mesh: PartSurface | None,
) -> bool:
    s = geom.size_m
    q = quat_wxyz(tf.r)
    scale: FloatArray | None = None
    if geom.kind == "box":
        head, attrs = "Cube", ["double size = 1"]
        scale = np.asarray(s[:3], dtype=np.float64)
    elif geom.kind == "sphere":
        head, attrs = "Sphere", [f"double radius = {_f(s[0])}"]
    elif geom.kind == "cylinder":
        head = "Cylinder"
        attrs = [
            f"double radius = {_f(s[0])}",
            f"double height = {_f(s[1])}",
            'uniform token axis = "Z"',
        ]
    elif geom.kind == "capsule":
        head = "Capsule"
        attrs = [
            f"double radius = {_f(s[0])}",
            f"double height = {_f(s[1])}",
            'uniform token axis = "Z"',
        ]
    elif geom.kind == "ellipsoid":
        head, attrs = "Sphere", ["double radius = 1"]
        scale = np.asarray(s[:3], dtype=np.float64)
    elif mesh is not None:
        pts = np.asarray(mesh.nodes_mm, dtype=np.float64) / 1000.0
        used = np.unique(mesh.triangles.reshape(-1))
        remap = {int(old): new for new, old in enumerate(used)}
        idx = [remap[int(v)] for v in mesh.triangles.reshape(-1)]
        head = "Mesh"
        attrs = [
            "point3f[] points = [" + ", ".join(_usd_vec(pts[i]) for i in used) + "]",
            "int[] faceVertexCounts = ["
            + ", ".join("3" for _ in range(len(mesh.triangles)))
            + "]",
            "int[] faceVertexIndices = [" + ", ".join(str(i) for i in idx) + "]",
            'uniform token subdivisionScheme = "none"',
        ]
    else:
        return False
    ops = ['"xformOp:translate"', '"xformOp:orient"']
    lines.append(f'        def {head} "{ident}"')
    lines.append("        {")
    lines.extend(f"            {a}" for a in attrs)
    lines.append(f"            double3 xformOp:translate = {_usd_vec(tf.translation)}")
    lines.append(f"            quatd xformOp:orient = {_usd_vec(q)}")
    if scale is not None:
        lines.append(f"            double3 xformOp:scale = {_usd_vec(scale)}")
        ops.append('"xformOp:scale"')
    lines.append(f"            uniform token[] xformOpOrder = [{', '.join(ops)}]")
    lines.append("        }")
    return True


def write_usda(
    model: RobotModel,
    *,
    part_surface: PartSurface | None = None,
    damping_ratio: float = 0.05,
) -> tuple[bytes, list[str], dict[str, Any]]:
    """OpenUSD (usda) stage with UsdPhysics bodies and joints, notes, and a summary."""
    notes: list[str] = []
    compliant = _compliant_part(model)
    part_link = compliant[0].link if compliant is not None else None
    poses = _home_poses(model)
    parent_joint = {j.child: j for j in model.joints}
    # A link is its own body when it is the base, hangs on a moving joint, or is a compliant part.
    body_of: dict[str, str] = {}
    for lname in (model.base_link, *(j.child for j in model.joint_order)):
        pj = parent_joint.get(lname)
        if pj is None or pj.kind != "fixed" or lname == part_link:
            body_of[lname] = lname
        else:
            body_of[lname] = body_of[pj.parent]
    used: set[str] = {"Robot", "joints"}
    bodies: dict[str, _UsdBody] = {}
    for link_name in (model.base_link, *(j.child for j in model.joint_order)):
        owner = body_of[link_name]
        if owner not in bodies:
            bodies[owner] = _UsdBody(
                owner, _usd_ident(owner, used), poses[owner], Inertial(), []
            )
        body = bodies[owner]
        rel = poses[owner].inverse().compose(poses[link_name])
        link = model.link(link_name)
        if link.inertial.is_massive:
            body.inertial = body.inertial.combined(link.inertial.transformed(rel))
        for geom in link.geometry:
            body.shapes.append((rel.compose(geom.origin), geom))
    merged = sorted(k for k, v in body_of.items() if k != v)
    if merged:
        notes.append(
            "links joined by fixed joints are merged into the body they hang on: "
            + ", ".join(merged)
        )
    tiny = [
        b.link
        for b in bodies.values()
        if not b.inertial.is_massive and b.link != model.base_link
    ]
    if tiny:
        notes.append(
            f"moving bodies without mass get {TINY_MASS_KG:g} kg so a physics engine does not "
            f"assign its default mass: {', '.join(tiny)}"
        )

    lines = [
        "#usda 1.0",
        "(",
        '    defaultPrim = "Robot"',
        "    kilogramsPerUnit = 1",
        "    metersPerUnit = 1",
        '    upAxis = "Z"',
        ")",
        "",
        'def Xform "Robot" (',
        '    prepend apiSchemas = ["PhysicsArticulationRootAPI"]',
        ")",
        "{",
        f'    custom string formamech:robotName = "{model.name}"',
        f'    custom string formamech:modelSha256 = "{model.model_sha256}"',
    ]
    for body in bodies.values():
        inert = body.inertial
        mass = inert.mass_kg if inert.is_massive else TINY_MASS_KG
        moments, axes = _principal_inertia(
            np.asarray(inert.inertia_kg_m2, dtype=np.float64)
        )
        if not inert.is_massive:
            moments = np.full(3, TINY_INERTIA_KG_M2)
            axes = np.eye(3)
        moments = np.maximum(moments, TINY_INERTIA_KG_M2)
        lines += [
            "",
            f'    def Xform "{body.ident}" (',
            '        prepend apiSchemas = ["PhysicsRigidBodyAPI", "PhysicsMassAPI"]',
            "    )",
            "    {",
            f"        float physics:mass = {_f(mass)}",
            f"        point3f physics:centerOfMass = {_usd_vec(inert.com_m)}",
            f"        float3 physics:diagonalInertia = {_usd_vec(moments)}",
            f"        quatf physics:principalAxes = {_usd_vec(quat_wxyz(axes))}",
            f"        double3 xformOp:translate = {_usd_vec(body.pose.translation)}",
            f"        quatd xformOp:orient = {_usd_vec(quat_wxyz(body.pose.r))}",
            '        uniform token[] xformOpOrder = ["xformOp:translate", "xformOp:orient"]',
            f'        custom string formamech:link = "{body.link}"',
        ]
        shape_used: set[str] = set()
        for k, (tf, geom) in enumerate(body.shapes):
            ident = _usd_ident(f"shape{k}", shape_used)
            surface = part_surface if geom.mesh_file == "formamech_part" else None
            if not _usd_shape(lines, ident, tf, geom, surface):
                notes.append(
                    f"body {body.link}: mesh {geom.mesh_file!r} is not exported with the "
                    "model, so its shape is left out of the USD (the inertia is kept)"
                )
        lines.append("    }")

    def path(link: str) -> str:
        return f"</Robot/{bodies[body_of[link]].ident}>"

    lines += ["", '    def Scope "joints"', "    {"]
    lines += [
        '        def PhysicsFixedJoint "world_fixed"',
        "        {",
        f"            rel physics:body1 = {path(model.base_link)}",
        f"            point3f physics:localPos0 = {_usd_vec(poses[model.base_link].translation)}",
        "            quatf physics:localRot0 = (1, 0, 0, 0)",
        "            point3f physics:localPos1 = (0, 0, 0)",
        "            quatf physics:localRot1 = (1, 0, 0, 0)",
        "        }",
    ]
    joint_used: set[str] = {"world_fixed"}
    summary: dict[str, Any] = {"bodies": len(bodies), "joints": 0}
    for joint in model.joint_order:
        is_part = joint.child == part_link
        if joint.kind == "fixed" and not is_part:
            continue
        parent_body = bodies[body_of[joint.parent]]
        # Joint frame in the parent body: parent-link-in-body composed with the joint origin.
        in_parent = (
            poses[parent_body.link]
            .inverse()
            .compose(poses[joint.parent])
            .compose(joint.origin)
        )
        ident = _usd_ident(joint.name, joint_used)
        summary["joints"] += 1
        if is_part and compliant is not None:
            springs = spring_set(
                compliant[1], model.link(joint.child).inertial, damping_ratio
            )
            frame = (
                springs.hinge_axes.T
            )  # columns: rotation principal axes in the part frame
            t_part = (
                springs.slide_axes.T @ np.diag(springs.slide_k) @ springs.slide_axes
            )
            t_local = frame.T @ t_part @ frame
            diag_t = np.diag(t_local)
            off = float(
                np.linalg.norm(t_local - np.diag(diag_t)) / np.linalg.norm(t_local)
            )
            summary["part_drive_translation_offdiagonal_rel"] = off
            if off > 1.0e-6:
                notes.append(
                    "USD drives act along one frame per joint: the part's translational "
                    f"springs are taken on the rotation principal axes, dropping {off:.1%} "
                    "(relative) of cross terms. MJCF keeps both sets of axes."
                )
            pos0 = in_parent.apply(springs.center_m)
            rot0 = in_parent.r @ frame
            apis = [f'"PhysicsDriveAPI:trans{a.upper()}"' for a in _AXIS_LABELS] + [
                f'"PhysicsDriveAPI:rot{a.upper()}"' for a in _AXIS_LABELS
            ]
            lines += [
                f'        def PhysicsJoint "{ident}" (',
                f"            prepend apiSchemas = [{', '.join(apis)}]",
                "        )",
                "        {",
                f"            rel physics:body0 = {path(joint.parent)}",
                f"            rel physics:body1 = {path(joint.child)}",
                f"            point3f physics:localPos0 = {_usd_vec(pos0)}",
                f"            quatf physics:localRot0 = {_usd_vec(quat_wxyz(rot0))}",
                f"            point3f physics:localPos1 = {_usd_vec(springs.center_m)}",
                f"            quatf physics:localRot1 = {_usd_vec(quat_wxyz(frame))}",
            ]
            mass = max(model.link(joint.child).inertial.mass_kg, TINY_MASS_KG)
            for k, a in enumerate(_AXIS_LABELS):
                kt = float(diag_t[k])
                lines += [
                    f"            float drive:trans{a.upper()}:physics:stiffness = {_f(kt)}",
                    f"            float drive:trans{a.upper()}:physics:damping = "
                    f"{_f(2.0 * damping_ratio * math.sqrt(kt * mass))}",
                ]
            deg = math.pi / 180.0
            for k, a in enumerate(_AXIS_LABELS):
                lines += [
                    f"            float drive:rot{a.upper()}:physics:stiffness = "
                    f"{_f(springs.hinge_k[k] * deg)}",
                    f"            float drive:rot{a.upper()}:physics:damping = "
                    f"{_f(springs.hinge_c[k] * deg)}",
                ]
            lines.append("        }")
            continue
        align = _align_x_to(joint.axis)
        kind = (
            "PhysicsPrismaticJoint"
            if joint.kind == "prismatic"
            else "PhysicsRevoluteJoint"
        )
        drive = "linear" if joint.kind == "prismatic" else "angular"
        api_text = (
            f'["PhysicsDriveAPI:{drive}"]' if joint.effort_limit is not None else "[]"
        )
        lines += [
            f'        def {kind} "{ident}" (',
            f"            prepend apiSchemas = {api_text}",
            "        )",
            "        {",
            f"            rel physics:body0 = {path(joint.parent)}",
            f"            rel physics:body1 = {path(joint.child)}",
            f"            point3f physics:localPos0 = {_usd_vec(in_parent.translation)}",
            f"            quatf physics:localRot0 = {_usd_vec(quat_wxyz(in_parent.r @ align))}",
            "            point3f physics:localPos1 = (0, 0, 0)",
            f"            quatf physics:localRot1 = {_usd_vec(quat_wxyz(align))}",
            '            uniform token physics:axis = "X"',
        ]
        if (
            joint.kind != "continuous"
            and joint.lower is not None
            and joint.upper is not None
        ):
            scale = 1.0 if joint.kind == "prismatic" else 180.0 / math.pi
            lines += [
                f"            float physics:lowerLimit = {_f(joint.lower * scale)}",
                f"            float physics:upperLimit = {_f(joint.upper * scale)}",
            ]
        if joint.effort_limit is not None:
            lines += [
                f"            float drive:{drive}:physics:maxForce = {_f(joint.effort_limit)}",
                f"            float drive:{drive}:physics:stiffness = 0",
                f"            float drive:{drive}:physics:damping = 0",
            ]
        lines.append(f'            custom string formamech:joint = "{joint.name}"')
        if joint.damping:
            lines.append(
                f"            custom double formamech:damping = {_f(joint.damping)}"
            )
        if joint.velocity_limit is not None:
            lines.append(
                f"            custom double formamech:velocityLimit = {_f(joint.velocity_limit)}"
            )
        lines.append("        }")
    if any(j.damping for j in model.joints):
        notes.append(
            "UsdPhysics has no passive joint damping; it is kept as formamech:damping on each "
            "joint for the engine-specific setting"
        )
    lines += ["    }", "}", ""]
    return "\n".join(lines).encode("utf-8"), notes, summary


# ----------------------------------------------------------------------------------------------
# Read-back check and the export manifest
# ----------------------------------------------------------------------------------------------


def dynamics_round_trip(
    original: RobotModel, reread: RobotModel, *, samples: int = 8, seed: int = 0
) -> dict[str, Any]:
    """Compare mass matrix and gravity torques of the robot joints, read back from a file."""
    from piginot.robotics.rigid_body import KinematicTree

    names = [j.name for j in original.moving_joints]
    re_names = [j.name for j in reread.moving_joints]
    missing = sorted(set(names) - set(re_names))
    if missing:
        return {"ok": False, "reason": f"joints missing after read-back: {missing}"}
    if not names:
        return _mass_round_trip(original, reread)
    tree_a = KinematicTree(original)
    tree_b = KinematicTree(reread)
    lo, hi = original.joint_limits()
    lo = np.where(np.isfinite(lo), lo, -math.pi)
    hi = np.where(np.isfinite(hi), hi, math.pi)
    rng = np.random.default_rng(seed)
    idx = [re_names.index(n) for n in names]
    worst_m, worst_g = 0.0, 0.0
    for _ in range(samples):
        q = lo + (hi - lo) * rng.random(len(names))
        q_b = np.zeros(len(re_names))
        q_b[idx] = q
        m_a = (
            tree_a.mass_matrix(q).detach().cpu().numpy().reshape(len(names), len(names))
        )
        m_full = (
            tree_b.mass_matrix(q_b).detach().cpu().numpy().reshape(len(re_names), -1)
        )
        m_b = m_full[np.ix_(idx, idx)]
        g_a = tree_a.gravity_torques(q).detach().cpu().numpy().reshape(-1)
        g_b = tree_b.gravity_torques(q_b).detach().cpu().numpy().reshape(-1)[idx]
        worst_m = max(
            worst_m, float(np.max(np.abs(m_a - m_b)) / max(np.max(np.abs(m_a)), 1e-12))
        )
        worst_g = max(
            worst_g, float(np.max(np.abs(g_a - g_b)) / max(np.max(np.abs(g_a)), 1e-12))
        )
    return {
        "ok": True,
        "samples": samples,
        "mass_matrix_max_rel_diff": worst_m,
        "gravity_torque_max_rel_diff": worst_g,
    }


def _mass_round_trip(original: RobotModel, reread: RobotModel) -> dict[str, Any]:
    """For a model without joints: compare each link's mass, centre of mass and inertia."""
    worst = 0.0
    for link in original.links:
        if not link.inertial.is_massive:
            continue
        other = reread.link(link.name).inertial
        a = np.concatenate(
            [
                [link.inertial.mass_kg],
                link.inertial.com_m,
                np.ravel(link.inertial.inertia_kg_m2),
            ]
        )
        b = np.concatenate(
            [[other.mass_kg], other.com_m, np.ravel(other.inertia_kg_m2)]
        )
        scale = np.maximum(np.abs(a), 1e-12)
        worst = max(
            worst, float(np.max(np.abs(a - b) / np.where(np.abs(a) > 1e-9, scale, 1.0)))
        )
    return {"ok": True, "samples": 0, "mass_properties_max_rel_diff": worst}


def _sha_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def export_robot_files(
    model: RobotModel,
    output_dir: Path,
    *,
    formats: Sequence[str] = EXPORT_FORMATS,
    part_surface: PartSurface | None = None,
    damping_ratio: float = 0.05,
    extra_notes: Sequence[str] = (),
    flexible_body: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Write the requested formats into ``output_dir`` and return the export manifest.

    ``extra_notes`` are added to every format's notes (what the files leave out that the
    project knows, such as identified joint drives). ``flexible_body`` (from
    ``robotics.reduce_flexible_part``) is written beside them for multibody tools with flexible
    bodies; the formats themselves keep the part rigid.
    """
    from piginot.robotics.robot_import import parse_mjcf, parse_urdf

    unknown = sorted(set(formats) - set(EXPORT_FORMATS))
    if unknown or not formats:
        raise ValueError(f"formats must be chosen from {list(EXPORT_FORMATS)}")
    if not (0.0 <= damping_ratio <= 2.0):
        raise ValueError("damping_ratio must be between 0 and 2")
    output_dir.mkdir(parents=True, exist_ok=True)
    stem = model.name
    source_sha = model.model_sha256
    files: list[dict[str, Any]] = []
    notes: dict[str, list[str]] = {}
    checks: dict[str, Any] = {}
    mesh_files: dict[str, str] = {}
    part = next(iter(model.mounted_parts), None)
    if part_surface is not None and part is not None:
        stl = boundary_stl(
            np.asarray(part_surface.nodes_mm, dtype=np.float64) / 1000.0,
            part_surface.triangles,
            part.link,
        )
        mesh_dir = output_dir / "meshes"
        mesh_dir.mkdir(exist_ok=True)
        (mesh_dir / f"{part.link}.stl").write_bytes(stl)
        mesh_files["formamech_part"] = f"meshes/{part.link}.stl"
        files.append(
            {
                "format": "stl",
                "path": f"meshes/{part.link}.stl",
                "sha256": _sha_bytes(stl),
            }
        )
        link = model.link(part.link)
        geom = LinkGeometry(
            "mesh", Transform(), (1.0, 1.0, 1.0), mesh_file="formamech_part"
        )
        model = model.with_link(
            Link(link.name, link.inertial, (geom,)),
            next(j for j in model.joints if j.child == part.link),
            part=part,
        )
    springs: SpringSet | None = None
    if "urdf" in formats:
        data, n = write_urdf(model, mesh_files=mesh_files)
        (output_dir / f"{stem}.urdf").write_bytes(data)
        files.append(
            {"format": "urdf", "path": f"{stem}.urdf", "sha256": _sha_bytes(data)}
        )
        notes["urdf"] = n
        checks["urdf"] = dynamics_round_trip(model, parse_urdf(data))
    if "mjcf" in formats:
        data, n, springs = write_mjcf(
            model, mesh_files=mesh_files, damping_ratio=damping_ratio
        )
        (output_dir / f"{stem}.xml").write_bytes(data)
        files.append(
            {"format": "mjcf", "path": f"{stem}.xml", "sha256": _sha_bytes(data)}
        )
        notes["mjcf"] = n
        checks["mjcf"] = dynamics_round_trip(model, parse_mjcf(data))
    if "usd" in formats:
        data, n, summary = write_usda(
            model, part_surface=part_surface, damping_ratio=damping_ratio
        )
        (output_dir / f"{stem}.usda").write_bytes(data)
        files.append(
            {"format": "usd", "path": f"{stem}.usda", "sha256": _sha_bytes(data)}
        )
        notes["usd"] = n
        checks["usd"] = {"ok": True, "read_back": False, **summary}
    if part is not None and part_surface is None:
        missing = (
            f"{part.link}: the part's mesh was not given (or changed since it was mounted), "
            "so its shape is written as its bounding box; its mass properties are the ones "
            "recorded when it was mounted"
        )
        for fmt in formats:
            notes.setdefault(fmt, []).append(missing)
    for note in extra_notes:
        for fmt in formats:
            notes.setdefault(fmt, []).append(str(note))
    flexible_doc: dict[str, Any] | None = None
    if flexible_body is not None:
        from piginot.robotics.flexible_export import write_flexible_part

        if part is None:
            raise ValueError("a flexible body needs a part mounted on the robot")
        parent = next(j.parent for j in model.joints if j.child == part.link)
        flex_files, flexible_doc, flex_note = write_flexible_part(
            flexible_body,
            output_dir,
            stem=stem,
            part_link=part.link,
            parent_link=parent,
            damping_ratio=damping_ratio,
        )
        files.extend(flex_files)
        flexible_doc["note"] = flex_note
    compliance_doc: dict[str, Any] | None = None
    found = _compliant_part(model)
    if found is not None:
        if springs is None:
            springs = spring_set(
                found[1], model.link(found[0].link).inertial, damping_ratio
            )
        compliance_doc = {
            "part_link": found[0].link,
            "elastic_center_m": [float(v) for v in springs.center_m],
            "translation_stiffness_n_per_m": [float(v) for v in springs.slide_k],
            "rotation_stiffness_nm_per_rad": [float(v) for v in springs.hinge_k],
            "damping_ratio": float(damping_ratio),
            "highest_frequency_hz": springs.highest_frequency_hz,
            "mjcf_timestep_s": springs.timestep_s,
            "spring_model_error_rel": found[1].spring_model_error_rel,
            "stiffness_sha256": found[1].stiffness_sha256,
        }
    manifest: dict[str, Any] = {
        "schema": ROBOT_EXPORT_SCHEMA,
        "robot": model.name,
        "model_sha256": source_sha,
        "dof": model.dof,
        "total_mass_kg": model.total_mass_kg,
        "files": files,
        "checks": checks,
        "notes": notes,
        "mounted_parts": [p.document() for p in model.mounted_parts],
        "compliance": compliance_doc,
        "scope": (
            "The files carry the masses, inertias, limits and shapes of the FormaMech robot "
            "model, which come from the source file and the mounted part's mesh. A compliant "
            "part is a lumped six-spring model of its FEM interface stiffness: its whole mass "
            "moves on the springs. Numerical consistency of the files with the model is checked "
            "by reading URDF and MJCF back; nothing here is validated against the real robot."
        ),
    }
    if flexible_doc is not None:
        manifest["flexible_part"] = flexible_doc
    manifest["manifest_sha256"] = _sha_bytes(canonical_json_bytes(manifest))
    (output_dir / f"{stem}.export.json").write_bytes(canonical_json_bytes(manifest))
    return manifest


__all__ = (
    "EXPORT_FORMATS",
    "ROBOT_EXPORT_SCHEMA",
    "PartSurface",
    "SpringSet",
    "boundary_stl",
    "dynamics_round_trip",
    "export_robot_files",
    "quat_wxyz",
    "spring_set",
    "write_mjcf",
    "write_urdf",
    "write_usda",
)
