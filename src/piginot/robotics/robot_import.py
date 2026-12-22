"""Read a URDF or MJCF robot description into a :class:`~piginot.robotics.robot_model.RobotModel`.

Both readers keep what the kinematics and rigid-body dynamics need (the tree, joint origins, axes,
limits, damping, armature, masses and inertias) and the primitive shapes for drawing. What they do
not understand they refuse with a message, rather than import a robot that moves differently from
the file:

* floating, planar, ball and free joints (the dynamics here assume a fixed base). A floating or
  free joint on the root body can instead be pinned where the file puts it with
  ``fix_floating_base=True``, which imports a humanoid as if it were mounted on a stand;
* MJCF ``<include>`` and ``<frame>`` elements, and tendons or equality constraints that couple joints
  (reported as warnings when they only affect actuation).

URDF mimic joints are imported as independent joints with a warning, because the leader-follower
coupling is a constraint, not a joint. XML with a document type declaration is refused outright, so
an entity expansion in an uploaded file cannot blow up the parser.
"""

from __future__ import annotations

import hashlib
import math
import re
import xml.etree.ElementTree as ET
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Final

import numpy as np
from numpy.typing import NDArray

from piginot.robotics.robot_model import (
    IDENTITY,
    GeometryKind,
    Inertial,
    InertiaSource,
    Joint,
    JointKind,
    Link,
    LinkGeometry,
    RobotModel,
    RobotSource,
    Transform,
    axis_angle_matrix,
    quat_to_matrix,
    rpy_to_matrix,
    solid_inertia,
)

FloatArray = NDArray[np.float64]

MAX_ROBOT_FILE_BYTES: Final = 5_000_000
_DOCTYPE = re.compile(rb"<!\s*(DOCTYPE|ENTITY)", re.IGNORECASE)
_BUILTIN_DIR: Final = Path(__file__).resolve().parent / "data"
BUILTIN_ROBOTS: Final[Mapping[str, str]] = {
    "demo_arm_6dof": "demo_arm_6dof.urdf",
    "demo_biped_12dof": "demo_biped_12dof.urdf",
}


class RobotImportError(ValueError):
    """The file is not a robot description this reader can import faithfully."""


def _parse_xml(data: bytes) -> ET.Element:
    if len(data) > MAX_ROBOT_FILE_BYTES:
        raise RobotImportError(
            f"the robot file is {len(data)} bytes; the limit is {MAX_ROBOT_FILE_BYTES}"
        )
    if _DOCTYPE.search(data[:4096]) or _DOCTYPE.search(data):
        raise RobotImportError(
            "the file declares a DOCTYPE or ENTITY; robot files do not need one and it is "
            "refused so that entity expansion cannot be used against the parser"
        )
    try:
        return ET.fromstring(data)
    except ET.ParseError as exc:
        raise RobotImportError(f"not well-formed XML: {exc}") from exc


def _floats(
    text: str | None, count: int, label: str, default: tuple[float, ...] | None = None
) -> tuple[float, ...]:
    if text is None or not text.strip():
        if default is None:
            raise RobotImportError(f"{label} is missing")
        return default
    try:
        values = tuple(float(v) for v in text.split())
    except ValueError as exc:
        raise RobotImportError(f"{label} must be numbers, got {text!r}") from exc
    if len(values) != count:
        raise RobotImportError(f"{label} must have {count} numbers, got {len(values)}")
    if not all(math.isfinite(v) for v in values):
        raise RobotImportError(f"{label} must be finite")
    return values


def _unit(axis: tuple[float, ...], label: str) -> tuple[float, float, float]:
    a = np.asarray(axis, dtype=np.float64)
    norm = float(np.linalg.norm(a))
    if norm < 1.0e-12:
        raise RobotImportError(f"{label} is a zero vector")
    a = a / norm
    return (float(a[0]), float(a[1]), float(a[2]))


def _opt_float(el: ET.Element | None, key: str) -> float | None:
    if el is None or el.get(key) is None:
        return None
    try:
        value = float(str(el.get(key)))
    except ValueError as exc:
        raise RobotImportError(
            f"attribute {key}={el.get(key)!r} is not a number"
        ) from exc
    if not math.isfinite(value):
        raise RobotImportError(f"attribute {key} must be finite")
    return value


# ----------------------------------------------------------------------------------------------
# URDF
# ----------------------------------------------------------------------------------------------


def _urdf_origin(el: ET.Element | None) -> Transform:
    if el is None:
        return IDENTITY
    xyz = _floats(el.get("xyz"), 3, "origin xyz", (0.0, 0.0, 0.0))
    rpy = _floats(el.get("rpy"), 3, "origin rpy", (0.0, 0.0, 0.0))
    return Transform.from_arrays(rpy_to_matrix(rpy), np.asarray(xyz))


def _urdf_geometry(el: ET.Element) -> LinkGeometry | None:
    geom = el.find("geometry")
    if geom is None:
        return None
    origin = _urdf_origin(el.find("origin"))
    box = geom.find("box")
    if box is not None:
        return LinkGeometry("box", origin, _floats(box.get("size"), 3, "box size"))
    cyl = geom.find("cylinder")
    if cyl is not None:
        return LinkGeometry(
            "cylinder",
            origin,
            (float(cyl.get("radius", "0")), float(cyl.get("length", "0"))),
        )
    sph = geom.find("sphere")
    if sph is not None:
        return LinkGeometry("sphere", origin, (float(sph.get("radius", "0")),))
    cap = geom.find("capsule")
    if cap is not None:
        return LinkGeometry(
            "capsule",
            origin,
            (float(cap.get("radius", "0")), float(cap.get("length", "0"))),
        )
    mesh = geom.find("mesh")
    if mesh is not None:
        scale = _floats(mesh.get("scale"), 3, "mesh scale", (1.0, 1.0, 1.0))
        return LinkGeometry(
            "mesh", origin, scale, mesh_file=str(mesh.get("filename", ""))
        )
    return None


def _urdf_inertial(el: ET.Element | None, link: str) -> Inertial:
    if el is None:
        return Inertial()
    mass_el = el.find("mass")
    mass = _opt_float(mass_el, "value") or 0.0
    origin = _urdf_origin(el.find("origin"))
    ine = el.find("inertia")
    vals = {
        k: (_opt_float(ine, k) or 0.0)
        for k in ("ixx", "ixy", "ixz", "iyy", "iyz", "izz")
    }
    inertia = np.array(
        [
            [vals["ixx"], vals["ixy"], vals["ixz"]],
            [vals["ixy"], vals["iyy"], vals["iyz"]],
            [vals["ixz"], vals["iyz"], vals["izz"]],
        ],
        dtype=np.float64,
    )
    try:
        local = Inertial(
            mass, (0.0, 0.0, 0.0), _as_mat3(inertia), "explicit" if mass > 0 else "none"
        )
    except ValueError as exc:
        raise RobotImportError(f"link {link!r}: {exc}") from exc
    return local.transformed(origin)


Mat3Tuple = tuple[
    tuple[float, float, float], tuple[float, float, float], tuple[float, float, float]
]


def _as_mat3(m: FloatArray) -> Mat3Tuple:
    r = np.asarray(m, dtype=np.float64).reshape(3, 3)
    return (
        (float(r[0, 0]), float(r[0, 1]), float(r[0, 2])),
        (float(r[1, 0]), float(r[1, 1]), float(r[1, 2])),
        (float(r[2, 0]), float(r[2, 1]), float(r[2, 2])),
    )


_URDF_KINDS: Final[Mapping[str, JointKind]] = {
    "revolute": "revolute",
    "continuous": "continuous",
    "prismatic": "prismatic",
    "fixed": "fixed",
}


def parse_urdf(
    data: bytes, *, source_path: str = "", fix_floating_base: bool = False
) -> RobotModel:
    """Read a URDF document (bytes) into a robot model.

    With ``fix_floating_base``, a ``floating`` joint on the root link becomes a fixed joint at
    its origin (the robot is pinned where the file puts it), with a warning.
    """
    root = _parse_xml(data)
    if root.tag != "robot":
        raise RobotImportError(f"a URDF file starts with <robot>, not <{root.tag}>")
    name = str(root.get("name") or "robot")
    warnings: list[str] = []
    links: list[Link] = []
    for el in root.findall("link"):
        lname = el.get("name")
        if not lname:
            raise RobotImportError("a <link> has no name")
        geometry = tuple(
            g
            for g in (_urdf_geometry(v) for v in el.findall("visual"))
            if g is not None
        )
        collision = tuple(
            g
            for g in (_urdf_geometry(v) for v in el.findall("collision"))
            if g is not None
        )
        if not geometry:
            geometry = collision
        links.append(
            Link(
                lname,
                _urdf_inertial(el.find("inertial"), lname),
                geometry,
                collision,
            )
        )
    joints: list[Joint] = []
    pinned: list[str] = []
    for el in root.findall("joint"):
        jname = el.get("name") or ""
        jtype = el.get("type") or ""
        if jtype == "floating" and fix_floating_base:
            pinned.append(jname)
            jtype = "fixed"
        if jtype not in _URDF_KINDS:
            hint = (
                " Import with fix_floating_base to pin the robot at the joint's origin, as if "
                "on a stand."
                if jtype == "floating"
                else ""
            )
            raise RobotImportError(
                f"joint {jname!r} is of type {jtype!r}; only revolute, continuous, prismatic "
                "and fixed joints are supported (the base is fixed, so floating and planar "
                "joints are refused)." + hint
            )
        parent = el.find("parent")
        child = el.find("child")
        if parent is None or child is None:
            raise RobotImportError(f"joint {jname!r} needs <parent> and <child>")
        axis = (1.0, 0.0, 0.0)
        axis_el = el.find("axis")
        # A fixed joint does not move, so its axis is never used: some published models (Unitree
        # H1) give fixed joints a zero axis, which must not stop the import.
        if axis_el is not None and jtype != "fixed":
            axis = _unit(
                _floats(axis_el.get("xyz"), 3, f"joint {jname!r} axis"),
                f"joint {jname!r} axis",
            )
        limit = el.find("limit")
        dyn = el.find("dynamics")
        kind = _URDF_KINDS[jtype]
        lower = upper = None
        if kind in ("revolute", "prismatic"):
            if limit is None:
                raise RobotImportError(
                    f"{kind} joint {jname!r} needs a <limit> element"
                )
            lower = _opt_float(limit, "lower") or 0.0
            upper = _opt_float(limit, "upper") or 0.0
        effort = _opt_float(limit, "effort")
        velocity = _opt_float(limit, "velocity")
        mimic = el.find("mimic")
        mimic_of = ""
        if mimic is not None:
            mimic_of = str(mimic.get("joint", ""))
            warnings.append(
                f"joint {jname!r} mimics {mimic_of!r}; it is imported as an independent joint, "
                "so command it yourself to follow its leader"
            )
        try:
            joints.append(
                Joint(
                    name=jname,
                    kind=kind,
                    parent=str(parent.get("link", "")),
                    child=str(child.get("link", "")),
                    origin=_urdf_origin(el.find("origin")),
                    axis=axis if kind != "fixed" else (0.0, 0.0, 1.0),
                    lower=lower,
                    upper=upper,
                    effort_limit=effort if effort else None,
                    velocity_limit=velocity if velocity else None,
                    damping=_opt_float(dyn, "damping") or 0.0,
                    friction=_opt_float(dyn, "friction") or 0.0,
                    mimic_of=mimic_of,
                )
            )
        except ValueError as exc:
            raise RobotImportError(str(exc)) from exc
    if root.find("transmission") is not None:
        warnings.append(
            "<transmission> elements are ignored (gear ratios are not applied)"
        )
    children = {j.child for j in joints}
    roots = [lk.name for lk in links if lk.name not in children]
    if len(roots) != 1:
        raise RobotImportError(
            f"a robot needs exactly one root link; this file has {len(roots)}: {roots[:5]}"
        )
    base = roots[0]
    if pinned:
        parent_of = {j.name: j.parent for j in joints}
        inner = [n for n in pinned if parent_of[n] != base]
        if inner:
            raise RobotImportError(
                f"floating joint {inner[0]!r} is not on the root link; only the base of the "
                "robot can be pinned"
            )
        warnings.append(
            f"floating joint {pinned[0]!r} is pinned at its origin (fix_floating_base): the "
            "robot is held there as if mounted on a stand, so it cannot fall or walk"
        )
    sha = hashlib.sha256(data).hexdigest()
    try:
        return RobotModel(
            name=name,
            base_link=base,
            links=tuple(links),
            joints=tuple(joints),
            source=RobotSource("urdf", source_path, sha),
            warnings=tuple(warnings),
        )
    except ValueError as exc:
        raise RobotImportError(str(exc)) from exc


# ----------------------------------------------------------------------------------------------
# MJCF
# ----------------------------------------------------------------------------------------------


@dataclass
class _MjcfCompiler:
    degrees: bool = True
    eulerseq: str = "xyz"
    inertia_from_geom: str = "auto"  # auto | true | false
    autolimits: bool = True


@dataclass
class _MjcfDefaults:
    classes: dict[str, dict[str, dict[str, str]]] = field(default_factory=dict)

    def attrs(self, cls: str, tag: str, el: ET.Element) -> dict[str, str]:
        merged = dict(self.classes.get(cls, {}).get(tag, {}))
        merged.update({k: v for k, v in el.attrib.items()})
        return merged


def _mjcf_mesh_assets(
    root: ET.Element, compiler: ET.Element | None, defaults: _MjcfDefaults
) -> dict[str, tuple[str, tuple[float, ...]]]:
    """Mesh asset name -> (file path relative to the MJCF file, scale)."""
    folder = ""
    if compiler is not None:
        folder = compiler.get("meshdir") or compiler.get("assetdir") or ""
    out: dict[str, tuple[str, tuple[float, ...]]] = {}
    for el in root.findall("asset/mesh"):
        attrs = defaults.attrs(el.get("class", "main"), "mesh", el)
        file = attrs.get("file", "")
        if not file:
            continue
        name = (
            attrs.get("name")
            or file.replace("\\", "/").rsplit("/", 1)[-1].rsplit(".", 1)[0]
        )
        path = f"{folder.rstrip('/')}/{file}" if folder else file
        scale = _floats(attrs.get("scale"), 3, "mesh scale", (1.0, 1.0, 1.0))
        out[name] = (path, scale)
    return out


def _mj_collides(attrs: Mapping[str, str]) -> bool:
    """MuJoCo collides a geom when its contype or conaffinity is non-zero (both default 1)."""
    try:
        return (
            int(attrs.get("contype", "1")) != 0
            or int(attrs.get("conaffinity", "1")) != 0
        )
    except ValueError:
        return True


def _read_defaults(root: ET.Element) -> _MjcfDefaults:
    defaults = _MjcfDefaults()

    def walk(el: ET.Element, cls: str, inherited: dict[str, dict[str, str]]) -> None:
        own: dict[str, dict[str, str]] = {k: dict(v) for k, v in inherited.items()}
        for child in el:
            if child.tag == "default":
                continue
            own.setdefault(child.tag, {}).update(child.attrib)
        defaults.classes[cls] = own
        for child in el:
            if child.tag == "default":
                name = child.get("class")
                if not name:
                    raise RobotImportError("a nested MJCF <default> needs a class name")
                walk(child, name, own)

    top = root.find("default")
    if top is not None:
        walk(top, top.get("class", "main"), {})
    defaults.classes.setdefault("main", {})
    return defaults


def _mj_rotation(
    attrs: Mapping[str, str], comp: _MjcfCompiler, label: str
) -> FloatArray:
    if "quat" in attrs:
        return quat_to_matrix(_floats(attrs["quat"], 4, f"{label} quat"))
    if "axisangle" in attrs:
        v = _floats(attrs["axisangle"], 4, f"{label} axisangle")
        ang = math.radians(v[3]) if comp.degrees else v[3]
        return axis_angle_matrix(v[:3], ang)
    if "euler" in attrs:
        v = _floats(attrs["euler"], 3, f"{label} euler")
        angles = [math.radians(a) if comp.degrees else a for a in v]
        seq = comp.eulerseq
        if len(seq) != 3:
            raise RobotImportError(f"compiler eulerseq {seq!r} must have three letters")
        r = np.eye(3)
        for letter, ang in zip(seq, angles, strict=True):
            axis = {"x": (1.0, 0.0, 0.0), "y": (0.0, 1.0, 0.0), "z": (0.0, 0.0, 1.0)}[
                letter.lower()
            ]
            step = axis_angle_matrix(axis, ang)
            # Lower case: axes move with the frame (post-multiply); upper case: fixed axes.
            r = r @ step if letter.islower() else step @ r
        return np.asarray(r, dtype=np.float64)
    if "xyaxes" in attrs:
        v = _floats(attrs["xyaxes"], 6, f"{label} xyaxes")
        x = np.asarray(v[:3]) / max(1e-12, float(np.linalg.norm(v[:3])))
        y = np.asarray(v[3:])
        y = y - x * float(x @ y)
        y = y / max(1e-12, float(np.linalg.norm(y)))
        return np.stack([x, y, np.cross(x, y)], axis=1)
    if "zaxis" in attrs:
        zraw = np.asarray(_floats(attrs["zaxis"], 3, f"{label} zaxis"))
        z = zraw / max(1e-12, float(np.linalg.norm(zraw)))
        ref = np.array([0.0, 0.0, 1.0])
        turn = np.cross(ref, z)
        s = float(np.linalg.norm(turn))
        if s < 1e-12:
            return (
                np.eye(3) if z[2] > 0 else axis_angle_matrix((1.0, 0.0, 0.0), math.pi)
            )
        return axis_angle_matrix(
            [float(c) for c in turn], math.atan2(s, float(ref @ z))
        )
    return np.eye(3)


def _mj_pose(attrs: Mapping[str, str], comp: _MjcfCompiler, label: str) -> Transform:
    pos = _floats(attrs.get("pos"), 3, f"{label} pos", (0.0, 0.0, 0.0))
    return Transform.from_arrays(_mj_rotation(attrs, comp, label), np.asarray(pos))


_MJ_GEOM_KINDS: Final[Mapping[str, GeometryKind]] = {
    "box": "box",
    "sphere": "sphere",
    "cylinder": "cylinder",
    "capsule": "capsule",
    "ellipsoid": "ellipsoid",
    "mesh": "mesh",
}


def _mj_geom(
    attrs: Mapping[str, str], comp: _MjcfCompiler
) -> tuple[LinkGeometry | None, str]:
    gtype = attrs.get("type", "sphere")
    if gtype not in _MJ_GEOM_KINDS:
        return None, gtype  # plane, hfield, sdf: not part of a robot link's shape
    kind = _MJ_GEOM_KINDS[gtype]
    size = (
        [float(v) for v in attrs.get("size", "").split()] if attrs.get("size") else []
    )
    if "fromto" in attrs and kind in ("capsule", "cylinder", "box", "ellipsoid"):
        ft = np.asarray(_floats(attrs["fromto"], 6, "geom fromto"))
        a, b = ft[:3], ft[3:]
        length = float(np.linalg.norm(b - a))
        if length < 1.0e-12:
            raise RobotImportError("geom fromto has zero length")
        z = (b - a) / length
        rot = _mj_rotation({"zaxis": " ".join(str(v) for v in z)}, comp, "geom")
        origin = Transform.from_arrays(rot, 0.5 * (a + b))
        r = size[0] if size else 0.0
        if kind in ("capsule", "cylinder"):
            return LinkGeometry(kind, origin, (r, length)), gtype
        # MuJoCo uses the first size for both cross-section half-sizes of a fromto box or
        # ellipsoid (checked against MuJoCo's own body masses in the tests).
        half = [r, r]
        if kind == "box":
            return LinkGeometry(
                "box", origin, (2 * half[0], 2 * half[1], length)
            ), gtype
        return LinkGeometry(
            "ellipsoid", origin, (half[0], half[1], 0.5 * length)
        ), gtype
    origin = _mj_pose(attrs, comp, "geom")
    if kind == "box":
        if len(size) < 3:
            raise RobotImportError("box geom needs three half-sizes")
        return LinkGeometry("box", origin, tuple(2.0 * v for v in size[:3])), gtype
    if kind == "sphere":
        return LinkGeometry("sphere", origin, (size[0] if size else 0.0,)), gtype
    if kind in ("cylinder", "capsule"):
        if len(size) < 2:
            raise RobotImportError(f"{kind} geom needs a radius and a half-length")
        return LinkGeometry(kind, origin, (size[0], 2.0 * size[1])), gtype
    if kind == "ellipsoid":
        return LinkGeometry("ellipsoid", origin, tuple(size[:3])), gtype
    return LinkGeometry("mesh", origin, (), mesh_file=attrs.get("mesh", "")), gtype


@dataclass
class _MjBody:
    name: str
    pose: Transform  # relative to the parent body's frame
    joints: list[dict[str, str]]
    inertial: Inertial
    geoms: list[tuple[LinkGeometry, dict[str, str]]]
    children: list[_MjBody]
    inertia_missing_reason: str = ""


def _mj_inertial(
    el: ET.Element | None, comp: _MjcfCompiler, label: str
) -> Inertial | None:
    if el is None:
        return None
    mass = _opt_float(el, "mass")
    if mass is None:
        raise RobotImportError(f"{label}: <inertial> needs a mass")
    pose = _mj_pose(el.attrib, comp, f"{label} inertial")
    if el.get("diaginertia"):
        d = _floats(el.get("diaginertia"), 3, f"{label} diaginertia")
        inertia = np.diag(d)
    elif el.get("fullinertia"):
        f = _floats(el.get("fullinertia"), 6, f"{label} fullinertia")
        inertia = np.array(
            [[f[0], f[3], f[4]], [f[3], f[1], f[5]], [f[4], f[5], f[2]]],
            dtype=np.float64,
        )
    else:
        raise RobotImportError(f"{label}: <inertial> needs diaginertia or fullinertia")
    try:
        local = Inertial(mass, (0.0, 0.0, 0.0), _as_mat3(inertia), "explicit")
    except ValueError as exc:
        raise RobotImportError(f"{label}: {exc}") from exc
    return local.transformed(pose)


def _geom_inertial(
    geoms: list[tuple[LinkGeometry, dict[str, str]]],
) -> tuple[Inertial, str]:
    total = Inertial()
    for geom, attrs in geoms:
        if geom.kind == "mesh":
            return Inertial(), "a mesh geom has no inertia without its mesh file"
        mass_attr = attrs.get("mass")
        density = float(attrs.get("density", "1000"))
        m, inertia = solid_inertia(
            geom.kind,
            geom.size_m,
            density_kg_m3=density,
            mass_kg=None if mass_attr is None else float(mass_attr),
        )
        if m <= 0.0:
            continue
        part = Inertial(m, (0.0, 0.0, 0.0), _as_mat3(inertia), "geoms").transformed(
            geom.origin
        )
        total = total.combined(part)
    return total, ""


def parse_mjcf(
    data: bytes, *, source_path: str = "", fix_floating_base: bool = False
) -> RobotModel:
    """Read an MJCF (MuJoCo XML) document into a robot model.

    With ``fix_floating_base``, a free joint on a body directly under ``<worldbody>`` is dropped,
    so that body stays at the pose the file gives it, with a warning.

    Supported: nested ``<body>`` trees under ``<worldbody>``, hinge and slide joints (several per body
    become a chain), ``<inertial>`` or inertia from primitive geoms, ``<default>`` classes with
    ``childclass``, the compiler's ``angle``, ``eulerseq``, ``autolimits`` and ``inertiafromgeom``, and
    effort limits from ``actuatorfrcrange`` or a ``<motor>``/``<general>`` actuator on the joint.
    """
    root = _parse_xml(data)
    if root.tag != "mujoco":
        raise RobotImportError(f"an MJCF file starts with <mujoco>, not <{root.tag}>")
    for bad in ("include",):
        if root.find(f".//{bad}") is not None:
            raise RobotImportError(
                "the file uses <include>; merge the included files into one MJCF file first"
            )
    if root.find(".//frame") is not None:
        raise RobotImportError(
            "<frame> elements are not supported; flatten them into bodies"
        )
    comp = _MjcfCompiler()
    c_el = root.find("compiler")
    if c_el is not None:
        comp.degrees = c_el.get("angle", "degree") != "radian"
        comp.eulerseq = c_el.get("eulerseq", "xyz")
        comp.inertia_from_geom = c_el.get("inertiafromgeom", "auto")
        comp.autolimits = c_el.get("autolimits", "true") != "false"
    defaults = _read_defaults(root)
    mesh_assets = _mjcf_mesh_assets(root, c_el, defaults)
    world = root.find("worldbody")
    if world is None:
        raise RobotImportError("the MJCF file has no <worldbody>")
    warnings: list[str] = []
    if root.find("tendon") is not None:
        warnings.append(
            "<tendon> elements are ignored (no tendon forces in the dynamics)"
        )
    if root.find("equality") is not None:
        warnings.append(
            "<equality> constraints are ignored; joints they couple move independently here"
        )

    pinned: list[str] = []

    def read_body(el: ET.Element, inherited_class: str, top: bool) -> _MjBody:
        cls_child = el.get("childclass", inherited_class)
        bname = el.get("name") or ""
        if not bname:
            raise RobotImportError("every MJCF <body> of the robot needs a name")
        body_attrs = dict(el.attrib)
        pose = _mj_pose(body_attrs, comp, f"body {bname!r}")
        joints: list[dict[str, str]] = []
        for j in el:
            is_free = j.tag == "freejoint" or (
                j.tag == "joint"
                and defaults.attrs(j.get("class", cls_child), "joint", j).get("type")
                == "free"
            )
            if is_free:
                if fix_floating_base and top:
                    pinned.append(bname)
                    continue
                raise RobotImportError(
                    f"body {bname!r} has a free joint; floating-base robots are not supported "
                    "(the dynamics assume a fixed base). Import with fix_floating_base to pin "
                    "the robot where the file puts it, as if on a stand."
                    if top
                    else f"body {bname!r} has a free joint inside the robot; only the base "
                    "can be pinned"
                )
            if j.tag != "joint":
                continue
            attrs = defaults.attrs(j.get("class", cls_child), "joint", j)
            jtype = attrs.get("type", "hinge")
            if jtype not in ("hinge", "slide"):
                raise RobotImportError(
                    f"joint {attrs.get('name', '?')!r} in body {bname!r} is a {jtype} joint; "
                    "only hinge and slide joints are supported"
                )
            if not attrs.get("name"):
                attrs["name"] = f"{bname}_joint{len(joints)}"
            joints.append(attrs)
        geoms: list[tuple[LinkGeometry, dict[str, str]]] = []
        for g in el.findall("geom"):
            attrs = defaults.attrs(g.get("class", cls_child), "geom", g)
            geom, _ = _mj_geom(attrs, comp)
            if geom is not None:
                geoms.append((geom, attrs))
        explicit = _mj_inertial(el.find("inertial"), comp, f"body {bname!r}")
        reason = ""
        if explicit is not None and comp.inertia_from_geom != "true":
            inertial = explicit
        elif comp.inertia_from_geom == "false":
            inertial = Inertial()
            reason = "no <inertial> and inertiafromgeom is false"
        else:
            inertial, reason = _geom_inertial(geoms)
        children = [read_body(c, cls_child, False) for c in el.findall("body")]
        return _MjBody(bname, pose, joints, inertial, geoms, children, reason)

    top_bodies = [read_body(b, "main", True) for b in world.findall("body")]
    if pinned:
        warnings.append(
            f"the free joint of {pinned[0]!r} is pinned at the body's pose (fix_floating_base): "
            "the robot is held there as if mounted on a stand, so it cannot fall or walk"
        )
    if not top_bodies:
        raise RobotImportError("the MJCF <worldbody> has no <body>")
    if len(top_bodies) > 1:
        warnings.append(
            "the worldbody holds several bodies; they are all fixed to one world link"
        )
    effort = _mjcf_actuator_efforts(root, defaults)
    links: list[Link] = [Link("world")]
    joints_out: list[Joint] = []
    missing: list[str] = []

    def emit(body: _MjBody, parent_link: str, parent_anchor: FloatArray) -> None:
        # The parent's link frame sits at its last joint's anchor; express this body there.
        pose = Transform.from_arrays(body.pose.r, body.pose.p - parent_anchor)
        if body.inertia_missing_reason:
            missing.append(f"{body.name} ({body.inertia_missing_reason})")
        anchors = [
            np.asarray(_floats(j.get("pos"), 3, "joint pos", (0.0, 0.0, 0.0)))
            for j in body.joints
        ]
        last_anchor = anchors[-1] if anchors else np.zeros(3)
        shift = Transform.from_arrays(np.eye(3), -last_anchor)
        geometry = tuple(
            LinkGeometry(g.kind, shift.compose(g.origin), g.size_m, g.mesh_file)
            for g, _ in body.geoms
        )
        collision = tuple(
            LinkGeometry(
                g.kind,
                shift.compose(g.origin),
                mesh_assets.get(g.mesh_file, ("", ()))[1]
                if g.kind == "mesh"
                else g.size_m,
                mesh_assets.get(g.mesh_file, (g.mesh_file, ()))[0]
                if g.kind == "mesh"
                else "",
            )
            for g, attrs in body.geoms
            if _mj_collides(attrs)
        )
        inertial = body.inertial.transformed(shift)
        if not body.joints:
            links.append(Link(body.name, inertial, geometry, collision))
            joints_out.append(
                Joint(f"{body.name}_fixed", "fixed", parent_link, body.name, pose)
            )
        else:
            prev_link = parent_link
            prev_anchor: FloatArray = np.zeros(3)
            for k, attrs in enumerate(body.joints):
                is_last = k == len(body.joints) - 1
                link_name = body.name if is_last else f"{body.name}__{attrs['name']}"
                if k == 0:
                    origin = pose.compose(Transform.from_arrays(np.eye(3), anchors[0]))
                else:
                    origin = Transform.from_arrays(np.eye(3), anchors[k] - prev_anchor)
                joints_out.append(
                    _mj_joint(attrs, prev_link, link_name, origin, comp, effort)
                )
                links.append(
                    Link(link_name, inertial, geometry, collision)
                    if is_last
                    else Link(link_name)
                )
                prev_link, prev_anchor = link_name, anchors[k]
        for child in body.children:
            emit(child, body.name, last_anchor)

    for body in top_bodies:
        emit(body, "world", np.zeros(3))
    if missing:
        warnings.append(
            "no inertia for: "
            + "; ".join(missing[:6])
            + ("..." if len(missing) > 6 else "")
            + ". Kinematics work; dynamics refuse until these links have mass"
        )
    sha = hashlib.sha256(data).hexdigest()
    try:
        return RobotModel(
            name=str(root.get("model") or "robot"),
            base_link="world",
            links=tuple(links),
            joints=tuple(joints_out),
            source=RobotSource("mjcf", source_path, sha),
            warnings=tuple(warnings),
        )
    except ValueError as exc:
        raise RobotImportError(str(exc)) from exc


def _mjcf_actuator_efforts(
    root: ET.Element, defaults: _MjcfDefaults
) -> dict[str, float]:
    out: dict[str, float] = {}
    act = root.find("actuator")
    if act is None:
        return out
    for el in act:
        attrs = defaults.attrs(el.get("class", "main"), el.tag, el)
        joint = attrs.get("joint")
        if not joint:
            continue
        limit: float | None = None
        if attrs.get("forcerange") and attrs.get("forcelimited", "auto") != "false":
            lo, hi = _floats(attrs["forcerange"], 2, "actuator forcerange")
            limit = max(abs(lo), abs(hi))
        elif el.tag == "motor" and attrs.get("ctrlrange"):
            lo, hi = _floats(attrs["ctrlrange"], 2, "actuator ctrlrange")
            gear = float(attrs.get("gear", "1").split()[0])
            limit = max(abs(lo), abs(hi)) * abs(gear)
        if limit:
            out[joint] = limit
    return out


def _mj_joint(
    attrs: Mapping[str, str],
    parent: str,
    child: str,
    origin: Transform,
    comp: _MjcfCompiler,
    efforts: Mapping[str, float],
) -> Joint:
    name = attrs["name"]
    jtype = attrs.get("type", "hinge")
    axis = _unit(
        _floats(attrs.get("axis"), 3, f"joint {name!r} axis", (0.0, 0.0, 1.0)),
        f"joint {name!r} axis",
    )
    limited = attrs.get("limited", "auto")
    has_range = bool(attrs.get("range"))
    is_limited = limited == "true" or (
        limited == "auto" and comp.autolimits and has_range
    )
    lower = upper = None
    if is_limited:
        lo, hi = _floats(attrs.get("range"), 2, f"joint {name!r} range")
        if jtype == "hinge" and comp.degrees:
            lo, hi = math.radians(lo), math.radians(hi)
        lower, upper = lo, hi
    kind: JointKind = (
        "prismatic"
        if jtype == "slide"
        else ("revolute" if is_limited else "continuous")
    )
    effort = efforts.get(name)
    if (
        attrs.get("actuatorfrcrange")
        and attrs.get("actuatorfrclimited", "auto") != "false"
    ):
        lo, hi = _floats(
            attrs["actuatorfrcrange"], 2, f"joint {name!r} actuatorfrcrange"
        )
        effort = max(abs(lo), abs(hi)) or effort
    try:
        return Joint(
            name=name,
            kind=kind,
            parent=parent,
            child=child,
            origin=origin,
            axis=axis,
            lower=lower,
            upper=upper,
            effort_limit=effort if effort else None,
            damping=float(attrs.get("damping", "0")),
            friction=float(attrs.get("frictionloss", "0")),
            armature=float(attrs.get("armature", "0")),
        )
    except ValueError as exc:
        raise RobotImportError(str(exc)) from exc


# ----------------------------------------------------------------------------------------------
# Entry points
# ----------------------------------------------------------------------------------------------


def parse_robot(
    data: bytes, *, source_path: str = "", fix_floating_base: bool = False
) -> RobotModel:
    """Read URDF or MJCF, chosen by the root element."""
    root = _parse_xml(data)
    if root.tag == "robot":
        return parse_urdf(
            data, source_path=source_path, fix_floating_base=fix_floating_base
        )
    if root.tag == "mujoco":
        return parse_mjcf(
            data, source_path=source_path, fix_floating_base=fix_floating_base
        )
    if root.tag == "sdf":
        raise RobotImportError(
            "SDFormat files are not supported; export the model as URDF or MJCF"
        )
    raise RobotImportError(
        f"not a robot description: the root element is <{root.tag}>, expected <robot> (URDF) "
        "or <mujoco> (MJCF)"
    )


def load_robot_file(
    path: Path,
    *,
    source_path: str = "",
    fix_floating_base: bool = False,
    mesh_root: Path | None = None,
) -> RobotModel:
    """Read a URDF or MJCF file from disk.

    Collision meshes the file names are read from next to it, never from outside
    ``mesh_root`` (default: the robot file's folder), and each becomes the capsule that holds it.
    """
    from piginot.robotics.collision import attach_mesh_capsules

    if path.stat().st_size > MAX_ROBOT_FILE_BYTES:
        raise RobotImportError(
            f"the robot file is {path.stat().st_size} bytes; the limit is "
            f"{MAX_ROBOT_FILE_BYTES}"
        )
    model = parse_robot(
        path.read_bytes(),
        source_path=source_path or path.name,
        fix_floating_base=fix_floating_base,
    )
    if any(g.kind == "mesh" for lk in model.links for g in lk.collision):
        model, _ = attach_mesh_capsules(
            model, path.resolve().parent, mesh_root or path.resolve().parent
        )
    return model


def robot_mesh_files(
    path: Path, mesh_root: Path, *, fix_floating_base: bool = False
) -> list[Path]:
    """The mesh files a robot file names for its shapes that are there, inside ``mesh_root``."""
    from piginot.robotics.collision import find_mesh

    if path.stat().st_size > MAX_ROBOT_FILE_BYTES:
        return []
    model = parse_robot(
        path.read_bytes(), source_path=path.name, fix_floating_base=fix_floating_base
    )
    names = {
        g.mesh_file
        for lk in model.links
        for g in (*lk.geometry, *lk.collision)
        if g.kind == "mesh"
    }
    found = (find_mesh(n, path.resolve().parent, mesh_root) for n in sorted(names))
    return list(dict.fromkeys(f for f in found if f is not None))


def builtin_robot_path(name: str) -> Path:
    """The file of a robot that ships with FormaMech (see :data:`BUILTIN_ROBOTS`)."""
    if name not in BUILTIN_ROBOTS:
        raise RobotImportError(
            f"unknown built-in robot {name!r}; choose from {sorted(BUILTIN_ROBOTS)}"
        )
    return _BUILTIN_DIR / BUILTIN_ROBOTS[name]


def load_builtin_robot(name: str) -> RobotModel:
    """One of the robots that ship with FormaMech (see :data:`BUILTIN_ROBOTS`)."""
    raw = builtin_robot_path(name).read_bytes()
    return parse_robot(raw, source_path=f"builtin:{name}")


def inertia_source_counts(model: RobotModel) -> dict[InertiaSource, int]:
    counts: dict[InertiaSource, int] = {"explicit": 0, "geoms": 0, "part": 0, "none": 0}
    for link in model.links:
        counts[link.inertial.source] += 1
    return counts


def summary_document(model: RobotModel) -> dict[str, Any]:
    """What a person checks after an import: the tree, limits, masses and what is missing."""
    moving = model.moving_joints

    def shown(j: Joint, v: float | None) -> float | None:
        if v is None:
            return None
        return v * 1000.0 if j.kind == "prismatic" else math.degrees(v)

    return {
        "name": model.name,
        "format": model.source.format,
        "base_link": model.base_link,
        "tool_link": model.default_tool_link(),
        "n_links": len(model.links),
        "n_joints": len(model.joints),
        "dof": model.dof,
        "total_mass_kg": model.total_mass_kg,
        "inertia_sources": inertia_source_counts(model),
        "joints": [
            {
                "name": j.name,
                "kind": j.kind,
                "parent": j.parent,
                "child": j.child,
                "lower": shown(j, j.lower),
                "upper": shown(j, j.upper),
                "unit": "mm" if j.kind == "prismatic" else "deg",
                "effort_limit": j.effort_limit,
                "effort_unit": "N" if j.kind == "prismatic" else "N m",
                "velocity_limit": j.velocity_limit,
                "damping": j.damping,
            }
            for j in moving
        ],
        "warnings": list(model.warnings),
    }


__all__ = (
    "BUILTIN_ROBOTS",
    "MAX_ROBOT_FILE_BYTES",
    "RobotImportError",
    "inertia_source_counts",
    "builtin_robot_path",
    "load_builtin_robot",
    "load_robot_file",
    "parse_mjcf",
    "parse_robot",
    "parse_urdf",
    "robot_mesh_files",
    "summary_document",
)
