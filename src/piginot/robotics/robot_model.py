"""A robot as FormaMech holds it: links, joints and mass properties in one checked tree.

URDF and MJCF files are read into this model by :mod:`piginot.robotics.robot_import`, and the
kinematics and dynamics in :mod:`piginot.robotics.rigid_body` run on it. The model is the
project's own record of the robot, written to ``robots/<name>.robot.json`` with a hash, so a pose
check, a controller run or a mounted part can say which robot it used.

Conventions, the same as URDF:

* SI units inside the model: metres, kilograms, radians, newtons and newton-metres. Results that
  meet the rest of FormaMech (CLIK targets, obstacles, part offsets) are converted to millimetres at
  the boundary and say so in their key names.
* A joint carries a fixed ``origin`` transform from the parent link frame to the joint frame, and
  the child link frame *is* the joint frame. The joint moves the child about (revolute,
  continuous) or along (prismatic) ``axis``, given in the joint frame.
* The base link is fixed to the world. Floating-base robots are refused at import, because the
  dynamics here assume a fixed base, unless the import pins the floating joint where the file
  puts it (a humanoid on a stand). :meth:`RobotModel.with_locked_joints` holds further joints
  still for one run.

Each link's inertia records where it came from (``explicit`` in the file, computed from primitive
``geoms``, from a FormaMech ``part`` mesh, or ``none``), so a dynamics result can refuse a robot whose
moving links have no mass instead of returning numbers from a singular mass matrix.
"""

from __future__ import annotations

import hashlib
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from typing import Any, Final, Literal, cast, get_args

import numpy as np
from numpy.typing import NDArray

from piginot.contracts.canonical import canonical_json_bytes

FloatArray = NDArray[np.float64]

ROBOT_MODEL_SCHEMA: Final = "formamech.robot-model-v1"
JointKind = Literal["revolute", "continuous", "prismatic", "fixed"]
InertiaSource = Literal["explicit", "geoms", "part", "none"]
GeometryKind = Literal["box", "cylinder", "sphere", "capsule", "ellipsoid", "mesh"]
MOVING_KINDS: Final = ("revolute", "continuous", "prismatic")
_ID3: Final = ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0))

Vec3 = tuple[float, float, float]
Mat3 = tuple[Vec3, Vec3, Vec3]


def _vec3(values: Sequence[float] | FloatArray, label: str) -> Vec3:
    arr = np.asarray(values, dtype=np.float64).reshape(-1)
    if arr.size != 3 or not np.all(np.isfinite(arr)):
        raise ValueError(f"{label} must be three finite numbers")
    return (float(arr[0]), float(arr[1]), float(arr[2]))


def _checked(value: object, allowed: Any, label: str) -> str:
    """``value`` checked against a ``Literal`` type, for documents read back from disk."""
    text = str(value)
    if text not in get_args(allowed):
        raise ValueError(f"{label} {text!r} is not one of {list(get_args(allowed))}")
    return text


def _mat3(values: Sequence[Sequence[float]] | FloatArray, label: str) -> Mat3:
    arr = np.asarray(values, dtype=np.float64)
    if arr.shape != (3, 3) or not np.all(np.isfinite(arr)):
        raise ValueError(f"{label} must be a finite 3x3 matrix")
    return (
        (float(arr[0, 0]), float(arr[0, 1]), float(arr[0, 2])),
        (float(arr[1, 0]), float(arr[1, 1]), float(arr[1, 2])),
        (float(arr[2, 0]), float(arr[2, 1]), float(arr[2, 2])),
    )


def rotation_is_proper(rotation: FloatArray, tol: float = 1.0e-6) -> bool:
    """True when ``rotation`` is orthonormal with determinant +1."""
    r = np.asarray(rotation, dtype=np.float64)
    return bool(
        np.allclose(r @ r.T, np.eye(3), atol=tol)
        and abs(float(np.linalg.det(r)) - 1.0) < tol
    )


def rpy_to_matrix(rpy: Sequence[float]) -> FloatArray:
    """URDF roll-pitch-yaw (fixed axes x, then y, then z) to a rotation matrix."""
    r, p, y = (float(v) for v in rpy)
    cr, sr = math.cos(r), math.sin(r)
    cp, sp = math.cos(p), math.sin(p)
    cy, sy = math.cos(y), math.sin(y)
    return np.array(
        [
            [cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
            [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
            [-sp, cp * sr, cp * cr],
        ],
        dtype=np.float64,
    )


def matrix_to_rpy(rotation: FloatArray) -> Vec3:
    """Inverse of :func:`rpy_to_matrix` (pitch in [-pi/2, pi/2])."""
    r = np.asarray(rotation, dtype=np.float64)
    pitch = math.asin(max(-1.0, min(1.0, -float(r[2, 0]))))
    if abs(math.cos(pitch)) > 1.0e-9:
        roll = math.atan2(float(r[2, 1]), float(r[2, 2]))
        yaw = math.atan2(float(r[1, 0]), float(r[0, 0]))
    else:  # gimbal lock: put everything in yaw
        roll = 0.0
        yaw = math.atan2(-float(r[0, 1]), float(r[1, 1]))
    return (roll, pitch, yaw)


def axis_angle_matrix(axis: Sequence[float], angle: float) -> FloatArray:
    """Rotation by ``angle`` about the unit vector ``axis`` (Rodrigues)."""
    a: FloatArray = np.asarray(axis, dtype=np.float64).reshape(3)
    norm = float(np.linalg.norm(a))
    if norm < 1.0e-12:
        raise ValueError("rotation axis must not be zero")
    a = np.asarray(a / norm, dtype=np.float64)
    k = np.array(
        [[0.0, -a[2], a[1]], [a[2], 0.0, -a[0]], [-a[1], a[0], 0.0]], dtype=np.float64
    )
    return np.asarray(
        np.eye(3) + math.sin(angle) * k + (1.0 - math.cos(angle)) * (k @ k),
        dtype=np.float64,
    )


def quat_to_matrix(wxyz: Sequence[float]) -> FloatArray:
    """Unit quaternion ``(w, x, y, z)`` to a rotation matrix (normalised first)."""
    q = np.asarray(wxyz, dtype=np.float64).reshape(4)
    norm = float(np.linalg.norm(q))
    if norm < 1.0e-12:
        raise ValueError("quaternion must not be zero")
    w, x, y, z = q / norm
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


@dataclass(frozen=True, slots=True)
class Transform:
    """Rigid transform: a point ``p`` in the child frame is ``rotation @ p + translation``."""

    translation: Vec3 = (0.0, 0.0, 0.0)
    rotation: Mat3 = _ID3

    def __post_init__(self) -> None:
        _vec3(self.translation, "translation")
        if not rotation_is_proper(np.asarray(self.rotation, dtype=np.float64)):
            raise ValueError("rotation must be a proper rotation matrix")

    @staticmethod
    def from_arrays(rotation: FloatArray, translation: FloatArray) -> Transform:
        return Transform(_vec3(translation, "translation"), _mat3(rotation, "rotation"))

    @property
    def r(self) -> FloatArray:
        return np.asarray(self.rotation, dtype=np.float64)

    @property
    def p(self) -> FloatArray:
        return np.asarray(self.translation, dtype=np.float64)

    def compose(self, other: Transform) -> Transform:
        """``self`` then ``other``: the pose of ``other``'s child frame in ``self``'s parent frame."""
        return Transform.from_arrays(self.r @ other.r, self.r @ other.p + self.p)

    def inverse(self) -> Transform:
        return Transform.from_arrays(self.r.T, -(self.r.T @ self.p))

    def apply(self, point: FloatArray) -> FloatArray:
        return np.asarray(self.r @ np.asarray(point, dtype=np.float64) + self.p)

    def document(self) -> dict[str, Any]:
        return {
            "translation": list(self.translation),
            "rotation": [list(row) for row in self.rotation],
        }

    @staticmethod
    def from_document(doc: Mapping[str, Any]) -> Transform:
        return Transform.from_arrays(
            np.asarray(doc["rotation"], dtype=np.float64),
            np.asarray(doc["translation"], dtype=np.float64),
        )


IDENTITY: Final = Transform()


@dataclass(frozen=True, slots=True)
class Inertial:
    """Mass, centre of mass (link frame) and rotational inertia about the centre of mass."""

    mass_kg: float = 0.0
    com_m: Vec3 = (0.0, 0.0, 0.0)
    inertia_kg_m2: Mat3 = ((0.0, 0.0, 0.0), (0.0, 0.0, 0.0), (0.0, 0.0, 0.0))
    source: InertiaSource = "none"

    def __post_init__(self) -> None:
        if not math.isfinite(self.mass_kg) or self.mass_kg < 0.0:
            raise ValueError("mass_kg must be finite and non-negative")
        _vec3(self.com_m, "com_m")
        inertia = np.asarray(self.inertia_kg_m2, dtype=np.float64)
        if inertia.shape != (3, 3) or not np.all(np.isfinite(inertia)):
            raise ValueError("inertia_kg_m2 must be a finite 3x3 matrix")
        if not np.allclose(
            inertia, inertia.T, atol=1.0e-9 * max(1.0, abs(inertia).max())
        ):
            raise ValueError("inertia_kg_m2 must be symmetric")
        eig = np.linalg.eigvalsh(inertia)
        scale = max(1.0e-12, float(abs(eig).max()))
        if float(eig.min()) < -1.0e-8 * scale:
            raise ValueError("inertia_kg_m2 must be positive semi-definite")
        # Triangle inequality of the principal moments (a physical rigid body).
        a, b, c = (float(v) for v in eig)
        if a + b < c - 1.0e-6 * scale:
            raise ValueError(
                "inertia_kg_m2 breaks the triangle inequality of principal moments"
            )

    @property
    def is_massive(self) -> bool:
        return self.mass_kg > 0.0

    def transformed(self, tf: Transform) -> Inertial:
        """The same body seen from a frame in which this link frame sits at ``tf``."""
        r = tf.r
        com = tf.apply(np.asarray(self.com_m))
        inertia = r @ np.asarray(self.inertia_kg_m2) @ r.T
        return Inertial(
            self.mass_kg, _vec3(com, "com"), _mat3(inertia, "inertia"), self.source
        )

    def combined(self, other: Inertial) -> Inertial:
        """Two bodies expressed in the same frame, lumped into one (parallel-axis theorem)."""
        m = self.mass_kg + other.mass_kg
        if m <= 0.0:
            return Inertial(
                source=self.source if self.source != "none" else other.source
            )
        c1, c2 = np.asarray(self.com_m), np.asarray(other.com_m)
        com = (self.mass_kg * c1 + other.mass_kg * c2) / m

        def shifted(inertial: Inertial, c: FloatArray) -> FloatArray:
            d = c - com
            shifted_inertia = np.asarray(inertial.inertia_kg_m2) + inertial.mass_kg * (
                float(d @ d) * np.eye(3) - np.outer(d, d)
            )
            return np.asarray(shifted_inertia, dtype=np.float64)

        inertia = shifted(self, c1) + shifted(other, c2)
        inertia = 0.5 * (inertia + inertia.T)
        sources = {self.source, other.source} - {"none"}
        source: InertiaSource = (
            "part"
            if "part" in sources
            else "explicit"
            if "explicit" in sources
            else "geoms"
            if "geoms" in sources
            else "none"
        )
        return Inertial(m, _vec3(com, "com"), _mat3(inertia, "inertia"), source)

    def document(self) -> dict[str, Any]:
        return {
            "mass_kg": self.mass_kg,
            "com_m": list(self.com_m),
            "inertia_kg_m2": [list(row) for row in self.inertia_kg_m2],
            "source": self.source,
        }

    @staticmethod
    def from_document(doc: Mapping[str, Any]) -> Inertial:
        return Inertial(
            float(doc["mass_kg"]),
            _vec3(doc["com_m"], "com_m"),
            _mat3(doc["inertia_kg_m2"], "inertia_kg_m2"),
            cast(
                InertiaSource, _checked(doc["source"], InertiaSource, "inertia source")
            ),
        )


@dataclass(frozen=True, slots=True)
class LinkGeometry:
    """A shape attached to a link, for drawing and clearance; sizes in metres."""

    kind: GeometryKind
    origin: Transform = IDENTITY
    size_m: tuple[float, ...] = ()
    mesh_file: str = ""

    def document(self) -> dict[str, Any]:
        doc: dict[str, Any] = {
            "kind": self.kind,
            "origin": self.origin.document(),
            "size_m": list(self.size_m),
        }
        if self.mesh_file:
            doc["mesh_file"] = self.mesh_file
        return doc

    @staticmethod
    def from_document(doc: Mapping[str, Any]) -> LinkGeometry:
        return LinkGeometry(
            kind=cast(
                GeometryKind, _checked(doc["kind"], GeometryKind, "geometry kind")
            ),
            origin=Transform.from_document(doc["origin"]),
            size_m=tuple(float(v) for v in doc.get("size_m", ())),
            mesh_file=str(doc.get("mesh_file", "")),
        )


@dataclass(frozen=True, slots=True)
class Link:
    name: str
    inertial: Inertial = field(default_factory=Inertial)
    geometry: tuple[LinkGeometry, ...] = ()
    # Shapes for self-collision (URDF <collision>, MJCF geoms that collide). Mesh shapes are
    # replaced by the capsule that holds the mesh when the mesh file is read at import.
    collision: tuple[LinkGeometry, ...] = ()

    def document(self) -> dict[str, Any]:
        doc: dict[str, Any] = {
            "name": self.name,
            "inertial": self.inertial.document(),
            "geometry": [g.document() for g in self.geometry],
        }
        # Written only when present, so models saved before keep their hash.
        if self.collision:
            doc["collision"] = [g.document() for g in self.collision]
        return doc

    @staticmethod
    def from_document(doc: Mapping[str, Any]) -> Link:
        return Link(
            name=str(doc["name"]),
            inertial=Inertial.from_document(doc["inertial"]),
            geometry=tuple(
                LinkGeometry.from_document(g) for g in doc.get("geometry", ())
            ),
            collision=tuple(
                LinkGeometry.from_document(g) for g in doc.get("collision", ())
            ),
        )


@dataclass(frozen=True, slots=True)
class Joint:
    """A joint between two links. Limits are in rad (rad/s, N m) or m (m/s, N) for prismatic."""

    name: str
    kind: JointKind
    parent: str
    child: str
    origin: Transform = IDENTITY
    axis: Vec3 = (0.0, 0.0, 1.0)
    lower: float | None = None
    upper: float | None = None
    effort_limit: float | None = None
    velocity_limit: float | None = None
    damping: float = 0.0
    friction: float = 0.0
    armature: float = 0.0
    mimic_of: str = ""

    def __post_init__(self) -> None:
        if self.kind not in ("revolute", "continuous", "prismatic", "fixed"):
            raise ValueError(f"joint {self.name!r}: unsupported kind {self.kind!r}")
        axis = np.asarray(self.axis, dtype=np.float64)
        if self.kind != "fixed" and not math.isclose(
            float(np.linalg.norm(axis)), 1.0, abs_tol=1.0e-6
        ):
            raise ValueError(f"joint {self.name!r}: axis must be a unit vector")
        if (
            self.lower is not None
            and self.upper is not None
            and self.lower > self.upper
        ):
            raise ValueError(f"joint {self.name!r}: lower limit is above upper limit")
        for label, value in (
            ("effort_limit", self.effort_limit),
            ("velocity_limit", self.velocity_limit),
        ):
            if value is not None and (not math.isfinite(value) or value <= 0.0):
                raise ValueError(f"joint {self.name!r}: {label} must be positive")
        for label, value in (
            ("damping", self.damping),
            ("friction", self.friction),
            ("armature", self.armature),
        ):
            if not math.isfinite(value) or value < 0.0:
                raise ValueError(f"joint {self.name!r}: {label} must be non-negative")

    @property
    def moving(self) -> bool:
        return self.kind in MOVING_KINDS

    def document(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "kind": self.kind,
            "parent": self.parent,
            "child": self.child,
            "origin": self.origin.document(),
            "axis": list(self.axis),
            "lower": self.lower,
            "upper": self.upper,
            "effort_limit": self.effort_limit,
            "velocity_limit": self.velocity_limit,
            "damping": self.damping,
            "friction": self.friction,
            "armature": self.armature,
            "mimic_of": self.mimic_of,
        }

    @staticmethod
    def from_document(doc: Mapping[str, Any]) -> Joint:
        def opt(key: str) -> float | None:
            value = doc.get(key)
            return None if value is None else float(value)

        return Joint(
            name=str(doc["name"]),
            kind=cast(JointKind, _checked(doc["kind"], JointKind, "joint kind")),
            parent=str(doc["parent"]),
            child=str(doc["child"]),
            origin=Transform.from_document(doc["origin"]),
            axis=_vec3(doc["axis"], "axis"),
            lower=opt("lower"),
            upper=opt("upper"),
            effort_limit=opt("effort_limit"),
            velocity_limit=opt("velocity_limit"),
            damping=float(doc.get("damping", 0.0)),
            friction=float(doc.get("friction", 0.0)),
            armature=float(doc.get("armature", 0.0)),
            mimic_of=str(doc.get("mimic_of", "")),
        )


@dataclass(frozen=True, slots=True)
class RobotSource:
    """Where the model came from: the file format, its project path and its hash."""

    format: str
    path: str = ""
    sha256: str = ""

    def document(self) -> dict[str, Any]:
        return {"format": self.format, "path": self.path, "sha256": self.sha256}


@dataclass(frozen=True, slots=True)
class PartCompliance:
    """The part's elastic mount as three slide and three hinge springs (SI, part link frame).

    Comes from the FEM interface stiffness of the part (held faces against loaded faces): the
    springs act at the elastic centre along the principal axes of the compliance. The rigid-body
    dynamics in FormaMech still treat the part as rigid; exports to simulators carry the springs.
    """

    elastic_center_m: Vec3
    translation_axes: Mat3  # rows: unit axes
    translation_stiffness_n_per_m: Vec3
    rotation_axes: Mat3  # rows: unit axes
    rotation_stiffness_nm_per_rad: Vec3
    spring_model_error_rel: float
    stiffness_sha256: str

    def __post_init__(self) -> None:
        for label, values in (
            ("translation_stiffness_n_per_m", self.translation_stiffness_n_per_m),
            ("rotation_stiffness_nm_per_rad", self.rotation_stiffness_nm_per_rad),
        ):
            if not all(math.isfinite(v) and v > 0.0 for v in values):
                raise ValueError(f"{label} must be finite and positive")
        for label, axes in (
            ("translation_axes", self.translation_axes),
            ("rotation_axes", self.rotation_axes),
        ):
            a = np.asarray(axes, dtype=np.float64)
            if not np.allclose(a @ a.T, np.eye(3), atol=1.0e-6):
                raise ValueError(f"{label} must be orthonormal")

    def document(self) -> dict[str, Any]:
        return {
            "elastic_center_m": list(self.elastic_center_m),
            "translation_axes": [list(r) for r in self.translation_axes],
            "translation_stiffness_n_per_m": list(self.translation_stiffness_n_per_m),
            "rotation_axes": [list(r) for r in self.rotation_axes],
            "rotation_stiffness_nm_per_rad": list(self.rotation_stiffness_nm_per_rad),
            "spring_model_error_rel": self.spring_model_error_rel,
            "stiffness_sha256": self.stiffness_sha256,
        }

    @staticmethod
    def from_document(doc: Mapping[str, Any]) -> PartCompliance:
        return PartCompliance(
            elastic_center_m=_vec3(doc["elastic_center_m"], "elastic_center_m"),
            translation_axes=_mat3(doc["translation_axes"], "translation_axes"),
            translation_stiffness_n_per_m=_vec3(
                doc["translation_stiffness_n_per_m"], "translation_stiffness_n_per_m"
            ),
            rotation_axes=_mat3(doc["rotation_axes"], "rotation_axes"),
            rotation_stiffness_nm_per_rad=_vec3(
                doc["rotation_stiffness_nm_per_rad"], "rotation_stiffness_nm_per_rad"
            ),
            spring_model_error_rel=float(doc["spring_model_error_rel"]),
            stiffness_sha256=str(doc["stiffness_sha256"]),
        )


@dataclass(frozen=True, slots=True)
class MountedPart:
    """A FormaMech part fixed to a link, recorded so the pose check can say what it carries."""

    link: str
    parent_link: str
    mesh_sha256: str
    density_kg_m3: float
    volume_mm3: float
    mass_kg: float
    workspace_dir: str
    compliance: PartCompliance | None = None

    def document(self) -> dict[str, Any]:
        doc: dict[str, Any] = {
            "link": self.link,
            "parent_link": self.parent_link,
            "mesh_sha256": self.mesh_sha256,
            "density_kg_m3": self.density_kg_m3,
            "volume_mm3": self.volume_mm3,
            "mass_kg": self.mass_kg,
            "workspace_dir": self.workspace_dir,
        }
        if self.compliance is not None:
            doc["compliance"] = self.compliance.document()
        return doc

    @staticmethod
    def from_document(doc: Mapping[str, Any]) -> MountedPart:
        raw = doc.get("compliance")
        return MountedPart(
            link=str(doc["link"]),
            parent_link=str(doc["parent_link"]),
            mesh_sha256=str(doc["mesh_sha256"]),
            density_kg_m3=float(doc["density_kg_m3"]),
            volume_mm3=float(doc["volume_mm3"]),
            mass_kg=float(doc["mass_kg"]),
            workspace_dir=str(doc["workspace_dir"]),
            compliance=None
            if raw is None
            else PartCompliance.from_document(cast(Mapping[str, Any], raw)),
        )


@dataclass(frozen=True, slots=True)
class RobotModel:
    """A fixed-base kinematic tree. Construction checks it is one tree rooted at ``base_link``."""

    name: str
    base_link: str
    links: tuple[Link, ...]
    joints: tuple[Joint, ...]
    source: RobotSource = field(default_factory=lambda: RobotSource("python"))
    warnings: tuple[str, ...] = ()
    mounted_parts: tuple[MountedPart, ...] = ()

    def __post_init__(self) -> None:
        names = [link.name for link in self.links]
        if len(set(names)) != len(names):
            raise ValueError("link names must be unique")
        if self.base_link not in names:
            raise ValueError(f"base link {self.base_link!r} is not a link of the robot")
        joint_names = [j.name for j in self.joints]
        if len(set(joint_names)) != len(joint_names):
            raise ValueError("joint names must be unique")
        children: set[str] = set()
        for j in self.joints:
            for end in (j.parent, j.child):
                if end not in names:
                    raise ValueError(f"joint {j.name!r} refers to unknown link {end!r}")
            if j.child in children:
                raise ValueError(f"link {j.child!r} has more than one parent joint")
            if j.child == self.base_link:
                raise ValueError("the base link cannot be the child of a joint")
            children.add(j.child)
        if len(self.joints) != len(self.links) - 1:
            raise ValueError(
                "the robot is not a single tree: every link except the base needs exactly "
                "one parent joint"
            )
        # Every link must be reachable from the base (no cycles, no islands).
        order = self._joint_order()
        if len(order) != len(self.joints):
            raise ValueError(
                "the joints form a cycle or leave links detached from the base"
            )
        for j in self.joints:
            if j.mimic_of and j.mimic_of not in joint_names:
                raise ValueError(
                    f"joint {j.name!r} mimics unknown joint {j.mimic_of!r}"
                )

    def _joint_order(self) -> tuple[int, ...]:
        by_parent: dict[str, list[int]] = {}
        for idx, j in enumerate(self.joints):
            by_parent.setdefault(j.parent, []).append(idx)
        order: list[int] = []
        stack = [self.base_link]
        seen = {self.base_link}
        while stack:
            link = stack.pop(0)
            for idx in by_parent.get(link, []):
                child = self.joints[idx].child
                if child in seen:
                    continue
                seen.add(child)
                order.append(idx)
                stack.append(child)
        return tuple(order)

    @property
    def joint_order(self) -> tuple[Joint, ...]:
        """Joints in breadth-first order from the base (parents before children)."""
        return tuple(self.joints[i] for i in self._joint_order())

    @property
    def moving_joints(self) -> tuple[Joint, ...]:
        """The degrees of freedom, in the order of the configuration vector ``q``."""
        return tuple(j for j in self.joint_order if j.moving)

    @property
    def dof(self) -> int:
        return len(self.moving_joints)

    def link(self, name: str) -> Link:
        for link in self.links:
            if link.name == name:
                return link
        raise KeyError(f"no link named {name!r}")

    def parent_joint(self, link_name: str) -> Joint | None:
        for j in self.joints:
            if j.child == link_name:
                return j
        return None

    def chain_to(self, link_name: str) -> tuple[str, ...]:
        """Link names from the base to ``link_name`` inclusive."""
        self.link(link_name)
        chain = [link_name]
        while chain[-1] != self.base_link:
            j = self.parent_joint(chain[-1])
            assert j is not None  # guaranteed by the tree check
            chain.append(j.parent)
        return tuple(reversed(chain))

    @property
    def leaf_links(self) -> tuple[str, ...]:
        parents = {j.parent for j in self.joints}
        return tuple(link.name for link in self.links if link.name not in parents)

    def default_tool_link(self) -> str:
        """The end of the longest chain (most moving joints, then most links); ties by name.

        A mounted part is a payload, not a tool frame: its parent link stands in for it.
        """
        part_parent = {p.link: p.parent_link for p in self.mounted_parts}
        best: tuple[int, int, str] | None = None
        for leaf in dict.fromkeys(part_parent.get(lk, lk) for lk in self.leaf_links):
            chain = self.chain_to(leaf)
            moving = sum(
                1
                for name in chain[1:]
                if (pj := self.parent_joint(name)) is not None and pj.moving
            )
            key = (moving, len(chain), leaf)
            if (
                best is None
                or key[:2] > best[:2]
                or (key[:2] == best[:2] and leaf < best[2])
            ):
                best = key
        return self.base_link if best is None else best[2]

    @property
    def total_mass_kg(self) -> float:
        return float(sum(link.inertial.mass_kg for link in self.links))

    def joint_limits(self) -> tuple[FloatArray, FloatArray]:
        """Lower and upper position limits per DOF; unlimited joints get -inf/+inf."""
        lo = np.array(
            [-np.inf if j.lower is None else j.lower for j in self.moving_joints],
            dtype=np.float64,
        )
        hi = np.array(
            [np.inf if j.upper is None else j.upper for j in self.moving_joints],
            dtype=np.float64,
        )
        return lo, hi

    def home_configuration(self) -> FloatArray:
        """Zero, moved inside the limits when zero is outside them."""
        lo, hi = self.joint_limits()
        return np.asarray(np.clip(np.zeros(self.dof), lo, hi), dtype=np.float64)

    def with_link(
        self, link: Link, joint: Joint, *, part: MountedPart | None = None
    ) -> RobotModel:
        """A copy with one more link fixed by ``joint`` (replacing a link of the same name)."""
        links = tuple(lk for lk in self.links if lk.name != link.name) + (link,)
        joints = tuple(j for j in self.joints if j.child != link.name) + (joint,)
        parts = tuple(p for p in self.mounted_parts if p.link != link.name)
        if part is not None:
            parts = parts + (part,)
        return replace(self, links=links, joints=joints, mounted_parts=parts)

    def with_locked_joints(self, values: Mapping[str, float]) -> RobotModel:
        """A copy in which each named joint is held at a value and becomes a fixed joint.

        ``values`` maps joint names to positions in rad (m for prismatic joints). A locked joint's
        motion at that value is folded into its origin, so the links behind it sit exactly where
        they would with the joint at that position, and their mass is lumped by the dynamics like
        any other fixed link. This is how a humanoid on a stand holds its legs and waist while one
        arm runs alone; the model hash changes, so a result names the joints it held.
        """
        by_name = {j.name: j for j in self.joints}
        for name, value in values.items():
            joint = by_name.get(name)
            if joint is None:
                raise ValueError(
                    f"cannot lock {name!r}: the robot has no joint of that name"
                )
            if not joint.moving:
                raise ValueError(f"cannot lock {name!r}: it is already a fixed joint")
            if not math.isfinite(value):
                raise ValueError(f"cannot lock {name!r}: the value must be finite")
            tol = 1.0e-9
            if (joint.lower is not None and value < joint.lower - tol) or (
                joint.upper is not None and value > joint.upper + tol
            ):
                raise ValueError(
                    f"cannot lock {name!r} at {value:g}: outside its limits "
                    f"[{joint.lower}, {joint.upper}]"
                )
        joints: list[Joint] = []
        notes: list[str] = []
        for j in self.joints:
            if j.name not in values:
                joints.append(j)
                continue
            value = float(values[j.name])
            if j.kind == "prismatic":
                motion = Transform.from_arrays(np.eye(3), np.asarray(j.axis) * value)
            else:
                motion = Transform.from_arrays(
                    axis_angle_matrix(j.axis, value), np.zeros(3)
                )
            joints.append(
                Joint(
                    name=j.name,
                    kind="fixed",
                    parent=j.parent,
                    child=j.child,
                    origin=j.origin.compose(motion),
                )
            )
        followers = [
            j.name
            for j in self.joints
            if j.mimic_of in values and j.name not in values and j.moving
        ]
        if followers:
            notes.append(
                "locked joints lead mimic joints that still move freely: "
                + ", ".join(followers)
            )
        return replace(
            self, joints=tuple(joints), warnings=self.warnings + tuple(notes)
        )

    def document(self) -> dict[str, Any]:
        doc: dict[str, Any] = {
            "schema": ROBOT_MODEL_SCHEMA,
            "name": self.name,
            "base_link": self.base_link,
            "source": self.source.document(),
            "links": [link.document() for link in self.links],
            "joints": [j.document() for j in self.joints],
            "warnings": list(self.warnings),
            "mounted_parts": [p.document() for p in self.mounted_parts],
        }
        doc["model_sha256"] = hashlib.sha256(canonical_json_bytes(doc)).hexdigest()
        return doc

    @property
    def model_sha256(self) -> str:
        return str(self.document()["model_sha256"])

    @staticmethod
    def from_document(doc: Mapping[str, Any]) -> RobotModel:
        if doc.get("schema") != ROBOT_MODEL_SCHEMA:
            raise ValueError(
                f"not a FormaMech robot model (schema {doc.get('schema')!r}); import the "
                "URDF or MJCF file with robotics.import_robot first"
            )
        src = doc.get("source", {})
        model = RobotModel(
            name=str(doc["name"]),
            base_link=str(doc["base_link"]),
            links=tuple(Link.from_document(lk) for lk in doc["links"]),
            joints=tuple(Joint.from_document(j) for j in doc["joints"]),
            source=RobotSource(
                str(src.get("format", "")),
                str(src.get("path", "")),
                str(src.get("sha256", "")),
            ),
            warnings=tuple(str(w) for w in doc.get("warnings", ())),
            mounted_parts=tuple(
                MountedPart.from_document(p) for p in doc.get("mounted_parts", ())
            ),
        )
        stored = doc.get("model_sha256")
        if stored is not None and stored != model.model_sha256:
            raise ValueError(
                "the robot file was changed after it was written (model_sha256 does not match); "
                "import the robot again"
            )
        return model


# ----------------------------------------------------------------------------------------------
# Mass properties of shapes and meshes
# ----------------------------------------------------------------------------------------------


def solid_inertia(
    kind: GeometryKind,
    size_m: Sequence[float],
    *,
    density_kg_m3: float | None = None,
    mass_kg: float | None = None,
) -> tuple[float, FloatArray]:
    """Mass and inertia about the centre (shape frame) of a uniform primitive.

    Sizes: box = full lengths (x, y, z); sphere = radius; cylinder and capsule = radius, full
    length of the straight part along z; ellipsoid = semi-axes. Give a density or a mass.
    """
    s = [float(v) for v in size_m]
    if kind == "box":
        a, b, c = s
        vol = a * b * c
    elif kind == "sphere":
        (r,) = s[:1]
        vol = 4.0 / 3.0 * math.pi * r**3
    elif kind == "cylinder":
        r, h = s[:2]
        vol = math.pi * r * r * h
    elif kind == "capsule":
        r, h = s[:2]
        vol = math.pi * r * r * h + 4.0 / 3.0 * math.pi * r**3
    elif kind == "ellipsoid":
        a, b, c = s
        vol = 4.0 / 3.0 * math.pi * a * b * c
    else:
        raise ValueError(f"no closed-form inertia for a {kind} shape")
    if vol <= 0.0:
        raise ValueError(f"{kind} shape has no volume")
    if mass_kg is None:
        if density_kg_m3 is None:
            raise ValueError("give density_kg_m3 or mass_kg")
        mass_kg = density_kg_m3 * vol
    m = float(mass_kg)
    if kind == "box":
        a, b, c = s
        diag = (m / 12.0) * np.array([b * b + c * c, a * a + c * c, a * a + b * b])
    elif kind == "sphere":
        r = s[0]
        diag = np.full(3, 0.4 * m * r * r)
    elif kind == "cylinder":
        r, h = s[:2]
        ixx = m * (3.0 * r * r + h * h) / 12.0
        diag = np.array([ixx, ixx, 0.5 * m * r * r])
    elif kind == "capsule":
        r, h = s[:2]
        m_cyl = m * (math.pi * r * r * h) / vol
        m_hemi = 0.5 * (m - m_cyl)
        izz = 0.5 * m_cyl * r * r + 2.0 * (0.4 * m_hemi * r * r)
        # Each hemisphere: own axis term 0.4 m r^2 shifted by its centroid (3r/8 from the flat face).
        hemi_axial = 0.4 * m_hemi * r * r - m_hemi * (3.0 * r / 8.0) ** 2
        d = 0.5 * h + 3.0 * r / 8.0
        ixx = m_cyl * (3.0 * r * r + h * h) / 12.0 + 2.0 * (hemi_axial + m_hemi * d * d)
        diag = np.array([ixx, ixx, izz])
    else:  # ellipsoid
        a, b, c = s
        diag = (m / 5.0) * np.array([b * b + c * c, a * a + c * c, a * a + b * b])
    return m, np.diag(diag).astype(np.float64)


def tetra_mesh_mass_properties(
    nodes_m: FloatArray, tets: NDArray[np.int64], density_kg_m3: float
) -> tuple[float, float, FloatArray, FloatArray]:
    """Volume, mass, centre of mass and inertia about it of a uniform tetrahedral mesh.

    Uses the corner nodes only (quadratic midside nodes do not change a straight-sided volume).
    Exact for straight-sided tetrahedra (the closed form of Tonon, J. Math. Stat. 2005).
    Returns ``(volume_m3, mass_kg, com_m (3,), inertia_kg_m2 (3, 3))``.
    """
    if not math.isfinite(density_kg_m3) or density_kg_m3 <= 0.0:
        raise ValueError("density_kg_m3 must be positive")
    x = np.asarray(nodes_m, dtype=np.float64)
    t = np.asarray(tets, dtype=np.int64)[:, :4]
    p0, p1, p2, p3 = (x[t[:, k]] for k in range(4))
    vol6 = np.einsum("ij,ij->i", p1 - p0, np.cross(p2 - p0, p3 - p0))
    vols = np.abs(vol6) / 6.0
    volume = float(vols.sum())
    if volume <= 0.0:
        raise ValueError("the mesh has no volume")
    centroids = 0.25 * (p0 + p1 + p2 + p3)
    com = (vols[:, None] * centroids).sum(axis=0) / volume
    # Second moments: integral of x_a x_b over each tet = V/20 (sum_i x_ia x_ib + sum_a sum_b).
    pts = np.stack([p0, p1, p2, p3], axis=1) - com[None, None, :]  # (T, 4, 3)
    s = pts.sum(axis=1)  # (T, 3)
    second = np.einsum("tka,tkb->tab", pts, pts) + np.einsum("ta,tb->tab", s, s)
    cov = (vols[:, None, None] * second / 20.0).sum(axis=0) * density_kg_m3
    inertia = np.trace(cov) * np.eye(3) - cov
    inertia = 0.5 * (inertia + inertia.T)
    return (
        volume,
        volume * density_kg_m3,
        com.astype(np.float64),
        inertia.astype(np.float64),
    )


def feet_named(links: Sequence[str]) -> tuple[str, str] | None:
    """The two links named like a pair of ankle-roll or foot links, or None."""
    for key in ("ankle_roll", "foot", "ankle"):
        hits = [n for n in links if key in n.lower()]
        if len(hits) == 2:
            return min(hits), max(hits)
    return None


__all__ = (
    "IDENTITY",
    "MOVING_KINDS",
    "ROBOT_MODEL_SCHEMA",
    "Inertial",
    "Joint",
    "Link",
    "LinkGeometry",
    "MountedPart",
    "PartCompliance",
    "RobotModel",
    "RobotSource",
    "Transform",
    "axis_angle_matrix",
    "feet_named",
    "matrix_to_rpy",
    "quat_to_matrix",
    "rotation_is_proper",
    "rpy_to_matrix",
    "solid_inertia",
    "tetra_mesh_mass_properties",
)
