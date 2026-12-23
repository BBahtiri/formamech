"""Contact force and pressure a robot tool would put on a person: a pre-check, not a measurement.

ISO 10218-2 lets a collaborative robot touch a person when the force and pressure of the contact
stay below limits per body region (power and force limiting). Those limits are checked on the real
robot with a measuring device: a spring with the body region's spring constant under a soft layer,
and pressure-sensitive film between the layer and the tool. This module computes the same
quantities before there is a robot to measure:

1. **Contact of the tool with the body.** The tool's contact face, taken as rigid with the radius
   of its edges, is pressed into the body region's soft layer (its Young's modulus and thickness,
   on a rigid backing), through a compliant pad if the tool has one (:func:`contact_curve`, the
   project's 3D SDF contact solver, one solve in load steps, a quarter of the face by symmetry).
   Each load step gives the force and, at every contact node, the pressure: its force over its
   share of the surface. The peak pressure is read per zone of the face: the face itself, the two
   pairs of edges and the corners, so the check says where the tool fails.
2. **Transient contact.** The two-body model of ISO/TS 15066 Annex A: the robot's effective mass
   and the body region's effective mass collide at the relative speed; the kinetic energy of the
   reduced mass, ``E = mu v^2 / 2``, is taken up by the layer and pad (the area under the force-depth
   curve) and the body region's spring (``F^2 / (2 K)``). The force where both add up to ``E`` is
   the peak force; each zone's pressure is read from its pressure-force curve at that force.
3. **Quasi-static contact.** The robot clamps with its force limit; the pressure at that force.
4. **Limits.** Each body region's limits, its effective mass, spring constant and soft layer, and
   the factor the transient limits allow above the quasi-static ones, are the user's, with their
   source; none are built in.

The tool is rigid here, which overestimates the pressure of a tool that gives way itself. A pad is
modelled as a layer of its thickness over the body's layer, bonded to it, and the pressure is read
where the tool meets the pad, which overestimates the pressure the pad passes on. The largest
nodal pressure grows as the mesh is refined at an edge that is sharper than the elements. Every
number here is numerical; whether a robot cell meets ISO 10218-2 is decided by measurement on the
real cell.
"""

from __future__ import annotations

import hashlib
import json
import math
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Any, Final

import numpy as np
from numpy.typing import NDArray

from piginot.contracts import MaterialSpec, Quantity, Unit
from piginot.fem.backend_3d import DirichletBC3D, face_node_indices_3d
from piginot.fem.diff_contact_3d import (
    RigidSdfIndenter3D,
    SdfPrimitiveKind,
    solve_3d_sdf_contact,
)
from piginot.geometry.mesh3d import CanonicalMesh3D, make_brick_tet10_mesh

FloatArray = NDArray[np.float64]

CONTACT_CHECK_SCHEMA: Final = "formamech.contact-pressure-check-v1"
PAD_DESIGN_SCHEMA: Final = "formamech.contact-pad-design-v1"
_AXES: Final = "xyz"
_MAX_EXTRA_DEPTHS: Final = 2
_MIN_EDGE_RADIUS_MM: Final = 0.2
ZONES: Final = ("face", "edges_a", "edges_b", "corners")
SCOPE: Final = (
    "A numerical pre-check of the force and pressure the tool's contact face would put on a "
    "person: contact FEM of the face, rigid with its edge radius and any pad, pressed into the "
    "body region's soft layer, and the two-body collision model of ISO/TS 15066 Annex A with the "
    "limits you entered. It is not a measurement and does not show that the cell meets ISO "
    "10218-2: that needs force and pressure measured on the real robot. Numerical verification, "
    "not experimental validation."
)
REMAINING_MEASUREMENTS: Final = (
    "Measure force and pressure at each contact situation on the real robot, with a measuring "
    "device that has the body region's spring constant and soft layer and a pressure-sensitive "
    "film, as ISO 10218-2 requires for power and force limiting.",
    "Measure the robot's speed and effective mass at the contact point, including how it stops "
    "after contact; this check takes them as given.",
    "Test the pad's and the layer's actual materials: the check uses the Young's moduli and "
    "Poisson ratios you gave, in a hyperelastic model without rate effects.",
    "Check the tool's real edges: the check uses one edge radius for the whole contact face and "
    "takes the tool as rigid.",
    "Use the risk assessment to list every body region and contact situation; this check covers "
    "the contact face pressed squarely, not tilted onto an edge.",
)


@dataclass(frozen=True, slots=True)
class BodyRegionLimit:
    """The limits, biomechanical values and soft layer of one body region, from a source the
    user names."""

    name: str
    max_force_n: float
    max_pressure_n_per_cm2: float
    transient_factor: float
    effective_mass_kg: float
    spring_constant_n_per_mm: float
    layer_youngs_modulus_mpa: float
    layer_thickness_mm: float
    source: str
    layer_poisson_ratio: float = 0.45

    def __post_init__(self) -> None:
        if not self.name.strip():
            raise ValueError("a body region needs a name")
        if not self.source.strip():
            raise ValueError(
                f"body region {self.name!r}: say where its limits come from (source)"
            )
        for label, value in (
            ("max_force_n", self.max_force_n),
            ("max_pressure_n_per_cm2", self.max_pressure_n_per_cm2),
            ("effective_mass_kg", self.effective_mass_kg),
            ("spring_constant_n_per_mm", self.spring_constant_n_per_mm),
            ("layer_youngs_modulus_mpa", self.layer_youngs_modulus_mpa),
            ("layer_thickness_mm", self.layer_thickness_mm),
        ):
            if not (math.isfinite(value) and value > 0.0):
                raise ValueError(f"body region {self.name!r}: {label} must be positive")
        if not (math.isfinite(self.transient_factor) and self.transient_factor >= 1.0):
            raise ValueError(
                f"body region {self.name!r}: transient_factor must be at least 1"
            )
        if not 0.0 <= self.layer_poisson_ratio < 0.5:
            raise ValueError(
                f"body region {self.name!r}: layer_poisson_ratio must lie in [0, 0.5)"
            )

    @classmethod
    def from_mapping(cls, doc: Mapping[str, Any]) -> BodyRegionLimit:
        missing = [k for k in REGION_FIELDS if k not in doc]
        if missing:
            raise ValueError(
                f"body region {doc.get('name', '?')!r} lacks {', '.join(missing)}"
            )
        return cls(
            name=str(doc["name"]),
            max_force_n=float(doc["max_force_n"]),
            max_pressure_n_per_cm2=float(doc["max_pressure_n_per_cm2"]),
            transient_factor=float(doc.get("transient_factor", 1.0)),
            effective_mass_kg=float(doc["effective_mass_kg"]),
            spring_constant_n_per_mm=float(doc["spring_constant_n_per_mm"]),
            layer_youngs_modulus_mpa=float(doc["layer_youngs_modulus_mpa"]),
            layer_thickness_mm=float(doc["layer_thickness_mm"]),
            layer_poisson_ratio=float(doc.get("layer_poisson_ratio", 0.45)),
            source=str(doc["source"]),
        )

    def document(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "max_force_n": self.max_force_n,
            "max_pressure_n_per_cm2": self.max_pressure_n_per_cm2,
            "transient_factor": self.transient_factor,
            "effective_mass_kg": self.effective_mass_kg,
            "spring_constant_n_per_mm": self.spring_constant_n_per_mm,
            "layer_youngs_modulus_mpa": self.layer_youngs_modulus_mpa,
            "layer_thickness_mm": self.layer_thickness_mm,
            "layer_poisson_ratio": self.layer_poisson_ratio,
            "source": self.source,
        }


REGION_FIELDS: Final = (
    "name",
    "max_force_n",
    "max_pressure_n_per_cm2",
    "effective_mass_kg",
    "spring_constant_n_per_mm",
    "layer_youngs_modulus_mpa",
    "layer_thickness_mm",
    "source",
)


@dataclass(frozen=True, slots=True)
class Pad:
    """A compliant pad over the tool's contact face."""

    youngs_modulus_mpa: float
    thickness_mm: float
    poisson_ratio: float = 0.45

    def __post_init__(self) -> None:
        if not (
            math.isfinite(self.youngs_modulus_mpa) and self.youngs_modulus_mpa > 0.0
        ):
            raise ValueError("the pad's Young's modulus must be positive")
        if not (math.isfinite(self.thickness_mm) and 0.0 < self.thickness_mm <= 100.0):
            raise ValueError("the pad's thickness must lie in (0, 100] mm")
        if not 0.0 <= self.poisson_ratio < 0.5:
            raise ValueError("the pad's Poisson ratio must lie in [0, 0.5)")

    def document(self) -> dict[str, float]:
        return {
            "youngs_modulus_mpa": self.youngs_modulus_mpa,
            "thickness_mm": self.thickness_mm,
            "poisson_ratio": self.poisson_ratio,
        }


@dataclass(frozen=True, slots=True)
class ToolFace:
    """The tool's contact face: its size along the part's two in-plane axes and its edge radius."""

    width_mm: float
    length_mm: float
    edge_radius_mm: float
    axes: tuple[str, str] = ("x", "y")

    def __post_init__(self) -> None:
        if not (self.width_mm > 0.0 and self.length_mm > 0.0):
            raise ValueError("the contact face needs a positive size")
        if not (
            math.isfinite(self.edge_radius_mm)
            and _MIN_EDGE_RADIUS_MM
            <= self.edge_radius_mm
            <= 0.5 * min(self.width_mm, self.length_mm)
        ):
            raise ValueError(
                f"edge_radius_mm must lie between {_MIN_EDGE_RADIUS_MM} mm and half the face's "
                "shorter side"
            )

    def zone_labels(self) -> dict[str, str]:
        a, b = self.axes
        return {
            "face": "face",
            "edges_a": f"edges at {a}_min and {a}_max",
            "edges_b": f"edges at {b}_min and {b}_max",
            "corners": "corners",
        }


@dataclass(frozen=True, slots=True)
class FaceFrame:
    """An axis-aligned planar contact face: its normal axis, outward sign and in-plane extent."""

    tag: str
    normal_axis: int
    sign: int
    plane_mm: float
    in_plane: tuple[int, int]
    lower_mm: tuple[float, float]
    upper_mm: tuple[float, float]
    thickness_mm: float

    @property
    def normal(self) -> FloatArray:
        n = np.zeros(3)
        n[self.normal_axis] = float(self.sign)
        return n

    def point(self, a_mm: float, b_mm: float) -> FloatArray:
        p = np.zeros(3)
        p[self.normal_axis] = self.plane_mm
        p[self.in_plane[0]] = a_mm
        p[self.in_plane[1]] = b_mm
        return p


def face_frame(mesh: CanonicalMesh3D, tag: str, *, tol_deg: float = 5.0) -> FaceFrame:
    """The contact face as an axis-aligned plane, or a refusal that says why it is not one."""
    if tag not in mesh.semantic_face_tags:
        raise LookupError(
            f"the part has no face {tag!r}; its faces are {sorted(mesh.semantic_face_tags)}"
        )
    nodes = np.asarray(mesh.nodes, dtype=np.float64)
    tris = np.asarray(
        [mesh.surface_triangles[i] for i in mesh.semantic_face_tags[tag]],
        dtype=np.int64,
    )
    if tris.size == 0:
        raise ValueError(f"face {tag!r} has no surface triangles")
    a, b, c = nodes[tris[:, 0]], nodes[tris[:, 1]], nodes[tris[:, 2]]
    area_vec = 0.5 * np.cross(b - a, c - a).sum(axis=0)
    norm = float(np.linalg.norm(area_vec))
    if norm <= 0.0:
        raise ValueError(f"face {tag!r} has no area")
    n = area_vec / norm
    axis = int(np.argmax(np.abs(n)))
    if abs(n[axis]) < math.cos(math.radians(tol_deg)):
        raise ValueError(
            f"face {tag!r} is not within {tol_deg:g} degrees of a coordinate plane (normal "
            f"{np.round(n, 3).tolist()}); the pre-check needs a flat contact face aligned with "
            "the part's axes"
        )
    sign = 1 if n[axis] > 0 else -1
    face_nodes = nodes[np.unique(tris)]
    spread = float(np.ptp(face_nodes[:, axis]))
    in_plane = tuple(k for k in range(3) if k != axis)
    extent = max(float(np.ptp(face_nodes[:, k])) for k in in_plane)
    if spread > 0.02 * max(extent, 1e-9):
        raise ValueError(
            f"face {tag!r} is not flat: it spans {spread:.3g} mm along its normal"
        )
    i0, i1 = int(in_plane[0]), int(in_plane[1])
    plane = float(np.mean(face_nodes[:, axis]))
    thickness = (
        plane - float(nodes[:, axis].min())
        if sign > 0
        else float(nodes[:, axis].max()) - plane
    )
    return FaceFrame(
        tag=tag,
        normal_axis=axis,
        sign=sign,
        plane_mm=plane,
        in_plane=(i0, i1),
        lower_mm=(float(face_nodes[:, i0].min()), float(face_nodes[:, i1].min())),
        upper_mm=(float(face_nodes[:, i0].max()), float(face_nodes[:, i1].max())),
        thickness_mm=thickness,
    )


def _edge_midside_map(mesh: CanonicalMesh3D) -> dict[tuple[int, int], int]:
    if mesh.cell_type.value != "tet10":
        return {}
    pairs = ((0, 1, 4), (1, 2, 5), (0, 2, 6), (0, 3, 7), (1, 3, 8), (2, 3, 9))
    out: dict[tuple[int, int], int] = {}
    for cell in mesh.cells:
        for i, j, m in pairs:
            u, v = cell[i], cell[j]
            out[(u, v) if u < v else (v, u)] = cell[m]
    return out


def nodal_areas(mesh: CanonicalMesh3D, tags: Sequence[str]) -> dict[int, float]:
    """Each face node's share of the face area (mm^2); a quadratic face is split into four."""
    nodes = np.asarray(mesh.nodes, dtype=np.float64)
    mids = _edge_midside_map(mesh)
    out: dict[int, float] = {}

    def add(tri: tuple[int, int, int]) -> None:
        p = nodes[list(tri)]
        area = 0.5 * float(np.linalg.norm(np.cross(p[1] - p[0], p[2] - p[0])))
        for k in tri:
            out[k] = out.get(k, 0.0) + area / 3.0

    for tag in tags:
        for ti in mesh.semantic_face_tags[tag]:
            a, b, c = mesh.surface_triangles[ti]
            if mids:
                ab = mids[(a, b) if a < b else (b, a)]
                bc = mids[(b, c) if b < c else (c, b)]
                ca = mids[(c, a) if c < a else (a, c)]
                for tri in ((a, ab, ca), (ab, b, bc), (ca, bc, c), (ab, bc, ca)):
                    add(tri)
            else:
                add((a, b, c))
    return out


def _graded(breaks: Sequence[float], sizes: Sequence[float]) -> FloatArray:
    """Element boundaries over ``breaks`` with about ``sizes[i]`` between ``breaks[i]`` and
    ``breaks[i + 1]``."""
    out = [float(breaks[0])]
    for lo, hi, h in zip(breaks[:-1], breaks[1:], sizes, strict=True):
        if hi <= lo + 1e-12:
            continue
        n = max(1, math.ceil((hi - lo) / h - 1e-9))
        out.extend(float(v) for v in np.linspace(lo, hi, n + 1)[1:])
    return np.asarray(out, dtype=np.float64)


@dataclass(frozen=True, slots=True)
class ContactStack:
    """A quarter of the body's soft layer, with the pad on it, under a quarter of the tool face.

    The tool face is centred on the origin: the planes ``x_min`` and ``y_min`` are planes of
    symmetry, ``z_min`` sits on the rigid backing and ``z_max`` is the surface the tool presses.
    """

    mesh: CanonicalMesh3D
    cell_material_ids: tuple[int, ...]
    top_mm: float
    fine_mm: float


def contact_stack(
    tool: ToolFace, region: BodyRegionLimit, pad: Pad | None = None
) -> ContactStack:
    """The layer (and pad) meshed finely around the tool's edges and coarsely away from them."""
    r = tool.edge_radius_mm
    t_layer = region.layer_thickness_mm
    t_pad = 0.0 if pad is None else pad.thickness_mm
    top = t_layer + t_pad
    # About 250 bricks: fine enough at the edges to resolve their radius roughly, so a solve
    # stays within a minute on a CPU. The peak pressure at an edge sharper than the elements is
    # mesh-dependent, which the scope says.
    fine = min(max(0.5 * r, 0.6, top / 16.0), 1.2, top / 3.0)
    coarse = max(3.0 * fine, min(4.0, top / 2.0))
    margin = max(0.5 * top, 2.0 * r, 3.0)
    band = max(1.5 * r, 1.5 * fine)

    def plane(half: float) -> FloatArray:
        # The edge of the tool face is an element boundary, so a pad can stop there.
        lo = max(half - band, 0.0)
        return _graded(
            (0.0, lo, half, half + band, half + margin), (coarse, fine, fine, coarse)
        )

    xs = plane(0.5 * tool.width_mm)
    ys = plane(0.5 * tool.length_mm)
    near = min(top, max(2.0 * fine, 0.2 * top))
    if pad is None:
        zs = _graded((0.0, top - near, top), (coarse, fine))
    else:
        below = max(t_layer - near, 0.0)
        # Two elements through the pad (quadratic, so its bending is resolved).
        zs = _graded((0.0, below, t_layer, top), (coarse, fine, t_pad / 2.0))
    nx, ny, nz = len(xs) - 1, len(ys) - 1, len(zs) - 1
    base = make_brick_tet10_mesh(float(nx), float(ny), float(nz), nx=nx, ny=ny, nz=nz)
    idx = np.asarray(base.nodes, dtype=np.float64)
    grid = np.arange
    mapped = np.column_stack(
        (
            np.interp(idx[:, 0], grid(nx + 1), xs),
            np.interp(idx[:, 1], grid(ny + 1), ys),
            np.interp(idx[:, 2], grid(nz + 1), zs),
        )
    )
    mesh = CanonicalMesh3D(
        nodes=tuple((float(x), float(y), float(z)) for x, y, z in mapped),
        cells=base.cells,
        cell_type=base.cell_type,
        surface_triangles=base.surface_triangles,
        semantic_face_tags=base.semantic_face_tags,
        unit=base.unit,
        metadata={"source": "contact_stack", "fine_mm": fine},
    )
    if pad is None:
        ids = tuple(0 for _ in mesh.cells)
    else:
        # 0 layer, 1 pad over the tool face, 2 the pad's level beyond the face, left empty: a
        # material a thousand times softer than the pad, which carries next to nothing.
        mid = mapped[np.asarray(mesh.cells)[:, :4]].mean(axis=1)
        in_pad = mid[:, 2] > t_layer
        beyond = (mid[:, 0] > 0.5 * tool.width_mm) | (mid[:, 1] > 0.5 * tool.length_mm)
        ids = tuple(int(v) for v in np.where(in_pad, np.where(beyond, 2, 1), 0))
    return ContactStack(mesh=mesh, cell_material_ids=ids, top_mm=top, fine_mm=fine)


def pad_material(
    youngs_modulus_mpa: float, poisson_ratio: float, name: str
) -> MaterialSpec:
    """A compressible neo-Hookean material."""
    if not (math.isfinite(youngs_modulus_mpa) and youngs_modulus_mpa > 0.0):
        raise ValueError(f"the {name}'s Young's modulus must be positive")
    if not (0.0 <= poisson_ratio < 0.5):
        raise ValueError(f"the {name}'s Poisson ratio must lie in [0, 0.5)")
    return MaterialSpec(
        name=name,
        model="compressible_neo_hookean",
        properties={
            "elastic_modulus": Quantity(youngs_modulus_mpa, Unit.MPA).to_canonical(),
            "poisson_ratio": Quantity(poisson_ratio, Unit.ONE).to_canonical(),
        },
    )


def _zone_of(
    x: FloatArray, y: FloatArray, tool: ToolFace, band: float
) -> NDArray[np.int64]:
    """0 face, 1 edges at the ends of the first axis, 2 of the second, 3 corners."""
    near_a = (0.5 * tool.width_mm - x) < band
    near_b = (0.5 * tool.length_mm - y) < band
    return np.where(near_a & near_b, 3, np.where(near_a, 1, np.where(near_b, 2, 0)))


@dataclass(frozen=True, slots=True)
class ContactCurve:
    """Force, peak pressure and contact area per depth, for one zone of the tool face."""

    label: str
    depths_mm: tuple[float, ...]
    forces_n: tuple[float, ...]
    peak_pressures_n_per_cm2: tuple[float, ...]
    contact_areas_mm2: tuple[float, ...]
    wall_time_s: float = 0.0
    failed_depth_mm: float | None = None
    failure_reason: str = ""
    solves: int = 1
    out_of_time: bool = False

    def document(self) -> dict[str, Any]:
        return {
            "label": self.label,
            "depths_mm": list(self.depths_mm),
            "forces_n": list(self.forces_n),
            "peak_pressures_n_per_cm2": list(self.peak_pressures_n_per_cm2),
            "contact_areas_mm2": list(self.contact_areas_mm2),
            "wall_time_s": self.wall_time_s,
            "failed_depth_mm": self.failed_depth_mm,
            "failure_reason": self.failure_reason,
            "solves": self.solves,
            "out_of_time": self.out_of_time,
        }


class _OutOfTime(Exception):
    """Raised from the load-step callback once the call's time is spent."""


def _reach(points: Sequence[tuple[float, float, list[float], float]]) -> float:
    return points[-1][0] if points else 0.0


_NO_TIME: Final = "not solved: the time for one call ran out first"
_NO_TIME_RETRY: Final = "no time left in this call to retry with smaller load steps"
_STOPPED: Final = "stopped at the time limit of one call, after the load steps shown"


def contact_curve(
    tool: ToolFace,
    region: BodyRegionLimit,
    *,
    pad: Pad | None = None,
    depth_mm: float,
    load_steps: int = 4,
    before_solve: Callable[[], None] | None = None,
    deadline: float | None = None,
    expected_s: float = 0.0,
) -> list[ContactCurve]:
    """Press the tool face into the layer to ``depth_mm`` in ``load_steps`` steps; one curve per
    zone of the face (same forces, the zone's own peak pressure).

    One solve gives the whole curve. If it stops before the full depth, it is tried once more
    with twice the steps; the curves then end at the deepest step that converged and say why.

    ``deadline`` (a ``time.perf_counter()`` value) stops the solve after the load step that
    passes it, and keeps the steps solved so far: the curves then say ``out_of_time``. No
    solve starts once it has passed or when ``expected_s``, the time a solve is expected to
    take, would pass it; the retry starts only if it looks like it fits.
    """
    stack = contact_stack(tool, region, pad)
    mesh = stack.mesh
    layer = pad_material(
        region.layer_youngs_modulus_mpa, region.layer_poisson_ratio, "body layer"
    )
    extra: tuple[MaterialSpec, ...] = ()
    if pad is not None:
        stiffest = max(pad.youngs_modulus_mpa, region.layer_youngs_modulus_mpa)
        empty = max(1.0e-3 * pad.youngs_modulus_mpa, 2.0e-4 * stiffest)
        extra = (
            pad_material(pad.youngs_modulus_mpa, pad.poisson_ratio, "pad"),
            pad_material(empty, pad.poisson_ratio, "empty beyond the pad"),
        )
    top_e = region.layer_youngs_modulus_mpa if pad is None else pad.youngs_modulus_mpa
    areas = nodal_areas(mesh, ["z_max"])
    nodes = np.asarray(mesh.nodes, dtype=np.float64)
    contact_ids = face_node_indices_3d(mesh, ["z_max"])
    band = max(1.5 * tool.edge_radius_mm, 1.5 * stack.fine_mm)
    zone = _zone_of(nodes[contact_ids, 0], nodes[contact_ids, 1], tool, band)
    node_area = np.asarray([areas.get(int(n), 0.0) for n in contact_ids])
    held = (
        DirichletBC3D("backing", ("z_min",), ("x", "y", "z"), (0.0, 0.0, 0.0)),
        DirichletBC3D("symmetry_x", ("x_min",), ("x",), (0.0,)),
        DirichletBC3D("symmetry_y", ("y_min",), ("y",), (0.0,)),
    )
    reach = 10.0
    gap = 0.02
    indenter = RigidSdfIndenter3D(
        name="tool-face",
        kind=SdfPrimitiveKind.BOX,
        contact_face_tags=("z_max",),
        initial_center_mm=(0.0, 0.0, stack.top_mm + reach + gap),
        center_mm=(0.0, 0.0, stack.top_mm + reach - float(depth_mm)),
        radius_mm=tool.edge_radius_mm,
        half_extents_mm=(0.5 * tool.width_mm, 0.5 * tool.length_mm, reach),
        corner_rounding_mm=tool.edge_radius_mm,
        # A soft penalty with augmented-Lagrangian updates: a stiffer one makes the contact at
        # the tool's edge chatter in and out over Newton iterations (three times as many), and
        # the updates hold the penetration under its tolerance all the same.
        penalty_mpa_per_mm=max(top_e, 6.0 * top_e / max(stack.fine_mm, 1e-3)),
    )
    points: list[tuple[float, float, list[float], float]] = []
    # With a pad, the body feels the pressure where the pad meets its layer: the force the pad
    # cells put on the layer cells at the interface nodes, over the same tributary areas (the
    # interface plane is meshed like the top face). Without one, the contact pressure itself.
    interface: NDArray[np.int64] | None = None
    if pad is not None:
        t_layer = region.layer_thickness_mm
        tol = 1e-6 * max(stack.top_mm, 1.0)
        at_iface = np.flatnonzero(np.abs(nodes[:, 2] - t_layer) < tol)
        key = {(round(nodes[k, 0], 9), round(nodes[k, 1], 9)): int(k) for k in at_iface}
        interface = np.asarray(
            [key[(round(nodes[n, 0], 9), round(nodes[n, 1], 9))] for n in contact_ids],
            dtype=np.int64,
        )

    def record(
        factor: float,
        total: tuple[float, float, float],
        node_forces: FloatArray,
        layer_forces: FloatArray,
    ) -> None:
        depth = factor * (float(depth_mm) + gap) - gap
        if depth <= 0.0:
            return
        if interface is None:
            fz = -np.asarray(node_forces, dtype=np.float64)[
                :, 2
            ]  # pressing into the layer
        else:
            # The layer's own internal force at the interface balances what the pad puts on
            # it, which points down (negative z) where the pad presses.
            fz = -np.asarray(layer_forces, dtype=np.float64)[interface, 2]
        # A node carries load when it takes a thousandth of the largest nodal force or more
        # (the empty level beyond a pad passes on next to nothing, but not exactly zero).
        on = (fz > 1.0e-3 * max(float(fz.max(initial=0.0)), 1e-12)) & (node_area > 0.0)
        p = np.zeros(len(contact_ids))
        p[on] = fz[on] / node_area[on] * 100.0  # N/mm^2 -> N/cm^2
        peaks = [float(p[zone == k].max(initial=0.0)) for k in range(len(ZONES))]
        # A quarter of the face was solved: four times its force and area.
        points.append(
            (depth, -4.0 * float(total[2]), peaks, 4.0 * float(node_area[on].sum()))
        )
        if deadline is not None and time.perf_counter() > deadline and factor < 1.0:
            raise _OutOfTime

    labels = tool.zone_labels()

    def curves(
        failed: float | None, reason: str, solves: int, wall: float, late: bool
    ) -> list[ContactCurve]:
        return [
            ContactCurve(
                label=labels[name],
                depths_mm=tuple(pt[0] for pt in points),
                forces_n=tuple(pt[1] for pt in points),
                peak_pressures_n_per_cm2=tuple(pt[2][k] for pt in points),
                contact_areas_mm2=tuple(pt[3] for pt in points),
                wall_time_s=wall,
                failed_depth_mm=failed,
                failure_reason=reason,
                solves=solves,
                out_of_time=late,
            )
            for k, name in enumerate(ZONES)
        ]

    wall = 0.0
    solves = 0
    reason = ""
    for steps in (load_steps, 2 * load_steps):
        now = time.perf_counter()
        # The retry takes about twice the first try: start it only if that fits.
        need = 2.0 * wall if solves else expected_s
        if deadline is not None and (now > deadline or now + need > deadline):
            if solves == 0:
                return curves(float(depth_mm), _NO_TIME, 0, 0.0, True)
            return curves(
                float(depth_mm), f"{reason}; {_NO_TIME_RETRY}", solves, wall, True
            )
        saved = list(points)
        points.clear()
        if before_solve is not None:
            before_solve()  # charges the solve; may refuse when the budget is spent
        solves += 1
        t0 = time.perf_counter()
        try:
            res = solve_3d_sdf_contact(
                mesh,
                layer,
                dirichlet_bcs=held,
                indenter=indenter,
                load_steps=steps,
                max_al_iterations=20,
                penetration_tol_mm=max(2.0e-3, 0.01 * float(depth_mm)),
                # Residual in N: a ten-thousandth of a newton, far below the forces read here.
                solver_tolerance=1.0e-4,
                on_load_step=record,
                extra_materials=extra,
                cell_material_ids=None if pad is None else stack.cell_material_ids,
            )
        except _OutOfTime:
            wall += time.perf_counter() - t0
            if _reach(saved) > _reach(points):
                points[:] = saved  # the first try got further
            return curves(float(depth_mm), _STOPPED, solves, wall, True)
        wall += float(res.wall_time_s)
        if res.converged:
            return curves(None, "", solves, wall, False)
        reason = str(res.reason)
        if steps == 2 * load_steps and _reach(saved) > _reach(points):
            points[:] = saved
    return curves(float(depth_mm), reason, solves, wall, False)


def _depth_for(curve: ContactCurve, force_n: float) -> float:
    """A depth that reaches ``force_n``: the last secant extended (the layer stiffens as it is
    pressed, so this overshoots), a tenth more, and at least a fifth beyond the last depth."""
    d, f = curve.depths_mm, curve.forces_n
    slope = (f[-1] - f[-2]) / max(d[-1] - d[-2], 1e-12)
    reach = d[-1] + 1.1 * (force_n - f[-1]) / max(slope, 1e-12)
    return max(reach, 1.2 * d[-1])


def _merge(a: ContactCurve, b: ContactCurve) -> ContactCurve:
    """``a`` with the points of the deeper solve ``b`` beyond its last depth."""
    last = a.depths_mm[-1] if a.depths_mm else 0.0
    keep = [k for k, d in enumerate(b.depths_mm) if d > last * (1.0 + 1e-9)]
    return ContactCurve(
        label=a.label,
        depths_mm=a.depths_mm + tuple(b.depths_mm[k] for k in keep),
        forces_n=a.forces_n + tuple(b.forces_n[k] for k in keep),
        peak_pressures_n_per_cm2=a.peak_pressures_n_per_cm2
        + tuple(b.peak_pressures_n_per_cm2[k] for k in keep),
        contact_areas_mm2=a.contact_areas_mm2
        + tuple(b.contact_areas_mm2[k] for k in keep),
        wall_time_s=a.wall_time_s + b.wall_time_s,
        failed_depth_mm=b.failed_depth_mm,
        failure_reason=b.failure_reason,
        solves=a.solves + b.solves,
        out_of_time=b.out_of_time,
    )


# --- collision model ----------------------------------------------------------------------


def reduced_mass_kg(robot_kg: float, body_kg: float) -> float:
    """``mu = (1/m_R + 1/m_H)^-1``."""
    return 1.0 / (1.0 / robot_kg + 1.0 / body_kg)


@dataclass(frozen=True, slots=True)
class _Curve:
    depth: FloatArray
    force: FloatArray
    pressure: FloatArray
    energy: FloatArray  # N mm, area under force-depth

    @classmethod
    def of(cls, c: ContactCurve) -> _Curve:
        d = np.concatenate(([0.0], c.depths_mm))
        f = np.concatenate(([0.0], c.forces_n))
        p = np.concatenate(([0.0], c.peak_pressures_n_per_cm2))
        if np.any(np.diff(f) <= 0.0):
            raise ValueError(
                f"position {c.label!r}: the force does not grow with depth "
                f"({np.round(f, 4).tolist()} N); refine the mesh or change the depths"
            )
        e = np.concatenate(([0.0], np.cumsum(0.5 * (f[1:] + f[:-1]) * np.diff(d))))
        return cls(d, f, np.maximum.accumulate(p), e)

    @property
    def f_max(self) -> float:
        return float(self.force[-1])

    def pad_energy(self, force: float) -> float:
        """Energy stored in the pad at ``force`` (N mm), linear in depth beyond the last solve."""
        if force <= self.f_max:
            d = float(np.interp(force, self.force, self.depth))
            i = int(np.searchsorted(self.force, force, side="right")) - 1
            i = min(max(i, 0), len(self.force) - 2)
            return float(
                self.energy[i] + 0.5 * (self.force[i] + force) * (d - self.depth[i])
            )
        k = (self.force[-1] - self.force[-2]) / (self.depth[-1] - self.depth[-2])
        d = self.depth[-1] + (force - self.f_max) / k
        return float(
            self.energy[-1] + 0.5 * (self.f_max + force) * (d - self.depth[-1])
        )

    def pressure_at(self, force: float) -> float:
        if force <= self.f_max:
            return float(np.interp(force, self.force, self.pressure))
        slope = (self.pressure[-1] - self.pressure[-2]) / (
            self.force[-1] - self.force[-2]
        )
        return float(self.pressure[-1] + max(slope, 0.0) * (force - self.f_max))

    def force_at_pressure(self, pressure: float) -> float | None:
        """Smallest solved force at which the peak pressure reaches ``pressure``; None beyond."""
        if pressure > self.pressure[-1]:
            return None
        return float(np.interp(pressure, self.pressure, self.force))


def _kinetic_energy_nmm(mu_kg: float, speed_mm_s: float) -> float:
    """``mu v^2 / 2`` in N mm (mJ)."""
    return 0.5 * mu_kg * (speed_mm_s / 1000.0) ** 2 * 1000.0


def _force_needed(
    curve: ContactCurve, regions: Sequence[BodyRegionLimit], collision: Collision
) -> float | None:
    try:
        c = _Curve.of(curve)
    except ValueError:
        return None
    need = collision.clamp_force_n or 0.0
    for reg in regions:
        mu = reduced_mass_kg(collision.robot_mass_kg, reg.effective_mass_kg)
        energy = _kinetic_energy_nmm(mu, collision.speed_mm_s)
        need = max(need, _peak_force(c, energy, reg.spring_constant_n_per_mm))
    return need


def _energy(curve: _Curve, force: float, body_k: float) -> float:
    return curve.pad_energy(force) + force * force / (2.0 * body_k)


def _peak_force(curve: _Curve, energy_nmm: float, body_k: float) -> float:
    hi = max(curve.f_max, 1e-9)
    while _energy(curve, hi, body_k) < energy_nmm:
        hi *= 2.0
    lo = 0.0
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        if _energy(curve, mid, body_k) < energy_nmm:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def _speed_mm_s(energy_nmm: float, mu_kg: float) -> float:
    return math.sqrt(2.0 * energy_nmm * 1.0e-3 / mu_kg) * 1000.0


def assess(
    contact: ContactCurve, region: BodyRegionLimit, collision: Collision
) -> dict[str, Any]:
    """Transient and quasi-static verdicts for one position and body region."""
    curve = _Curve.of(contact)
    mu = reduced_mass_kg(collision.robot_mass_kg, region.effective_mass_kg)
    energy = _kinetic_energy_nmm(mu, collision.speed_mm_s)
    clamp_force_n = collision.clamp_force_n
    f_t = _peak_force(curve, energy, region.spring_constant_n_per_mm)
    p_t = curve.pressure_at(f_t)
    f_lim_t = region.transient_factor * region.max_force_n
    p_lim_t = region.transient_factor * region.max_pressure_n_per_cm2
    beyond = f_t > curve.f_max

    def verdict(force: float, pressure: float, f_lim: float, p_lim: float) -> str:
        within = force <= curve.f_max
        if force > f_lim or (
            pressure > p_lim and (within or curve.pressure[-1] > p_lim)
        ):
            return "fail"
        return "pass" if within else "beyond_solved_range"

    transient = {
        "peak_force_n": f_t,
        "peak_pressure_n_per_cm2": p_t,
        "force_limit_n": f_lim_t,
        "pressure_limit_n_per_cm2": p_lim_t,
        "energy_mj": energy,
        "reduced_mass_kg": mu,
        "extrapolated": beyond,
        "verdict": verdict(f_t, p_t, f_lim_t, p_lim_t),
    }
    # The highest speed: the force at which the first limit is reached, then the energy there.
    f_by_p = curve.force_at_pressure(p_lim_t)
    f_allow = f_lim_t if f_by_p is None else min(f_lim_t, f_by_p)
    lower_bound = f_by_p is None and f_lim_t > curve.f_max
    if lower_bound:
        f_allow = curve.f_max
    v_max = _speed_mm_s(_energy(curve, f_allow, region.spring_constant_n_per_mm), mu)
    out: dict[str, Any] = {
        "position": contact.label,
        "region": region.name,
        "transient": transient,
        "max_speed_mm_s": v_max,
        "max_speed_is_lower_bound": lower_bound,
        "limited_by": "pressure"
        if f_by_p is not None and f_by_p < f_lim_t
        else "force",
    }
    if clamp_force_n is not None:
        p_q = curve.pressure_at(clamp_force_n)
        out["quasi_static"] = {
            "force_n": clamp_force_n,
            "peak_pressure_n_per_cm2": p_q,
            "force_limit_n": region.max_force_n,
            "pressure_limit_n_per_cm2": region.max_pressure_n_per_cm2,
            "extrapolated": clamp_force_n > curve.f_max,
            "verdict": verdict(
                clamp_force_n, p_q, region.max_force_n, region.max_pressure_n_per_cm2
            ),
        }
    return out


@dataclass(frozen=True, slots=True)
class Collision:
    """How the robot meets the person: its effective mass, speed and clamping force."""

    robot_mass_kg: float
    speed_mm_s: float
    clamp_force_n: float | None = None

    def __post_init__(self) -> None:
        if not (math.isfinite(self.robot_mass_kg) and self.robot_mass_kg > 0.0):
            raise ValueError("the robot's effective mass must be positive")
        if not (math.isfinite(self.speed_mm_s) and self.speed_mm_s > 0.0):
            raise ValueError("the speed must be positive")
        if self.clamp_force_n is not None and not (
            math.isfinite(self.clamp_force_n) and self.clamp_force_n > 0.0
        ):
            raise ValueError("the clamping force must be positive")

    def document(self) -> dict[str, Any]:
        return {
            "robot_effective_mass_kg": self.robot_mass_kg,
            "speed_mm_s": self.speed_mm_s,
            "clamp_force_n": self.clamp_force_n,
        }


def evaluate_region(
    tool: ToolFace,
    region: BodyRegionLimit,
    collision: Collision,
    *,
    pad: Pad | None = None,
    depth_fraction: float = 0.2,
    before_solve: Callable[[], None] | None = None,
    deadline: float | None = None,
    expected_s: float = 0.0,
) -> dict[str, Any]:
    """Solve the tool on one region's layer and assess every zone of the face.

    ``deadline`` and ``expected_s`` as for :func:`contact_curve`; a deeper solve is expected
    to take as long as the first.
    """
    if not 0.05 <= depth_fraction <= 0.5:
        raise ValueError(
            "depth_fraction must lie between 0.05 and 0.5 of the layer's thickness"
        )
    top = region.layer_thickness_mm + (0.0 if pad is None else pad.thickness_mm)
    cap = 0.5 * top
    curves = contact_curve(
        tool,
        region,
        pad=pad,
        depth_mm=depth_fraction * top,
        before_solve=before_solve,
        deadline=deadline,
        expected_s=expected_s,
    )
    # Press deeper while the force of interest (the clamping force, the collision's peak force)
    # lies beyond the solved range, so that the verdict is read, not extrapolated.
    for _ in range(_MAX_EXTRA_DEPTHS):
        c0 = curves[0]
        if c0.failed_depth_mm is not None or len(c0.depths_mm) < 2 or c0.out_of_time:
            break
        need = _force_needed(c0, [region], collision)
        if need is None or need <= c0.forces_n[-1]:
            break
        deeper = min(_depth_for(c0, need), cap)
        if deeper <= c0.depths_mm[-1] * 1.01:
            break
        more = contact_curve(
            tool,
            region,
            pad=pad,
            depth_mm=deeper,
            before_solve=before_solve,
            deadline=deadline,
            expected_s=c0.wall_time_s / max(c0.solves, 1),
        )
        if more[0].out_of_time and not more[0].depths_mm:
            # No time to press deeper: keep what was solved, and say so.
            curves = [replace(c, out_of_time=True) for c in curves]
            break
        curves = [_merge(a, b) for a, b in zip(curves, more, strict=True)]
    rows: list[dict[str, Any]] = []
    unsolved: list[dict[str, Any]] = []
    c0 = curves[0]
    if len(c0.depths_mm) < 2:
        unsolved.append(
            {
                "region": region.name,
                "failed_depth_mm": c0.failed_depth_mm,
                "reason": c0.failure_reason or "too few converged load steps",
                "out_of_time": c0.out_of_time,
            }
        )
    else:
        for c in curves:
            if max(c.peak_pressures_n_per_cm2) <= 0.0:
                continue  # the zone never touched (a face narrower than the edge bands)
            try:
                rows.append(assess(c, region, collision))
            except ValueError as exc:
                unsolved.append(
                    {
                        "region": region.name,
                        "failed_depth_mm": None,
                        "reason": str(exc),
                        "out_of_time": False,
                    }
                )
    return {
        "region": region.name,
        "curves": [c.document() for c in curves],
        "rows": rows,
        "unsolved": unsolved,
        "fem_solves": c0.solves,
        "mesh_nodes": len(contact_stack(tool, region, pad).mesh.nodes),
        "out_of_time": c0.out_of_time,
        "solve_wall_time_s": c0.wall_time_s / max(c0.solves, 1),
    }


def check_contact(
    tool: ToolFace,
    regions: Sequence[BodyRegionLimit],
    collision: Collision,
    *,
    pad: Pad | None = None,
    depth_fraction: float = 0.2,
    before_solve: Callable[[], None] | None = None,
    deadline: float | None = None,
) -> dict[str, Any]:
    """Every body region: the curves, the assessed zones and the verdicts.

    A region the call had no time left for is listed under ``unsolved`` with
    ``out_of_time``; checking it on its own in another call settles it.
    """
    if not regions:
        raise ValueError("give at least one body region with its limits")
    per_region: list[dict[str, Any]] = []
    expected = 0.0
    for reg in regions:
        res = evaluate_region(
            tool,
            reg,
            collision,
            pad=pad,
            depth_fraction=depth_fraction,
            before_solve=before_solve,
            deadline=deadline,
            expected_s=expected,
        )
        expected = max(expected, float(res["solve_wall_time_s"]))
        per_region.append(res)
    rows = [row for pr in per_region for row in pr["rows"]]
    unsolved = [u for pr in per_region for u in pr["unsolved"]]
    summary = summarise(rows, regions)
    verdict = overall_verdict(summary) if summary else "unresolved"
    if unsolved and verdict != "fail":
        verdict = "unresolved"
    return {
        "verdict": verdict,
        "summary": summary,
        "tool": {
            "size_mm": [tool.width_mm, tool.length_mm],
            "axes": list(tool.axes),
            "edge_radius_mm": tool.edge_radius_mm,
            "pad": None if pad is None else pad.document(),
        },
        "zones": tool.zone_labels(),
        "regions": per_region,
        "rows": rows,
        "unsolved": unsolved,
        "fem_solves": sum(int(pr["fem_solves"]) for pr in per_region),
        "out_of_time": any(bool(pr["out_of_time"]) for pr in per_region),
    }


def summarise(
    rows: Sequence[Mapping[str, Any]], regions: Sequence[BodyRegionLimit]
) -> dict[str, Any]:
    """Per region: the worst position, the highest safe speed and an overall verdict."""
    out: dict[str, Any] = {}
    for reg in regions:
        mine = [r for r in rows if r["region"] == reg.name]
        if not mine:
            continue
        worst = max(
            mine,
            key=lambda r: (
                r["transient"]["peak_pressure_n_per_cm2"]
                / r["transient"]["pressure_limit_n_per_cm2"]
            ),
        )
        slowest = min(mine, key=lambda r: r["max_speed_mm_s"])
        verdicts = [r["transient"]["verdict"] for r in mine] + [
            r["quasi_static"]["verdict"] for r in mine if "quasi_static" in r
        ]
        overall = (
            "fail"
            if "fail" in verdicts
            else "unresolved"
            if "beyond_solved_range" in verdicts
            else "pass"
        )
        out[reg.name] = {
            "verdict": overall,
            "worst_position": worst["position"],
            "worst_pressure_ratio": worst["transient"]["peak_pressure_n_per_cm2"]
            / worst["transient"]["pressure_limit_n_per_cm2"],
            "max_speed_mm_s": slowest["max_speed_mm_s"],
            "max_speed_position": slowest["position"],
            "max_speed_is_lower_bound": slowest["max_speed_is_lower_bound"],
            "failing_positions": sorted(
                {
                    r["position"]
                    for r in mine
                    if r["transient"]["verdict"] == "fail"
                    or r.get("quasi_static", {}).get("verdict") == "fail"
                }
            ),
        }
    return out


def overall_verdict(summary: Mapping[str, Mapping[str, Any]]) -> str:
    verdicts = [s["verdict"] for s in summary.values()]
    if "fail" in verdicts:
        return "fail"
    return "unresolved" if "unresolved" in verdicts else "pass"


# --- redesign -----------------------------------------------------------------------------


def write_pad_step(
    path: Any,
    width_mm: float,
    length_mm: float,
    thickness_mm: float,
    edge_radius_mm: float,
) -> dict[str, Any]:
    """The rounded pad as a STEP solid (build123d, the ``[cad-occ]`` extra), or why not."""
    try:
        import build123d as b3d  # type: ignore[import-not-found,unused-ignore]
    except ImportError:
        return {
            "written": False,
            "reason": "build123d is not installed; install formamech[cad-occ] for the STEP file",
        }
    r = float(edge_radius_mm)
    align = (b3d.Align.MIN, b3d.Align.MIN, b3d.Align.MIN)
    if r <= 0.0:
        solid = b3d.Box(width_mm, length_mm, thickness_mm, align=align)
    else:
        # The rounded block is the set of points within r of an inner box: offset the inner box
        # (which reaches r below the back face) by r with round joins, then cut the back flat.
        inner = b3d.Pos(r, r, -r) * b3d.Box(
            width_mm - 2.0 * r, length_mm - 2.0 * r, thickness_mm, align=align
        )
        grown = b3d.offset(inner, amount=r, kind=b3d.Kind.ARC)
        solid = grown & b3d.Box(width_mm, length_mm, thickness_mm, align=align)
    b3d.export_step(solid, str(path))
    return {"written": True, "volume_mm3": float(solid.volume)}


PAD_THICKNESSES_MM: Final = (3.0, 5.0, 8.0)
PAD_MODULI_MPA: Final = (5.0, 2.0, 1.0)
EDGE_RADII_MM: Final = (1.0, 2.0, 3.0, 5.0)


def design_candidates(
    tool: ToolFace,
    *,
    edge_radii_mm: Sequence[float] = EDGE_RADII_MM,
    moduli_mpa: Sequence[float] = PAD_MODULI_MPA,
    thicknesses_mm: Sequence[float] = PAD_THICKNESSES_MM,
) -> list[tuple[float, Pad | None]]:
    """(edge radius, pad) to try, least change first: rounder edges, then a pad over the face,
    thin and stiff first (it changes the tool least and holds parts most firmly), softer, then
    thicker."""
    cap = 0.5 * min(tool.width_mm, tool.length_mm)
    radii = sorted({float(r) for r in edge_radii_mm if tool.edge_radius_mm < r <= cap})
    out: list[tuple[float, Pad | None]] = [(r, None) for r in radii]
    best_r = radii[-1] if radii else tool.edge_radius_mm
    mods = sorted({float(m) for m in moduli_mpa if m > 0.0}, reverse=True)
    thick = sorted({float(t) for t in thicknesses_mm if t > 0.0})
    for t in thick:
        out.extend((best_r, Pad(e, t)) for e in mods)
    return out


def _passes(result: Mapping[str, Any]) -> bool:
    rows = result["rows"]
    if result["unsolved"] or not rows:
        return False
    verdicts = [r["transient"]["verdict"] for r in rows] + [
        r["quasi_static"]["verdict"] for r in rows if "quasi_static" in r
    ]
    return all(v == "pass" for v in verdicts)


def redesign(
    tool: ToolFace,
    regions: Sequence[BodyRegionLimit],
    collision: Collision,
    *,
    region_order: Sequence[str] | None = None,
    edge_radii_mm: Sequence[float] = EDGE_RADII_MM,
    moduli_mpa: Sequence[float] = PAD_MODULI_MPA,
    thicknesses_mm: Sequence[float] = PAD_THICKNESSES_MM,
    max_candidates: int = 8,
    depth_fraction: float = 0.2,
    before_solve: Callable[[], None] | None = None,
    deadline: float | None = None,
    previous: Sequence[Mapping[str, Any]] = (),
) -> dict[str, Any]:
    """The first change to the tool face, least change first, that passes every region.

    Each candidate is tried on the region that failed worst first (``region_order``); only a
    candidate that passes there is tried on the others.

    Once ``deadline`` has passed no further candidate starts: the result says
    ``out_of_time`` and lists the candidates ``not_tried``. Entries of an earlier run's
    ``candidates_tried`` given as ``previous`` are taken over without solving again, so a
    run that ran out of time goes on where it stopped (an entry cut short is solved again).
    """
    if not 1 <= max_candidates <= 16:
        raise ValueError("max_candidates must lie between 1 and 16")
    by_name = {r.name: r for r in regions}
    order = [
        by_name[n] for n in (region_order or [r.name for r in regions]) if n in by_name
    ]
    order += [r for r in regions if r not in order]
    candidates = design_candidates(
        tool,
        edge_radii_mm=edge_radii_mm,
        moduli_mpa=moduli_mpa,
        thicknesses_mm=thicknesses_mm,
    )[:max_candidates]
    if not candidates:
        raise ValueError(
            "nothing to try: give edge radii larger than the face's current one, or pad moduli "
            "and thicknesses"
        )
    done = {
        _candidate_key(float(e["edge_radius_mm"]), e.get("pad")): e
        for e in previous
        if not e.get("out_of_time") and {"passes", "rows", "unsolved"} <= set(e)
    }
    tried: list[dict[str, Any]] = []
    chosen: dict[str, Any] | None = None
    not_tried: list[dict[str, Any]] = []
    late = False
    expected = 0.0
    for r, pad in candidates:
        pad_doc = None if pad is None else pad.document()
        earlier = done.get(_candidate_key(r, pad_doc))
        if earlier is None and (
            late or (deadline is not None and time.perf_counter() > deadline)
        ):
            late = True
            not_tried.append({"edge_radius_mm": r, "pad": pad_doc})
            continue
        if earlier is not None:
            kept: dict[str, Any] = {
                **dict(earlier),
                "fem_solves": 0,
                "from_earlier_run": True,
            }
            tried.append(kept)
            if kept["passes"]:
                chosen = kept
                break
            continue
        face = ToolFace(tool.width_mm, tool.length_mm, r, tool.axes)
        entry: dict[str, Any] = {
            "edge_radius_mm": r,
            "pad": pad_doc,
            "regions_checked": [],
            "rows": [],
            "unsolved": [],
            "fem_solves": 0,
            "out_of_time": False,
        }
        passed = True
        for reg in order:
            res = evaluate_region(
                face,
                reg,
                collision,
                pad=pad,
                depth_fraction=depth_fraction,
                before_solve=before_solve,
                deadline=deadline,
                expected_s=expected,
            )
            expected = max(expected, float(res["solve_wall_time_s"]))
            entry["fem_solves"] += int(res["fem_solves"])
            entry["out_of_time"] = bool(entry["out_of_time"] or res["out_of_time"])
            entry["regions_checked"].append(reg.name)
            entry["rows"].extend(res["rows"])
            entry["unsolved"].extend(res["unsolved"])
            if not _passes(res):
                passed = False
                break
        if entry["out_of_time"] and entry["fem_solves"] == 0:
            late = True  # no time to start it
            not_tried.append({"edge_radius_mm": r, "pad": pad_doc})
            continue
        entry["passes"] = passed
        entry["summary"] = summarise(entry["rows"], regions)
        tried.append(entry)
        if entry["out_of_time"]:
            late = True
        if passed:
            chosen = entry
            break
    return {
        "candidates_tried": tried,
        "found": chosen is not None,
        "design": chosen,
        "fem_solves": sum(int(c["fem_solves"]) for c in tried),
        "out_of_time": late and chosen is None,
        "not_tried": not_tried if chosen is None else [],
    }


def _candidate_key(r: float, pad: Mapping[str, Any] | None) -> str:
    return json.dumps({"r": round(r, 9), "pad": pad}, sort_keys=True)


def canonical_json(doc: Mapping[str, Any]) -> str:
    return json.dumps(doc, indent=2, sort_keys=True) + "\n"


def document_sha256(doc: Mapping[str, Any]) -> str:
    from piginot.contracts.canonical import canonical_json_bytes

    return hashlib.sha256(canonical_json_bytes(dict(doc))).hexdigest()


__all__ = (
    "CONTACT_CHECK_SCHEMA",
    "EDGE_RADII_MM",
    "PAD_DESIGN_SCHEMA",
    "PAD_MODULI_MPA",
    "PAD_THICKNESSES_MM",
    "REGION_FIELDS",
    "REMAINING_MEASUREMENTS",
    "SCOPE",
    "ZONES",
    "BodyRegionLimit",
    "Collision",
    "ContactCurve",
    "ContactStack",
    "FaceFrame",
    "Pad",
    "ToolFace",
    "assess",
    "check_contact",
    "contact_curve",
    "contact_stack",
    "design_candidates",
    "evaluate_region",
    "face_frame",
    "nodal_areas",
    "overall_verdict",
    "pad_material",
    "reduced_mass_kg",
    "redesign",
    "summarise",
    "write_pad_step",
)
