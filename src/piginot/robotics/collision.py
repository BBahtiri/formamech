"""Self-collision: capsules around each link, and the clearance between links that can touch.

Every collision shape of a link is covered by one capsule (a segment with a radius). A capsule
is convex, so a capsule that holds every vertex of a shape holds the whole shape: the
clearances here are never larger than the true ones between the shapes the robot file gives.
They can be smaller, because a capsule is rounder than a box or a mesh.

Which pairs are checked follows what URDF and MJCF tools do by default: links on the same
rigid body never move against each other, a body and its parent touch at their joint by design,
and pairs that already overlap with every joint at its home position are taken as touching by
design too (a hip cover around the pelvis). A run can also name the pose it starts from: the
robot is really there, so capsules that overlap there are overshoot, not contact. Every other
pair of shapes is checked.

Mesh shapes are read from STL (binary or ASCII) or OBJ files and covered by up to six
capsules, so a torso is not one big ball.
"""

from __future__ import annotations

import math
import struct
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Final

import numpy as np
from numpy.typing import NDArray

from piginot.robotics.robot_model import LinkGeometry, RobotModel, Transform

if TYPE_CHECKING:
    from piginot.robotics.rigid_body import KinematicTree

FloatArray = NDArray[np.float64]

MM_PER_M: Final = 1000.0
MAX_MESH_FILE_BYTES: Final = 64 * 1024 * 1024
MAX_MESH_VERTICES: Final = 2_000_000
MESH_SUFFIXES: Final = (".stl", ".obj")


class MeshReadError(ValueError):
    """A collision mesh could not be read."""


# ----------------------------------------------------------------------------------------------
# Mesh files
# ----------------------------------------------------------------------------------------------


def read_mesh_triangles(path: Path) -> FloatArray:
    """The triangles of an STL (binary or ASCII) or OBJ file, in the file's units: ``(T, 3, 3)``."""
    size = path.stat().st_size
    if size > MAX_MESH_FILE_BYTES:
        raise MeshReadError(
            f"{path.name} is {size} bytes; the limit is {MAX_MESH_FILE_BYTES}"
        )
    data = path.read_bytes()
    suffix = path.suffix.lower()
    if suffix == ".stl":
        pts = _stl_vertices(data)
    elif suffix == ".obj":
        pts = _obj_triangles(data)
    else:
        raise MeshReadError(
            f"{path.name}: only STL and OBJ meshes are read for collision shapes"
        )
    if pts.shape[0] < 3:
        raise MeshReadError(f"{path.name} has no triangles")
    if not np.all(np.isfinite(pts)):
        raise MeshReadError(f"{path.name} has vertices that are not finite numbers")
    return pts[: pts.shape[0] // 3 * 3].reshape(-1, 3, 3)


def _stl_vertices(data: bytes) -> FloatArray:
    if len(data) >= 84:
        (count,) = struct.unpack_from("<I", data, 80)
        if len(data) == 84 + 50 * count:
            if 3 * count > MAX_MESH_VERTICES:
                raise MeshReadError(f"the STL has {count} triangles; too many")
            rec = np.dtype(
                [
                    ("normal", "<f4", 3),
                    ("v", "<f4", (3, 3)),
                    ("attr", "<u2"),
                ]
            )
            tri = np.frombuffer(data, dtype=rec, count=count, offset=84)
            return np.asarray(tri["v"].reshape(-1, 3), dtype=np.float64)
    text = data.decode("ascii", errors="replace")
    if not text.lstrip().lower().startswith("solid"):
        raise MeshReadError("not a binary STL (size does not match) nor an ASCII STL")
    rows: list[list[float]] = []
    for line in text.splitlines():
        parts = line.split()
        if len(parts) == 4 and parts[0].lower() == "vertex":
            rows.append([float(v) for v in parts[1:]])
            if len(rows) > MAX_MESH_VERTICES:
                raise MeshReadError("the STL has too many vertices")
    return np.asarray(rows, dtype=np.float64).reshape(-1, 3)


def _obj_triangles(data: bytes) -> FloatArray:
    """OBJ faces as triangle corners (polygons fanned), vertices only."""
    verts: list[list[float]] = []
    corners: list[list[float]] = []
    for line in data.decode("utf-8", errors="replace").splitlines():
        parts = line.split()
        if len(parts) >= 4 and parts[0] == "v":
            verts.append([float(v) for v in parts[1:4]])
        elif len(parts) >= 4 and parts[0] == "f":
            idx = []
            for token in parts[1:]:
                k = int(token.split("/")[0])
                k = k - 1 if k > 0 else len(verts) + k
                if not 0 <= k < len(verts):
                    raise MeshReadError(
                        "an OBJ face names a vertex that does not exist"
                    )
                idx.append(k)
            for m in range(1, len(idx) - 1):
                corners.extend((verts[idx[0]], verts[idx[m]], verts[idx[m + 1]]))
        if len(corners) > MAX_MESH_VERTICES or len(verts) > MAX_MESH_VERTICES:
            raise MeshReadError("the OBJ has too many vertices")
    return np.asarray(corners, dtype=np.float64).reshape(-1, 3)


def mesh_candidates(reference: str, robot_dir: Path) -> list[Path]:
    """Where a mesh named in a robot file may sit, relative to the robot file's folder.

    ``package://pkg/meshes/a.stl`` is looked for as ``meshes/a.stl`` and ``pkg/meshes/a.stl``
    next to the robot file and one folder up (the usual ``pkg/urdf/robot.urdf`` layout).
    Absolute paths and other URL schemes are not followed.
    """
    ref = reference.strip().replace("\\", "/")
    if not ref:
        return []
    if ref.startswith("package://"):
        rest = ref[len("package://") :]
        pkg, _, inner = rest.partition("/")
        rels = [inner, rest] if inner else [rest]
        bases = [robot_dir, robot_dir.parent]
        return [b / r for r in rels for b in bases]
    if "://" in ref or ref.startswith("/") or (len(ref) > 1 and ref[1] == ":"):
        return []
    return [robot_dir / ref]


def find_mesh(reference: str, robot_dir: Path, root: Path) -> Path | None:
    """The first candidate that exists and stays inside ``root`` (the project), or ``None``."""
    root = root.resolve()
    for cand in mesh_candidates(reference, robot_dir):
        resolved = cand.resolve()
        try:
            resolved.relative_to(root)
        except ValueError:
            continue
        if resolved.is_file():
            return resolved
    return None


# ----------------------------------------------------------------------------------------------
# Capsules
# ----------------------------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class Capsule:
    """A segment ``a``-``b`` with a radius, in a link's frame (metres)."""

    a: tuple[float, float, float]
    b: tuple[float, float, float]
    radius_m: float

    @property
    def length_m(self) -> float:
        return float(np.linalg.norm(np.subtract(self.b, self.a)))


def _vec(v: FloatArray) -> tuple[float, float, float]:
    return (float(v[0]), float(v[1]), float(v[2]))


def _capsule_along(points: FloatArray, centre: FloatArray, axis: FloatArray) -> Capsule:
    """The thinnest capsule on the line ``centre + t axis`` that holds every point."""
    rel = points - centre
    t = rel @ axis
    d = np.linalg.norm(rel - t[:, None] * axis[None, :], axis=1)
    r = float(d.max())
    slack = np.sqrt(np.maximum(r * r - d * d, 0.0))
    t0 = float(np.min(t + slack))
    t1 = float(np.max(t - slack))
    if t0 > t1:  # short and fat: a sphere around the middle holds it
        mid = centre + 0.5 * (t0 + t1) * axis
        r = float(np.linalg.norm(points - mid, axis=1).max())
        return Capsule(_vec(mid), _vec(mid), r)
    return Capsule(_vec(centre + t0 * axis), _vec(centre + t1 * axis), r)


def fit_capsule(points: FloatArray) -> Capsule:
    """A capsule that holds every point, along whichever principal axis gives the least volume.

    Because a capsule is convex, it then holds the convex hull of the points as well.
    """
    pts = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    if pts.shape[0] == 0:
        raise ValueError("a capsule needs at least one point")
    mean = pts.mean(axis=0)
    if pts.shape[0] == 1:
        return Capsule(_vec(mean), _vec(mean), 0.0)
    _, vecs = np.linalg.eigh(np.cov((pts - mean).T))
    # Centre the axis on the bounding box in the principal frame, not on the mean: a mesh with
    # fine detail on one side pulls the mean there and the radius up.
    local = (pts - mean) @ vecs
    centre = mean + vecs @ (0.5 * (local.min(axis=0) + local.max(axis=0)))
    best: Capsule | None = None
    best_vol = math.inf
    for k in range(3):
        cap = _capsule_along(pts, centre, vecs[:, k])
        vol = math.pi * cap.radius_m**2 * (cap.length_m + 4.0 / 3.0 * cap.radius_m)
        if vol < best_vol:
            best, best_vol = cap, vol
    assert best is not None
    return best


def capsule_geometry(cap: Capsule, *, mesh_file: str = "") -> LinkGeometry:
    """The capsule as a link geometry: along the local z axis, centred at ``origin``."""
    a, b = np.asarray(cap.a), np.asarray(cap.b)
    length = float(np.linalg.norm(b - a))
    z = (b - a) / length if length > 1.0e-12 else np.array([0.0, 0.0, 1.0])
    helper = np.array([1.0, 0.0, 0.0]) if abs(z[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
    x = np.cross(helper, z)
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    rot = np.column_stack([x, y, z])
    return LinkGeometry(
        "capsule",
        Transform.from_arrays(rot, 0.5 * (a + b)),
        (float(cap.radius_m), length),
        mesh_file=mesh_file,
    )


def capsule_of_geometry(geom: LinkGeometry) -> Capsule | None:
    """A capsule that holds ``geom`` (in the link frame), or ``None`` for an unread mesh."""
    o = geom.origin
    s = geom.size_m
    if geom.kind == "sphere":
        c = o.p
        return Capsule(_vec(c), _vec(c), float(s[0]))
    if geom.kind in ("capsule", "cylinder"):
        # A cylinder is held by the capsule on its own axis with its own radius.
        h = 0.5 * float(s[1])
        a = o.apply(np.array([0.0, 0.0, -h]))
        b = o.apply(np.array([0.0, 0.0, h]))
        return Capsule(_vec(a), _vec(b), float(s[0]))
    if geom.kind in ("box", "ellipsoid"):
        half = (
            0.5 * np.asarray(s[:3], dtype=np.float64)
            if geom.kind == "box"
            else np.asarray(s[:3], dtype=np.float64)
        )
        corners = (
            np.array(
                [[sx, sy, sz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)],
                dtype=np.float64,
            )
            * half[None, :]
        )
        return fit_capsule((o.r @ corners.T).T + o.p[None, :])
    return None


def _volume(cap: Capsule) -> float:
    return math.pi * cap.radius_m**2 * (cap.length_m + 4.0 / 3.0 * cap.radius_m)


def _refine(
    tri: FloatArray, parts: int = 12, max_triangles: int = 400_000
) -> FloatArray:
    """Split long triangles (4 to 1 at the edge midpoints) until no edge is longer than the
    mesh size over ``parts``. CAD meshes have long slivers that would land in both halves of a
    split and keep each half as wide as the whole."""
    pts = tri.reshape(-1, 3)
    limit = float(np.linalg.norm(pts.max(axis=0) - pts.min(axis=0))) / parts
    for _ in range(8):
        edge = np.linalg.norm(tri - np.roll(tri, 1, axis=1), axis=2).max(axis=1)
        long = edge > limit
        if not np.any(long) or tri.shape[0] + 3 * int(long.sum()) > max_triangles:
            break
        a, b, c = tri[long, 0], tri[long, 1], tri[long, 2]
        ab, bc, ca = 0.5 * (a + b), 0.5 * (b + c), 0.5 * (c + a)
        split = np.concatenate(
            [
                np.stack([a, ab, ca], 1),
                np.stack([ab, b, bc], 1),
                np.stack([ca, bc, c], 1),
                np.stack([ab, bc, ca], 1),
            ]
        )
        tri = np.concatenate([tri[~long], split])
    return tri


def _rough_capsule(tri: FloatArray, points: int = 3000) -> Capsule:
    corners = tri.reshape(-1, 3)
    return fit_capsule(corners[:: max(1, corners.shape[0] // points)])


def fit_capsules(triangles: FloatArray, max_capsules: int = 6) -> list[Capsule]:
    """A few capsules whose union holds every triangle of a mesh surface.

    One capsule around a whole torso is mostly air and would swallow an arm that hangs next to
    it. The triangles of the largest capsule are split in two (at the median or the middle of their
    centres, along whichever principal axis gives the smaller pair), and the set with the least total
    volume is kept (a further capsule must save a tenth of the volume). Each capsule holds all
    corners of its triangles, so it holds those triangles too.
    """
    tri = _refine(np.asarray(triangles, dtype=np.float64).reshape(-1, 3, 3))
    groups = [tri]
    caps = [fit_capsule(tri.reshape(-1, 3))]
    best_caps, best_total = list(caps), _volume(caps[0])
    # Split greedily up to the cap count and keep the set with the least total volume: a blob
    # such as a torso only gets smaller after two splits, not one.
    while len(caps) < max_capsules:
        k = int(np.argmax([_volume(c) for c in caps]))
        part = groups[k]
        if part.shape[0] < 2:
            break
        centres = part.mean(axis=1)
        _, vecs = np.linalg.eigh(np.cov((centres - centres.mean(axis=0)).T))
        best: tuple[float, FloatArray, FloatArray, Capsule, Capsule] | None = None
        for axis in vecs.T:
            t = centres @ axis
            # Fine detail crowds triangles into one corner, so the median alone can cut off a
            # sliver; the middle of the span is tried as well.
            for cut in (float(np.median(t)), 0.5 * float(t.min() + t.max())):
                lo, hi = part[t <= cut], part[t > cut]
                if lo.shape[0] == 0 or hi.shape[0] == 0:
                    continue
                # Candidates are compared on a thinned set of corners; the chosen split is
                # fitted on all of them below, so the capsules still hold every triangle.
                c_lo, c_hi = _rough_capsule(lo), _rough_capsule(hi)
                vol = _volume(c_lo) + _volume(c_hi)
                if best is None or vol < best[0]:
                    best = (vol, lo, hi, c_lo, c_hi)
        if best is None:
            break
        _, lo, hi, _, _ = best
        c_lo, c_hi = fit_capsule(lo.reshape(-1, 3)), fit_capsule(hi.reshape(-1, 3))
        groups[k : k + 1] = [lo, hi]
        caps[k : k + 1] = [c_lo, c_hi]
        total = sum(_volume(c) for c in caps)
        if total < 0.9 * best_total:
            best_caps, best_total = list(caps), total
    return best_caps


def mesh_capsules(
    geom: LinkGeometry, triangles: FloatArray, max_capsules: int = 6
) -> tuple[LinkGeometry, ...]:
    """Capsule geometries that hold a mesh shape (its scale and placement applied)."""
    scale = np.asarray(geom.size_m[:3] if geom.size_m else (1.0, 1.0, 1.0))
    pts = triangles.reshape(-1, 3) * scale[None, :]
    pts = (geom.origin.r @ pts.T).T + geom.origin.p[None, :]
    return tuple(
        capsule_geometry(c, mesh_file=geom.mesh_file)
        for c in fit_capsules(pts.reshape(-1, 3, 3), max_capsules)
    )


# ----------------------------------------------------------------------------------------------
# Distance between segments
# ----------------------------------------------------------------------------------------------


def segment_distance(
    p1: FloatArray, q1: FloatArray, p2: FloatArray, q2: FloatArray
) -> FloatArray:
    """Distance between segments ``p1 q1`` and ``p2 q2``, broadcast over leading axes.

    Closest points as in Ericson, *Real-Time Collision Detection*, section 5.1.9, written
    without branches so a whole batch of pairs and configurations goes at once.
    """
    eps = 1.0e-18
    d1 = q1 - p1
    d2 = q2 - p2
    r = p1 - p2
    a = np.einsum("...i,...i->...", d1, d1)
    e = np.einsum("...i,...i->...", d2, d2)
    f = np.einsum("...i,...i->...", d2, r)
    c = np.einsum("...i,...i->...", d1, r)
    b = np.einsum("...i,...i->...", d1, d2)
    a_ok = a > eps
    e_ok = e > eps
    safe_a = np.where(a_ok, a, 1.0)
    safe_e = np.where(e_ok, e, 1.0)
    denom = a * e - b * b
    s = np.where(
        denom > eps * np.maximum(a * e, eps),
        np.clip((b * f - c * e) / np.where(denom > 0, denom, 1.0), 0.0, 1.0),
        0.0,
    )
    t = (b * s + f) / safe_e
    s = np.where(t < 0.0, np.clip(-c / safe_a, 0.0, 1.0), s)
    s = np.where(t > 1.0, np.clip((b - c) / safe_a, 0.0, 1.0), s)
    t = np.clip(t, 0.0, 1.0)
    # Degenerate segments (points).
    s = np.where(a_ok, s, 0.0)
    t = np.where(a_ok, t, np.clip(f / safe_e, 0.0, 1.0))
    s = np.where(a_ok & ~e_ok, np.clip(-c / safe_a, 0.0, 1.0), s)
    t = np.where(e_ok, t, 0.0)
    c1 = p1 + s[..., None] * d1
    c2 = p2 + t[..., None] * d2
    return np.asarray(np.linalg.norm(c1 - c2, axis=-1), dtype=np.float64)


# ----------------------------------------------------------------------------------------------
# The checker
# ----------------------------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class _Shape:
    link: str
    body: int
    a: FloatArray  # in the body frame (metres)
    b: FloatArray
    radius_m: float


class SelfCollision:
    """Capsule clearance between the robot's links that can touch, batched over configurations.

    Only collision shapes count. The shapes a link is drawn with are often cut to look right,
    not to hold the link (a wrist drawn as two cylinders that overlap when it turns), so a robot
    file without collision shapes gets no self-collision check, and :attr:`shape_sources` says
    how many links had shapes and how many had a mesh that could not be read.
    """

    def __init__(
        self,
        model: RobotModel,
        tree: KinematicTree,
        *,
        start: FloatArray | None = None,
    ) -> None:
        """``start`` is a pose the robot is really in (where a run begins): pairs whose capsules
        overlap there are capsule overshoot, not contact, and are left out like those at home.
        """
        self.tree = tree
        shapes: list[_Shape] = []
        sources: dict[str, int] = {"collision": 0, "unread_mesh": 0}
        for link in model.links:
            frame = tree.frames.get(link.name)
            if frame is None or not link.collision:
                continue
            caps = [c for c in (capsule_of_geometry(g) for g in link.collision) if c]
            if len(caps) < len(link.collision):
                sources["unread_mesh"] += 1
            if not caps:
                continue
            sources["collision"] += 1
            for cap in caps:
                shapes.append(
                    _Shape(
                        link.name,
                        frame.body,
                        frame.offset.apply(np.asarray(cap.a)),
                        frame.offset.apply(np.asarray(cap.b)),
                        cap.radius_m,
                    )
                )
        self.shapes = tuple(shapes)
        self.shape_sources: Mapping[str, int] = sources
        parent = tree.parent

        def adjacent(i: int, j: int) -> bool:
            return (i >= 0 and parent[i] == j) or (j >= 0 and parent[j] == i)

        candidates = [
            (i, j)
            for i in range(len(shapes))
            for j in range(i + 1, len(shapes))
            if shapes[i].body != shapes[j].body
            and not adjacent(shapes[i].body, shapes[j].body)
        ]
        self._ia = np.array([p[0] for p in candidates], dtype=np.int64)
        self._ib = np.array([p[1] for p in candidates], dtype=np.int64)
        self.pairs_skipped_same_or_adjacent = len(shapes) * (
            len(shapes) - 1
        ) // 2 - len(candidates)
        self.pairs_touching_at_home = self._drop_touching(model.home_configuration())
        self.pairs_touching_at_start: tuple[str, ...] = ()
        if start is not None:
            self.pairs_touching_at_start = self._drop_touching(
                np.asarray(start, dtype=np.float64)
            )

    def _drop_touching(self, q: FloatArray) -> tuple[str, ...]:
        if self._ia.size == 0:
            return ()
        keep = self._pair_clearance(q[None, :])[0] > 0.0
        names = tuple(
            sorted(
                {
                    _pair_name(self.shapes[int(i)].link, self.shapes[int(j)].link)
                    for i, j in zip(self._ia[~keep], self._ib[~keep], strict=True)
                }
            )
        )
        self._ia, self._ib = self._ia[keep], self._ib[keep]
        return names

    @property
    def pair_count(self) -> int:
        return int(self._ia.size)

    def _endpoints(self, q: FloatArray) -> tuple[FloatArray, FloatArray]:
        import torch

        r, p = self.tree.body_poses(torch.as_tensor(np.asarray(q, dtype=np.float64)))
        rn, pn = r.numpy(), p.numpy()  # (B, n, 3, 3), (B, n, 3)
        bsz = rn.shape[0]
        a = np.empty((bsz, len(self.shapes), 3))
        b = np.empty((bsz, len(self.shapes), 3))
        for k, sh in enumerate(self.shapes):
            if sh.body < 0:
                a[:, k], b[:, k] = sh.a, sh.b
            else:
                rot, pos = rn[:, sh.body], pn[:, sh.body]
                a[:, k] = pos + rot @ sh.a
                b[:, k] = pos + rot @ sh.b
        return a, b

    def _pair_clearance(self, q: FloatArray) -> FloatArray:
        """Clearance of each checked pair (mm): ``(B, P)``."""
        q2 = np.atleast_2d(np.asarray(q, dtype=np.float64))
        if self._ia.size == 0:
            return np.zeros((q2.shape[0], 0))
        a, b = self._endpoints(q2)
        radii = np.array([s.radius_m for s in self.shapes])
        dist = segment_distance(
            a[:, self._ia], b[:, self._ia], a[:, self._ib], b[:, self._ib]
        )
        gap = dist - radii[self._ia][None, :] - radii[self._ib][None, :]
        return np.asarray(gap * MM_PER_M, dtype=np.float64)

    def clearance_mm(self, q: FloatArray) -> FloatArray:
        """Smallest clearance (mm) over the checked pairs, per configuration: ``(B,)``.

        ``+inf`` when no pair is checked.
        """
        pc = self._pair_clearance(q)
        if pc.shape[1] == 0:
            return np.full(pc.shape[0], math.inf)
        return np.asarray(pc.min(axis=1), dtype=np.float64)

    def closest(self, q: FloatArray) -> tuple[float, tuple[str, str] | None]:
        """Smallest clearance (mm) at one configuration and the two links it is between."""
        pc = self._pair_clearance(np.asarray(q, dtype=np.float64)[None, :])[0]
        if pc.size == 0:
            return math.inf, None
        k = int(np.argmin(pc))
        return float(pc[k]), (
            self.shapes[int(self._ia[k])].link,
            self.shapes[int(self._ib[k])].link,
        )

    def summary(self) -> dict[str, Any]:
        return {
            "pairs_checked": self.pair_count,
            "pairs_touching_at_home": list(self.pairs_touching_at_home),
            "pairs_touching_at_start": list(self.pairs_touching_at_start),
            "shape_sources": dict(self.shape_sources),
        }

    def report(self, path: Sequence[FloatArray] | FloatArray) -> dict[str, Any]:
        """Clearance along a joint path: the minimum, where it is, and the first contact."""
        qs = np.atleast_2d(np.asarray(path, dtype=np.float64))
        clear = self.clearance_mm(qs)
        doc = self.summary()
        if self.pair_count == 0:
            doc.update(
                min_clearance_mm=None,
                closest_links=None,
                at_step=None,
                first_contact_step=None,
                in_collision=False,
            )
            return doc
        k = int(np.argmin(clear))
        value, pair = self.closest(qs[k])
        hits = np.flatnonzero(clear < 0.0)
        doc.update(
            min_clearance_mm=value,
            closest_links=list(pair) if pair else None,
            at_step=k,
            first_contact_step=int(hits[0]) if hits.size else None,
            in_collision=bool(hits.size),
        )
        return doc


def _pair_name(a: str, b: str) -> str:
    return " / ".join(sorted((a, b)))


def boundary_triangles(nodes: FloatArray, tets: NDArray[np.int64]) -> FloatArray:
    """The outer faces of a tetrahedral mesh as triangle corners: ``(T, 3, 3)``."""
    t = np.asarray(tets, dtype=np.int64).reshape(-1, 4)
    faces = np.concatenate(
        [t[:, [0, 1, 2]], t[:, [0, 1, 3]], t[:, [0, 2, 3]], t[:, [1, 2, 3]]]
    )
    _, index, counts = np.unique(
        np.sort(faces, axis=1), axis=0, return_index=True, return_counts=True
    )
    outer = faces[index[counts == 1]]
    return np.asarray(np.asarray(nodes, dtype=np.float64)[outer], dtype=np.float64)


def attach_mesh_capsules(
    model: RobotModel, robot_dir: Path, root: Path
) -> tuple[RobotModel, list[str]]:
    """Replace each mesh collision shape with the capsule that holds the mesh file's vertices.

    Meshes are looked for next to the robot file (see :func:`mesh_candidates`) and only inside
    ``root``. A mesh that cannot be found or read is left out, and the returned notes say so.
    """
    from dataclasses import replace

    notes: list[str] = []
    missing: list[str] = []
    cache: dict[str, FloatArray] = {}
    links = []
    for link in model.links:
        shapes: list[LinkGeometry] = []
        for g in link.collision:
            if g.kind != "mesh":
                shapes.append(g)
                continue
            path = find_mesh(g.mesh_file, robot_dir, root)
            if path is None:
                missing.append(f"{link.name} ({g.mesh_file})")
                continue
            key = str(path)
            if key not in cache:
                try:
                    cache[key] = read_mesh_triangles(path)
                except (MeshReadError, ValueError, OSError) as err:
                    notes.append(
                        f"collision mesh {g.mesh_file!r} of {link.name}: {err}"
                    )
                    continue
            shapes.extend(mesh_capsules(g, cache[key]))
        links.append(replace(link, collision=tuple(shapes)))
    if missing:
        notes.append(
            "collision meshes not found next to the robot file, so these links have no "
            "collision shape (upload the mesh folder with the robot file): "
            + "; ".join(missing[:6])
            + ("..." if len(missing) > 6 else "")
        )
    return replace(
        model, links=tuple(links), warnings=tuple(model.warnings) + tuple(notes)
    ), notes
