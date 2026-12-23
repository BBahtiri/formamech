"""Linear response library of a part: one factorization, many load cases.

The stiffness is the tangent of FormaMech's own 3D solid kernel at the
undeformed state (``TorchFemBackend3D``, the kernel behind
``fem.solve_3d_solid``), so a reconstructed field and an exact solve of the same
load agree to solver precision inside the small-strain range. Each unit load
(1 N along x, y or z spread evenly over a face, or 1 MPa pressure on it) costs
one back-substitution.

The sensor operator maps the nodal displacement vector to what each sensor
reads: displacement along a direction at a point, or normal strain along a
direction averaged over the gage length.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Final

import numpy as np
from numpy.typing import NDArray
from scipy.sparse import csr_matrix  # type: ignore[import-untyped]
from scipy.sparse.linalg import splu  # type: ignore[import-untyped]
from scipy.spatial import cKDTree  # type: ignore[import-untyped]

from piginot.fem.backend_3d import (
    TorchFemBackend3D,
    TractionBC3D,
    _tet_shape_grads_ref,
    assemble_surface_tractions_3d,
    face_node_indices_3d,
)
from piginot.fem.tangent_assembly_3d import (
    TangentPattern3D,
    assemble_hyperelastic_3d,
)
from piginot.fem.thermo_mechanical_3d import tet_shape_values_ref
from piginot.geometry.mesh3d import CanonicalMesh3D
from piginot.identify.contracts import ObservationError, SensorReading

FloatArray = NDArray[np.float64]

# A point is accepted inside a tetrahedron when its smallest barycentric
# coordinate is above this. Surface sensors sit on faceted curved faces, so a
# small negative value is allowed and clipped.
_BARY_TOLERANCE: Final = -0.15
_GAGE_POINTS: Final = 5
# A gage point counts when it is at most this fraction of the median edge length
# further outside the mesh than the gage centre.
_OVERHANG_FRACTION: Final = 0.05
_DIRECTIONS: Final = ("x", "y", "z")


def parse_support(spec: str) -> tuple[str, tuple[str, ...]]:
    """Split a held face into its tag and the directions it holds.

    ``"face-0035"`` is clamped (x, y and z held). ``"face-0051:yz"`` is a pin or a
    roller that holds only y and z, so the face may slide along x.
    """
    tag, sep, tail = spec.rpartition(":")
    if sep and tail and set(tail) <= set(_DIRECTIONS) and len(set(tail)) == len(tail):
        return tag, tuple(c for c in _DIRECTIONS if c in tail)
    return spec, _DIRECTIONS


def describe_support(spec: str) -> str:
    """``face-0035`` for a clamp, ``face-0051 (y, z held)`` for a partial support."""
    tag, comps = parse_support(spec)
    return tag if comps == _DIRECTIONS else f"{tag} ({', '.join(comps)} held)"


def face_areas_mm2(mesh: CanonicalMesh3D) -> dict[str, float]:
    pts = np.asarray(mesh.nodes, dtype=np.float64)
    tris = np.asarray(mesh.surface_triangles, dtype=np.int64)
    a, b, c = pts[tris[:, 0]], pts[tris[:, 1]], pts[tris[:, 2]]
    tri_area = 0.5 * np.linalg.norm(np.cross(b - a, c - a), axis=1)
    return {
        tag: float(np.sum(tri_area[list(idx)]))
        for tag, idx in mesh.semantic_face_tags.items()
    }


def face_mean_normals(mesh: CanonicalMesh3D) -> dict[str, FloatArray]:
    """Area-weighted outward unit normal of every tagged face."""
    pts = np.asarray(mesh.nodes, dtype=np.float64)
    tris = np.asarray(mesh.surface_triangles, dtype=np.int64)
    a, b, c = pts[tris[:, 0]], pts[tris[:, 1]], pts[tris[:, 2]]
    cross = np.cross(b - a, c - a)
    out: dict[str, FloatArray] = {}
    for tag, idx in mesh.semantic_face_tags.items():
        v = np.sum(cross[list(idx)], axis=0)
        n = float(np.linalg.norm(v))
        out[tag] = v / n if n > 0.0 else np.array([0.0, 0.0, 1.0])
    return out


def von_mises_from_voigt(s: FloatArray) -> FloatArray:
    """von Mises stress of Voigt stresses ``(..., 6)`` ordered xx, yy, zz, yz, xz, xy."""
    sxx, syy, szz, syz, sxz, sxy = (s[..., k] for k in range(6))
    val = 0.5 * ((sxx - syy) ** 2 + (syy - szz) ** 2 + (szz - sxx) ** 2) + 3.0 * (
        syz**2 + sxz**2 + sxy**2
    )
    return np.asarray(np.sqrt(np.maximum(val, 0.0)), dtype=np.float64)


@dataclass(frozen=True, slots=True)
class LoadColumn:
    """One unit load: 1 N along ``component`` over ``face_tag``, or 1 MPa pressure on it."""

    face_tag: str
    kind: str  # "force" or "pressure"
    component: str = ""  # "x", "y" or "z" for a force

    @property
    def key(self) -> str:
        return f"{self.face_tag}:{self.kind}{':' + self.component if self.component else ''}"


@dataclass
class LinearPartModel:
    """Linear-elastic model of a meshed part on its supports, factorized once.

    ``clamped_faces`` lists the held faces: a plain tag is clamped, ``tag:yz``
    holds only the named directions (a pin or a roller).
    """

    mesh: CanonicalMesh3D
    youngs_modulus_mpa: float
    poisson_ratio: float
    clamped_faces: tuple[str, ...]
    _cache: dict[str, tuple[FloatArray, FloatArray]] = field(
        default_factory=dict, repr=False
    )

    def __post_init__(self) -> None:
        from piginot.certify.part_check import neo_hookean_material_spec

        e_mod = float(self.youngs_modulus_mpa)
        nu = float(self.poisson_ratio)
        if not (math.isfinite(e_mod) and e_mod > 0.0):
            raise ValueError("Young's modulus must be positive")
        if not (math.isfinite(nu) and -1.0 < nu < 0.5):
            raise ValueError("Poisson's ratio must lie in (-1, 0.5)")
        if not self.clamped_faces:
            raise ObservationError("the part needs at least one held face")
        held = [parse_support(s) for s in self.clamped_faces]
        unknown = sorted({t for t, _ in held} - set(self.mesh.semantic_face_tags))
        if unknown:
            raise ObservationError(f"unknown held face(s): {', '.join(unknown)}")
        self.lame_lambda = e_mod * nu / ((1.0 + nu) * (1.0 - 2.0 * nu))
        self.lame_mu = e_mod / (2.0 * (1.0 + nu))
        backend = TorchFemBackend3D()
        cells, d_phys, w_vol, cell_vols = backend._element_geometry(self.mesh)
        self._cells = cells
        self._d_phys = d_phys
        self._w_vol = w_vol
        self._cell_vols = cell_vols
        self.n_nodes = len(self.mesh.nodes)
        self.n_dofs = 3 * self.n_nodes
        _, k_mat, _, _, _, _ = assemble_hyperelastic_3d(
            np.zeros(self.n_dofs, dtype=np.float64),
            cells,
            d_phys,
            w_vol,
            TangentPattern3D.from_cells(cells, self.n_nodes),
            neo_hookean_material_spec(e_mod, nu),
        )
        k_sym = (0.5 * (k_mat + k_mat.T)).tocsr()
        constrained = np.zeros(self.n_dofs, dtype=bool)
        for tag, comps in held:
            for nid in face_node_indices_3d(self.mesh, (tag,)):
                for c in comps:
                    constrained[3 * nid + _DIRECTIONS.index(c)] = True
        self._free = np.nonzero(~constrained)[0]
        if self._free.size == 0:
            raise ObservationError("every node of the part is held")
        _require_no_free_motion(
            np.asarray(self.mesh.nodes, dtype=np.float64), constrained
        )
        self._lu = splu(k_sym[self._free][:, self._free].tocsc())
        self._areas = face_areas_mm2(self.mesh)
        self._normals = face_mean_normals(self.mesh)

    @property
    def held_tags(self) -> tuple[str, ...]:
        """The tags of the held faces, without the directions."""
        return tuple(dict.fromkeys(parse_support(s)[0] for s in self.clamped_faces))

    # -- loads --------------------------------------------------------------------------

    def face_area_mm2(self, tag: str) -> float:
        return self._areas[tag]

    def face_normal(self, tag: str) -> FloatArray:
        return self._normals[tag]

    def load_vector(self, column: LoadColumn) -> FloatArray:
        tag = column.face_tag
        if tag not in self.mesh.semantic_face_tags:
            raise ObservationError(f"unknown face {tag!r}")
        area = self._areas[tag]
        if area <= 1.0e-12:
            raise ObservationError(f"face {tag!r} has no area to carry a load")
        t: FloatArray
        if column.kind == "force":
            t = np.zeros(3)
            t["xyz".index(column.component)] = 1.0 / area
        elif column.kind == "pressure":
            t = np.asarray(-self._normals[tag], dtype=np.float64)
        else:
            raise ValueError(f"unknown load kind {column.kind!r}")
        bc = TractionBC3D(
            name=f"unit_{tag}"[:64],
            face_tags=(tag,),
            traction_mpa=(float(t[0]), float(t[1]), float(t[2])),
        )
        return assemble_surface_tractions_3d(self.mesh, (bc,)).reshape(-1)

    def solve(self, load: FloatArray) -> FloatArray:
        u = np.zeros(self.n_dofs, dtype=np.float64)
        u[self._free] = self._lu.solve(np.asarray(load, dtype=np.float64)[self._free])
        return u

    def response(self, column: LoadColumn) -> tuple[FloatArray, FloatArray]:
        """Displacement ``(n_dofs,)`` and nodal Voigt stress ``(n_nodes, 6)`` of one unit load."""
        key = column.key
        if key not in self._cache:
            u = self.solve(self.load_vector(column))
            self._cache[key] = (u, self.nodal_stress(u))
        return self._cache[key]

    # -- fields ---------------------------------------------------------------------------

    def nodal_stress(self, u_flat: FloatArray) -> FloatArray:
        """Small-strain Cauchy stress projected to the nodes (volume-weighted), Voigt order."""
        u_elem = u_flat.reshape(-1, 3)[self._cells]
        grad = np.einsum("eni,eqnj->eqij", u_elem, self._d_phys)
        eps = 0.5 * (grad + np.swapaxes(grad, -1, -2))
        tr = np.trace(eps, axis1=-2, axis2=-1)
        sig = 2.0 * self.lame_mu * eps + self.lame_lambda * tr[
            ..., None, None
        ] * np.eye(3)
        w = self._w_vol
        cell_sig = np.einsum("eq,eqij->eij", w, sig) / np.sum(w, axis=1)[:, None, None]
        voigt = np.stack(
            (
                cell_sig[:, 0, 0],
                cell_sig[:, 1, 1],
                cell_sig[:, 2, 2],
                cell_sig[:, 1, 2],
                cell_sig[:, 0, 2],
                cell_sig[:, 0, 1],
            ),
            axis=-1,
        )
        num = np.zeros((self.n_nodes, 6))
        den = np.zeros(self.n_nodes)
        n_loc = self._cells.shape[1]
        vols = self._cell_vols
        np.add.at(
            num,
            self._cells.reshape(-1),
            np.repeat(voigt * vols[:, None], n_loc, axis=0),
        )
        np.add.at(den, self._cells.reshape(-1), np.repeat(vols, n_loc))
        return np.asarray(num / np.maximum(den, 1.0e-30)[:, None], dtype=np.float64)

    def strain_tensors(self, voigt_stress: FloatArray) -> FloatArray:
        """Small strain tensors ``(n, 3, 3)`` of Voigt stresses ``(n, 6)`` under the linear law."""
        e_mod = float(self.youngs_modulus_mpa)
        nu = float(self.poisson_ratio)
        s = voigt_stress
        tr = s[:, 0] + s[:, 1] + s[:, 2]
        tensor = np.zeros((s.shape[0], 3, 3))
        tensor[:, 0, 0], tensor[:, 1, 1], tensor[:, 2, 2] = s[:, 0], s[:, 1], s[:, 2]
        tensor[:, 1, 2] = tensor[:, 2, 1] = s[:, 3]
        tensor[:, 0, 2] = tensor[:, 2, 0] = s[:, 4]
        tensor[:, 0, 1] = tensor[:, 1, 0] = s[:, 5]
        return np.asarray(
            ((1.0 + nu) * tensor - nu * tr[:, None, None] * np.eye(3)) / e_mod,
            dtype=np.float64,
        )

    def max_principal_strain(self, voigt_stress: FloatArray) -> float:
        """Largest absolute principal strain of nodal stresses under the linear law."""
        eig = np.linalg.eigvalsh(self.strain_tensors(voigt_stress))
        return float(np.max(np.abs(eig))) if eig.size else 0.0


# -- sensor operator ------------------------------------------------------------------------


def _require_no_free_motion(nodes: FloatArray, constrained: NDArray[np.bool_]) -> None:
    """Refuse supports that leave the part free to slide or spin as a rigid body."""
    centre = nodes.mean(axis=0)
    r = nodes - centre
    scale = float(np.max(np.abs(r))) or 1.0
    modes = np.zeros((3 * len(nodes), 6))
    for k in range(3):
        modes[k::3, k] = 1.0
    # Rotations about x, y and z: u = w x r, scaled so every mode is of order one.
    modes[1::3, 3], modes[2::3, 3] = -r[:, 2] / scale, r[:, 1] / scale
    modes[0::3, 4], modes[2::3, 4] = r[:, 2] / scale, -r[:, 0] / scale
    modes[0::3, 5], modes[1::3, 5] = -r[:, 1] / scale, r[:, 0] / scale
    held = modes[constrained]
    sv = np.linalg.svd(held, compute_uv=False) if held.size else np.zeros(1)
    if sv.size < 6 or sv[-1] < 1.0e-8 * max(sv[0], 1.0e-300):
        raise ObservationError(
            "the supports leave the part free to move as a rigid body; hold more "
            "faces or more directions"
        )


@dataclass(frozen=True)
class SensorOperator:
    """Sparse map from the nodal displacement vector to the sensor readings."""

    matrix: csr_matrix
    located: tuple[int, ...]  # number of gage points found inside the part, per reading
    distance_outside_mm: tuple[float, ...]

    def apply(self, u_flat: FloatArray) -> FloatArray:
        return np.asarray(self.matrix @ u_flat, dtype=np.float64)


class PointLocator:
    """Finds the tetrahedron that holds a point, with a tolerance for faceted curved faces."""

    def __init__(self, mesh: CanonicalMesh3D) -> None:
        self.mesh = mesh
        self.nodes = np.asarray(mesh.nodes, dtype=np.float64)
        self.cells = np.asarray(mesh.cells, dtype=np.int64)
        corners = self.nodes[self.cells[:, :4]]
        self.corners = corners
        self.tree = cKDTree(corners.mean(axis=1))
        t = np.stack(
            (
                corners[:, 1] - corners[:, 0],
                corners[:, 2] - corners[:, 0],
                corners[:, 3] - corners[:, 0],
            ),
            axis=-1,
        )
        self.inv_t = np.linalg.inv(t)
        edges = np.linalg.norm(corners[:, 1] - corners[:, 0], axis=1)
        self.h = float(np.median(edges)) if edges.size else 1.0

    def locate(self, p: FloatArray) -> tuple[int, FloatArray, float] | None:
        k = min(48, len(self.cells))
        _, idx = self.tree.query(p, k=k)
        idx = np.atleast_1d(idx)
        lam123 = np.einsum(
            "eij,ej->ei", self.inv_t[idx], p[None, :] - self.corners[idx, 0]
        )
        lam = np.concatenate((1.0 - lam123.sum(axis=1, keepdims=True), lam123), axis=1)
        score = lam.min(axis=1)
        best = int(np.argmax(score))
        if score[best] < _BARY_TOLERANCE:
            return None
        lam_b = np.clip(lam[best], 0.0, None)
        lam_b = lam_b / lam_b.sum()
        projected = lam_b @ self.corners[idx[best]]
        return int(idx[best]), lam_b, float(np.linalg.norm(projected - p))

    def inside(self, p: FloatArray, tol_mm: float) -> bool:
        """Whether ``p`` lies in the part or at most ``tol_mm`` outside it."""
        hit = self.locate(p)
        return hit is not None and hit[2] <= tol_mm

    def shape(self, cell: int, lam: FloatArray) -> tuple[FloatArray, FloatArray]:
        """``N (n_loc,)`` and ``dN/dX (n_loc, 3)`` at barycentric ``lam`` in ``cell``."""
        xi = lam[1:][None, :]
        ctype = self.mesh.cell_type
        n_val = tet_shape_values_ref(ctype, xi)[0]
        d_ref = _tet_shape_grads_ref(ctype, xi)[0]
        x_e = self.nodes[self.cells[cell]]
        jac = np.einsum("ni,na->ia", x_e, d_ref)
        d_phys = d_ref @ np.linalg.inv(jac)
        return n_val, d_phys


def build_sensor_operator(
    mesh: CanonicalMesh3D, readings: Sequence[SensorReading]
) -> SensorOperator:
    """The sensor operator of ``readings`` on ``mesh``; refuses a sensor that is not on the part."""
    loc = PointLocator(mesh)
    n_dofs = 3 * len(mesh.nodes)
    rows: list[int] = []
    cols: list[int] = []
    vals: list[float] = []
    found: list[int] = []
    outside: list[float] = []
    for i, r in enumerate(readings):
        p0 = np.asarray(r.position_mm, dtype=np.float64)
        d = np.asarray(r.direction, dtype=np.float64)
        centre = loc.locate(p0)
        if centre is None:
            raise ObservationError(
                f"sensor {r.sensor_id!r} at {tuple(round(v, 3) for v in r.position_mm)} mm "
                "is not on the part; check the position unit and the coordinate frame"
            )
        if r.kind == "strain" and r.gage_length_mm > 0.0:
            ts = np.linspace(-0.5, 0.5, _GAGE_POINTS) * r.gage_length_mm
            points = [p0 + t * d for t in ts]
        else:
            points = [p0]
        # A gage end that overhangs an edge measures nothing: only the length of the
        # grid that lies on the part counts. The margin keeps a gage on a faceted
        # curved face whole.
        end_tol = centre[2] + _OVERHANG_FRACTION * loc.h
        acc: dict[int, float] = {}
        n_in = 0
        worst = 0.0
        for p in points:
            hit = loc.locate(p)
            if hit is None or hit[2] > end_tol:
                continue
            cell, lam, dist = hit
            n_in += 1
            worst = max(worst, dist)
            n_val, d_phys = loc.shape(cell, lam)
            nodes = loc.cells[cell]
            for a, nid in enumerate(nodes):
                if r.kind == "displacement":
                    coef = n_val[a] * d
                else:
                    coef = d * float(d_phys[a] @ d)
                for c in range(3):
                    if coef[c] != 0.0:
                        key = 3 * int(nid) + c
                        acc[key] = acc.get(key, 0.0) + float(coef[c])
        for key, v in acc.items():
            rows.append(i)
            cols.append(key)
            vals.append(v / n_in)
        found.append(n_in)
        outside.append(worst)
    mat = csr_matrix((vals, (rows, cols)), shape=(len(readings), n_dofs))
    return SensorOperator(
        matrix=mat, located=tuple(found), distance_outside_mm=tuple(outside)
    )


def response_summary(model: LinearPartModel) -> Mapping[str, Any]:
    return {
        "n_nodes": model.n_nodes,
        "n_dofs": model.n_dofs,
        "cell_type": model.mesh.cell_type.value,
        "clamped_faces": list(model.clamped_faces),
        "youngs_modulus_mpa": float(model.youngs_modulus_mpa),
        "poisson_ratio": float(model.poisson_ratio),
    }


__all__ = (
    "LinearPartModel",
    "LoadColumn",
    "PointLocator",
    "SensorOperator",
    "build_sensor_operator",
    "face_areas_mm2",
    "face_mean_normals",
    "response_summary",
    "von_mises_from_voigt",
)
