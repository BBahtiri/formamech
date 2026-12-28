"""The 6x6 stiffness of a part between the faces that hold it and the face that carries the load.

A soft finger, a compliant flange or a tool adapter is held on some faces and loaded on
another. For a robot model or a simulator the useful number is not one stress field but the
**interface stiffness**: the 6x6 matrix ``K`` that maps a small rigid motion of the loaded face
(three translations in mm, three rotations in rad about a reference point) to the wrench the
part pushes back with. It is what a MuJoCo, Isaac or Newton model needs to carry the part's
compliance.

Six linear solves on one sparse factorisation give it. The loaded faces move as one rigid body
(their nodes follow each unit motion exactly), the held faces keep the components the design
brief holds, the rest of the part is free. ``K[i, j]`` is the work-conjugate reaction of case
``j`` in direction ``i``; Betti's theorem makes it symmetric, and the symmetry error is reported.

The **elastic centre** is the point about which translation and rotation decouple best (the
translation-rotation block of the compliance is smallest in the least-squares sense). At that
point a model of three slide joints and three hinge joints along the principal axes reproduces
the part's compliance except for the coupling that is left, which is reported as a relative
error. Scope: small-strain linear elasticity of the meshed part; numerical verification of the
discrete model only, not an experimental validation.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Final

import numpy as np
from numpy.typing import NDArray
from scipy.sparse import coo_matrix, csc_matrix, csr_matrix  # type: ignore[import-untyped]
from scipy.sparse.linalg import splu  # type: ignore[import-untyped]

from piginot.fem.backend_3d import (
    TorchFemBackend3D,
    _tet_quadrature,
    face_node_indices_3d,
)
from piginot.geometry.mesh3d import CanonicalMesh3D

FloatArray = NDArray[np.float64]

INTERFACE_STIFFNESS_SCHEMA: Final = "formamech.interface-stiffness-6x6-v1"
DOF_LABELS: Final = ("ux", "uy", "uz", "rx", "ry", "rz")
_COMPONENTS: Final = {"x": 0, "y": 1, "z": 2}


@dataclass(frozen=True, slots=True)
class ElasticOperators3D:
    """Unit deviatoric and volumetric stiffness: ``K = G A_dev + K_bulk A_vol`` (mm, MPa)."""

    a_dev: csr_matrix
    a_vol: csr_matrix

    def stiffness(self, youngs_modulus_mpa: float, poisson_ratio: float) -> csr_matrix:
        if not (math.isfinite(youngs_modulus_mpa) and youngs_modulus_mpa > 0.0):
            raise ValueError("youngs_modulus_mpa must be positive")
        if not (-1.0 < poisson_ratio < 0.5):
            raise ValueError("poisson_ratio must lie in (-1, 0.5)")
        shear = youngs_modulus_mpa / (2.0 * (1.0 + poisson_ratio))
        bulk = youngs_modulus_mpa / (3.0 * (1.0 - 2.0 * poisson_ratio))
        return (shear * self.a_dev + bulk * self.a_vol).tocsr()


def elastic_operators_3d(mesh: CanonicalMesh3D) -> ElasticOperators3D:
    """Assemble the unit deviatoric and volumetric stiffness matrices of a TET4/TET10 mesh."""
    helper = TorchFemBackend3D()
    cells, d_phys, w_vol, _vols, rows, cols = helper._precompute_geometry(mesh)
    n_elem, n_loc = cells.shape
    n_dofs = 3 * len(mesh.nodes)
    # P[e,a,i,b,k] = sum_q w d_a,i d_b,k ; G[e,a,b] = sum_i P[e,a,i,b,i]
    p = np.einsum("eq,eqai,eqbk->eaibk", w_vol, d_phys, d_phys)
    g = np.einsum("eaibi->eab", p)
    k_dev = (
        np.einsum("ik,eab->eaibk", np.eye(3), g)
        + np.transpose(p, (0, 1, 4, 3, 2))
        - (2.0 / 3.0) * p
    )
    n_edof = 3 * n_loc

    def to_csr(k: FloatArray) -> csr_matrix:
        return coo_matrix(
            (k.reshape(n_elem, n_edof, n_edof).reshape(-1), (rows, cols)),
            shape=(n_dofs, n_dofs),
        ).tocsr()

    return ElasticOperators3D(a_dev=to_csr(k_dev), a_vol=to_csr(p))


def elastic_stress_3d(
    mesh: CanonicalMesh3D,
    displacement_mm: FloatArray,
    youngs_modulus_mpa: float,
    poisson_ratio: float,
) -> tuple[FloatArray, FloatArray, FloatArray]:
    """Stress (n, 3, 3) of an elastic part in MPa, where it is most exact.

    At the integration points of its elements: their places, their shares of the volume
    (mm^3) and the stress there.
    """
    cells, d_phys, w_vol, _ = TorchFemBackend3D()._element_geometry(mesh)
    slope = np.einsum(
        "eai,eqaj->eqij", np.asarray(displacement_mm).reshape(-1, 3)[cells], d_phys
    ).reshape(-1, 3, 3)
    strain = 0.5 * (slope + np.swapaxes(slope, 1, 2))
    shear = youngs_modulus_mpa / (2.0 * (1.0 + poisson_ratio))
    lame = 2.0 * shear * poisson_ratio / (1.0 - 2.0 * poisson_ratio)
    growth = np.trace(strain, axis1=1, axis2=2)
    stress = 2.0 * shear * strain + lame * growth[:, None, None] * np.eye(3)
    corners = np.asarray(mesh.nodes, dtype=np.float64)[cells[:, :4]]
    within, _ = _tet_quadrature(mesh.cell_type)
    # The edges of the elements are straight.
    points = corners[:, :1] + np.einsum(
        "qa,eai->eqi", within, corners[:, 1:] - corners[:, :1]
    )
    return points.reshape(-1, 3), w_vol.reshape(-1), np.asarray(stress)


def factor_symmetric(matrix: Any) -> Any:
    """Sparse LU of a symmetric stiffness: minimum-degree ordering on A + A^T, no pivoting."""
    a = csc_matrix(matrix)
    a.sort_indices()
    return splu(
        a,
        permc_spec="MMD_AT_PLUS_A",
        diag_pivot_thresh=0.0,
        options={"SymmetricMode": True},
    )


def _skew(r: FloatArray) -> FloatArray:
    return np.array(
        [[0.0, -r[2], r[1]], [r[2], 0.0, -r[0]], [-r[1], r[0], 0.0]], dtype=np.float64
    )


def shift_matrix(r_mm: FloatArray) -> FloatArray:
    """``A`` with ``d_p = A d_o`` for generalised displacements at ``p = o + r``."""
    a = np.eye(6, dtype=np.float64)
    a[:3, 3:] = -_skew(np.asarray(r_mm, dtype=np.float64))
    return a


@dataclass(frozen=True, slots=True)
class InterfaceStiffness:
    """6x6 interface stiffness at a reference point, and its decoupled spring model."""

    stiffness: FloatArray  # (6, 6) at reference_point_mm; N/mm, N/rad, N mm/rad
    reference_point_mm: FloatArray
    elastic_center_mm: FloatArray
    translation_axes: FloatArray  # (3, 3) columns: principal directions
    translation_stiffness_n_per_mm: FloatArray  # (3,)
    rotation_axes: FloatArray  # (3, 3) columns
    rotation_stiffness_n_mm_per_rad: FloatArray  # (3,)
    symmetry_error_rel: float
    spring_model_error_rel: float
    length_scale_mm: float
    youngs_modulus_mpa: float
    poisson_ratio: float
    held_faces: dict[str, tuple[str, ...]]
    interface_faces: tuple[str, ...]
    n_dofs: int

    def stiffness_at(self, point_mm: Sequence[float] | FloatArray) -> FloatArray:
        """The same stiffness expressed about another point (``K_p = A^-T K A^-1``)."""
        r = np.asarray(point_mm, dtype=np.float64) - self.reference_point_mm
        a_inv = np.linalg.inv(shift_matrix(r))
        out: FloatArray = a_inv.T @ self.stiffness @ a_inv
        return out

    def spring_model_stiffness(self) -> FloatArray:
        """6x6 stiffness of the slide and hinge springs, about the elastic centre."""
        c = np.zeros((6, 6), dtype=np.float64)
        t, r = self.translation_axes, self.rotation_axes
        c[:3, :3] = t @ np.diag(1.0 / self.translation_stiffness_n_per_mm) @ t.T
        c[3:, 3:] = r @ np.diag(1.0 / self.rotation_stiffness_n_mm_per_rad) @ r.T
        out: FloatArray = np.asarray(np.linalg.inv(c), dtype=np.float64)
        return out

    def document(self) -> dict[str, Any]:
        return {
            "schema": INTERFACE_STIFFNESS_SCHEMA,
            "dof_labels": list(DOF_LABELS),
            "units": {
                "translation": "mm",
                "rotation": "rad",
                "force": "N",
                "moment": "N mm",
                "stiffness_tt": "N/mm",
                "stiffness_tr": "N/rad",
                "stiffness_rr": "N mm/rad",
            },
            "reference_point_mm": [float(v) for v in self.reference_point_mm],
            "stiffness_6x6": [[float(v) for v in row] for row in self.stiffness],
            "elastic_center_mm": [float(v) for v in self.elastic_center_mm],
            "stiffness_6x6_at_elastic_center": [
                [float(v) for v in row]
                for row in self.stiffness_at(self.elastic_center_mm)
            ],
            "spring_model": {
                "translation_axes": [
                    [float(v) for v in self.translation_axes[:, i]] for i in range(3)
                ],
                "translation_stiffness_n_per_mm": [
                    float(v) for v in self.translation_stiffness_n_per_mm
                ],
                "rotation_axes": [
                    [float(v) for v in self.rotation_axes[:, i]] for i in range(3)
                ],
                "rotation_stiffness_n_mm_per_rad": [
                    float(v) for v in self.rotation_stiffness_n_mm_per_rad
                ],
                "relative_error": float(self.spring_model_error_rel),
                "length_scale_mm": float(self.length_scale_mm),
            },
            "symmetry_error_rel": float(self.symmetry_error_rel),
            "material": {
                "youngs_modulus_mpa": float(self.youngs_modulus_mpa),
                "poisson_ratio": float(self.poisson_ratio),
            },
            "held_faces": {k: list(v) for k, v in sorted(self.held_faces.items())},
            "interface_faces": list(self.interface_faces),
            "n_dofs": int(self.n_dofs),
        }


def _elastic_center(compliance: FloatArray) -> FloatArray:
    """Shift ``r`` that minimises the translation-rotation block of ``A C A^T``."""
    c_tr, c_rr = compliance[:3, 3:], compliance[3:, 3:]
    # (A C A^T)_tr = C_tr - S(r) C_rr, linear in r.
    cols = [(_skew(np.eye(3)[k]) @ c_rr).reshape(-1) for k in range(3)]
    design = np.stack(cols, axis=1)
    r, *_ = np.linalg.lstsq(design, c_tr.reshape(-1), rcond=None)
    return np.asarray(r, dtype=np.float64)


def _principal(block: FloatArray) -> tuple[FloatArray, FloatArray]:
    """Eigen-decomposition of a symmetric compliance block: axes (columns) and stiffnesses."""
    sym = 0.5 * (block + block.T)
    vals, vecs = np.linalg.eigh(sym)
    if np.any(vals <= 0.0):
        raise ValueError("the interface compliance is not positive definite")
    if np.linalg.det(vecs) < 0.0:
        vecs[:, 2] = -vecs[:, 2]
    return np.asarray(vecs, dtype=np.float64), np.asarray(1.0 / vals, dtype=np.float64)


def interface_stiffness_6x6(
    mesh: CanonicalMesh3D,
    *,
    held_faces: Mapping[str, Sequence[str]],
    interface_faces: Sequence[str],
    youngs_modulus_mpa: float,
    poisson_ratio: float,
    reference_point_mm: Sequence[float] | None = None,
    operators: ElasticOperators3D | None = None,
) -> InterfaceStiffness:
    """6x6 stiffness of the rigid ``interface_faces`` against the ``held_faces``.

    ``held_faces`` maps a face tag to the components it holds (``("x", "y", "z")`` for a
    clamp). The reference point defaults to the centroid of the interface nodes.
    """
    tags = set(mesh.semantic_face_tags)
    unknown = sorted((set(held_faces) | set(interface_faces)) - tags)
    if unknown:
        raise ValueError(f"the mesh has no face {', '.join(unknown)}")
    if not interface_faces:
        raise ValueError("name at least one loaded face as the interface")
    if not held_faces:
        raise ValueError("name at least one held face")
    nodes = np.asarray(mesh.nodes, dtype=np.float64)
    n_dofs = 3 * len(nodes)
    iface = np.asarray(
        face_node_indices_3d(mesh, tuple(interface_faces)), dtype=np.int64
    )
    fixed = np.zeros(n_dofs, dtype=bool)
    held_nodes: set[int] = set()
    for tag, comps in held_faces.items():
        if not comps:
            raise ValueError(f"held face {tag!r} holds no component")
        idx = np.asarray(face_node_indices_3d(mesh, (tag,)), dtype=np.int64)
        held_nodes.update(int(i) for i in idx)
        for comp in comps:
            if comp not in _COMPONENTS:
                raise ValueError(f"component {comp!r} must be x, y or z")
            fixed[3 * idx + _COMPONENTS[comp]] = True
    shared = held_nodes.intersection(int(i) for i in iface)
    if shared:
        raise ValueError(
            "the held faces and the loaded faces touch (they share "
            f"{len(shared)} nodes); the interface must be separate from the support"
        )
    for c in range(3):
        fixed[3 * iface + c] = True
    ref = (
        nodes[iface].mean(axis=0)
        if reference_point_mm is None
        else np.asarray(reference_point_mm, dtype=np.float64).reshape(3)
    )
    ops = operators or elastic_operators_3d(mesh)
    k_mat = ops.stiffness(youngs_modulus_mpa, poisson_ratio)
    free = np.nonzero(~fixed)[0]
    fixed_idx = np.nonzero(fixed)[0]
    factor = factor_symmetric(k_mat[free][:, free])
    k_free_fixed = k_mat[free][:, fixed_idx]

    rel = nodes[iface] - ref
    unit_motions: list[FloatArray] = []
    for j in range(6):
        motion: FloatArray = np.zeros((len(iface), 3), dtype=np.float64)
        if j < 3:
            motion[:, j] = 1.0
        else:
            motion = np.asarray(np.cross(np.eye(3)[j - 3], rel), dtype=np.float64)
        unit_motions.append(motion)

    stiff = np.zeros((6, 6), dtype=np.float64)
    for j, case in enumerate(unit_motions):
        u_full = np.zeros(n_dofs, dtype=np.float64)
        for c in range(3):
            u_full[3 * iface + c] = case[:, c]
        u_full[free] = factor.solve(-(k_free_fixed @ u_full[fixed_idx]))
        reaction = (k_mat @ u_full).reshape(-1, 3)[iface]
        for i, w in enumerate(unit_motions):
            stiff[i, j] = float(np.sum(reaction * w))
    if not np.all(np.isfinite(stiff)):
        raise ValueError("the interface stiffness is not finite")
    norm = float(np.linalg.norm(stiff))
    symmetry = float(np.linalg.norm(stiff - stiff.T)) / norm
    stiff_sym = 0.5 * (stiff + stiff.T)
    try:
        compliance = np.asarray(np.linalg.inv(stiff_sym), dtype=np.float64)
    except np.linalg.LinAlgError as exc:
        raise ValueError(
            "the part can move as a rigid body: the held faces do not hold it in all "
            "six directions"
        ) from exc
    if np.min(np.linalg.eigvalsh(stiff_sym)) <= 0.0:
        raise ValueError(
            "the interface stiffness is not positive definite: the held faces do not hold "
            "the part in all six directions"
        )
    r = _elastic_center(compliance)
    shift = shift_matrix(r)
    c_center = shift @ compliance @ shift.T
    t_axes, t_stiff = _principal(c_center[:3, :3])
    r_axes, r_stiff = _principal(c_center[3:, 3:])
    span = nodes.max(axis=0) - nodes.min(axis=0)
    length = float(np.linalg.norm(span))
    scale = np.diag([1.0, 1.0, 1.0, length, length, length])
    model_c = np.zeros((6, 6), dtype=np.float64)
    model_c[:3, :3] = c_center[:3, :3]
    model_c[3:, 3:] = c_center[3:, 3:]
    err = float(
        np.linalg.norm(scale @ (model_c - c_center) @ scale, 2)
        / np.linalg.norm(scale @ c_center @ scale, 2)
    )
    return InterfaceStiffness(
        stiffness=stiff_sym,
        reference_point_mm=ref,
        elastic_center_mm=ref + r,
        translation_axes=t_axes,
        translation_stiffness_n_per_mm=t_stiff,
        rotation_axes=r_axes,
        rotation_stiffness_n_mm_per_rad=r_stiff,
        symmetry_error_rel=symmetry,
        spring_model_error_rel=err,
        length_scale_mm=length,
        youngs_modulus_mpa=float(youngs_modulus_mpa),
        poisson_ratio=float(poisson_ratio),
        held_faces={k: tuple(v) for k, v in held_faces.items()},
        interface_faces=tuple(interface_faces),
        n_dofs=n_dofs,
    )


__all__ = (
    "DOF_LABELS",
    "INTERFACE_STIFFNESS_SCHEMA",
    "ElasticOperators3D",
    "InterfaceStiffness",
    "elastic_operators_3d",
    "elastic_stress_3d",
    "factor_symmetric",
    "interface_stiffness_6x6",
    "shift_matrix",
)
