"""Stress in a part that rides on a moving robot link: twelve unit load cases, one factorisation.

A part fixed to a robot link (a bracket, a sensor mount, an end-effector finger) is loaded by its own
inertia and weight and by whatever it carries. When the part is stiff next to how fast the load
changes (see :attr:`InertialStressBasis.first_frequency_hz`), it moves with the link as a rigid
body, and every material point at ``x`` (part frame, mm) feels the same field

    a(x) - g = (a_o - g) + M x,   M = S(alpha) + S(omega)^2,

where ``a_o - g`` is the specific force at the frame origin, ``omega`` and ``alpha`` the link's
angular velocity and acceleration and ``S`` the cross-product matrix. The d'Alembert body force
is ``b(x) = -rho (a(x) - g)``. A point mass carried on the tool faces adds ``-m (a(c) - g)`` at its
centre ``c``. Both are linear in the twelve numbers ``(a_o - g, M)``, so with the mount faces held
the stress anywhere is ``sigma(x, t) = sum_k c_k(t) S_k(x)`` with twelve unit stress fields
``S_k`` from one factorisation of the stiffness. Superposition is exact for the linear model.

The consistent load of the body force is ``-M_mass a_nodal`` (the acceleration field is linear, so
the finite element space holds it exactly). The carried mass's force and moment about the tool
faces' centroid are spread over the tool-face nodes as a rigid-body-consistent distribution (RBE3
with equal weights), which is statically exact but makes stress right at the tool faces depend on
the mesh.

Under each of the twelve loads the part also has a frequency at which it swings back from the shape
that load gives it (:attr:`InertialStressBasis.load_frequencies_hz`), from Rayleigh's quotient
``f u / (u M u)`` of that shape ``u``. For a load that bends the part as its first mode does, it is
the first natural frequency within about a percent.

Scope: small-strain linear elasticity, the mount faces rigidly held, quasi-static stress fields (a
caller that wants the part's own vibration passes the loads through oscillators at these
frequencies). Numerical verification of the discrete model only.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, replace
from typing import Any, Final

import numpy as np
from numpy.typing import NDArray
from scipy.sparse.linalg import LinearOperator, eigsh  # type: ignore[import-untyped]

from piginot.fem.backend_3d import _tet_shape_grads_ref, face_node_indices_3d
from piginot.fem.interface_stiffness_3d import (
    ElasticOperators3D,
    elastic_operators_3d,
    factor_symmetric,
)
from piginot.fem.modal_3d import assemble_3d_mass_matrix
from piginot.geometry.mesh3d import CanonicalMesh3D, CellType3D

FloatArray = NDArray[np.float64]
IntArray = NDArray[np.int64]

COEFFICIENT_LABELS: Final = (
    "ax",
    "ay",
    "az",
    "m_xx",
    "m_xy",
    "m_xz",
    "m_yx",
    "m_yy",
    "m_yz",
    "m_zx",
    "m_zy",
    "m_zz",
)
"""The twelve load coefficients: ``a_o - g`` in m/s^2, then ``M`` row by row in 1/s^2."""
VOIGT_LABELS: Final = ("xx", "yy", "zz", "yz", "xz", "xy")
_MM_PER_M: Final = 1000.0
_CORNER_XI: Final = np.array(
    [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
    dtype=np.float64,
)


def load_coefficients(
    omega: FloatArray, alpha: FloatArray, specific_force: FloatArray
) -> FloatArray:
    """The twelve coefficients ``(T, 12)`` from ``omega``, ``alpha`` and ``a_o - g`` ``(T, 3)``.

    Inputs are in the part frame, in rad/s, rad/s^2 and m/s^2.
    """
    w = np.asarray(omega, dtype=np.float64).reshape(-1, 3)
    al = np.asarray(alpha, dtype=np.float64).reshape(-1, 3)
    sf = np.asarray(specific_force, dtype=np.float64).reshape(-1, 3)
    m = np.zeros((w.shape[0], 3, 3), dtype=np.float64)
    m[:, 0, 1], m[:, 0, 2], m[:, 1, 2] = -al[:, 2], al[:, 1], -al[:, 0]
    m[:, 1, 0], m[:, 2, 0], m[:, 2, 1] = al[:, 2], -al[:, 1], al[:, 0]
    # S(w)^2 = w w^T - |w|^2 I
    m += np.einsum("ti,tj->tij", w, w) - np.einsum("ti,ti->t", w, w)[
        :, None, None
    ] * np.eye(3)
    return np.hstack((sf, m.reshape(-1, 9)))


def acceleration_field_mm_s2(coefficients: FloatArray, x_mm: FloatArray) -> FloatArray:
    """``a(x) - g`` in mm/s^2 at points ``(P, 3)`` for one coefficient vector ``(12,)``."""
    c = np.asarray(coefficients, dtype=np.float64).reshape(12)
    return (
        _MM_PER_M * c[:3][None, :]
        + np.asarray(x_mm, dtype=np.float64) @ c[3:].reshape(3, 3).T
    )


def von_mises(stress_voigt: FloatArray) -> FloatArray:
    """Von Mises stress of Voigt stresses ``(..., 6)`` ordered xx, yy, zz, yz, xz, xy."""
    s = np.asarray(stress_voigt, dtype=np.float64)
    sxx, syy, szz, syz, sxz, sxy = (s[..., k] for k in range(6))
    out: FloatArray = np.sqrt(
        np.maximum(
            0.5 * ((sxx - syy) ** 2 + (syy - szz) ** 2 + (szz - sxx) ** 2)
            + 3.0 * (syz**2 + sxz**2 + sxy**2),
            0.0,
        )
    )
    return out


@dataclass(frozen=True, slots=True)
class InertialStressBasis:
    """Twelve unit stress fields of a part held at its mount, at its corner nodes."""

    corner_nodes: IntArray  # (Nc,) node index in the mesh
    positions_mm: FloatArray  # (Nc, 3)
    stress: FloatArray  # (12, Nc, 6) MPa per unit coefficient
    displacement_mm: FloatArray  # (12, N, 3) per unit coefficient, every node
    on_interface: NDArray[np.bool_]  # (Nc,) on a mount or tool face
    mount_faces: tuple[str, ...]
    tool_faces: tuple[str, ...]
    mass_t: float
    payload_t: float
    payload_point_mm: tuple[float, float, float] | None
    first_frequency_hz: float | None
    load_frequencies_hz: (
        FloatArray  # (12,) at which the part rings after each unit load
    )
    load_work_n_mm: FloatArray  # (12,) of each unit load over the deflection it causes
    n_dofs: int
    cell_type: str

    def stress_at(self, coefficients: FloatArray) -> FloatArray:
        """Stress ``(T, Nc, 6)`` (MPa) at the corner nodes for coefficients ``(T, 12)``."""
        c = np.asarray(coefficients, dtype=np.float64).reshape(-1, 12)
        out: FloatArray = np.einsum("tk,knv->tnv", c, self.stress)
        return out


def _dofs(nodes: IntArray) -> IntArray:
    return (3 * nodes[:, None] + np.arange(3)[None, :]).reshape(-1)


def _carried_mass_forces(
    nodes_mm: FloatArray,
    tool: IntArray,
    force_n: FloatArray,
    point_mm: FloatArray,
) -> FloatArray:
    """Nodal forces ``(len(tool), 3)`` on the tool nodes equal to ``force_n`` acting at ``point_mm``.

    Equal weights; the moment about the tool nodes' centroid is carried by ``lambda x r_i`` with
    ``J lambda = moment``, ``J = sum(|r|^2 I - r r^T)``, so the forces sum to ``force_n`` and their
    moment is the moment of ``force_n`` at ``point_mm``.
    """
    pts = nodes_mm[tool]
    centre = pts.mean(axis=0)
    r = pts - centre
    moment = np.cross(point_mm - centre, force_n)
    j = np.einsum("ni,ni->", r, r) * np.eye(3) - r.T @ r
    lam = np.linalg.lstsq(j, moment, rcond=None)[0]
    out: FloatArray = force_n[None, :] / len(tool) + np.cross(lam[None, :], r)
    return out


def _corner_stress(
    mesh: CanonicalMesh3D,
    displacement_mm: FloatArray,
    youngs_modulus_mpa: float,
    poisson_ratio: float,
) -> tuple[IntArray, FloatArray]:
    """Volume-weighted nodal average of each cell's stress at its corners: ``(ids, (..., Nc, 6))``.

    ``displacement_mm`` is ``(N, 3)`` or a batch ``(K, N, 3)``.
    """
    nodes = np.asarray(mesh.nodes, dtype=np.float64)
    cells = np.asarray(mesh.cells, dtype=np.int64)
    u = np.asarray(displacement_mm, dtype=np.float64)
    batch = u.ndim == 3
    u = u if batch else u[None]
    grad_ref = _tet_shape_grads_ref(mesh.cell_type, _CORNER_XI)  # (4, n_loc, 3)
    jac = np.einsum("eai,paj->epij", nodes[cells], grad_ref)
    grad = np.einsum("epji,paj->epai", np.linalg.inv(jac), grad_ref)  # (E, 4, n_loc, 3)
    vol = np.abs(np.linalg.det(jac[:, 0])) / 6.0  # straight cells; a weight only
    du = np.einsum("epai,kaej->kepji", grad, np.swapaxes(u[:, cells], 1, 2))
    eps = 0.5 * (du + np.swapaxes(du, -1, -2))
    lam = (
        youngs_modulus_mpa
        * poisson_ratio
        / ((1.0 + poisson_ratio) * (1.0 - 2.0 * poisson_ratio))
    )
    mu = youngs_modulus_mpa / (2.0 * (1.0 + poisson_ratio))
    tr = np.trace(eps, axis1=-2, axis2=-1)
    sig = 2.0 * mu * eps + lam * tr[..., None, None] * np.eye(3)
    voigt = np.stack(
        [
            sig[..., 0, 0],
            sig[..., 1, 1],
            sig[..., 2, 2],
            sig[..., 1, 2],
            sig[..., 0, 2],
            sig[..., 0, 1],
        ],
        axis=-1,
    )  # (K, E, 4, 6)
    corners = cells[:, :4]
    ids = np.unique(corners)
    where = np.searchsorted(ids, corners)
    num = np.zeros(
        (ids.size, u.shape[0], 6), dtype=np.float64
    )  # node first, for add.at
    den = np.zeros(ids.size, dtype=np.float64)
    for a in range(4):
        np.add.at(
            num,
            where[:, a],
            (voigt[:, :, a, :] * vol[None, :, None]).transpose(1, 0, 2),
        )
        np.add.at(den, where[:, a], vol)
    out = (num / den[:, None, None]).transpose(1, 0, 2)
    return ids, out if batch else out[0]


@dataclass(frozen=True, slots=True)
class _HeldPart:
    mesh: CanonicalMesh3D
    nodes_mm: FloatArray
    free: IntArray
    # scipy's sparse matrices and factor objects are untyped (scipy ships no stubs).
    factor: Any
    k_free: Any
    mass: Any
    tool: IntArray
    mount: IntArray
    density_t_per_mm3: float
    payload_t: float
    payload_point_mm: FloatArray | None


def _held_part(
    mesh: CanonicalMesh3D,
    *,
    mount_faces: Sequence[str],
    tool_faces: Sequence[str],
    youngs_modulus_mpa: float,
    poisson_ratio: float,
    density_t_per_mm3: float,
    payload_t: float,
    payload_point_mm: Sequence[float] | None,
    operators: ElasticOperators3D | None,
) -> _HeldPart:
    if mesh.cell_type not in (CellType3D.TET4, CellType3D.TET10):
        raise ValueError(
            f"{mesh.cell_type.value} cells are not covered (TET4 and TET10 are)"
        )
    if str(getattr(mesh.unit, "value", mesh.unit)).lower() != "mm":
        raise ValueError("the part mesh must be in millimetres")
    tags = set(mesh.semantic_face_tags)
    unknown = sorted((set(mount_faces) | set(tool_faces)) - tags)
    if unknown:
        raise ValueError(f"the mesh has no face {', '.join(unknown)}")
    if not mount_faces:
        raise ValueError("name the faces that fix the part to the robot (the mount)")
    if not (math.isfinite(density_t_per_mm3) and density_t_per_mm3 > 0.0):
        raise ValueError("the density must be positive")
    if not (math.isfinite(payload_t) and payload_t >= 0.0):
        raise ValueError("the carried mass must be zero or positive")
    nodes = np.asarray(mesh.nodes, dtype=np.float64)
    mount = np.asarray(face_node_indices_3d(mesh, tuple(mount_faces)), dtype=np.int64)
    tool = (
        np.asarray(face_node_indices_3d(mesh, tuple(tool_faces)), dtype=np.int64)
        if tool_faces
        else np.zeros(0, dtype=np.int64)
    )
    if set(mount.tolist()) & set(tool.tolist()):
        raise ValueError(
            "the mount faces and the tool faces touch; the two interfaces must be separate"
        )
    point = None
    if payload_t > 0.0:
        if tool.size < 3:
            raise ValueError(
                "a carried mass needs tool faces to hang on: mark the faces that carry it as "
                "loaded in the design brief"
            )
        if payload_point_mm is None:
            point = nodes[tool].mean(axis=0)
        else:
            point = np.asarray(payload_point_mm, dtype=np.float64).reshape(3)
    ops = operators or elastic_operators_3d(mesh)
    k = ops.stiffness(youngs_modulus_mpa, poisson_ratio)
    held = np.zeros(3 * len(nodes), dtype=bool)
    held[_dofs(mount)] = True
    free = np.nonzero(~held)[0]
    k_ff = k[free][:, free]
    try:
        factor = factor_symmetric(k_ff)
    except RuntimeError as exc:  # singular: something is not held
        raise ValueError(
            "the part is not held: part of it is not connected to the mount faces"
        ) from exc
    mass = assemble_3d_mass_matrix(mesh, density_t_per_mm3)
    return _HeldPart(
        mesh=mesh,
        nodes_mm=nodes,
        free=free,
        factor=factor,
        k_free=k_ff,
        mass=mass,
        tool=tool,
        mount=mount,
        density_t_per_mm3=float(density_t_per_mm3),
        payload_t=float(payload_t),
        payload_point_mm=point,
    )


def _loads(part: _HeldPart, coefficients: FloatArray) -> FloatArray:
    """Nodal loads ``(K, 3N)`` for coefficient vectors ``(K, 12)``."""
    c = np.asarray(coefficients, dtype=np.float64).reshape(-1, 12)
    n = len(part.nodes_mm)
    out = np.zeros((c.shape[0], 3 * n), dtype=np.float64)
    for row, ck in enumerate(c):
        acc = acceleration_field_mm_s2(ck, part.nodes_mm).reshape(-1)
        out[row] = -(part.mass @ acc)
        if part.payload_t > 0.0 and part.payload_point_mm is not None:
            a_c = acceleration_field_mm_s2(ck, part.payload_point_mm[None, :])[0]
            f = _carried_mass_forces(
                part.nodes_mm, part.tool, -part.payload_t * a_c, part.payload_point_mm
            )
            out[row, _dofs(part.tool)] += f.reshape(-1)
    return out


def _solve(part: _HeldPart, loads: FloatArray) -> FloatArray:
    """Displacements ``(K, N, 3)`` for loads ``(K, 3N)``, mount held."""
    n = len(part.nodes_mm)
    u = np.zeros((loads.shape[0], 3 * n), dtype=np.float64)
    sol = part.factor.solve(np.ascontiguousarray(loads[:, part.free].T))
    u[:, part.free] = np.asarray(sol, dtype=np.float64).reshape(part.free.size, -1).T
    if not bool(np.all(np.isfinite(u))):
        raise ValueError("the held part has no finite solution: is it fully connected?")
    return u.reshape(-1, n, 3)


def _load_frequencies_hz(
    part: _HeldPart, loads: FloatArray, u: FloatArray
) -> tuple[FloatArray, FloatArray]:
    """Rayleigh's frequency (Hz) of the held part in the shape that each load gives it, and the
    work (N mm) that load does."""
    flat = u.reshape(len(u), -1)
    work = np.einsum("kn,kn->k", loads, flat)
    moving = np.array([float(row @ (part.mass @ row)) for row in flat])
    if part.payload_t > 0.0 and part.payload_point_mm is not None:
        # How far the carried mass moves is what unit forces on it work against.
        unit = np.stack(
            [
                _carried_mass_forces(part.nodes_mm, part.tool, e, part.payload_point_mm)
                for e in np.eye(3)
            ]
        )
        moved = np.einsum("jna,kna->kj", unit, u[:, part.tool])
        moving += part.payload_t * np.sum(moved**2, axis=1)
    work = np.maximum(work, 0.0)
    return np.sqrt(work / moving) / (2.0 * math.pi), work


def _first_frequency_hz(part: _HeldPart) -> float:
    """Lowest natural frequency (Hz) with the mount held, the carried mass on the tool nodes."""
    m = part.mass
    if part.payload_t > 0.0:
        from scipy.sparse import diags  # type: ignore[import-untyped]

        extra = np.zeros(m.shape[0], dtype=np.float64)
        extra[_dofs(part.tool)] = part.payload_t / part.tool.size
        m = m + diags(extra)
    m_ff = m[part.free][:, part.free]
    size = part.free.size
    op = LinearOperator(
        (size, size),
        matvec=lambda x: part.factor.solve(np.asarray(x, dtype=np.float64)),
        dtype=np.float64,
    )
    lam = eigsh(part.k_free, k=1, M=m_ff, sigma=0.0, which="LM", OPinv=op)[0]
    return float(math.sqrt(max(float(lam[0]), 0.0)) / (2.0 * math.pi))


def inertial_stress_basis(
    mesh: CanonicalMesh3D,
    *,
    mount_faces: Sequence[str],
    tool_faces: Sequence[str] = (),
    youngs_modulus_mpa: float,
    poisson_ratio: float,
    density_t_per_mm3: float,
    payload_t: float = 0.0,
    payload_point_mm: Sequence[float] | None = None,
    modal: bool = True,
    operators: ElasticOperators3D | None = None,
) -> InertialStressBasis:
    """The twelve unit stress fields of the part with ``mount_faces`` held (one factorisation).

    ``payload_t`` (tonnes) is a point mass carried on ``tool_faces`` at ``payload_point_mm``
    (default: the tool faces' centroid). With ``modal``, the lowest natural frequency of the held
    part (with the carried mass spread over the tool nodes) is computed on the same factorisation.
    """
    return inertial_stress_bases(
        mesh,
        mount_faces=mount_faces,
        tool_faces=tool_faces,
        youngs_modulus_mpa=youngs_modulus_mpa,
        poisson_ratio=poisson_ratio,
        density_t_per_mm3=density_t_per_mm3,
        payloads_t=(payload_t,),
        payload_point_mm=payload_point_mm,
        modal=modal,
        operators=operators,
    )[0]


def inertial_stress_bases(
    mesh: CanonicalMesh3D,
    *,
    mount_faces: Sequence[str],
    tool_faces: Sequence[str] = (),
    youngs_modulus_mpa: float,
    poisson_ratio: float,
    density_t_per_mm3: float,
    payloads_t: Sequence[float],
    payload_point_mm: Sequence[float] | None = None,
    modal: bool = True,
    operators: ElasticOperators3D | None = None,
) -> tuple[InertialStressBasis, ...]:
    """:func:`inertial_stress_basis` for each carried mass, all on the same factorisation."""
    if not payloads_t or not all(math.isfinite(m) and m >= 0.0 for m in payloads_t):
        raise ValueError("the carried mass must be zero or positive")
    heaviest = _held_part(
        mesh,
        mount_faces=mount_faces,
        tool_faces=tool_faces,
        youngs_modulus_mpa=youngs_modulus_mpa,
        poisson_ratio=poisson_ratio,
        density_t_per_mm3=density_t_per_mm3,
        payload_t=max(float(m) for m in payloads_t),
        payload_point_mm=payload_point_mm,
        operators=operators,
    )
    return tuple(
        _basis(
            replace(
                heaviest,
                payload_t=float(m),
                payload_point_mm=heaviest.payload_point_mm if m > 0.0 else None,
            ),
            tuple(mount_faces),
            tuple(tool_faces),
            youngs_modulus_mpa,
            poisson_ratio,
            modal,
        )
        for m in payloads_t
    )


def _basis(
    part: _HeldPart,
    mount_faces: tuple[str, ...],
    tool_faces: tuple[str, ...],
    youngs_modulus_mpa: float,
    poisson_ratio: float,
    modal: bool,
) -> InertialStressBasis:
    mesh = part.mesh
    loads = _loads(part, np.eye(12))
    u = _solve(part, loads)
    ids, stress = _corner_stress(mesh, u, youngs_modulus_mpa, poisson_ratio)
    interface = np.zeros(len(part.nodes_mm), dtype=bool)
    interface[part.mount] = True
    interface[part.tool] = True
    total_mass = float(part.mass.sum() / 3.0)
    frequencies, work = _load_frequencies_hz(part, loads, u)
    return InertialStressBasis(
        corner_nodes=ids,
        positions_mm=part.nodes_mm[ids],
        stress=stress,
        displacement_mm=u,
        on_interface=interface[ids],
        mount_faces=mount_faces,
        tool_faces=tool_faces,
        mass_t=total_mass,
        payload_t=part.payload_t,
        payload_point_mm=None
        if part.payload_point_mm is None
        else (
            float(part.payload_point_mm[0]),
            float(part.payload_point_mm[1]),
            float(part.payload_point_mm[2]),
        ),
        first_frequency_hz=_first_frequency_hz(part) if modal else None,
        load_frequencies_hz=frequencies,
        load_work_n_mm=work,
        n_dofs=3 * len(part.nodes_mm),
        cell_type=mesh.cell_type.value,
    )


def solve_inertial_load(
    mesh: CanonicalMesh3D,
    coefficients: FloatArray,
    *,
    mount_faces: Sequence[str],
    tool_faces: Sequence[str] = (),
    youngs_modulus_mpa: float,
    poisson_ratio: float,
    density_t_per_mm3: float,
    payload_t: float = 0.0,
    payload_point_mm: Sequence[float] | None = None,
) -> tuple[IntArray, FloatArray]:
    """Corner-node ids and stress ``(Nc, 6)`` for one load ``coefficients`` ``(12,)``, solved directly.

    The same loads as :func:`inertial_stress_basis`, for one frame and without superposition:
    run on another mesh of the part (the same corners with the other element order) it checks
    how much the stress there depends on the discretisation.
    """
    part = _held_part(
        mesh,
        mount_faces=mount_faces,
        tool_faces=tool_faces,
        youngs_modulus_mpa=youngs_modulus_mpa,
        poisson_ratio=poisson_ratio,
        density_t_per_mm3=density_t_per_mm3,
        payload_t=payload_t,
        payload_point_mm=payload_point_mm,
        operators=None,
    )
    u = _solve(part, _loads(part, np.asarray(coefficients, dtype=np.float64)[None]))
    ids, stress = _corner_stress(mesh, u[0], youngs_modulus_mpa, poisson_ratio)
    return ids, stress


__all__ = (
    "COEFFICIENT_LABELS",
    "VOIGT_LABELS",
    "InertialStressBasis",
    "acceleration_field_mm_s2",
    "inertial_stress_bases",
    "inertial_stress_basis",
    "load_coefficients",
    "solve_inertial_load",
    "von_mises",
)
