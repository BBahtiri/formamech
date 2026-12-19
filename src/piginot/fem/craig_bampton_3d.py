"""A part as a reduced flexible body: Craig-Bampton from its TET4/TET10 mesh, with a bound.

A part between a robot's flange and a tool (an arm extension, an adapter, a soft finger) is
rigid in the robot model and, at best, six springs with its whole mass on them in the exports.
Neither says at what frequency the part rings or how its mass moves when it does. The
Craig-Bampton reduction keeps both, in a model small enough for a multibody simulator:

* the **mount** faces (the design brief's clamped and supported faces) and the **tool** faces
  (its loaded faces) each move as one rigid interface with six coordinates (three translations
  of the interface's centre in m, three rotations in rad);
* the **constraint modes**: the static shape of the part when one interface coordinate moves by
  one and the others are held, from one factorisation of the interior stiffness;
* the **fixed-interface modes**: the part's normal modes with both interfaces held.

The reduced stiffness and mass (``12 + n`` square, SI) are what Simscape Multibody's Reduced
Order Flexible Solid, and other superelement formats, take. Statics are exact: the tool block of
the stiffness with the mount held is the 6x6 interface stiffness. The rigid-body check confirms
that the reduced mass carries the part's mass and inertia and that a rigid motion strains
nothing.

**The check.** With the mount held, the reduced model's natural frequencies are Rayleigh-Ritz
values of the full mesh, so each is at or above the full model's (never below). The full model's
own frequencies up to the cutoff are computed (one more factorisation) and compared: modes are
added until each reduced frequency below the cutoff is within the tolerance of the full one. If
the largest allowed number of modes is not enough, the reduction is refused (``ESCALATED``) and
the full model's frequencies stand in its place.
Scope: small-strain linear elasticity of the meshed part with rigid interfaces; numerical
verification of the discrete model only, not an experimental validation, and the rigid
interfaces stiffen the part where the real joint (bolts, a clamp) would give.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Final

import numpy as np
from numpy.typing import NDArray
from scipy.linalg import eigh  # type: ignore[import-untyped]
from scipy.sparse import csr_matrix, hstack  # type: ignore[import-untyped]
from scipy.sparse.linalg import eigsh  # type: ignore[import-untyped]

from piginot.fem.backend_3d import face_node_indices_3d
from piginot.fem.interface_stiffness_3d import (
    ElasticOperators3D,
    elastic_operators_3d,
    factor_symmetric,
)
from piginot.fem.modal_3d import assemble_3d_mass_matrix
from piginot.geometry.mesh3d import CanonicalMesh3D

FloatArray = NDArray[np.float64]

REDUCED_BODY_SCHEMA: Final = "formamech.reduced-flexible-body-v1"
BOUNDARY_LABELS: Final = ("ux", "uy", "uz", "rx", "ry", "rz")
# FE units here are mm, N, t and s: energy N mm = 1e-3 J, so K and M in SI are 1e-3 B^T K B.
_TO_SI: Final = 1.0e-3
_MM_PER_M: Final = 1000.0


@dataclass(frozen=True, slots=True)
class ModeCheck:
    """A natural frequency of the reduced model (mount held) against the full mesh's."""

    frequency_hz: float
    full_frequency_hz: float

    @property
    def relative_error(self) -> float:
        # Rayleigh-Ritz: the reduced frequency is at or above the full one.
        return (self.frequency_hz - self.full_frequency_hz) / self.full_frequency_hz


@dataclass(frozen=True, slots=True)
class ReducedFlexibleBody:
    """Reduced stiffness and mass of a part on two rigid interfaces plus its normal modes."""

    stiffness_si: FloatArray  # (12 + n, 12 + n): N/m, N, N m/rad
    mass_si: FloatArray  # kg, kg m, kg m^2
    mount_origin_m: FloatArray
    tool_origin_m: FloatArray
    fixed_interface_frequencies_hz: tuple[float, ...]
    clamped_modes: tuple[ModeCheck, ...]
    cutoff_hz: float
    tolerance: float
    verdict: str  # REDUCED or ESCALATED
    full_model_frequencies_hz: tuple[float, ...]
    mass_kg: float
    rigid_body_mass_error_rel: float
    rigid_body_strain_rel: float
    interface_stiffness_si: FloatArray  # 6x6 at the tool, mount held
    n_dofs: int
    n_modes: int
    # The six-spring model of the exports: the whole part, rigid, on the tool's 6x6 stiffness.
    lumped_frequencies_hz: tuple[float, ...] = ()

    @property
    def size(self) -> int:
        return 12 + self.n_modes

    def document(self) -> dict[str, Any]:
        return {
            "schema": REDUCED_BODY_SCHEMA,
            "verdict": self.verdict,
            "coordinates": (
                [f"mount_{c}" for c in BOUNDARY_LABELS]
                + [f"tool_{c}" for c in BOUNDARY_LABELS]
                + [f"mode_{k + 1}" for k in range(self.n_modes)]
            ),
            "units": {
                "translation": "m",
                "rotation": "rad",
                "modal": "sqrt(kg) m (unit modal mass)",
                "stiffness": "SI (N/m, N, N m/rad)",
                "mass": "SI (kg, kg m, kg m^2)",
            },
            "stiffness": self.stiffness_si.tolist(),
            "mass": self.mass_si.tolist(),
            "mount_origin_m": self.mount_origin_m.tolist(),
            "tool_origin_m": self.tool_origin_m.tolist(),
            "fixed_interface_frequencies_hz": list(self.fixed_interface_frequencies_hz),
            "clamped_modes": [
                {
                    "frequency_hz": m.frequency_hz,
                    "full_frequency_hz": m.full_frequency_hz,
                    "relative_error": m.relative_error,
                }
                for m in self.clamped_modes
            ],
            "cutoff_hz": self.cutoff_hz,
            "tolerance": self.tolerance,
            "full_model_frequencies_hz": list(self.full_model_frequencies_hz),
            "mass_kg": self.mass_kg,
            "rigid_body_mass_error_rel": self.rigid_body_mass_error_rel,
            "rigid_body_strain_rel": self.rigid_body_strain_rel,
            "interface_stiffness_si": self.interface_stiffness_si.tolist(),
            "n_dofs": self.n_dofs,
            "n_modes": self.n_modes,
            "lumped_frequencies_hz": list(self.lumped_frequencies_hz),
        }


def _rigid_map(points_mm: FloatArray, origin_mm: FloatArray) -> FloatArray:
    """Displacements (mm) of ``points`` per unit interface motion: columns m, m, m, rad x3."""
    rel = points_mm - origin_mm
    n = len(points_mm)
    t = np.zeros((3 * n, 6), dtype=np.float64)
    for c in range(3):
        t[c::3, c] = _MM_PER_M
    for j in range(3):
        t[:, 3 + j] = np.cross(np.eye(3)[j], rel).reshape(-1)
    return t


def _sparse_map(n_dofs: int, dofs: NDArray[np.int64], dense: FloatArray) -> csr_matrix:
    rows = np.repeat(dofs, dense.shape[1])
    cols = np.tile(np.arange(dense.shape[1]), dofs.size)
    return csr_matrix((dense.reshape(-1), (rows, cols)), shape=(n_dofs, dense.shape[1]))


def _reduced_frequencies(k_g: Any, m_g: Any, basis: FloatArray) -> FloatArray:
    """Natural frequencies (Hz) of the held-mount part on the reduced basis."""
    import scipy.linalg  # type: ignore[import-untyped]

    k_r = basis.T @ (k_g @ basis)
    m_r = basis.T @ (m_g @ basis)
    lam = scipy.linalg.eigh(0.5 * (k_r + k_r.T), 0.5 * (m_r + m_r.T), eigvals_only=True)
    return np.asarray(np.sqrt(np.maximum(lam, 0.0)) / (2.0 * math.pi), dtype=np.float64)


def _full_frequencies(k_g: Any, m_g: Any, cutoff_hz: float, start: int) -> FloatArray:
    """The full model's natural frequencies (Hz) up to past the cutoff (at least ``start``)."""
    n = max(start, 1) + 2
    limit = k_g.shape[0] - 2
    while True:
        n = min(n, limit)
        lam = eigsh(k_g, k=n, M=m_g, sigma=0.0, which="LM")[0]
        f = np.sort(np.sqrt(np.maximum(lam, 0.0))) / (2.0 * math.pi)
        if f[-1] > cutoff_hz or n >= limit:
            return np.asarray(f, dtype=np.float64)
        n *= 2


def craig_bampton_reduce(
    mesh: CanonicalMesh3D,
    *,
    mount_faces: Sequence[str],
    tool_faces: Sequence[str],
    youngs_modulus_mpa: float,
    poisson_ratio: float,
    density_t_per_mm3: float,
    cutoff_hz: float,
    tolerance: float = 0.01,
    min_modes: int = 4,
    max_modes: int = 40,
    operators: ElasticOperators3D | None = None,
) -> ReducedFlexibleBody:
    """Reduce the part to its two rigid interfaces and the normal modes it needs.

    Modes start at ``min_modes`` (or every fixed-interface mode below 1.5 times the cutoff)
    and double until each reduced frequency below ``cutoff_hz`` (mount held) is within
    ``tolerance`` of the full model's. If ``max_modes`` is not enough, the verdict is
    ``ESCALATED``.
    """
    if not (math.isfinite(cutoff_hz) and cutoff_hz > 0.0):
        raise ValueError("cutoff_hz must be positive")
    if not 0.0 < tolerance < 1.0:
        raise ValueError("tolerance must lie in (0, 1)")
    if not 1 <= min_modes <= max_modes:
        raise ValueError("need 1 <= min_modes <= max_modes")
    tags = set(mesh.semantic_face_tags)
    unknown = sorted((set(mount_faces) | set(tool_faces)) - tags)
    if unknown:
        raise ValueError(f"the mesh has no face {', '.join(unknown)}")
    if not mount_faces or not tool_faces:
        raise ValueError("name the mount faces and the tool faces")
    nodes = np.asarray(mesh.nodes, dtype=np.float64)
    n_dofs = 3 * len(nodes)
    mount = np.asarray(face_node_indices_3d(mesh, tuple(mount_faces)), dtype=np.int64)
    tool = np.asarray(face_node_indices_3d(mesh, tuple(tool_faces)), dtype=np.int64)
    if set(mount.tolist()) & set(tool.tolist()):
        raise ValueError(
            "the mount faces and the tool faces touch; the two interfaces must be separate"
        )
    ops = operators or elastic_operators_3d(mesh)
    k = ops.stiffness(youngs_modulus_mpa, poisson_ratio)
    m = assemble_3d_mass_matrix(mesh, density_t_per_mm3)

    def dofs(idx: NDArray[np.int64]) -> NDArray[np.int64]:
        return (3 * idx[:, None] + np.arange(3)[None, :]).reshape(-1)

    mount_dofs, tool_dofs = dofs(mount), dofs(tool)
    boundary = np.zeros(n_dofs, dtype=bool)
    boundary[mount_dofs] = True
    boundary[tool_dofs] = True
    interior = np.nonzero(~boundary)[0]
    o_mount = nodes[mount].mean(axis=0)
    o_tool = nodes[tool].mean(axis=0)
    # Full displacement per unit boundary coordinate (12 columns), zero in the interior.
    t_b = (
        _sparse_map(
            n_dofs,
            mount_dofs,
            np.hstack(
                [_rigid_map(nodes[mount], o_mount), np.zeros((mount_dofs.size, 6))]
            ),
        )
        + _sparse_map(
            n_dofs,
            tool_dofs,
            np.hstack([np.zeros((tool_dofs.size, 6)), _rigid_map(nodes[tool], o_tool)]),
        )
    ).tocsr()
    k_ii = k[interior][:, interior]
    m_ii = m[interior][:, interior]
    k_ib = (k @ t_b)[interior]
    factor = factor_symmetric(k_ii)
    psi = np.asarray(-factor.solve(np.asarray(k_ib.todense())), dtype=np.float64)

    # The held-mount space (interior and the tool's six), for the bound and the full check.
    sel = csr_matrix(
        (np.ones(interior.size), (interior, np.arange(interior.size))),
        shape=(n_dofs, interior.size),
    )
    g = hstack([sel, t_b[:, 6:]]).tocsr()
    k_g = (g.T @ k @ g).tocsc()
    m_g = (g.T @ m @ g).tocsc()
    full: FloatArray = np.zeros(0)

    n_try = max(int(min_modes), 1)
    phi: FloatArray = np.zeros((interior.size, 0))
    omega2: FloatArray = np.zeros(0)
    checks: list[ModeCheck] = []
    verdict = "ESCALATED"
    while True:
        n_eig = min(n_try, interior.size - 2)
        lam, vec = eigsh(k_ii, k=n_eig, M=m_ii, sigma=0.0, which="LM")
        order = np.argsort(lam)
        omega2 = np.asarray(lam[order], dtype=np.float64)
        phi = np.asarray(vec[:, order], dtype=np.float64)
        f_fixed = np.sqrt(np.maximum(omega2, 0.0)) / (2.0 * math.pi)
        if f_fixed[-1] < 1.5 * cutoff_hz and n_try < max_modes:
            n_try = min(2 * n_try, max_modes)
            continue
        # Basis of the held-mount space: tool constraint modes and the fixed-interface modes.
        basis = np.zeros((interior.size + 6, 6 + phi.shape[1]))
        basis[: interior.size, :6] = psi[:, 6:]
        basis[interior.size :, :6] = np.eye(6)
        basis[: interior.size, 6:] = phi
        reduced = _reduced_frequencies(k_g, m_g, basis)
        n_below = max(int(np.sum(reduced <= cutoff_hz)), 1)
        if full.size < n_below + 1 or full[-1] <= cutoff_hz:
            full = _full_frequencies(k_g, m_g, cutoff_hz, n_below)
        n_check = min(n_below, full.size)
        checks = [ModeCheck(float(reduced[i]), float(full[i])) for i in range(n_check)]
        if all(c.relative_error <= tolerance for c in checks):
            verdict = "REDUCED"
            break
        if n_try >= max_modes:
            break
        n_try = min(2 * n_try, max_modes)

    n_modes = phi.shape[1]
    # Unit modal mass in kg: 1e-3 phi^T M phi = 1.
    phi_si = phi / np.sqrt(_TO_SI * np.einsum("ij,ij->j", phi, m_ii @ phi))
    basis_full = np.zeros((n_dofs, 12 + n_modes))
    basis_full[:, :12] = np.asarray(t_b.todense())
    basis_full[interior, :12] += psi
    basis_full[interior, 12:] = phi_si
    k_si = _TO_SI * (basis_full.T @ (k @ basis_full))
    m_si = _TO_SI * (basis_full.T @ (m @ basis_full))
    k_si = 0.5 * (k_si + k_si.T)
    m_si = 0.5 * (m_si + m_si.T)

    # Rigid-body check: both interfaces in one rigid motion about the mount's origin.
    rigid = np.zeros((12 + n_modes, 6))
    rigid[:6, :6] = np.eye(6)
    shift = np.eye(6)
    r_m = (o_tool - o_mount) / _MM_PER_M
    shift[:3, 3:] = -np.array(
        [[0, -r_m[2], r_m[1]], [r_m[2], 0, -r_m[0]], [-r_m[1], r_m[0], 0]]
    )
    rigid[6:12, :6] = shift
    strain = float(np.linalg.norm(k_si @ rigid)) / max(
        float(np.linalg.norm(k_si)), 1e-300
    )
    ones = np.zeros(n_dofs)
    ones[0::3] = 1.0
    mass_kg = 1000.0 * float(ones @ (m @ ones))  # t to kg
    reduced_mass = float(rigid[:, 0] @ m_si @ rigid[:, 0])
    mass_err = abs(reduced_mass - mass_kg) / mass_kg

    # Six-spring model: the part moves rigidly with the tool interface on the 6x6 stiffness.
    about_tool = np.zeros((12 + n_modes, 6))
    about_tool[6:12, :6] = np.eye(6)
    back = np.eye(6)
    r_t = (o_mount - o_tool) / _MM_PER_M
    back[:3, 3:] = -np.array(
        [[0, -r_t[2], r_t[1]], [r_t[2], 0, -r_t[0]], [-r_t[1], r_t[0], 0]]
    )
    about_tool[:6, :6] = back
    rigid_mass_tool = about_tool.T @ m_si @ about_tool
    lam_lumped = eigh(k_si[6:12, 6:12], 0.5 * (rigid_mass_tool + rigid_mass_tool.T))[0]
    lumped = np.sqrt(np.maximum(lam_lumped, 0.0)) / (2.0 * math.pi)

    return ReducedFlexibleBody(
        stiffness_si=k_si,
        mass_si=m_si,
        mount_origin_m=o_mount / _MM_PER_M,
        tool_origin_m=o_tool / _MM_PER_M,
        fixed_interface_frequencies_hz=tuple(float(v) for v in f_fixed),
        clamped_modes=tuple(checks),
        cutoff_hz=float(cutoff_hz),
        tolerance=float(tolerance),
        verdict=verdict,
        full_model_frequencies_hz=tuple(float(v) for v in full if v <= cutoff_hz),
        mass_kg=mass_kg,
        rigid_body_mass_error_rel=mass_err,
        rigid_body_strain_rel=strain,
        # The modes are uncoupled from the interfaces in stiffness, so this is the statically
        # condensed 6x6 at the tool with the mount held.
        interface_stiffness_si=k_si[6:12, 6:12].copy(),
        n_dofs=n_dofs,
        n_modes=n_modes,
        lumped_frequencies_hz=tuple(float(v) for v in lumped),
    )


__all__ = (
    "BOUNDARY_LABELS",
    "REDUCED_BODY_SCHEMA",
    "ModeCheck",
    "ReducedFlexibleBody",
    "craig_bampton_reduce",
)
