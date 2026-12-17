"""Linear 3D stiffness, complex dynamic stiffness and steady self-heating of a bushing.

The sleeves of a rubber-metal bushing are three orders of magnitude stiffer than the rubber, so
they enter as rigid motions of the bonded faces: the outer sleeve is held, the inner sleeve is
moved by a small radial, axial, torsional or conical motion, and the reaction on the inner
sleeve gives the rate. At the amplitudes of the Paderborn tests (0.04 to 0.3 mm over a rubber
wall of about 15 mm) strains stay around 1 %, so small-strain linear elasticity is the right
model, and it makes three things cheap:

* **shape factors** ``k / G``: every rate of an isotropic part is ``G`` times a number that
  depends only on geometry and on ``K / G``. One solve per load case gives them;
* **complex dynamic stiffness** of a linear viscoelastic rubber with a relaxing shear modulus
  ``G*(w)`` and an elastic bulk modulus ``K``: ``K_mat = G* A_dev + K A_vol`` is assembled from
  two real matrices and solved in complex arithmetic, so the FEM rate at any frequency costs one
  sparse solve. This is the "FEM behind the surrogate" check of the bushing flagship: it is not
  exactly ``G* x shape factor`` because only the shear part relaxes;
* **dissipation density** ``p = w G'' (e_dev : conj(e_dev))`` from the complex strain field,
  whose volume integral equals the cycle-averaged input power ``w Im(K*) |U|^2 / 2`` (checked),
  and the **steady temperature rise** it drives with the sleeves as heat sinks and convection on
  the free rubber surfaces.

The element formulation is pure displacement. Use ``TET10`` and a Poisson ratio no closer to 0.5
than about 0.495: nearly incompressible rubber locks linear elements and stiffens quadratic ones
slightly, which the shape factors would inherit. Not an experimental validation (ASME V&V 10:
numerical verification of the discrete model only).
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any, Final

import numpy as np
from numpy.typing import NDArray
from scipy.sparse import (  # type: ignore[import-untyped]
    coo_matrix,
    csc_matrix,
    csr_matrix,
)
from scipy.sparse.linalg import (  # type: ignore[import-untyped]
    LinearOperator,
    gmres,
    splu,
)

from piginot.fem.backend_3d import (
    TorchFemBackend3D,
    _tet_quadrature,
    face_node_indices_3d,
)
from piginot.fem.thermo_mechanical_3d import (
    ConvectionBC3D,
    ThermalMaterialSpec,
    _apply_convection_bcs,
    _assemble_thermal_matrices,
    tet_shape_values_ref,
)
from piginot.geometry.mesh3d import CanonicalMesh3D

FloatArray = NDArray[np.float64]
ComplexArray = NDArray[np.complex128]
BUSHING_STIFFNESS_SCHEMA: Final = "formamech.bushing-stiffness-3d-v1"
LOAD_CASES: Final = ("radial_x", "radial_y", "axial", "torsional", "conical")
INNER: Final = "inner_sleeve"
OUTER: Final = "outer_sleeve"


@dataclass(frozen=True, slots=True)
class _Operators:
    a_dev: csr_matrix
    a_vol: csr_matrix
    inner: NDArray[np.int64]
    outer: NDArray[np.int64]
    nodes: FloatArray
    z_mid: float


def assemble_bushing_operators(mesh: CanonicalMesh3D) -> _Operators:
    """Unit deviatoric and volumetric stiffness matrices: ``K = G A_dev + K_bulk A_vol``."""
    for tag in (INNER, OUTER):
        if tag not in mesh.semantic_face_tags:
            raise ValueError(
                f"the mesh has no {tag!r} face: build it with make_bushing_mesh"
            )
    helper = TorchFemBackend3D()
    cells, d_phys, w_vol, _vols, rows, cols = helper._precompute_geometry(mesh)
    n_elem, n_loc = cells.shape
    n_dofs = 3 * len(mesh.nodes)
    # P[e,a,i,b,k] = sum_q w d_a,i d_b,k ; G[e,a,b] = sum_i P[e,a,i,b,i]
    p = np.einsum("eq,eqai,eqbk->eaibk", w_vol, d_phys, d_phys)
    g = np.einsum("eaibi->eab", p)
    eye = np.eye(3)
    k_vol = p
    k_dev = (
        np.einsum("ik,eab->eaibk", eye, g)
        + np.transpose(p, (0, 1, 4, 3, 2))
        - (2.0 / 3.0) * p
    )
    n_edof = 3 * n_loc

    def to_csr(k: FloatArray) -> csr_matrix:
        return coo_matrix(
            (k.reshape(n_elem, n_edof, n_edof).reshape(-1), (rows, cols)),
            shape=(n_dofs, n_dofs),
        ).tocsr()

    inner = np.asarray(face_node_indices_3d(mesh, (INNER,)), dtype=np.int64)
    outer = np.asarray(face_node_indices_3d(mesh, (OUTER,)), dtype=np.int64)
    if np.intersect1d(inner, outer).size:
        raise ValueError("inner and outer sleeve faces share nodes")
    nodes = np.asarray(mesh.nodes, dtype=np.float64)
    return _Operators(
        a_dev=to_csr(k_dev),
        a_vol=to_csr(k_vol),
        inner=inner,
        outer=outer,
        nodes=nodes,
        z_mid=0.5 * float(nodes[:, 2].min() + nodes[:, 2].max()),
    )


def _rigid_motion(ops: _Operators, case: str) -> tuple[FloatArray, FloatArray]:
    """Unit motion of the inner sleeve nodes, and the generalised-force weights (N or N mm)."""
    pts = ops.nodes[ops.inner]
    u = np.zeros((pts.shape[0], 3), dtype=np.float64)
    if case == "radial_x":
        u[:, 0] = 1.0
    elif case == "radial_y":
        u[:, 1] = 1.0
    elif case == "axial":
        u[:, 2] = 1.0
    elif case == "torsional":  # unit rotation about z
        u[:, 0] = -pts[:, 1]
        u[:, 1] = pts[:, 0]
    elif case == "conical":  # unit rotation about x through the mid-length
        u[:, 1] = -(pts[:, 2] - ops.z_mid)
        u[:, 2] = pts[:, 1]
    else:
        raise ValueError(f"unknown load case {case!r}; choose from {LOAD_CASES}")
    # The work conjugate of the generalised displacement is sum(R . u_unit).
    return u, u


def _factor(matrix: Any) -> Any:
    """Sparse LU of a symmetric stiffness: minimum-degree ordering on A + A^T, no pivoting.

    SuperLU's default column ordering ignores symmetry and fills in several times more; for the
    (complex-)symmetric matrices here the symmetric mode is exact and about seven times faster.
    """
    a = csc_matrix(matrix)
    a.sort_indices()
    return splu(
        a,
        permc_spec="MMD_AT_PLUS_A",
        diag_pivot_thresh=0.0,
        options={"SymmetricMode": True},
    )


def _solve_case(
    ops: _Operators, k_mat: csr_matrix, case: str, *, factor: Any = None
) -> tuple[complex, ComplexArray]:
    n_dofs = k_mat.shape[0]
    u_unit, weights = _rigid_motion(ops, case)
    fixed = np.zeros(n_dofs, dtype=bool)
    u_full = np.zeros(n_dofs, dtype=k_mat.dtype)
    for c in range(3):
        fixed[3 * ops.inner + c] = True
        fixed[3 * ops.outer + c] = True
        u_full[3 * ops.inner + c] = u_unit[:, c]
    free = np.nonzero(~fixed)[0]
    k_ff = k_mat[free][:, free]
    rhs = -(k_mat[free][:, fixed] @ u_full[fixed])
    u_f = (factor if factor is not None else _factor(k_ff)).solve(rhs)
    u_full[free] = u_f
    reaction = (k_mat @ u_full).reshape(-1, 3)[ops.inner]
    rate = complex(np.sum(reaction * weights))
    return rate, np.asarray(u_full, dtype=np.complex128)


@dataclass(frozen=True, slots=True)
class BushingStiffness:
    """Static rates of a bushing for one shear modulus and Poisson ratio."""

    shear_modulus_mpa: float
    poisson_ratio: float
    rates: dict[str, float]
    units: dict[str, str] = field(default_factory=dict)
    n_dofs: int = 0

    def shape_factors(self) -> dict[str, float]:
        """Rates per unit shear modulus (mm for forces, N mm/rad per MPa for moments)."""
        return {k: v / self.shear_modulus_mpa for k, v in self.rates.items()}

    def document(self) -> dict[str, Any]:
        return {
            "schema": BUSHING_STIFFNESS_SCHEMA,
            "shear_modulus_mpa": self.shear_modulus_mpa,
            "poisson_ratio": self.poisson_ratio,
            "rates": dict(self.rates),
            "units": dict(self.units),
            "shape_factors": self.shape_factors(),
            "n_dofs": self.n_dofs,
        }


def bulk_from_poisson(shear_modulus: float, poisson_ratio: float) -> float:
    if not (-1.0 < poisson_ratio < 0.5):
        raise ValueError("poisson_ratio must lie in (-1, 0.5)")
    return (
        2.0
        * shear_modulus
        * (1.0 + poisson_ratio)
        / (3.0 * (1.0 - 2.0 * poisson_ratio))
    )


def bushing_stiffness_3d(
    mesh: CanonicalMesh3D,
    *,
    shear_modulus_mpa: float = 1.0,
    poisson_ratio: float = 0.49,
    cases: Sequence[str] = LOAD_CASES,
    operators: _Operators | None = None,
) -> BushingStiffness:
    """Radial, axial, torsional and conical rates of a bushing mesh (outer sleeve held)."""
    if not (math.isfinite(shear_modulus_mpa) and shear_modulus_mpa > 0.0):
        raise ValueError("shear_modulus_mpa must be positive")
    ops = operators or assemble_bushing_operators(mesh)
    bulk = bulk_from_poisson(shear_modulus_mpa, poisson_ratio)
    k_mat = (shear_modulus_mpa * ops.a_dev + bulk * ops.a_vol).tocsr()
    fixed = np.zeros(k_mat.shape[0], dtype=bool)
    for c in range(3):
        fixed[3 * ops.inner + c] = True
        fixed[3 * ops.outer + c] = True
    free = np.nonzero(~fixed)[0]
    factor = _factor(k_mat[free][:, free])
    rates: dict[str, float] = {}
    units: dict[str, str] = {}
    for case in cases:
        rate, _ = _solve_case(ops, k_mat, case, factor=factor)
        rates[case] = float(rate.real)
        units[case] = "N mm/rad" if case in ("torsional", "conical") else "N/mm"
    return BushingStiffness(
        shear_modulus_mpa=float(shear_modulus_mpa),
        poisson_ratio=float(poisson_ratio),
        rates=rates,
        units=units,
        n_dofs=int(k_mat.shape[0]),
    )


@dataclass(frozen=True, slots=True)
class ComplexRadialResult:
    """FEM complex rate at several frequencies, with the cycle-energy cross-check."""

    frequencies_hz: tuple[float, ...]
    stiffness_n_per_mm: tuple[complex, ...]
    dissipation_check_rel: tuple[float, ...]
    case: str

    def document(self) -> dict[str, Any]:
        return {
            "case": self.case,
            "frequencies_hz": list(self.frequencies_hz),
            "dynamic_stiffness_n_per_mm": [abs(k) for k in self.stiffness_n_per_mm],
            "loss_angle_deg": [
                math.degrees(math.atan2(k.imag, k.real))
                for k in self.stiffness_n_per_mm
            ],
            "dissipation_check_rel": list(self.dissipation_check_rel),
        }


def _strain_phasors(
    mesh: CanonicalMesh3D, u_full: ComplexArray
) -> tuple[ComplexArray, FloatArray, NDArray[np.int64]]:
    helper = TorchFemBackend3D()
    cells, d_phys, w_vol, *_ = helper._precompute_geometry(mesh)
    u_e = u_full.reshape(-1, 3)[cells]  # (E, n, 3)
    grad = np.einsum("eni,eqnj->eqij", u_e, d_phys)
    eps = 0.5 * (grad + np.swapaxes(grad, -1, -2))
    tr = np.trace(eps, axis1=-2, axis2=-1)
    dev = eps - tr[..., None, None] * np.eye(3) / 3.0
    return dev, w_vol, cells


def dissipation_density(
    mesh: CanonicalMesh3D,
    u_full: ComplexArray,
    shear_modulus: complex,
    frequency_hz: float,
) -> tuple[FloatArray, FloatArray]:
    """Cycle-averaged dissipation ``w G'' e_dev:conj(e_dev)`` per quadrature point, and weights."""
    dev, w_vol, _ = _strain_phasors(mesh, u_full)
    dd = np.real(np.einsum("eqij,eqij->eq", dev, np.conj(dev)))
    omega = 2.0 * math.pi * frequency_hz
    return omega * shear_modulus.imag * dd, w_vol


def complex_bushing_stiffness(
    mesh: CanonicalMesh3D,
    *,
    frequencies_hz: Sequence[float],
    shear_moduli_mpa: Sequence[complex],
    bulk_modulus_mpa: float,
    case: str = "radial_x",
    operators: _Operators | None = None,
) -> ComplexRadialResult:
    """Complex rate of a linear viscoelastic bushing (relaxing shear, elastic bulk)."""
    if len(frequencies_hz) != len(shear_moduli_mpa):
        raise ValueError("one shear modulus per frequency")
    ops = operators or assemble_bushing_operators(mesh)
    out: list[complex] = []
    checks: list[float] = []
    for f, g in zip(frequencies_hz, shear_moduli_mpa, strict=True):
        k_mat = (
            complex(g) * ops.a_dev.astype(np.complex128) + bulk_modulus_mpa * ops.a_vol
        ).tocsr()
        rate, u_full = _solve_case(ops, k_mat, case)
        out.append(rate)
        if case.startswith("radial") or case == "axial":
            p, w = dissipation_density(mesh, u_full, complex(g), float(f))
            p_fem = float(np.sum(p * w))
            p_ref = 0.5 * 2.0 * math.pi * float(f) * rate.imag  # unit amplitude
            checks.append(abs(p_fem - p_ref) / max(abs(p_ref), 1.0e-300))
        else:
            checks.append(float("nan"))
    return ComplexRadialResult(
        frequencies_hz=tuple(float(f) for f in frequencies_hz),
        stiffness_n_per_mm=tuple(out),
        dissipation_check_rel=tuple(checks),
        case=case,
    )


class ComplexRateSolver:
    """Complex rates of one bushing for many shear moduli: one real factorisation, then GMRES.

    A design search asks the same mesh for its rate at many complex shear moduli (several
    compounds, frequencies and strain levels). A direct complex factorisation per modulus costs
    about four times a real one. Here the real matrix ``g_p A_dev + A_vol`` (with ``g_p`` the
    reference ratio ``G / K``) is factorised once and preconditions GMRES on
    ``(G*/K) A_dev + A_vol``; rubber's loss factor and the spread of ``G*`` over a band keep the
    preconditioned spectrum close to 1, so a solve takes about ten back-substitutions. The
    tolerance is tight (``1e-10``) and a solve that does not converge falls back to the direct
    complex factorisation, counted in :attr:`n_direct_fallbacks`. Rates agree with
    :func:`complex_bushing_stiffness` to about ``1e-10``.
    """

    def __init__(
        self,
        operators: _Operators,
        *,
        poisson_ratio: float = 0.495,
        rtol: float = 1.0e-10,
    ) -> None:
        self.ops = operators
        self.rtol = float(rtol)
        n_dofs = operators.a_dev.shape[0]
        fixed = np.zeros(n_dofs, dtype=bool)
        for c in range(3):
            fixed[3 * operators.inner + c] = True
            fixed[3 * operators.outer + c] = True
        self._fixed = fixed
        self._free = np.nonzero(~fixed)[0]
        a_dev = operators.a_dev.tocsr()
        a_vol = operators.a_vol.tocsr()
        self._dev_ff = a_dev[self._free][:, self._free]
        self._vol_ff = a_vol[self._free][:, self._free]
        self._dev_fc = a_dev[self._free][:, fixed]
        self._vol_fc = a_vol[self._free][:, fixed]
        g_ratio = 1.0 / bulk_from_poisson(1.0, poisson_ratio)
        self._lu = _factor((g_ratio * self._dev_ff + self._vol_ff).tocsc())
        self.n_solves = 0
        self.n_iterations = 0
        self.n_direct_fallbacks = 0

    def _precondition(self, x: ComplexArray) -> ComplexArray:
        re = self._lu.solve(np.ascontiguousarray(x.real))
        im = self._lu.solve(np.ascontiguousarray(x.imag))
        return np.asarray(re + 1j * im, dtype=np.complex128)

    def rate(
        self,
        shear_modulus_mpa: complex,
        bulk_modulus_mpa: float,
        case: str = "radial_x",
        *,
        rtol: float | None = None,
    ) -> complex:
        """Complex rate (N/mm, or N mm/rad) of ``case`` for ``G*`` and an elastic bulk modulus."""
        return self.solve(shear_modulus_mpa, bulk_modulus_mpa, case, rtol=rtol)[0]

    def solve(
        self,
        shear_modulus_mpa: complex,
        bulk_modulus_mpa: float,
        case: str = "radial_x",
        *,
        rtol: float | None = None,
    ) -> tuple[complex, ComplexArray]:
        """The complex rate and the full displacement phasor for a unit sleeve motion."""
        if not (math.isfinite(bulk_modulus_mpa) and bulk_modulus_mpa > 0.0):
            raise ValueError("bulk_modulus_mpa must be positive")
        g = complex(shear_modulus_mpa) / float(bulk_modulus_mpa)
        u_unit, weights = _rigid_motion(self.ops, case)
        u_full = np.zeros(self._fixed.size, dtype=np.complex128)
        for c in range(3):
            u_full[3 * self.ops.inner + c] = u_unit[:, c]
        u_c = u_full[self._fixed]
        dev_ff, vol_ff = self._dev_ff, self._vol_ff

        def _matvec(x: ComplexArray) -> ComplexArray:
            return np.asarray(g * (dev_ff @ x) + vol_ff @ x, dtype=np.complex128)

        a_ff = LinearOperator(dev_ff.shape, matvec=_matvec, dtype=np.complex128)
        rhs = -(g * (self._dev_fc @ u_c) + self._vol_fc @ u_c)
        count = [0]

        def _cb(_r: Any) -> None:
            count[0] += 1

        prec = LinearOperator(
            a_ff.shape, matvec=self._precondition, dtype=np.complex128
        )
        x, info = gmres(
            a_ff,
            rhs,
            M=prec,
            rtol=self.rtol if rtol is None else float(rtol),
            atol=0.0,
            restart=80,
            maxiter=400,
            callback=_cb,
            callback_type="pr_norm",
        )
        self.n_solves += 1
        self.n_iterations += count[0]
        if info != 0:
            self.n_direct_fallbacks += 1
            x = _factor((g * dev_ff + vol_ff).tocsr()).solve(rhs)
        u_full[self._free] = x
        force = g * (self.ops.a_dev @ u_full) + self.ops.a_vol @ u_full
        reaction = force.reshape(-1, 3)[self.ops.inner]
        return complex(np.sum(reaction * weights)) * float(bulk_modulus_mpa), u_full


def shear_strain_amplitude(
    mesh: CanonicalMesh3D,
    *,
    shear_modulus_mpa: complex,
    bulk_modulus_mpa: float,
    amplitude: float,
    case: str = "radial_x",
    operators: _Operators | None = None,
    displacement: ComplexArray | None = None,
) -> tuple[float, float]:
    """Peak and volume-RMS equivalent shear-strain amplitude ``sqrt(2 e_dev : conj(e_dev))``.

    For a sleeve motion of ``amplitude`` (mm, or rad). In simple shear the measure equals the
    engineering shear strain. The peak sits at a quadrature point, usually where a sleeve meets a
    free rubber edge, and grows with mesh refinement there: compare peaks at one mesh only.
    ``displacement`` is the unit-motion phasor if it is already solved (for example by
    :meth:`ComplexRateSolver.solve`); otherwise it is solved here.
    """
    if displacement is None:
        ops = operators or assemble_bushing_operators(mesh)
        k_mat = (
            complex(shear_modulus_mpa) * ops.a_dev.astype(np.complex128)
            + bulk_modulus_mpa * ops.a_vol
        ).tocsr()
        _rate, u_full = _solve_case(ops, k_mat, case)
    else:
        u_full = np.asarray(displacement, dtype=np.complex128)
    dev, w_vol, _ = _strain_phasors(mesh, u_full)
    gamma = np.sqrt(2.0 * np.real(np.einsum("eqij,eqij->eq", dev, np.conj(dev))))
    peak = float(gamma.max()) * abs(amplitude)
    rms = float(np.sqrt(np.sum(gamma**2 * w_vol) / np.sum(w_vol))) * abs(amplitude)
    return peak, rms


@dataclass(frozen=True, slots=True)
class SelfHeatingEstimate:
    heat_power_w: float
    peak_rise_k: float
    mean_rise_k: float
    nodal_rise_k: FloatArray
    source_power_fem_w: float
    sleeve_condition: str
    convection_w_per_mm2_k: float

    def document(self) -> dict[str, Any]:
        return {
            "heat_power_w": self.heat_power_w,
            "peak_temperature_rise_k": self.peak_rise_k,
            "mean_temperature_rise_k": self.mean_rise_k,
            "sleeve_condition": self.sleeve_condition,
            "convection_w_per_mm2_k": self.convection_w_per_mm2_k,
        }


def steady_self_heating(
    mesh: CanonicalMesh3D,
    *,
    heat_power_w: float,
    frequency_hz: float,
    shear_modulus_mpa: complex,
    bulk_modulus_mpa: float,
    case: str = "radial_x",
    thermal: ThermalMaterialSpec | None = None,
    convection_w_per_mm2_k: float = 1.0e-5,
    sleeves_at_ambient: bool = True,
    operators: _Operators | None = None,
) -> SelfHeatingEstimate:
    """Steady temperature rise for a given total heat power, distributed like the FEM loss.

    The dissipation density of the complex FEM solution sets *where* the heat is released; its
    total is scaled to ``heat_power_w`` (from the calibrated twin, which also carries the
    amplitude dependence the linear FEM does not). Heat leaves through the sleeves (held at
    ambient, the metal and the vehicle being large heat sinks) and by convection from the free
    rubber surfaces. Steady state, so the result is an upper bound for a short run.
    """
    th = thermal or ThermalMaterialSpec(
        conductivity_w_per_mm_k=2.5e-4,
        density_t_per_mm3=1.15e-9,
        specific_heat_mj_per_t_k=1.8e9,
        thermal_expansion_per_k=0.0,
    )
    ops = operators or assemble_bushing_operators(mesh)
    k_mat = (
        complex(shear_modulus_mpa) * ops.a_dev.astype(np.complex128)
        + bulk_modulus_mpa * ops.a_vol
    ).tocsr()
    _rate, u_full = _solve_case(ops, k_mat, case)
    p, w = dissipation_density(mesh, u_full, complex(shear_modulus_mpa), frequency_hz)
    xi, _wref = _tet_quadrature(mesh.cell_type)
    shape = tet_shape_values_ref(mesh.cell_type, xi)  # (Q, n)
    cells = np.asarray(mesh.cells, dtype=np.int64)
    elem_load = np.einsum("eq,eq,qn->en", p, w, shape)  # mW per node of element
    n_nodes = len(mesh.nodes)
    load = np.zeros(n_nodes, dtype=np.float64)
    np.add.at(load, cells, elem_load)
    total = float(load.sum())
    if total <= 0.0:
        raise ValueError(
            "the FEM solution dissipates nothing: is the loss modulus positive?"
        )
    load *= heat_power_w / total  # W, distributed like the FEM loss
    k_th, _c = _assemble_thermal_matrices(mesh, th)
    free_tags = tuple(
        t for t in ("end_front", "end_back", "void") if t in mesh.semantic_face_tags
    )
    sleeve_tags: tuple[str, ...] = ()
    if not sleeves_at_ambient:
        free_tags = free_tags + (INNER, OUTER)
    else:
        sleeve_tags = (INNER, OUTER)
    k_conv, _rhs = _apply_convection_bcs(
        mesh, [ConvectionBC3D("free", free_tags, convection_w_per_mm2_k, 0.0)]
    )
    a = (k_th + k_conv).tocsr()
    fixed = np.zeros(n_nodes, dtype=bool)
    if sleeve_tags:
        fixed[np.asarray(face_node_indices_3d(mesh, sleeve_tags), dtype=np.int64)] = (
            True
        )
    free = np.nonzero(~fixed)[0]
    rise = np.zeros(n_nodes, dtype=np.float64)
    rise[free] = _factor(a[free][:, free]).solve(load[free])
    vol_w = np.zeros(n_nodes, dtype=np.float64)
    np.add.at(vol_w, cells, np.einsum("eq,qn->en", w, shape))
    return SelfHeatingEstimate(
        heat_power_w=float(heat_power_w),
        peak_rise_k=float(rise.max()),
        mean_rise_k=float(np.sum(rise * vol_w) / np.sum(vol_w)),
        nodal_rise_k=rise,
        source_power_fem_w=total * 1.0e-3,
        sleeve_condition="sleeves held at ambient"
        if sleeves_at_ambient
        else "sleeves convect",
        convection_w_per_mm2_k=float(convection_w_per_mm2_k),
    )


__all__ = (
    "BUSHING_STIFFNESS_SCHEMA",
    "LOAD_CASES",
    "BushingStiffness",
    "ComplexRadialResult",
    "ComplexRateSolver",
    "SelfHeatingEstimate",
    "assemble_bushing_operators",
    "bulk_from_poisson",
    "bushing_stiffness_3d",
    "complex_bushing_stiffness",
    "dissipation_density",
    "shear_strain_amplitude",
    "steady_self_heating",
)
