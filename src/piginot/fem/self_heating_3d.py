"""Cyclic self-heating of a viscoelastic 3D part: dissipation becomes heat, heat shifts relaxation.

Drives the stateful generalized-Maxwell law (:mod:`piginot.stateful.viscoelastic`) through a
cyclic displacement history on a ``TET4``/``TET10`` part, and couples it to transient heat
conduction in a staggered way:

1. the law sees the temperature field of the end of the previous step (its relaxation
   times shift by an Arrhenius factor when the law declares an activation temperature),
2. the step's dissipation, per quadrature point, becomes a volumetric heat source,
3. the thermal field is advanced by backward Euler with convection to ambient.

The coupling is first order in the step size (the law lags the temperature by one step).

Two energy balances are kept and both are reported:

* mechanical: work done on the part against stored energy plus dissipation
  (:mod:`piginot.stateful.energy_audit`), checked per step and over closed cycles;
* thermal: heat released against the change in stored thermal energy plus the heat lost
  by convection. This one closes to the linear-solve tolerance, because the thermal
  scheme conserves energy exactly and the source is assembled with the same quadrature
  rule that integrates the dissipation.

Scope. The free energy of the law does not depend on temperature, so there is no
thermoelastic (Gough-Joule) heating or cooling from reversible work, and no thermal
expansion; only dissipative heating and temperature-dependent relaxation are modelled.
A fraction ``heat_fraction`` of the dissipated work becomes heat (1.0 by default, which is
exact for a pure Maxwell dashpot). The result is numerical agreement with the discrete
model, not an experimental validation. Resolving thousands of cycles needs a cycle-jump
integrator; this solver resolves every step, and reports the adiabatic heating rate of the
last cycle so that the size of the effect is visible after a few cycles.
"""

from __future__ import annotations

import dataclasses
import hashlib
import math
import time
from dataclasses import dataclass, field
from typing import Any, Final

import numpy as np
from numpy.typing import NDArray
from scipy.sparse import csc_matrix, diags  # type: ignore[import-untyped]
from scipy.sparse.linalg import splu  # type: ignore[import-untyped]

from piginot.contracts.canonical import canonical_json_bytes
from piginot.contracts.convergence import ConvergenceReport
from piginot.contracts.units import Unit
from piginot.fem.backend_3d import (
    DirichletBC3D,
    TorchFemBackend3D,
    _tet_quadrature,
    face_node_indices_3d,
)
from piginot.fem.thermo_mechanical_3d import (
    ConvectionBC3D,
    ThermalMaterialSpec,
    _apply_convection_bcs,
    _assemble_thermal_matrices,
    duffy_tet_quadrature,
    tet_shape_values_ref,
)
from piginot.geometry.mesh3d import CanonicalMesh3D, CellType3D
from piginot.stateful.energy_audit import EnergyAuditConfig, EnergyLedger
from piginot.stateful.fem_stepper_3d import (
    LoadStep3D,
    StepEnergySnapshot,
    solve_incremental_fem_3d_trajectory,
)
from piginot.stateful.viscoelastic import (
    GeneralizedMaxwellConfig,
    GeneralizedMaxwellViscoelastic,
)

FloatArray = NDArray[np.float64]
SELF_HEATING_SCHEMA: Final = "formamech.cyclic-self-heating-3d-v1"
_AXES: Final = {"x": 0, "y": 1, "z": 2}
_TAG_MIN: Final = "__self_heating_axis_min"
_TAG_MAX: Final = "__self_heating_axis_max"
_TAG_ALL: Final = "__self_heating_surface"
_MJ_TO_J: Final = 1.0e-3  # the mechanics is in N*mm (= mJ), the thermal side in J
_SCOPE: Final = (
    "Numerical agreement with the discrete model: a generalized-Maxwell law with "
    "temperature-dependent relaxation, dissipation as the only heat source, one-step-lagged "
    "staggered coupling. No thermoelastic coupling or thermal expansion. Not an "
    "experimental validation, and not a prediction for a real polymer without calibrated "
    "parameters."
)


@dataclass(frozen=True, slots=True)
class CyclicLoadSpec:
    """Cyclic displacement of one end face: the min face is clamped, the max face is driven."""

    axis: str = "x"
    peak_strain: float = 0.05
    frequency_hz: float = 1.0
    cycles: int = 3
    steps_per_cycle: int = 16
    waveform: str = "pulsating"

    def __post_init__(self) -> None:
        if self.axis not in _AXES:
            raise ValueError("axis must be 'x', 'y' or 'z'")
        if self.waveform not in ("pulsating", "reversed"):
            raise ValueError(
                "waveform must be 'pulsating' (0 to peak to 0) or 'reversed'"
            )
        if not math.isfinite(self.peak_strain) or not (0.0 < self.peak_strain <= 0.3):
            raise ValueError("peak_strain must lie in (0, 0.3]")
        if not math.isfinite(self.frequency_hz) or self.frequency_hz <= 0.0:
            raise ValueError("frequency_hz must be positive and finite")
        if (
            type(self.cycles) is not int
            or type(self.steps_per_cycle) is not int
            or self.cycles < 1
            or self.steps_per_cycle < 4
        ):
            raise ValueError("cycles must be >= 1 and steps_per_cycle >= 4 (integers)")

    @property
    def n_steps(self) -> int:
        return self.cycles * self.steps_per_cycle

    @property
    def dt_s(self) -> float:
        return 1.0 / (self.frequency_hz * self.steps_per_cycle)

    def strain_at_step(self, k: int) -> float:
        """Nominal strain at the end of step ``k`` (``k = 1 ... n_steps``)."""
        phase = 2.0 * math.pi * k / self.steps_per_cycle
        if self.waveform == "pulsating":
            return self.peak_strain * 0.5 * (1.0 - math.cos(phase))
        return self.peak_strain * math.sin(phase)


@dataclass(frozen=True, slots=True)
class SelfHeatingThermal:
    """Thermal side: conduction, capacity, convection to ambient and the heat fraction."""

    material: ThermalMaterialSpec = field(
        default_factory=lambda: ThermalMaterialSpec(
            conductivity_w_per_mm_k=2.0e-4,
            density_t_per_mm3=1.1e-9,
            specific_heat_mj_per_t_k=1.8e9,
            thermal_expansion_per_k=0.0,
        )
    )
    initial_temperature_k: float = 293.15
    ambient_temperature_k: float = 293.15
    convection_w_per_mm2_k: float = 1.0e-5
    heat_fraction: float = 1.0

    def __post_init__(self) -> None:
        for name in ("initial_temperature_k", "ambient_temperature_k"):
            v = getattr(self, name)
            if not math.isfinite(v) or v <= 0.0:
                raise ValueError(f"{name} must be positive and finite (K)")
        if (
            not math.isfinite(self.convection_w_per_mm2_k)
            or self.convection_w_per_mm2_k < 0.0
        ):
            raise ValueError("convection_w_per_mm2_k must be >= 0")
        if not math.isfinite(self.heat_fraction) or not (
            0.0 <= self.heat_fraction <= 1.0
        ):
            raise ValueError("heat_fraction must lie in [0, 1]")


@dataclass(frozen=True, slots=True)
class HeatBalance:
    """Thermal energy bookkeeping in joules. ``residual`` closes to the solve tolerance."""

    heat_released_j: float
    stored_thermal_j: float
    convective_loss_j: float

    @property
    def residual_j(self) -> float:
        return self.heat_released_j - self.stored_thermal_j - self.convective_loss_j

    @property
    def residual_rel(self) -> float:
        return abs(self.residual_j) / max(abs(self.heat_released_j), 1.0e-300)

    def document(self) -> dict[str, float]:
        return {
            "heat_released_j": float(self.heat_released_j),
            "stored_thermal_j": float(self.stored_thermal_j),
            "convective_loss_j": float(self.convective_loss_j),
            "residual_j": float(self.residual_j),
            "residual_rel": float(self.residual_rel),
        }


@dataclass(frozen=True, slots=True)
class CyclicSelfHeatingResult:
    """Everything a cyclic self-heating run produced."""

    mesh_id: str
    converged: bool
    steps_per_cycle: int
    frequency_hz: float
    time_s: FloatArray  # (T,)
    displacement_mm: FloatArray  # (T,) applied displacement of the driven face
    force_n: FloatArray  # (T,) reaction along the axis on the driven face
    mean_temperature_k: FloatArray  # (T,)
    max_temperature_k: FloatArray  # (T,)
    step_dissipation_mj: FloatArray  # (T,)
    nodal_temperature_k: FloatArray  # (N,) at the end of the run
    nodal_displacement: FloatArray  # (N, 3) at the end of the run
    nodal_cycle_dissipation_mj_per_mm3: FloatArray  # (N,) of the last full cycle
    adiabatic_rise_per_cycle_k_max: float
    adiabatic_rise_per_cycle_k_mean: float
    entropy_production_j_per_k: float
    ledger: EnergyLedger
    heat_balance: HeatBalance
    heat_fraction: float
    initial_temperature_k: float
    activation_temperature_k: float
    wall_time_s: float
    convergence: ConvergenceReport | None = None

    @property
    def peak_temperature_rise_k(self) -> float:
        return float(np.max(self.max_temperature_k) - self.initial_temperature_k)

    def document(self, *, include_steps: bool = True) -> dict[str, Any]:
        ledger_doc = self.ledger.document()
        cycles = ledger_doc.get("cycles", [])
        ends = [
            (c + 1) * self.steps_per_cycle - 1
            for c in range(len(self.mean_temperature_k) // self.steps_per_cycle)
        ]
        for c, row in enumerate(cycles):
            if c < len(ends):
                row["mean_temperature_k_at_end"] = float(
                    self.mean_temperature_k[ends[c]]
                )
                row["max_temperature_k_at_end"] = float(self.max_temperature_k[ends[c]])
        doc: dict[str, Any] = {
            "schema": SELF_HEATING_SCHEMA,
            "mesh_id": self.mesh_id,
            "converged": self.converged,
            "step_count": int(self.time_s.size),
            "steps_per_cycle": self.steps_per_cycle,
            "frequency_hz": float(self.frequency_hz),
            "initial_temperature_k": float(self.initial_temperature_k),
            "activation_temperature_k": float(self.activation_temperature_k),
            "heat_fraction": float(self.heat_fraction),
            "max_temperature_k": float(np.max(self.max_temperature_k)),
            "final_mean_temperature_k": float(self.mean_temperature_k[-1]),
            "peak_temperature_rise_k": self.peak_temperature_rise_k,
            "adiabatic_rise_per_cycle_k_max": float(
                self.adiabatic_rise_per_cycle_k_max
            ),
            "adiabatic_rise_per_cycle_k_mean": float(
                self.adiabatic_rise_per_cycle_k_mean
            ),
            "adiabatic_rise_per_second_k_max": float(
                self.adiabatic_rise_per_cycle_k_max * self.frequency_hz
            ),
            "entropy_production_j_per_k": float(self.entropy_production_j_per_k),
            "total_dissipation_mj": float(np.sum(self.step_dissipation_mj)),
            "heat_balance": self.heat_balance.document(),
            "energy_audit": ledger_doc,
            "scope": _SCOPE,
        }
        if include_steps:
            doc["steps"] = {
                "time_s": [float(v) for v in self.time_s],
                "displacement_mm": [float(v) for v in self.displacement_mm],
                "force_n": [float(v) for v in self.force_n],
                "mean_temperature_k": [float(v) for v in self.mean_temperature_k],
                "max_temperature_k": [float(v) for v in self.max_temperature_k],
                "dissipation_mj": [float(v) for v in self.step_dissipation_mj],
            }
        # The receipt covers the numbers, not how long this machine took to get them.
        doc["result_sha256"] = hashlib.sha256(canonical_json_bytes(doc)).hexdigest()
        doc["wall_time_s"] = float(self.wall_time_s)
        if self.convergence is not None:
            doc["convergence"] = self.convergence.document()
        return doc


def _plane_triangles(
    mesh: CanonicalMesh3D, axis: int, value: float, tol: float
) -> tuple[int, ...]:
    nodes = np.asarray(mesh.nodes, dtype=np.float64)
    tris = np.asarray(mesh.surface_triangles, dtype=np.int64).reshape(-1, 3)
    on_plane = np.all(np.abs(nodes[tris, axis] - value) <= tol, axis=1)
    return tuple(int(i) for i in np.nonzero(on_plane)[0])


def _tagged_mesh(mesh: CanonicalMesh3D, axis: int) -> tuple[CanonicalMesh3D, float]:
    """Add end-face and whole-surface tags, found from the geometry, and return the length."""
    nodes = np.asarray(mesh.nodes, dtype=np.float64)
    lo, hi = float(nodes[:, axis].min()), float(nodes[:, axis].max())
    extent = float(np.max(nodes.max(axis=0) - nodes.min(axis=0)))
    tol = 1.0e-6 * extent + 1.0e-12
    length = hi - lo
    if length <= 0.0:
        raise ValueError("the part has no extent along the chosen axis")
    tris_min = _plane_triangles(mesh, axis, lo, tol)
    tris_max = _plane_triangles(mesh, axis, hi, tol)
    if not tris_min or not tris_max:
        raise ValueError(
            "the chosen axis has no flat end face to clamp and to drive; "
            "pick another axis or a part with flat ends"
        )
    tags = dict(mesh.semantic_face_tags)
    tags[_TAG_MIN] = tris_min
    tags[_TAG_MAX] = tris_max
    tags[_TAG_ALL] = tuple(range(len(mesh.surface_triangles)))
    return dataclasses.replace(mesh, semantic_face_tags=tags), length


def _lumped_fractions(cell_type: CellType3D) -> FloatArray:
    """Share of an element's heat that each node takes: its diagonal-lumped capacity share.

    The consistent load of a quadratic tetrahedron is negative at its corners, which would
    cool the corner nodes of a part that only ever receives heat. Spreading each element's
    heat like its heat capacity is positive, exact in total, and puts a uniform source on a
    uniform temperature rise.
    """
    order = 3 if cell_type is CellType3D.TET10 else 2
    xi_pts, w_ref = duffy_tet_quadrature(order)
    n_val = tet_shape_values_ref(cell_type, xi_pts)
    diag = np.einsum("q,qn->n", w_ref, n_val * n_val)
    return np.asarray(diag / float(np.sum(diag)), dtype=np.float64)


class _HeatSolver:
    """Backward-Euler transient conduction with convection and a nodal heat source."""

    def __init__(
        self,
        mesh: CanonicalMesh3D,
        thermal: SelfHeatingThermal,
    ) -> None:
        self.n_nodes = len(mesh.nodes)
        k_mat, c_consistent = _assemble_thermal_matrices(mesh, thermal.material)
        self.k_mat = k_mat
        # Diagonal (HRZ) capacity: the consistent matrix overshoots and undershoots in a
        # boundary layer thinner than the elements when the step is short, which would
        # put nodes below the ambient temperature that only ever receives heat. The
        # lumped matrix keeps the discrete solution within the bounds and still carries
        # the part's full heat capacity, so the energy bookkeeping below stays exact.
        diag = np.asarray(c_consistent.diagonal(), dtype=np.float64)
        total = float(c_consistent.sum())
        self.c_mat = diags(diag * (total / float(np.sum(diag))), format="csr")
        convection = (
            (
                ConvectionBC3D(
                    "self_heating",
                    (_TAG_ALL,),
                    thermal.convection_w_per_mm2_k,
                    thermal.ambient_temperature_k,
                ),
            )
            if thermal.convection_w_per_mm2_k > 0.0
            else ()
        )
        k_conv, self.f_conv = _apply_convection_bcs(mesh, convection)
        # Row-sum lumping of the surface conductance keeps the uniform ambient state an
        # exact steady state (its rows sum to the load vector) and keeps it positive.
        self.k_conv = diags(np.asarray(k_conv.sum(axis=1)).reshape(-1), format="csr")
        self.theta: FloatArray = np.full(
            self.n_nodes, float(thermal.initial_temperature_k), dtype=np.float64
        )
        self.theta0 = self.theta.copy()
        self._lu: dict[float, Any] = {}
        ones = np.ones(self.n_nodes)
        self._capacity_row = np.asarray(self.c_mat @ ones).reshape(-1)  # J/K per node
        self.stored_j = 0.0
        self.loss_j = 0.0
        self.released_j = 0.0

    def mean_temperature(self) -> float:
        return float(
            np.dot(self._capacity_row, self.theta) / np.sum(self._capacity_row)
        )

    def advance(self, f_src_w: FloatArray, dt: float) -> None:
        key = round(dt, 15)
        lu = self._lu.get(key)
        if lu is None:
            a = (self.c_mat / dt + self.k_mat + self.k_conv).tocsc()
            lu = splu(csc_matrix(a))
            self._lu[key] = lu
        rhs = (self.c_mat @ self.theta) / dt + self.f_conv + f_src_w
        theta_new = np.asarray(lu.solve(rhs), dtype=np.float64)
        if not np.all(np.isfinite(theta_new)):
            raise RuntimeError("thermal solve produced non-finite temperatures")
        # Exact per-step energy bookkeeping, in joules.
        self.released_j += float(np.sum(f_src_w)) * dt
        self.stored_j += float(np.dot(self._capacity_row, theta_new - self.theta))
        self.loss_j += dt * float(np.sum(self.k_conv @ theta_new) - np.sum(self.f_conv))
        self.theta = theta_new

    def balance(self) -> HeatBalance:
        return HeatBalance(
            heat_released_j=self.released_j,
            stored_thermal_j=self.stored_j,
            convective_loss_j=self.loss_j,
        )


def nodal_heat_capacity_j_per_k(
    mesh: CanonicalMesh3D, thermal: SelfHeatingThermal
) -> FloatArray:
    """Heat that warms each node by one kelvin, as the heat balance of a run counts it."""
    # How the surface cools plays no part in it.
    alone = dataclasses.replace(thermal, convection_w_per_mm2_k=0.0)
    return _HeatSolver(mesh, alone)._capacity_row


def _nodal_from_elements(
    cells: NDArray[np.int64], n_nodes: int, per_element: FloatArray, volumes: FloatArray
) -> FloatArray:
    """Volume-weighted average of a per-element value at the nodes."""
    num = np.zeros(n_nodes)
    den = np.zeros(n_nodes)
    for local in range(cells.shape[1]):
        np.add.at(num, cells[:, local], per_element * volumes)
        np.add.at(den, cells[:, local], volumes)
    return np.asarray(num / np.maximum(den, 1.0e-300), dtype=np.float64)


def solve_cyclic_self_heating_3d(
    mesh: CanonicalMesh3D,
    law: GeneralizedMaxwellConfig,
    load: CyclicLoadSpec,
    thermal: SelfHeatingThermal | None = None,
    *,
    audit_config: EnergyAuditConfig | None = None,
    solver_tolerance: float = 1.0e-7,
) -> CyclicSelfHeatingResult:
    """Run the coupled cyclic analysis on ``mesh`` (millimetres) and audit both energy balances."""
    t0 = time.perf_counter()
    thermal_spec = SelfHeatingThermal() if thermal is None else thermal
    if mesh.unit is not Unit.MM:
        raise ValueError("self-heating expects a mesh in millimetres")
    axis = _AXES[load.axis]
    tagged, length = _tagged_mesh(mesh, axis)
    comps = ("x", "y", "z")
    driven_nodes = np.asarray(face_node_indices_3d(tagged, (_TAG_MAX,)), dtype=np.int64)
    amplitude_scale = length  # nominal strain times the length along the axis

    model = GeneralizedMaxwellViscoelastic(law)
    heat = _HeatSolver(tagged, thermal_spec)
    helper = TorchFemBackend3D()
    cells, _, w_vol, cell_vols, _, _ = helper._precompute_geometry(tagged)
    xi_pts, _ = _tet_quadrature(tagged.cell_type)
    shape_q = tet_shape_values_ref(tagged.cell_type, xi_pts)  # (Q, n_loc)
    n_elem = cells.shape[0]
    lump_fractions = _lumped_fractions(tagged.cell_type)
    heat_w_per_mj = thermal_spec.heat_fraction * _MJ_TO_J  # J per mJ of dissipation

    steps = [
        LoadStep3D(
            step_index=k - 1,
            time_s=k * load.dt_s,
            dt_s=load.dt_s,
            dirichlet_bcs=(
                DirichletBC3D("fix", (_TAG_MIN,), comps, (0.0, 0.0, 0.0)),
                DirichletBC3D(
                    "drive",
                    (_TAG_MAX,),
                    (load.axis,),
                    (load.strain_at_step(k) * amplitude_scale,),
                ),
            ),
        )
        for k in range(1, load.n_steps + 1)
    ]

    n_steps = len(steps)
    time_s = np.zeros(n_steps)
    disp = np.zeros(n_steps)
    force = np.zeros(n_steps)
    mean_t = np.full(n_steps, float(thermal_spec.initial_temperature_k))
    max_t = np.full(n_steps, float(thermal_spec.initial_temperature_k))
    step_diss = np.zeros(n_steps)
    entropy_mj_per_k = 0.0
    cycle_density = np.zeros(n_elem)  # dissipation per element volume, current cycle
    last_cycle_density = np.zeros(n_elem)
    counter = {"k": 0}

    def temperature_provider(_step: LoadStep3D) -> FloatArray:
        theta_q = np.einsum("qn,en->eq", shape_q, heat.theta[cells])
        return np.asarray(theta_q, dtype=np.float64)

    def observer(snap: StepEnergySnapshot) -> None:
        nonlocal entropy_mj_per_k, cycle_density, last_cycle_density
        k = counter["k"]
        counter["k"] = k + 1
        q_density = snap.dissipation_q  # mJ/mm^3 released in this step
        # Heat source in W: J per step over the step length, at the same quadrature.
        src = np.zeros(heat.n_nodes)
        power_q = q_density * (heat_w_per_mj / snap.dt_s)  # W/mm^3
        element_power = np.einsum("eq,eq->e", snap.weights_q, power_q)  # W per element
        np.add.at(src, cells, element_power[:, None] * lump_fractions[None, :])
        theta_start_q = snap.temperature_q
        if theta_start_q is not None:
            entropy_mj_per_k += float(
                np.sum(snap.weights_q * q_density / theta_start_q)
            )
        heat.advance(src, snap.dt_s)
        element_density = np.einsum("eq,eq->e", snap.weights_q, q_density) / cell_vols
        cycle_density = cycle_density + element_density
        if (k + 1) % load.steps_per_cycle == 0:
            last_cycle_density = cycle_density.copy()
            cycle_density = np.zeros(n_elem)
        time_s[k] = snap.time_s
        disp[k] = load.strain_at_step(k + 1) * amplitude_scale
        force[k] = float(np.sum(snap.internal_force.reshape(-1, 3)[driven_nodes, axis]))
        mean_t[k] = heat.mean_temperature()
        max_t[k] = float(np.max(heat.theta))
        step_diss[k] = snap.dissipation_total

    traj = solve_incremental_fem_3d_trajectory(
        tagged,
        model,
        steps,
        solver_tolerance=solver_tolerance,
        temperature_provider=temperature_provider,
        step_observer=observer,
        record_energy=True,
        energy_config=audit_config,
        energy_steps_per_cycle=load.steps_per_cycle,
    )
    assert traj.energy_ledger is not None
    rho_cp_j = (
        _MJ_TO_J
        * thermal_spec.material.density_t_per_mm3
        * thermal_spec.material.specific_heat_mj_per_t_k
    )  # J / (mm^3 K)
    rise_elem = heat_w_per_mj * last_cycle_density / rho_cp_j  # K per cycle, adiabatic
    nodal_density = _nodal_from_elements(
        cells, heat.n_nodes, last_cycle_density, cell_vols
    )
    mass_weights = cell_vols / float(np.sum(cell_vols))
    # A run that stopped early ends at its last solved step, not in zeros.
    solved = traj.solved_steps
    ran = slice(0, max(len(solved), 1))
    return CyclicSelfHeatingResult(
        mesh_id=mesh.mesh_id,
        converged=traj.converged,
        steps_per_cycle=load.steps_per_cycle,
        frequency_hz=load.frequency_hz,
        time_s=time_s[ran],
        displacement_mm=disp[ran],
        force_n=force[ran],
        mean_temperature_k=mean_t[ran],
        max_temperature_k=max_t[ran],
        step_dissipation_mj=step_diss[ran],
        nodal_temperature_k=heat.theta.copy(),
        nodal_displacement=(
            solved[-1].nodal_displacement if solved else np.zeros((heat.n_nodes, 3))
        ),
        nodal_cycle_dissipation_mj_per_mm3=nodal_density,
        adiabatic_rise_per_cycle_k_max=float(np.max(rise_elem)),
        adiabatic_rise_per_cycle_k_mean=float(np.sum(rise_elem * mass_weights)),
        entropy_production_j_per_k=entropy_mj_per_k * _MJ_TO_J,
        ledger=traj.energy_ledger,
        heat_balance=heat.balance(),
        heat_fraction=thermal_spec.heat_fraction,
        initial_temperature_k=thermal_spec.initial_temperature_k,
        activation_temperature_k=law.activation_temperature_k,
        wall_time_s=time.perf_counter() - t0,
        convergence=traj.convergence,
    )


__all__ = (
    "SELF_HEATING_SCHEMA",
    "CyclicLoadSpec",
    "CyclicSelfHeatingResult",
    "HeatBalance",
    "SelfHeatingThermal",
    "nodal_heat_capacity_j_per_k",
    "solve_cyclic_self_heating_3d",
)
