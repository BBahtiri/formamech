"""ASTM E1049 Rainflow Fatigue & Phase-Field Fracture (V4-3).

Implements two production durability & damage modules:

1. **Fatigue Life Evaluation** (:func:`rainflow_count_astm_e1049`,
   :func:`evaluate_fatigue_life`):
   * ASTM E1049-85 turning-point reduction + 3-point stack rainflow cycle counting,
   * Goodman and Gerber mean-stress corrections,
   * Basquin stress-life (S-N) and Coffin-Manson strain-life (E-N),
   * Palmgren-Miner linear cumulative damage rule ``D = sum_i n_i / N_{f,i}``.
2. **Phase-Field Fracture at Prescribed Loads** (:func:`solve_phase_field_fracture`):
   displacement and damage in balance at each load step, by
   :func:`~piginot.stateful.crack_loading_3d.settle`, with the damage bounded by that of
   the step before. To follow a crack past the highest load, see
   :mod:`~piginot.stateful.part_fracture_3d`.
"""

from __future__ import annotations

import hashlib
import json
import math
import time
import zipfile
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass
from enum import StrEnum
from pathlib import Path
from typing import Any, Final

import numpy as np
from numpy.typing import NDArray

from piginot.contracts.canonical import canonical_json_bytes
from piginot.contracts.convergence import (
    ConvergenceRecorder,
    ConvergenceReport,
    IncrementRecord,
    SolveStatus,
    StopCause,
)
from piginot.fem.backend_3d import DirichletBC3D, TractionBC3D
from piginot.geometry.mesh3d import CanonicalMesh3D, CellType3D
from piginot.stateful.crack_growth_3d import CrackingBody3D
from piginot.stateful.crack_loading_3d import LoadMethod, settle
from piginot.stateful.crack_models import (
    CrackLaw,
    CrackModel,
    Softening,
    TensionSplit,
)

FloatArray = NDArray[np.float64]
IntArray = NDArray[np.int64]

FATIGUE_RESULT_SCHEMA: Final = "formamech.fatigue-life-v1"
PHASE_FIELD_RESULT_SCHEMA: Final = "formamech.phase-field-fracture-v1"
PHASE_FIELD_STATE_SCHEMA: Final = "formamech.phase-field-state-v1"

#: Largest force out of balance, over the forces in the part, in a settled load step.
_FORCE_TOLERANCE: Final = 1.0e-7


class MeanStressModel(StrEnum):
    """Mean-stress correction models for cyclic fatigue."""

    NONE = "none"
    GOODMAN = "goodman"
    GERBER = "gerber"


class FatigueModel(StrEnum):
    """Fatigue life-curve formulation."""

    BASQUIN_SN = "basquin-sn"
    COFFIN_MANSON_EN = "coffin-manson-en"


@dataclass(frozen=True, slots=True)
class RainflowCycle:
    """One extracted rainflow cycle or half-cycle."""

    range_mpa: float
    amplitude_mpa: float
    mean_mpa: float
    count: float  # 0.5 for half-cycle, 1.0 for full cycle


@dataclass(frozen=True, slots=True)
class FatigueMaterialSpec:
    """Cyclic S-N / E-N fatigue material properties (MPa units)."""

    name: str
    ultimate_tensile_mpa: float
    fatigue_strength_coeff_mpa: float  # sigma_f'
    fatigue_strength_exp: float  # b < 0
    youngs_modulus_mpa: float = 210_000.0
    fatigue_ductility_coeff: float = 0.5  # eps_f'
    fatigue_ductility_exp: float = -0.6  # c < 0
    endurance_limit_mpa: float = 0.0

    def __post_init__(self) -> None:
        for name, val in (
            ("ultimate_tensile_mpa", self.ultimate_tensile_mpa),
            ("fatigue_strength_coeff_mpa", self.fatigue_strength_coeff_mpa),
            ("fatigue_strength_exp", self.fatigue_strength_exp),
            ("youngs_modulus_mpa", self.youngs_modulus_mpa),
            ("fatigue_ductility_coeff", self.fatigue_ductility_coeff),
            ("fatigue_ductility_exp", self.fatigue_ductility_exp),
            ("endurance_limit_mpa", self.endurance_limit_mpa),
        ):
            if not math.isfinite(float(val)):
                raise ValueError(f"FatigueMaterialSpec.{name} must be finite")
        if self.ultimate_tensile_mpa <= 0.0 or self.fatigue_strength_coeff_mpa <= 0.0:
            raise ValueError("strength parameters must be positive")
        if self.fatigue_strength_exp >= 0.0 or self.fatigue_ductility_exp >= 0.0:
            raise ValueError("fatigue exponents b and c must be strictly negative")
        if self.fatigue_ductility_coeff <= 0.0:
            raise ValueError("fatigue_ductility_coeff must be positive")
        if self.youngs_modulus_mpa <= 0.0:
            raise ValueError("youngs_modulus_mpa must be positive")
        if self.endurance_limit_mpa < 0.0:
            raise ValueError("endurance_limit_mpa must be nonnegative")


@dataclass(frozen=True, slots=True)
class FatigueLifeResult:
    """Auditable ASTM E1049 rainflow + Palmgren-Miner fatigue assessment."""

    material_name: str
    model: FatigueModel
    mean_stress_model: MeanStressModel
    cycles: tuple[RainflowCycle, ...]
    miner_damage: float
    blocks_to_failure: float
    safety_factor_life: float
    status: str  # "SAFE" | "FATIGUE_FAILURE_PREDICTED"

    def document(self) -> dict[str, Any]:
        return {
            "schema": FATIGUE_RESULT_SCHEMA,
            "material_name": self.material_name,
            "model": self.model.value,
            "mean_stress_model": self.mean_stress_model.value,
            "cycle_count": len(self.cycles),
            "miner_damage": (
                float(self.miner_damage) if math.isfinite(self.miner_damage) else None
            ),
            "blocks_to_failure": (
                float(self.blocks_to_failure)
                if math.isfinite(self.blocks_to_failure)
                else None
            ),
            "safety_factor_life": (
                float(self.safety_factor_life)
                if math.isfinite(self.safety_factor_life)
                else None
            ),
            "status": self.status,
        }


def _extract_turning_points(series: Sequence[float]) -> list[float]:
    """Filter a stress/strain history down to local peaks and valleys."""
    vals = [float(v) for v in series]
    if any(not math.isfinite(v) for v in vals):
        raise ValueError("stress_history_mpa must contain only finite numbers")
    if len(vals) < 2:
        return vals
    dedup: list[float] = [vals[0]]
    for fv in vals[1:]:
        if abs(fv - dedup[-1]) > 1.0e-14:
            dedup.append(fv)
    if len(dedup) <= 2:
        return dedup
    pts: list[float] = [dedup[0]]
    for idx in range(1, len(dedup) - 1):
        d1 = dedup[idx] - dedup[idx - 1]
        d2 = dedup[idx + 1] - dedup[idx]
        if d1 * d2 < 0.0:
            pts.append(dedup[idx])
    pts.append(dedup[-1])
    return pts


def _rearrange_repeating_block(reversals: list[float]) -> list[float]:
    """Rearrange a periodic block to start & end at its global maximum (ASTM E1049 §5.4.4)."""
    pts = list(reversals)
    if len(pts) < 3:
        return pts
    if abs(pts[-1] - pts[0]) <= 1.0e-14:
        pts.pop()
    # Prune circular non-turning points across the periodic wrap-around boundary
    changed = True
    while changed and len(pts) >= 3:
        changed = False
        n = len(pts)
        for i in range(n):
            p_prev = pts[i - 1]
            p_curr = pts[i]
            p_next = pts[(i + 1) % n]
            if (p_curr - p_prev) * (p_next - p_curr) >= -1.0e-28:
                pts.pop(i)
                changed = True
                break
    if len(pts) < 2:
        return pts
    i_max = max(range(len(pts)), key=lambda i: pts[i])
    return pts[i_max:] + pts[:i_max] + [pts[i_max]]


def rainflow_count_astm_e1049(
    stress_history_mpa: Sequence[float],
    *,
    repeating_block: bool = False,
) -> tuple[RainflowCycle, ...]:
    """Extract full (1.0) and half (0.5) cycles via ASTM E1049-85 3-point algorithm."""
    reversals = _extract_turning_points(stress_history_mpa)
    if repeating_block:
        reversals = _rearrange_repeating_block(reversals)
    if len(reversals) < 2:
        return ()

    stack: list[float] = []
    cycles: list[RainflowCycle] = []

    for val in reversals:
        stack.append(val)
        while len(stack) >= 3:
            x_range = abs(stack[-1] - stack[-2])
            y_range = abs(stack[-2] - stack[-3])
            if x_range < y_range - 1.0e-14:
                break
            if len(stack) == 3:
                y_mean = 0.5 * (stack[0] + stack[1])
                if repeating_block:
                    # Rearranged periodic block starts/ends at global extremum:
                    # touching stack[0] closes a full cycle (ASTM E1049 §5.4.4).
                    cycles.append(
                        RainflowCycle(
                            range_mpa=y_range,
                            amplitude_mpa=0.5 * y_range,
                            mean_mpa=y_mean,
                            count=1.0,
                        )
                    )
                    stack.pop()
                    stack.pop()
                else:
                    # Half-cycle starting at the beginning of an open-ended series
                    cycles.append(
                        RainflowCycle(
                            range_mpa=y_range,
                            amplitude_mpa=0.5 * y_range,
                            mean_mpa=y_mean,
                            count=0.5,
                        )
                    )
                    stack.pop(0)
            else:
                # Full enclosed cycle
                y_mean = 0.5 * (stack[-2] + stack[-3])
                cycles.append(
                    RainflowCycle(
                        range_mpa=y_range,
                        amplitude_mpa=0.5 * y_range,
                        mean_mpa=y_mean,
                        count=1.0,
                    )
                )
                top = stack.pop()
                stack.pop()
                stack.pop()
                stack.append(top)

    # Remaining stack ranges count as half-cycles
    for idx in range(len(stack) - 1):
        r = abs(stack[idx + 1] - stack[idx])
        m = 0.5 * (stack[idx + 1] + stack[idx])
        cycles.append(
            RainflowCycle(range_mpa=r, amplitude_mpa=0.5 * r, mean_mpa=m, count=0.5)
        )
    return tuple(cycles)


def _equivalent_amplitude(
    amp_mpa: float, mean_mpa: float, uts_mpa: float, model: MeanStressModel
) -> float:
    """Apply Goodman or Gerber mean-stress correction with static UTS rupture guard."""
    if mean_mpa + amp_mpa >= uts_mpa:
        return float("inf")
    if model is MeanStressModel.NONE or mean_mpa <= 0.0:
        return amp_mpa
    ratio = mean_mpa / uts_mpa
    if ratio >= 1.0:
        return float("inf")
    if model is MeanStressModel.GOODMAN:
        return amp_mpa / (1.0 - ratio)
    return amp_mpa / (1.0 - ratio * ratio)


def _neuber_elastoplastic_strain_amp(
    sig_eq_mpa: float, mat: FatigueMaterialSpec
) -> float:
    """Convert elastic nominal stress amplitude to local elastoplastic strain via Neuber + Ramberg-Osgood.

    Compatibility of Basquin and Coffin-Manson defines the cyclic Ramberg-Osgood curve::

        eps_a(sigma_a) = sigma_a / E + eps_f' * (sigma_a / sigma_f')^(c / b)

    Neuber's rule ``sigma_a * eps_a(sigma_a) = sig_eq^2 / E`` has a unique positive
    root ``sigma_a in (0, sig_eq]``, capturing cyclic plasticity in LCF while
    recovering ``eps_a -> sig_eq / E`` smoothly in HCF.
    """
    if sig_eq_mpa <= 1.0e-15:
        return 0.0
    e_mpa = mat.youngs_modulus_mpa
    target_energy = (sig_eq_mpa * sig_eq_mpa) / e_mpa
    exp_ratio = mat.fatigue_ductility_exp / mat.fatigue_strength_exp  # c / b > 0

    def _neuber_res(sig_a: float) -> float:
        if sig_a <= 0.0:
            return -target_energy
        eps_tot = sig_a / e_mpa + mat.fatigue_ductility_coeff * (
            (sig_a / mat.fatigue_strength_coeff_mpa) ** exp_ratio
        )
        return float(sig_a * eps_tot - target_energy)

    lo = 0.0
    hi = sig_eq_mpa
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        if _neuber_res(mid) < 0.0:
            lo = mid
        else:
            hi = mid
    sig_local = max(0.5 * (lo + hi), 1.0e-30)
    return float(target_energy / sig_local)


def _coffin_manson_cycles(strain_amp: float, mat: FatigueMaterialSpec) -> float:
    """Solve ``eps_a = (sigma_f'/E)*(2N)^b + eps_f'*(2N)^c`` for ``N_f``."""
    if strain_amp <= 1.0e-15:
        return float("inf")
    # Bracket in log10(2 N_f) space over [-2, 14]
    e_coeff = mat.fatigue_strength_coeff_mpa / mat.youngs_modulus_mpa
    b = mat.fatigue_strength_exp
    d_coeff = mat.fatigue_ductility_coeff
    c = mat.fatigue_ductility_exp

    def _f(log_2n: float) -> float:
        two_n = float(10.0**log_2n)
        return float(e_coeff * (two_n**b) + d_coeff * (two_n**c) - strain_amp)

    lo, hi = -2.0, 14.0
    if _f(lo) <= 0.0:
        return float(0.5 * (10.0**lo))
    if _f(hi) >= 0.0:
        return float("inf")
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        if _f(mid) > 0.0:
            lo = mid
        else:
            hi = mid
    return float(0.5 * (10.0 ** (0.5 * (lo + hi))))


def evaluate_fatigue_life(
    stress_history_mpa: Sequence[float],
    material: FatigueMaterialSpec,
    *,
    model: FatigueModel = FatigueModel.BASQUIN_SN,
    mean_stress_model: MeanStressModel = MeanStressModel.GOODMAN,
    block_repetitions: float = 1.0,
    repeating_block: bool | None = None,
) -> FatigueLifeResult:
    """Compute ASTM E1049 rainflow cycles and Palmgren-Miner cumulative damage."""
    if not math.isfinite(block_repetitions) or block_repetitions <= 0.0:
        raise ValueError("block_repetitions must be finite and positive")
    use_repeating = (
        (block_repetitions > 1.0) if repeating_block is None else bool(repeating_block)
    )
    cycles = rainflow_count_astm_e1049(
        stress_history_mpa, repeating_block=use_repeating
    )
    damage_per_block = 0.0

    for cyc in cycles:
        sig_eq = _equivalent_amplitude(
            cyc.amplitude_mpa,
            cyc.mean_mpa,
            material.ultimate_tensile_mpa,
            mean_stress_model,
        )
        if not math.isfinite(sig_eq):
            damage_per_block = float("inf")
            break
        if sig_eq <= material.endurance_limit_mpa or sig_eq <= 1.0e-15:
            continue
        if model is FatigueModel.BASQUIN_SN:
            # sig_eq = sigma_f' * (2 N_f)^b => N_f = 0.5 * (sig_eq / sigma_f')^(1/b)
            n_f = 0.5 * (
                (sig_eq / material.fatigue_strength_coeff_mpa)
                ** (1.0 / material.fatigue_strength_exp)
            )
        else:
            eps_a = _neuber_elastoplastic_strain_amp(sig_eq, material)
            n_f = _coffin_manson_cycles(eps_a, material)
        if n_f <= 0.0:
            damage_per_block = float("inf")
            break
        if math.isfinite(n_f):
            damage_per_block += cyc.count / n_f

    total_damage = damage_per_block * float(block_repetitions)
    blocks_to_fail = (
        float("inf") if damage_per_block <= 1.0e-30 else (1.0 / damage_per_block)
    )
    sf_life = float("inf") if total_damage <= 1.0e-30 else (1.0 / total_damage)
    status = "SAFE" if total_damage < 1.0 else "FATIGUE_FAILURE_PREDICTED"
    return FatigueLifeResult(
        material_name=material.name,
        model=model,
        mean_stress_model=mean_stress_model,
        cycles=cycles,
        miner_damage=float(total_damage),
        blocks_to_failure=float(blocks_to_fail),
        safety_factor_life=float(sf_life),
        status=status,
    )


# ---------------------------------------------------------------------------
# Phase-Field Fracture at Prescribed Loads
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class PhaseFieldConfig:
    """A material that cracks, and how its load steps are solved, on 3D TET4."""

    youngs_modulus_mpa: float = 20_000.0
    poisson_ratio: float = 0.25
    fracture_toughness_gc_n_per_mm: float = 0.5
    length_scale_lc_mm: float = 2.0
    residual_stiffness_k: float = 1.0e-6
    load_steps: int = 8
    # The most passes between displacement and damage in one load step, or steps of the
    # monolithic method. A step in which a crack runs needs many; a step that has not
    # settled by then ends the solve.
    staggered_iters: int = 400
    tolerance: float = 1.0e-4
    method: LoadMethod = LoadMethod.STAGGERED
    model: CrackModel = CrackModel.AT2
    tensile_strength_mpa: float | None = None  # of the cohesive model only
    softening: Softening = Softening.LINEAR
    split: TensionSplit = TensionSplit.SPECTRAL

    def __post_init__(self) -> None:
        for name in ("fracture_toughness_gc_n_per_mm", "length_scale_lc_mm"):
            value = getattr(self, name)
            if not math.isfinite(value) or value <= 0.0:
                raise ValueError(f"{name} must be finite and positive")
        if not math.isfinite(self.residual_stiffness_k) or not (
            0.0 < self.residual_stiffness_k < 1.0
        ):
            raise ValueError("residual_stiffness_k must lie in (0, 1)")
        if type(self.load_steps) is not int or self.load_steps < 1:
            raise ValueError("load_steps must be an integer >= 1")
        if type(self.staggered_iters) is not int or self.staggered_iters < 1:
            raise ValueError("staggered_iters must be an integer >= 1")
        if not math.isfinite(self.tolerance) or self.tolerance <= 0.0:
            raise ValueError("tolerance must be finite and positive")
        _ = self.law  # checks the material

    @property
    def law(self) -> CrackLaw:
        return CrackLaw(
            youngs_modulus_mpa=self.youngs_modulus_mpa,
            poisson_ratio=self.poisson_ratio,
            toughness_n_per_mm=self.fracture_toughness_gc_n_per_mm,
            length_scale_mm=self.length_scale_lc_mm,
            model=self.model,
            tensile_strength_mpa=self.tensile_strength_mpa,
            softening=self.softening,
            split=self.split,
            residual_stiffness=self.residual_stiffness_k,
        )


PhaseFieldWarmStartPredictor = Callable[
    [float, FloatArray, FloatArray],
    tuple[FloatArray | None, FloatArray | None],
]


@dataclass(frozen=True, slots=True)
class PhaseFieldFractureResult:
    """Auditable phase-field fracture history & fields at prescribed loads.

    Holds the load steps that were solved and nothing else: the solve ends at the first
    step that does not settle, ``convergence`` says why, and the final fields are those
    of the last solved step. Pass the result to :func:`solve_phase_field_fracture` as
    ``resume_from`` to go on from there.
    """

    mesh_id: str
    load_factors: tuple[float, ...]
    max_damage_history: tuple[float, ...]
    crack_surface_energy_mj: tuple[float, ...]
    monotone_irreversible: bool
    final_damage_nodal: FloatArray  # (N_nodes,) in [0, 1]
    final_displacement_mm: FloatArray  # (N_nodes, 3)
    wall_time_s: float
    total_newton_iterations: int = 0
    total_staggered_iterations: int = 0
    per_step_newton_iterations: tuple[int, ...] = ()
    per_step_staggered_iterations: tuple[int, ...] = ()
    reaction_force_history_n: tuple[float, ...] = ()
    damage_snapshots: tuple[FloatArray, ...] = ()
    displacement_snapshots: tuple[FloatArray, ...] = ()
    external_work_mj: float = 0.0
    initial_crack_surface_energy_mj: float = 0.0  # of a crack given at the start
    convergence: ConvergenceReport | None = None

    @property
    def converged(self) -> bool:
        return self.convergence is not None and self.convergence.converged

    @property
    def reason(self) -> str:
        if self.convergence is None:
            return "the solver did not report how it ended"
        return self.convergence.reason

    def document(self) -> dict[str, Any]:
        return {
            "schema": PHASE_FIELD_RESULT_SCHEMA,
            "converged": self.converged,
            "reason": self.reason,
            "mesh_id": self.mesh_id,
            "load_steps": len(self.load_factors),
            "max_damage": float(self.max_damage_history[-1])
            if self.max_damage_history
            else 0.0,
            "final_crack_surface_energy_mj": float(self.crack_surface_energy_mj[-1])
            if self.crack_surface_energy_mj
            else 0.0,
            "monotone_irreversible": self.monotone_irreversible,
            "total_newton_iterations": int(self.total_newton_iterations),
            "total_staggered_iterations": int(self.total_staggered_iterations),
            "wall_time_s": float(self.wall_time_s),
            "convergence": (
                None if self.convergence is None else self.convergence.document()
            ),
        }


def solve_phase_field_fracture(
    mesh: CanonicalMesh3D,
    *,
    dirichlet_bcs: Sequence[DirichletBC3D],
    traction_bcs: Sequence[TractionBC3D] = (),
    config: PhaseFieldConfig | None = None,
    initial_damage_nodal: FloatArray | None = None,
    warm_start_predictor: PhaseFieldWarmStartPredictor | None = None,
    record_history: bool = False,
    cold_start_each_step: bool = False,
    resume_from: PhaseFieldFractureResult | None = None,
) -> PhaseFieldFractureResult:
    """Raise moved supports, or loads, in even steps on a 3D ``TET4`` mesh that cracks.

    A load step counts as solved when the damage no longer changes between two passes and
    the displacement is in equilibrium with it. The first step that does not get there
    within ``config.staggered_iters`` ends the solve, because everything after it would
    grow from a crack that was never settled. No damage is below that of the step before.

    ``resume_from`` is an earlier result on the same mesh and loads: its solved steps are
    kept and the solve goes on with the steps of ``config`` beyond them.
    ``warm_start_predictor`` offers a first guess for each step. It can not change what a
    step converges to, only how fast.
    """
    t0 = time.perf_counter()
    if mesh.cell_type is not CellType3D.TET4:
        raise ValueError("solve_phase_field_fracture currently requires TET4 meshes")
    cfg = PhaseFieldConfig() if config is None else config
    body = CrackingBody3D(
        mesh, cfg.law, dirichlet_bcs=dirichlet_bcs, traction_bcs=traction_bcs
    )
    n = len(body.nodes)
    damage: FloatArray = np.zeros(n)
    if initial_damage_nodal is not None:
        damage = _nodal(initial_damage_nodal, n, "initial_damage_nodal")
        damage = np.clip(damage, 0.0, 1.0)
    #: Displacement divided by the load factor.
    shape: FloatArray = body.moved.copy()
    done = resume_from
    if done is not None:
        if done.mesh_id != mesh.mesh_id:
            raise ValueError("resume_from was solved on another mesh")
        if done.convergence is None:
            raise ValueError("resume_from does not hold the state to go on from")
        damage = done.final_damage_nodal.copy()
        if done.load_factors:
            shape = done.final_displacement_mm.reshape(-1) / done.load_factors[-1]
    trace = ConvergenceRecorder(
        f"phase-field-{cfg.model.value}",
        resume_from=None if done is None else done.convergence,
    )
    factors = [] if done is None else list(done.load_factors)
    peaks = [] if done is None else list(done.max_damage_history)
    crack_energies = [] if done is None else list(done.crack_surface_energy_mj)
    reactions = [] if done is None else list(done.reaction_force_history_n)
    solves = [] if done is None else list(done.per_step_newton_iterations)
    turns = [] if done is None else list(done.per_step_staggered_iterations)
    damages = [] if done is None else list(done.damage_snapshots)
    moves = [] if done is None else list(done.displacement_snapshots)
    work = 0.0 if done is None else float(done.external_work_mj)
    at_start = (
        body.crack_energy(damage)
        if done is None
        else done.initial_crack_surface_energy_mj
    )

    def watch(residual: float, change: float) -> None:
        trace.residual(residual, 1.0)
        trace.change(change)

    solved = factors[-1] if factors else 0.0
    pushing = _pushing(body, shape, damage, solved)
    for step in range(1, cfg.load_steps + 1):
        factor = step / cfg.load_steps
        if factor <= solved + 1.0e-12:
            continue
        trace.start(factor)
        guess_u: FloatArray = (
            body.moved.copy() if cold_start_each_step else shape.copy()
        )
        guess_d: FloatArray = damage
        if warm_start_predictor is not None:
            offered_u, offered_d = warm_start_predictor(
                factor, (solved * shape).reshape(-1, 3), damage
            )
            if offered_u is not None:
                guess_u = _nodal(offered_u, 3 * n, "warm-start displacement") / factor
            if offered_d is not None:
                guess_d = _nodal(offered_d, n, "warm-start damage")
                guess_d = np.clip(guess_d, damage, 1.0)
            held = np.ones(3 * n, dtype=bool)
            held[body.free] = False
            guess_u[held] = body.moved[held]
        now = settle(
            body,
            guess_u,
            guess_d,
            damage,
            factor,
            method=cfg.method,
            max_turns=cfg.staggered_iters,
            damage_tolerance=cfg.tolerance,
            force_tolerance=_FORCE_TOLERANCE,
            watch=watch,
        )
        if not now.converged:
            # Nothing of the unsolved step is kept.
            trace.stop(
                StopCause.MAX_ITER if now.failure is None else StopCause.DIVERGED,
                f"load step {step} of {cfg.load_steps} did not settle"
                + (
                    f" in {cfg.staggered_iters} passes between displacement and damage"
                    if now.failure is None
                    else f": {now.failure}"
                ),
            )
            solves_lost, turns_lost = now.linear_solves, now.turns
            break
        trace.accept()
        # Rounded as in a saved state, so that a run that goes on gives the same digits.
        reached = factor * now.displacement / factor
        pushes = _pushing(body, reached, now.damage, factor)
        work += 0.5 * float((pushing + pushes) @ (factor * reached - solved * shape))
        shape, damage, solved, pushing = reached, now.damage, factor, pushes
        factors.append(factor)
        peaks.append(float(np.max(damage)))
        crack_energies.append(body.crack_energy(damage))
        reactions.append(
            factor * body.unit_load_n
            if body.by_force
            else float(pushes @ np.sign(body.moved))
        )
        solves.append(now.linear_solves)
        turns.append(now.turns)
        if record_history:
            damages.append(damage.copy())
            moves.append((factor * shape).reshape(-1, 3))
    else:
        solves_lost = turns_lost = 0

    # Work done on the part against what it stores and what the crack took. A crack that
    # jumps within one step releases more than it takes, which shows up here.
    spent = solved**2 * body.elastic_energy(shape, damage)[0]
    if crack_energies:
        spent += crack_energies[-1] - at_start
    return PhaseFieldFractureResult(
        mesh_id=mesh.mesh_id,
        load_factors=tuple(factors),
        max_damage_history=tuple(peaks),
        crack_surface_energy_mj=tuple(crack_energies),
        monotone_irreversible=True,
        final_damage_nodal=damage,
        final_displacement_mm=(solved * shape).reshape(-1, 3),
        wall_time_s=time.perf_counter() - t0,
        total_newton_iterations=sum(solves) + solves_lost,
        total_staggered_iterations=sum(turns) + turns_lost,
        per_step_newton_iterations=tuple(solves),
        per_step_staggered_iterations=tuple(turns),
        reaction_force_history_n=tuple(reactions),
        damage_snapshots=tuple(damages),
        displacement_snapshots=tuple(moves),
        external_work_mj=work,
        initial_crack_surface_energy_mj=at_start,
        convergence=trace.report(
            returns_last_solved_state=True,
            irreversibility_violations=0,
            energy_balance_error_rel=abs(work - spent) / work if work > 0.0 else None,
        ),
    )


def _nodal(values: FloatArray, size: int, name: str) -> FloatArray:
    out = np.array(values, dtype=np.float64).reshape(-1)
    if out.shape != (size,) or not np.all(np.isfinite(out)):
        raise ValueError(f"{name} must be finite with {size} entries")
    return out


def _pushing(
    body: CrackingBody3D, shape: FloatArray, damage: FloatArray, factor: float
) -> FloatArray:
    """The forces (N) that do work on the part: its loads, or those at moved supports."""
    if body.by_force:
        return factor * body.load
    forces, _ = body.internal_forces(shape, damage, with_tangent=False)
    return np.asarray(np.where(body.moved != 0.0, factor * forces, 0.0))


def phase_field_problem_sha256(
    mesh: CanonicalMesh3D,
    dirichlet_bcs: Sequence[DirichletBC3D],
    config: PhaseFieldConfig,
) -> str:
    """Hash of the problem itself: mesh, loads and material, not how it is stepped."""
    law = config.law
    # The brittle model with the spectral split had no name in states written earlier.
    named = (
        {}
        if law.model is CrackModel.AT2 and law.split is TensionSplit.SPECTRAL
        else {
            "model": [law.model.value, law.split.value, law.softening.value],
            "strength": law.strength_mpa,
        }
    )
    digest = hashlib.sha256()
    digest.update(np.asarray(mesh.nodes, dtype="<f8").tobytes())
    digest.update(np.asarray(mesh.cells, dtype="<i8").tobytes())
    digest.update(
        canonical_json_bytes(
            {
                "supports": [
                    [list(bc.face_tags), list(bc.components), list(bc.values_mm)]
                    for bc in dirichlet_bcs
                ],
                "material": [
                    float(config.youngs_modulus_mpa),
                    float(config.poisson_ratio),
                    float(config.fracture_toughness_gc_n_per_mm),
                    float(config.length_scale_lc_mm),
                    float(config.residual_stiffness_k),
                ],
                **named,
            }
        )
    )
    return digest.hexdigest()


def save_phase_field_state(
    path: Path, result: PhaseFieldFractureResult, *, problem_sha256: str
) -> None:
    """Write the last solved step and the history before it, to go on from later.

    Holds no pickled objects. Field snapshots of the steps before it are not kept.
    """
    if result.convergence is None:
        raise ValueError("the result does not hold the state to go on from")
    head = {
        "schema": PHASE_FIELD_STATE_SCHEMA,
        "problem_sha256": problem_sha256,
        "mesh_id": result.mesh_id,
        "external_work_mj": float(result.external_work_mj),
        "initial_crack_surface_energy_mj": float(
            result.initial_crack_surface_energy_mj
        ),
        "total_newton_iterations": int(sum(result.per_step_newton_iterations)),
        "total_staggered_iterations": int(sum(result.per_step_staggered_iterations)),
        "irreversibility_violations": result.convergence.irreversibility_violations
        or 0,
        "solver": result.convergence.solver,
        "increments": [asdict(i) for i in result.convergence.increments if i.converged],
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path,
        head=np.array(json.dumps(head)),
        final_damage_nodal=result.final_damage_nodal,
        final_displacement_mm=result.final_displacement_mm,
        load_factors=np.array(result.load_factors),
        max_damage_history=np.array(result.max_damage_history),
        crack_surface_energy_mj=np.array(result.crack_surface_energy_mj),
        reaction_force_history_n=np.array(result.reaction_force_history_n),
        per_step_newton_iterations=np.array(result.per_step_newton_iterations),
        per_step_staggered_iterations=np.array(result.per_step_staggered_iterations),
    )


def load_phase_field_state(
    path: Path, *, problem_sha256: str
) -> PhaseFieldFractureResult:
    """Read a state written by :func:`save_phase_field_state` for the same problem."""
    try:
        with np.load(path, allow_pickle=False) as data:
            head = json.loads(str(data["head"]))
            arrays = {name: data[name] for name in data.files if name != "head"}
        if head["schema"] != PHASE_FIELD_STATE_SCHEMA:
            raise ValueError(f"schema {head['schema']!r}")
    except (KeyError, TypeError, ValueError, zipfile.BadZipFile) as exc:
        raise ValueError(f"{path.name} is not a phase-field state file") from exc
    if head["problem_sha256"] != problem_sha256:
        raise ValueError(
            f"{path.name} belongs to another part, load or material: start this one "
            "without resume_from"
        )
    increments = tuple(
        IncrementRecord(
            load_factor=float(i["load_factor"]),
            converged=True,
            residuals=tuple(i["residuals"]),
            changes=tuple(i["changes"]),
            cutbacks=int(i["cutbacks"]),
        )
        for i in head["increments"]
    )
    trace = ConvergenceReport(
        solver=str(head["solver"]),
        status=SolveStatus.CONVERGED,
        reason="solved so far",
        last_converged_load_factor=increments[-1].load_factor if increments else 0.0,
        increments=increments,
        irreversibility_violations=int(head["irreversibility_violations"]),
    )
    return PhaseFieldFractureResult(
        mesh_id=str(head["mesh_id"]),
        load_factors=tuple(float(v) for v in arrays["load_factors"]),
        max_damage_history=tuple(float(v) for v in arrays["max_damage_history"]),
        crack_surface_energy_mj=tuple(
            float(v) for v in arrays["crack_surface_energy_mj"]
        ),
        monotone_irreversible=head["irreversibility_violations"] == 0,
        final_damage_nodal=arrays["final_damage_nodal"],
        final_displacement_mm=arrays["final_displacement_mm"],
        wall_time_s=0.0,
        total_newton_iterations=int(head["total_newton_iterations"]),
        total_staggered_iterations=int(head["total_staggered_iterations"]),
        per_step_newton_iterations=tuple(
            int(v) for v in arrays["per_step_newton_iterations"]
        ),
        per_step_staggered_iterations=tuple(
            int(v) for v in arrays["per_step_staggered_iterations"]
        ),
        reaction_force_history_n=tuple(
            float(v) for v in arrays["reaction_force_history_n"]
        ),
        external_work_mj=float(head["external_work_mj"]),
        initial_crack_surface_energy_mj=float(head["initial_crack_surface_energy_mj"]),
        convergence=trace,
    )


__all__ = (
    "FATIGUE_RESULT_SCHEMA",
    "PHASE_FIELD_RESULT_SCHEMA",
    "PHASE_FIELD_STATE_SCHEMA",
    "FatigueLifeResult",
    "FatigueMaterialSpec",
    "FatigueModel",
    "MeanStressModel",
    "PhaseFieldConfig",
    "PhaseFieldFractureResult",
    "PhaseFieldWarmStartPredictor",
    "RainflowCycle",
    "evaluate_fatigue_life",
    "load_phase_field_state",
    "phase_field_problem_sha256",
    "rainflow_count_astm_e1049",
    "save_phase_field_state",
    "solve_phase_field_fracture",
)
