"""Energy-balance and closed-cycle-work audit for stateful constitutive runs.

A stateful law reports, at every step, a free energy ``Psi`` and a non-negative
step dissipation ``D``. The existing guards check each of those on its own. This
module checks that they agree with the work the loading actually did:

.. math::

    r_n = W_n - (\\Psi_n - \\Psi_{n-1}) - D_n, \\qquad
    W_n = \\tfrac12 (f_{n-1} + f_n) \\cdot \\Delta u_n,

where ``f`` is the internal-force vector (the applied load plus the reactions)
and ``W_n`` is the trapezoid work of the step. Nothing in the audit depends on
which internal variables a law carries, or on how many time scales it has: it
reads three numbers per step (work, stored energy, dissipation). That is what
lets one ledger serve a generalized Maxwell law, a neural GSM, or a law with
several nested levels.

What the audit does and does not promise:

* A step scheme that is first order in time (backward Euler, as every law here
  uses) does not close the balance exactly. ``r_n`` is the numerical dissipation
  of the scheme, and it shrinks in proportion to ``dt``. The verdict therefore
  measures ``|sum r_n|`` against the total dissipation, because the dissipation
  is what a thermal coupling turns into heat. A step that is too coarse for the
  relaxation times shows up as ``closure_ok = False`` and the ledger says so.
* Closed-cycle work is checked only for a run that starts in the virgin
  (ground) state and whose prescribed boundary data return to their starting
  values. Then ``sum W_n = Psi_N + sum D_n >= 0`` because ``Psi >= 0``.
* Passing is agreement with the law's own discrete model. It is not experimental
  validation of the law.
"""

from __future__ import annotations

import hashlib
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Final

import torch

from piginot.contracts.canonical import canonical_json_bytes
from piginot.stateful.constitutive import ConstitutiveModel

ENERGY_AUDIT_SCHEMA: Final = "formamech.energy-audit-v1"

# Fraction of the total step work below which a dissipation figure is not
# compared with it (a purely elastic run has nothing to close against).
_WORK_FLOOR: Final = 1.0e-9


@dataclass(frozen=True, slots=True)
class EnergyAuditConfig:
    """Tolerances of the audit. All are relative and dimensionless."""

    closure_tolerance: float = 0.10
    dissipation_tolerance: float = 1.0e-9
    cycle_tolerance: float = 1.0e-6

    def __post_init__(self) -> None:
        for name in ("closure_tolerance", "dissipation_tolerance", "cycle_tolerance"):
            value = getattr(self, name)
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(float(value))
                or float(value) < 0.0
            ):
                raise ValueError(f"{name} must be finite and >= 0")
            object.__setattr__(self, name, float(value))


@dataclass(frozen=True, slots=True)
class EnergyStepRecord:
    """One step of the ledger. Energies share one unit (mJ for N, mm, MPa)."""

    step_index: int
    time_s: float
    external_work: float  # trapezoid work 0.5 * (f_old + f_new) . du
    free_energy: float
    dissipation: float
    residual: float  # external_work - stored change - dissipation
    # Implicit end-point work f_new . du and its residual, when the driver supplies it.
    external_work_end_point: float | None = None
    residual_end_point: float | None = None
    # Dissipation split over the law's internal-variable levels, when it reports one.
    level_dissipation: tuple[float, ...] | None = None

    def document(self) -> dict[str, Any]:
        doc: dict[str, Any] = {
            "step_index": self.step_index,
            "time_s": float(self.time_s),
            "external_work": float(self.external_work),
            "free_energy": float(self.free_energy),
            "dissipation": float(self.dissipation),
            "residual": float(self.residual),
        }
        if self.external_work_end_point is not None:
            doc["external_work_end_point"] = float(self.external_work_end_point)
            doc["residual_end_point"] = float(self.residual_end_point or 0.0)
        if self.level_dissipation is not None:
            doc["level_dissipation"] = [float(v) for v in self.level_dissipation]
        return doc


@dataclass(frozen=True, slots=True)
class CycleSummary:
    """Energy totals of one load cycle, taken between the same strain phase of two cycles."""

    cycle_index: int
    step_count: int
    external_work: float
    stored_energy_change: float
    dissipation: float
    closure_residual: float
    level_dissipation: tuple[float, ...] | None = None

    def document(self) -> dict[str, Any]:
        doc: dict[str, Any] = {
            "cycle_index": self.cycle_index,
            "step_count": self.step_count,
            "external_work": float(self.external_work),
            "stored_energy_change": float(self.stored_energy_change),
            "dissipation": float(self.dissipation),
            "closure_residual": float(self.closure_residual),
        }
        if self.level_dissipation is not None:
            doc["level_dissipation"] = [float(v) for v in self.level_dissipation]
        return doc


@dataclass(frozen=True, slots=True)
class EnergyLedger:
    """Per-step energy bookkeeping and the verdicts drawn from it."""

    steps: tuple[EnergyStepRecord, ...]
    initial_free_energy: float
    cycle_closed: bool
    config: EnergyAuditConfig = field(default_factory=EnergyAuditConfig)
    # Steps per load cycle, when the run is periodic (enables ``cycle_summaries``).
    steps_per_cycle: int | None = None

    @property
    def total_work(self) -> float:
        return float(sum(s.external_work for s in self.steps))

    @property
    def total_dissipation(self) -> float:
        return float(sum(s.dissipation for s in self.steps))

    @property
    def final_free_energy(self) -> float:
        return float(self.steps[-1].free_energy) if self.steps else 0.0

    @property
    def stored_energy_change(self) -> float:
        return self.final_free_energy - float(self.initial_free_energy)

    @property
    def closure_residual(self) -> float:
        """``sum r_n``: the work not accounted for by stored energy plus dissipation."""
        return float(sum(s.residual for s in self.steps))

    @property
    def work_scale(self) -> float:
        return float(sum(abs(s.external_work) for s in self.steps))

    @property
    def closure_error(self) -> float:
        """``|sum r_n|`` relative to the total dissipation (floored by the work scale)."""
        floor = max(_WORK_FLOOR * self.work_scale, 1.0e-300)
        return abs(self.closure_residual) / max(self.total_dissipation, floor)

    @property
    def max_negative_dissipation(self) -> float:
        """Most negative step dissipation relative to the work scale (``0`` if none)."""
        floor = max(self.work_scale, 1.0e-300)
        worst = min((s.dissipation for s in self.steps), default=0.0)
        return max(0.0, -worst) / floor

    @property
    def level_dissipation_totals(self) -> tuple[float, ...] | None:
        """Total dissipation of each internal-variable level, or ``None`` if not reported."""
        rows = [s.level_dissipation for s in self.steps]
        if not rows or any(r is None for r in rows):
            return None
        width = len(rows[0] or ())
        if any(len(r or ()) != width for r in rows):
            return None
        return tuple(float(sum((r or ())[k] for r in rows)) for k in range(width))

    def cycle_summaries(self) -> tuple[CycleSummary, ...]:
        """Work, stored-energy change and dissipation of each load cycle.

        Cycles are consecutive blocks of ``steps_per_cycle`` steps, so every block
        starts at the same strain phase. A trailing partial block is dropped.
        """
        k = self.steps_per_cycle
        if k is None or k < 1:
            return ()
        out: list[CycleSummary] = []
        for c in range(len(self.steps) // k):
            block = self.steps[c * k : (c + 1) * k]
            before = (
                self.steps[c * k - 1].free_energy
                if c > 0
                else float(self.initial_free_energy)
            )
            levels: tuple[float, ...] | None = None
            if all(b.level_dissipation is not None for b in block):
                width = len(block[0].level_dissipation or ())
                if all(len(b.level_dissipation or ()) == width for b in block):
                    levels = tuple(
                        float(sum((b.level_dissipation or ())[j] for b in block))
                        for j in range(width)
                    )
            out.append(
                CycleSummary(
                    cycle_index=c,
                    step_count=k,
                    external_work=float(sum(b.external_work for b in block)),
                    stored_energy_change=float(block[-1].free_energy - before),
                    dissipation=float(sum(b.dissipation for b in block)),
                    closure_residual=float(sum(b.residual for b in block)),
                    level_dissipation=levels,
                )
            )
        return tuple(out)

    @property
    def second_law_ok(self) -> bool:
        return self.max_negative_dissipation <= self.config.dissipation_tolerance

    @property
    def closure_ok(self) -> bool:
        if not self.steps:
            return False
        if self.total_dissipation <= _WORK_FLOOR * self.work_scale:
            # Nothing dissipated: the balance is stored energy against work.
            scale = max(self.work_scale, 1.0e-300)
            return abs(self.closure_residual) / scale <= self.config.closure_tolerance
        return self.closure_error <= self.config.closure_tolerance

    @property
    def cycle_work(self) -> float | None:
        """Net work over the run when it is a closed cycle, else ``None``."""
        return self.total_work if self.cycle_closed else None

    @property
    def cycle_work_ok(self) -> bool | None:
        """``W_cyc >= 0`` for a closed cycle from the ground state (``None`` otherwise)."""
        if not self.cycle_closed:
            return None
        floor = max(self.work_scale, 1.0e-300)
        return self.total_work >= -self.config.cycle_tolerance * floor

    @property
    def passed(self) -> bool:
        cycle = self.cycle_work_ok
        return self.second_law_ok and self.closure_ok and (cycle is None or bool(cycle))

    def document(self) -> dict[str, Any]:
        doc: dict[str, Any] = {
            "schema": ENERGY_AUDIT_SCHEMA,
            "step_count": len(self.steps),
            "units": "mJ (N*mm)",
            "total_external_work": self.total_work,
            "stored_energy_change": self.stored_energy_change,
            "total_dissipation": self.total_dissipation,
            "closure_residual": self.closure_residual,
            "closure_error": self.closure_error,
            "closure_tolerance": self.config.closure_tolerance,
            "second_law_ok": self.second_law_ok,
            "closure_ok": self.closure_ok,
            "cycle_closed": self.cycle_closed,
            "cycle_work": self.cycle_work,
            "cycle_work_ok": self.cycle_work_ok,
            "passed": self.passed,
            "scope": (
                "Agreement of the law's reported energy and dissipation with the work "
                "done in the discrete model. Closure is first order in dt. This is not "
                "experimental validation."
            ),
            "steps": [s.document() for s in self.steps],
        }
        levels = self.level_dissipation_totals
        if levels is not None:
            doc["level_dissipation_totals"] = [float(v) for v in levels]
        cycles = self.cycle_summaries()
        if cycles:
            doc["steps_per_cycle"] = self.steps_per_cycle
            doc["cycles"] = [c.document() for c in cycles]
        doc["ledger_sha256"] = hashlib.sha256(canonical_json_bytes(doc)).hexdigest()
        return doc


class EnergyLedgerBuilder:
    """Accumulates steps from any driver (a material point, an FEM stepper, a co-simulation)."""

    def __init__(
        self,
        *,
        initial_free_energy: float = 0.0,
        config: EnergyAuditConfig | None = None,
    ) -> None:
        self._initial = float(initial_free_energy)
        self._config = EnergyAuditConfig() if config is None else config
        self._steps: list[EnergyStepRecord] = []
        self._previous = self._initial

    def add_step(
        self,
        *,
        step_index: int,
        time_s: float,
        external_work: float,
        free_energy: float,
        dissipation: float,
        external_work_end_point: float | None = None,
        level_dissipation: Sequence[float] | None = None,
    ) -> EnergyStepRecord:
        for label, value in (
            ("external_work", external_work),
            ("free_energy", free_energy),
            ("dissipation", dissipation),
        ):
            if not math.isfinite(value):
                raise ValueError(f"{label} must be finite")
        if external_work_end_point is not None and not math.isfinite(
            external_work_end_point
        ):
            raise ValueError("external_work_end_point must be finite")
        levels: tuple[float, ...] | None = None
        if level_dissipation is not None:
            levels = tuple(float(v) for v in level_dissipation)
            if not all(math.isfinite(v) for v in levels):
                raise ValueError("level_dissipation must be finite")
        stored = free_energy - self._previous
        residual = external_work - stored - dissipation
        record = EnergyStepRecord(
            step_index=int(step_index),
            time_s=float(time_s),
            external_work=float(external_work),
            free_energy=float(free_energy),
            dissipation=float(dissipation),
            residual=float(residual),
            external_work_end_point=(
                None
                if external_work_end_point is None
                else float(external_work_end_point)
            ),
            residual_end_point=(
                None
                if external_work_end_point is None
                else float(external_work_end_point - stored - dissipation)
            ),
            level_dissipation=levels,
        )
        self._steps.append(record)
        self._previous = float(free_energy)
        return record

    def build(
        self, *, cycle_closed: bool, steps_per_cycle: int | None = None
    ) -> EnergyLedger:
        return EnergyLedger(
            steps=tuple(self._steps),
            initial_free_energy=self._initial,
            cycle_closed=bool(cycle_closed),
            config=self._config,
            steps_per_cycle=steps_per_cycle,
        )


def audit_material_path(
    model: ConstitutiveModel,
    f_path: torch.Tensor,
    dt: float | Sequence[float],
    *,
    temperature: torch.Tensor | None = None,
    config: EnergyAuditConfig | None = None,
    closed_tolerance: float = 1.0e-9,
    steps_per_cycle: int | None = None,
) -> EnergyLedger:
    """Drive ``model`` through a deformation path at one material point and audit it.

    ``f_path`` has shape ``(T, 3, 3)`` and holds ``F_1 ... F_T``; the point starts
    at ``F_0 = I`` in the law's initial state. ``dt`` is one step size or ``T`` of
    them. ``temperature`` is a scalar or ``(T,)`` and is passed to the law at each
    step. The path counts as a closed cycle when ``F_T`` equals ``I``.

    Works for any :class:`~piginot.stateful.constitutive.ConstitutiveModel`,
    including laws with several internal-variable levels, because it reads only
    stress, free energy and dissipation.
    """
    if f_path.ndim != 3 or tuple(f_path.shape[-2:]) != (3, 3) or f_path.shape[0] < 1:
        raise ValueError("f_path must have shape (T, 3, 3) with T >= 1")
    n_steps = int(f_path.shape[0])
    if isinstance(dt, (int, float)):
        dts = [float(dt)] * n_steps
    else:
        dts = [float(v) for v in dt]
        if len(dts) != n_steps:
            raise ValueError("dt must be a number or have one entry per step")
    if any((not math.isfinite(v)) or v <= 0.0 for v in dts):
        raise ValueError("every dt must be finite and strictly positive")
    temps: list[torch.Tensor | None]
    if temperature is None:
        temps = [None] * n_steps
    elif temperature.ndim == 0:
        temps = [temperature] * n_steps
    elif tuple(temperature.shape) == (n_steps,):
        temps = [temperature[k] for k in range(n_steps)]
    else:
        raise ValueError("temperature must be a scalar or have shape (T,)")

    dtype = f_path.dtype
    eye = torch.eye(3, dtype=dtype, device=f_path.device)
    state: Mapping[str, torch.Tensor] = model.initial_state(
        (), dtype=dtype, device=f_path.device
    )
    f_prev = eye
    # The virgin state's own stress and energy (zero for a zero-anchored law).
    start = model.update(eye, eye, state, dts[0], temperature=temps[0])
    p_prev = start.stress
    builder = EnergyLedgerBuilder(
        initial_free_energy=float(start.free_energy.item()), config=config
    )
    time_s = 0.0
    for k in range(n_steps):
        f_new = f_path[k]
        upd = model.update(f_prev, f_new, state, dts[k], temperature=temps[k])
        if not upd.admissible:
            raise ValueError(f"law reported an inadmissible update at step {k}")
        df = f_new - f_prev
        work = 0.5 * float(((p_prev + upd.stress) * df).sum().item())
        work_end = float((upd.stress * df).sum().item())
        time_s += dts[k]
        levels = upd.dissipation_by_level
        builder.add_step(
            step_index=k,
            time_s=time_s,
            external_work=work,
            free_energy=float(upd.free_energy.item()),
            dissipation=float(upd.dissipation.item()),
            external_work_end_point=work_end,
            level_dissipation=(
                None if levels is None else [float(v) for v in levels.reshape(-1)]
            ),
        )
        state = {name: value.detach().clone() for name, value in upd.state_new.items()}
        f_prev = f_new
        p_prev = upd.stress
    closed = bool(
        float(torch.linalg.vector_norm(f_prev - eye).item()) <= closed_tolerance
    )
    return builder.build(cycle_closed=closed, steps_per_cycle=steps_per_cycle)


__all__ = (
    "ENERGY_AUDIT_SCHEMA",
    "CycleSummary",
    "EnergyAuditConfig",
    "EnergyLedger",
    "EnergyLedgerBuilder",
    "EnergyStepRecord",
    "audit_material_path",
)
