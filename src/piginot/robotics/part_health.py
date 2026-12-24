"""Part health: will the part you mounted on the robot hold up during a run, and for how long?

A part fixed to a robot link (``robotics.mount_part_on_robot``) rides every motion of that link.
This module turns the link's motion into the part's stress, during the run and after it:

* **Loads.** At each control step the part's link has an angular velocity ``omega``, an angular
  acceleration ``alpha`` and a specific force ``a_o - g`` at its origin
  (:class:`~piginot.robotics.tree_state.LinkMotion`). They fix the inertial load of
  every material point of the part, and of a mass it carries, through twelve coefficients
  (:func:`~piginot.fem.inertial_loads_3d.load_coefficients`).
* **Stress.** Twelve unit stress fields of the part held at its mount faces, from one FEM
  factorisation (:func:`~piginot.fem.inertial_loads_3d.inertial_stress_bases`), superpose to the
  stress at every node and every step. Superposition is exact for the linear model.
* **Its own vibration.** The part swings after a jolt and rings with a load near its own frequency.
  Every load passes one damped oscillator at the frequency that the part has in the shape that this
  load gives it (:class:`FeltLoads`). Without that the stress of a foot that lands would be its
  change of speed over the simulation's time step: a number of the simulation, not of the part.
* **During the run** the robot's controller keeps the part below its limit: the command filter of
  an arm (:func:`~piginot.robotics.guard_setup.with_part_limit`) and the balance controller of a
  humanoid (:mod:`~piginot.robotics.part_bound`).
* **Step gate.** :class:`PartStressGate` records the loads and watches the part's peak von Mises
  stress. Before each lift-off the walk asks it whether the part stayed under its allowable stress
  divided by the safety factor since the last lift-off; if not, the robot does not take the next
  step and stands on both feet instead.
* **After the run** (:func:`part_health_report`): the peak stress and where it sits, fatigue by
  ASTM E1049 rainflow counting of the normal stress on 13 planes at the most loaded nodes, with
  Basquin's S-N law, Goodman's mean-stress correction and Palmgren-Miner damage, scaled from the
  steps walked, or an arm's move there and back, to the service life, and a verdict.

The verdict is fail-closed. It is ``FAIL`` whenever the model puts the part over its allowable
stress or its damage budget. Otherwise it is ``PASS`` only when the evidence holds: on a mount that
gives a little (:data:`SOFTER_MOUNT`), with half the damping, the peak changes by at most 15% and
stays below the limit (so it does not hang on two numbers that nobody measured, as it does near a
resonance), the FEM stress at the hotspot is continuous between the cells that meet there to within
15% (so the mesh resolves it and it is not a singularity), and the run completed at least one step,
or the arm's move, for the fatigue scaling. Else ``REFUSED``.

Claim: numerical verification of the discrete FEM model of the part on the rigid-body model of
the robot. Peak stress and fatigue life are values of that model, not bounds. FormaMech's
Prager-Synge certificate builds a balanced stress for surface loads only, so it does not cover
these inertial body forces, and no energy bound is claimed. Fatigue properties from the uniform
material law are estimates of median behaviour, not measured data. Nothing here is validated
against a physical test.
"""

from __future__ import annotations

import hashlib
import math
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, field, replace
from typing import Any, Final, Literal

import numpy as np
from numpy.typing import NDArray
from scipy.linalg import expm  # type: ignore[import-untyped]

from piginot.fem.inertial_loads_3d import (
    COEFFICIENT_LABELS,
    InertialStressBasis,
    inertial_stress_bases,
    load_coefficients,
    von_mises,
)
from piginot.geometry.mesh3d import CanonicalMesh3D, CellType3D, elevate_to_tet10
from piginot.robotics.tree_state import LinkMotion, TreeState

FloatArray = NDArray[np.float64]

PART_HEALTH_SCHEMA: Final = "formamech.part-health-v1"
LOAD_ENERGY_FRACTION: Final = 0.95
STRESS_JUMP_TOLERANCE: Final = 0.15
"""Largest relative jump of the cells' stresses at the hotspot node for a resolved peak."""
VIBRATION_DAMPING: Final = 0.02
"""Damping ratio of the part's own vibration: a bolted metal part; more damping rings less."""
SOFTER_MOUNT: Final = 0.9
"""Share of its frequencies that the part keeps on a real joint, which gives a little where the
model holds it rigidly. The peak is worked out again with these, and with half the damping."""
VIBRATION_TOLERANCE: Final = 0.15
"""Largest relative change of the peak on that softer mount for a stress worth a verdict."""
_POINTS_PER_PERIOD: Final = 16.0
_MOST_SUBSTEPS: Final = 8
FATIGUE_CANDIDATES: Final = 12
SERIES_POINTS: Final = 600
_MM_PER_M: Final = 1000.0
_STANDARD_G: Final = 9.80665

# Unit normals of 13 planes: the 3 coordinate planes, 6 face diagonals and 4 body diagonals.
_PLANES: Final = np.array(
    [
        [1, 0, 0],
        [0, 1, 0],
        [0, 0, 1],
        [1, 1, 0],
        [1, -1, 0],
        [1, 0, 1],
        [1, 0, -1],
        [0, 1, 1],
        [0, 1, -1],
        [1, 1, 1],
        [1, 1, -1],
        [1, -1, 1],
        [-1, 1, 1],
    ],
    dtype=np.float64,
)
PLANE_NORMALS: Final = _PLANES / np.linalg.norm(_PLANES, axis=1)[:, None]

Verdict = Literal["PASS", "FAIL", "REFUSED"]
AlloyFamily = Literal["steel", "aluminium", "titanium"]
_FAMILIES: Final[tuple[AlloyFamily, ...]] = ("steel", "aluminium", "titanium")

# Uniform material law (Baeumel and Seeger, Materials Data for Cyclic Loading, Supplement 1,
# Elsevier 1990): sigma_f' and b from the ultimate tensile strength alone.
_UNIFORM_MATERIAL_LAW: Final[dict[str, tuple[float, float]]] = {
    "steel": (1.50, -0.087),
    "aluminium": (1.67, -0.095),
    "titanium": (1.67, -0.095),
}


# What a rough surface takes off the fatigue strength: K = (1 - a log10(Rz) log10(2 R_m / R_0))^b with
# Rz in um (FKM guideline "nonlinear", 2019, eq. 2.5-37; constants as in Bosch's pyLife,
# Apache-2.0): a, R_0 (MPa), b. It has none for titanium.
_ROUGHNESS: Final[dict[str, tuple[float, float, float]]] = {
    "steel": (0.27, 400.0, 0.43),
    "aluminium": (0.27, 133.0, 0.43),
}


def surface_factor(
    roughness_rz_um: float, ultimate_tensile_mpa: float, family: AlloyFamily | None
) -> float:
    """The share of a polished specimen's fatigue strength that a surface of this roughness has."""
    if family not in _ROUGHNESS:
        raise ValueError(
            "the surface's effect on the fatigue strength is known for steel and aluminium "
            f"alloys, not for {family or 'an alloy without a family (alloy_family)'}: give an "
            "S-N law measured on such a surface instead"
        )
    if not (math.isfinite(roughness_rz_um) and 0.0 < roughness_rz_um <= 1000.0):
        raise ValueError("surface_roughness_rz_um must be above 0 and at most 1000")
    if roughness_rz_um <= 1.0:
        return 1.0
    a, r0, b = _ROUGHNESS[family]
    strength = max(math.log10(2.0 * ultimate_tensile_mpa / r0), 0.0)
    left = 1.0 - a * math.log10(roughness_rz_um) * strength
    return float(max(left, 0.05) ** b)


@dataclass(frozen=True, slots=True)
class FatigueSpec:
    """Basquin S-N law ``sigma_a = k sigma_f' (2 N)^b`` with a Goodman correction at ``R_m``.

    ``k`` is the surface's factor (:func:`surface_factor`), 1 for the surface the law was made on.
    """

    ultimate_tensile_mpa: float
    fatigue_strength_coeff_mpa: float
    fatigue_strength_exp: float
    endurance_limit_mpa: float = 0.0
    source: str = "given"
    family: AlloyFamily | None = None
    estimated: bool = False  # from the tensile strength alone, not measured
    surface_roughness_rz_um: float | None = None

    def __post_init__(self) -> None:
        if self.surface_roughness_rz_um is not None:
            surface_factor(
                self.surface_roughness_rz_um, self.ultimate_tensile_mpa, self.family
            )
        for name in (
            "ultimate_tensile_mpa",
            "fatigue_strength_coeff_mpa",
        ):
            v = float(getattr(self, name))
            if not (math.isfinite(v) and v > 0.0):
                raise ValueError(f"{name} must be positive")
        if not (
            math.isfinite(self.fatigue_strength_exp) and self.fatigue_strength_exp < 0.0
        ):
            raise ValueError("fatigue_strength_exp (b) must be negative")
        if not (
            math.isfinite(self.endurance_limit_mpa) and self.endurance_limit_mpa >= 0.0
        ):
            raise ValueError("endurance_limit_mpa must be zero or positive")

    @property
    def surface_factor(self) -> float:
        rz = self.surface_roughness_rz_um
        return (
            1.0
            if rz is None
            else surface_factor(rz, self.ultimate_tensile_mpa, self.family)
        )

    @staticmethod
    def uniform_material_law(
        ultimate_tensile_mpa: float, family: AlloyFamily
    ) -> FatigueSpec:
        """Estimate from the tensile strength (Baeumel and Seeger's uniform material law)."""
        if family not in _UNIFORM_MATERIAL_LAW:
            raise ValueError("family must be steel, aluminium or titanium")
        ratio, b = _UNIFORM_MATERIAL_LAW[family]
        return FatigueSpec(
            ultimate_tensile_mpa=float(ultimate_tensile_mpa),
            fatigue_strength_coeff_mpa=ratio * float(ultimate_tensile_mpa),
            fatigue_strength_exp=b,
            source=(
                f"estimate: uniform material law for {family} alloys from R_m = "
                f"{float(ultimate_tensile_mpa):g} MPa (Baeumel and Seeger 1990), median "
                "behaviour of polished specimens, no endurance limit"
            ),
            family=family,
            estimated=True,
        )

    def document(self) -> dict[str, Any]:
        return {
            "model": "basquin-sn",
            "mean_stress_model": "goodman",
            "ultimate_tensile_mpa": float(self.ultimate_tensile_mpa),
            "fatigue_strength_coeff_mpa": float(self.fatigue_strength_coeff_mpa),
            "fatigue_strength_exp": float(self.fatigue_strength_exp),
            "endurance_limit_mpa": float(self.endurance_limit_mpa),
            "source": self.source,
            **(
                {}
                if self.surface_roughness_rz_um is None
                else {
                    "surface_roughness_rz_um": self.surface_roughness_rz_um,
                    "surface_factor": round(self.surface_factor, 6),
                }
            ),
        }


@dataclass(frozen=True, slots=True)
class PartHealthSpec:
    """What the part may take: allowable stress and safety factor, and its fatigue budget.

    ``service_steps`` counts what the run repeats: a robot's steps, or an arm's moves there and back.
    """

    allowable_von_mises_mpa: float
    safety_factor: float
    fatigue: FatigueSpec
    service_steps: float = 1.0e7
    max_damage: float = 0.5
    stop_when_overstressed: bool = True

    def __post_init__(self) -> None:
        if not (
            math.isfinite(self.allowable_von_mises_mpa)
            and self.allowable_von_mises_mpa > 0.0
        ):
            raise ValueError("the allowable stress must be positive")
        if not (math.isfinite(self.safety_factor) and self.safety_factor >= 1.0):
            raise ValueError("the safety factor must be at least 1")
        if not (math.isfinite(self.service_steps) and self.service_steps >= 1.0):
            raise ValueError("service_steps must be at least 1")
        if not (math.isfinite(self.max_damage) and 0.0 < self.max_damage <= 1.0):
            raise ValueError("max_damage must be in (0, 1]")

    @property
    def stress_limit_mpa(self) -> float:
        """The von Mises stress the part may reach: allowable over safety factor."""
        return self.allowable_von_mises_mpa / self.safety_factor


@dataclass(frozen=True, slots=True)
class PartMaterial:
    """Linear-elastic material of the part (MPa, kg/m^3)."""

    name: str
    youngs_modulus_mpa: float
    poisson_ratio: float
    density_kg_m3: float


@dataclass(frozen=True, slots=True)
class PartHealthModel:
    """A mounted part ready for the gate: its mesh, material, interfaces and unit stress fields."""

    mesh: CanonicalMesh3D
    analysis_mesh: CanonicalMesh3D
    material: PartMaterial
    spec: PartHealthSpec
    basis: InertialStressBasis
    interface_band_mm: float
    evaluated: NDArray[np.bool_]  # (Nc,) corner nodes the gate judges
    provenance: Mapping[str, str]
    notes: tuple[str, ...]


def build_part_health_model(
    mesh: CanonicalMesh3D,
    *,
    material: PartMaterial,
    spec: PartHealthSpec,
    mount_faces: Sequence[str],
    tool_faces: Sequence[str] = (),
    payload_kg: float = 0.0,
    payload_point_mm: Sequence[float] | None = None,
    interface_band_mm: float | None = None,
    provenance: Mapping[str, str] | None = None,
    notes: Sequence[str] = (),
) -> PartHealthModel:
    """:func:`build_part_health_models` for one carried mass."""
    return build_part_health_models(
        mesh,
        material=material,
        spec=spec,
        mount_faces=mount_faces,
        tool_faces=tool_faces,
        payloads_kg=(payload_kg,),
        payload_point_mm=payload_point_mm,
        interface_band_mm=interface_band_mm,
        provenance=provenance,
        notes=notes,
    )[0]


def build_part_health_models(
    mesh: CanonicalMesh3D,
    *,
    material: PartMaterial,
    spec: PartHealthSpec,
    mount_faces: Sequence[str],
    tool_faces: Sequence[str] = (),
    payloads_kg: Sequence[float] = (0.0,),
    payload_point_mm: Sequence[float] | None = None,
    interface_band_mm: float | None = None,
    provenance: Mapping[str, str] | None = None,
    notes: Sequence[str] = (),
) -> tuple[PartHealthModel, ...]:
    """Solve the twelve unit load cases of the part with its mount held, for each carried mass.

    One factorisation serves them all. A TET4 mesh is raised to straight-sided TET10 on the same corners first: linear tetrahedra
    are too stiff in bending to give a stress worth a fatigue estimate.

    The gate judges the stress outside a band of ``interface_band_mm`` around the mount and tool
    faces (default: the part's smallest overall dimension, the distance over which a load's
    local disturbance dies out by Saint-Venant's principle). Inside it the stress belongs to the
    idealised rigid mount and node loads, not to the part, and is only reported.
    """
    analysis = mesh
    extra = list(notes)
    if mesh.cell_type is CellType3D.TET4:
        analysis = elevate_to_tet10(mesh)
        extra.append(
            "The TET4 mesh was raised to quadratic TET10 on the same corners for the stress."
        )
    density_t = material.density_kg_m3 * 1.0e-12
    bases = inertial_stress_bases(
        analysis,
        mount_faces=mount_faces,
        tool_faces=tool_faces,
        youngs_modulus_mpa=material.youngs_modulus_mpa,
        poisson_ratio=material.poisson_ratio,
        density_t_per_mm3=density_t,
        payloads_t=[float(kg) * 1.0e-3 for kg in payloads_kg],
        payload_point_mm=payload_point_mm,
    )
    # The mesh and its interfaces, and so the nodes judged, are the same for every carried mass.
    basis = bases[0]
    pos = basis.positions_mm
    band = (
        float(np.min(pos.max(axis=0) - pos.min(axis=0)))
        if interface_band_mm is None
        else float(interface_band_mm)
    )
    if not (math.isfinite(band) and band >= 0.0):
        raise ValueError("interface_band_mm must be zero or positive")
    judged = ~basis.on_interface
    if band > 0.0 and bool(basis.on_interface.any()):
        from scipy.spatial import cKDTree  # type: ignore[import-untyped]

        dist, _ = cKDTree(pos[basis.on_interface]).query(pos)
        judged &= dist > band
    if not bool(judged.any()):
        raise ValueError(
            f"no node of the part lies outside the {band:g} mm band around its mount and tool "
            "faces: give a smaller interface_band_mm"
        )
    return tuple(
        PartHealthModel(
            mesh=mesh,
            analysis_mesh=analysis,
            material=material,
            spec=spec,
            basis=one,
            interface_band_mm=band,
            evaluated=judged,
            provenance=dict(provenance or {}),
            notes=tuple(extra),
        )
        for one in bases
    )


@dataclass
class PartStressGate:
    """Watches the mounted part's stress at every control step of a run.

    :meth:`observe` takes the robot's state and acceleration over the step; :meth:`refusal` says
    before a lift-off whether the part went over its limit since the last one.
    """

    model: PartHealthModel
    tree: Any  # KinematicTree
    link: str
    history: list[FloatArray] = field(default_factory=list)
    times_s: list[float] = field(default_factory=list)
    peak_utilisation: float = 0.0
    peak_time_s: float = 0.0
    window_peak: float = 0.0
    window_peak_time_s: float = 0.0
    last_refusal: dict[str, Any] | None = None
    tripped: dict[str, Any] | None = None  # set by the walk when this gate stopped it

    def __post_init__(self) -> None:
        mask = self.model.evaluated
        stress = self.model.basis.stress[:, mask, :]
        self._stress = np.ascontiguousarray(stress).reshape(stress.shape[0], -1)
        self._motion = LinkMotion(self.tree, self.link)
        self._limit = self.model.spec.stress_limit_mpa
        self._felt = FeltLoads(self.model.basis.load_frequencies_hz)

    def observe(self, t_s: float, state: TreeState, qdd: FloatArray) -> float:
        """Record the loads at the end of a step; returns the part's peak stress over its limit.

        The part starts calm under the first loads. Give it those of the robot standing still, so
        that it feels the jolt when the robot starts.
        """
        c = load_coefficients(*self._motion(state, qdd))[0]
        since = float(t_s) - self.times_s[-1] if self.times_s else 0.0
        self.history.append(c)
        self.times_s.append(float(t_s))
        # Rounded, so that the same step of a clock that counts up stays the same step.
        sigma = (self._felt.step(c, round(since, 9)) @ self._stress).reshape(-1, 6)
        util = float(np.max(von_mises(sigma))) / self._limit
        if not math.isfinite(util):
            util = math.inf
        if util > self.peak_utilisation:
            self.peak_utilisation, self.peak_time_s = util, float(t_s)
        if util > self.window_peak:
            self.window_peak, self.window_peak_time_s = util, float(t_s)
        return util

    def refusal(self) -> str | None:
        """Why the next step must not be taken, or ``None``; starts a new window either way."""
        peak, when = self.window_peak, self.window_peak_time_s
        self.window_peak = 0.0
        if not self.model.spec.stop_when_overstressed or peak <= 1.0:
            return None
        reason = (
            f"the mounted part reached {100.0 * peak:.0f}% of its stress limit at "
            f"{when:.2f} s ({self._limit:.4g} MPa: allowable "
            f"{self.model.spec.allowable_von_mises_mpa:g} MPa over safety factor "
            f"{self.model.spec.safety_factor:g})"
        )
        self.last_refusal = {
            "time_s": round(when, 4),
            "utilisation": round(peak, 4),
            "reason": reason,
        }
        return reason

    def coefficients(self) -> FloatArray:
        return (
            np.asarray(self.history, dtype=np.float64).reshape(-1, 12)
            if self.history
            else np.zeros((0, 12), dtype=np.float64)
        )


def _band_frequency(signal: FloatArray, dt_s: float, fraction: float) -> float:
    """Frequency (Hz) below which ``fraction`` of the signal's variation (power) lies."""
    x = np.asarray(signal, dtype=np.float64) - float(np.mean(signal))
    if x.size < 4 or not bool(np.any(np.abs(x) > 0.0)):
        return 0.0
    power = np.abs(np.fft.rfft(x)) ** 2
    power[0] = 0.0
    freq = np.fft.rfftfreq(x.size, dt_s)
    cum = np.cumsum(power)
    k = int(np.searchsorted(cum, fraction * cum[-1]))
    return float(freq[min(k, freq.size - 1)])


class FeltLoads:
    """The loads as the part feels them: each one through the part's own ringing.

    A robot that puts a foot down changes its speed at once, and a simulated floor does it within a
    time step. The part does not follow at once: it swings, at the frequency it has in the shape
    that the load gives it. So every load passes the response of one damped oscillator at that
    frequency (``load_frequencies_hz`` of the basis), which starts at rest under the first load.
    What changes slowly passes as it is, a resonance grows, and a sudden change of speed gives the
    same stress at any time step. The oscillators are exact for loads joined by straight lines.
    """

    def __init__(
        self, frequencies_hz: FloatArray, *, damping: float = VIBRATION_DAMPING
    ) -> None:
        self._w = 2.0 * math.pi * np.asarray(frequencies_hz, dtype=np.float64)
        self._zeta = damping
        self._dt = 0.0
        self._before: FloatArray | None = None
        self._state = np.zeros((self._w.size, 2))

    def _set_step(self, dt_s: float) -> None:
        """The oscillators' step, a fraction of ``dt_s`` that resolves the slowest of them."""
        slowest = float(self._w.min()) / (2.0 * math.pi)
        self.substeps = min(
            _MOST_SUBSTEPS,
            max(1, math.ceil(_POINTS_PER_PERIOD * slowest * dt_s - 1e-9)),
        )
        # x' = v, v' = w^2 (load - x) - 2 zeta w v with the load linear over the step: the
        # exponential of [state, load, slope] gives all three maps at once.
        m = np.zeros((self._w.size, 4, 4))
        m[:, 0, 1] = 1.0
        m[:, 1, 0] = -(self._w**2)
        m[:, 1, 1] = -2.0 * self._zeta * self._w
        m[:, 1, 2] = self._w**2
        m[:, 2, 3] = 1.0
        h = dt_s / self.substeps
        scale = np.diag([1.0, 1.0, 1.0, 1.0 / h])
        maps = np.stack([expm(one * h) @ scale for one in m])
        self._from_state = maps[:, :2, :2]
        self._from_load = maps[:, :2, 2]
        self._from_change = maps[:, :2, 3]
        self._dt = dt_s

    def step(self, load: FloatArray, dt_s: float) -> FloatArray:
        """The felt loads ``(n, 12)`` over the ``dt_s`` up to ``load``, the last one at its end."""
        now = np.asarray(load, dtype=np.float64)
        if self._before is None:
            self._before = now.copy()
            self._state[:, 0] = now
            return now[None, :].copy()
        if dt_s != self._dt:
            self._set_step(dt_s)
        change = (now - self._before) / self.substeps
        out = np.empty((self.substeps, now.size))
        for i in range(self.substeps):
            at = self._before + i * change
            self._state = (
                np.einsum("kij,kj->ki", self._from_state, self._state)
                + self._from_load * at[:, None]
                + self._from_change * change[:, None]
            )
            out[i] = self._state[:, 0]
        self._before = now.copy()
        return out


def felt_loads(
    coefficients: FloatArray,
    dt_s: float,
    frequencies_hz: FloatArray,
    *,
    damping: float = VIBRATION_DAMPING,
) -> tuple[FloatArray, NDArray[np.int64]]:
    """:class:`FeltLoads` over a whole run: the loads ``(N, 12)`` and the step each belongs to."""
    c = np.asarray(coefficients, dtype=np.float64)
    pieces = [f for _, f in felt_pieces(c, dt_s, frequencies_hz, damping=damping)]
    felt = np.concatenate(pieces)
    per_step = (len(felt) - 1) // max(len(c) - 1, 1)
    steps = np.repeat(np.arange(1, len(c)), per_step)
    return felt, np.concatenate([np.zeros(1, dtype=np.int64), steps])


def felt_pieces(
    coefficients: FloatArray,
    dt_s: float,
    frequencies_hz: FloatArray,
    *,
    damping: float = VIBRATION_DAMPING,
    piece: int = 50_000,
) -> Iterator[tuple[int, FloatArray]]:
    """:func:`felt_loads` in pieces of ``piece`` steps, each with the first step it belongs to.

    Seen from outside, each oscillator of :class:`FeltLoads` is a second-order digital filter of the
    load, so a long log takes seconds.
    """
    from scipy.signal import lfilter  # type: ignore[import-untyped]

    c = np.asarray(coefficients, dtype=np.float64)
    first = c[0].copy()
    yield 0, first[None, :].copy()
    if len(c) < 2:
        return
    one = FeltLoads(frequencies_hz, damping=damping)
    one._set_step(dt_s)
    n, sub = c.shape[1], one.substeps
    a_map, now, then = one._from_state, one._from_change, one._from_load
    trace, det = a_map[:, 0, 0] + a_map[:, 1, 1], np.linalg.det(a_map)
    # (I - A z)^-1 = (I - (tr(A) I - A) z) / (1 - tr(A) z + det(A) z^2), with z one sample back.
    turned = trace[:, None] * np.eye(2)[0] - a_map[:, 0, :]
    late = then - now
    numerator = np.stack(
        [
            now[:, 0],
            late[:, 0] - np.einsum("ki,ki->k", turned, now),
            -np.einsum("ki,ki->k", turned, late),
        ],
        axis=1,
    )
    memory = np.zeros((n, 2))
    share = np.arange(1, sub + 1)[None, :, None] / sub
    for start in range(1, len(c), piece):
        stop = min(start + piece, len(c))
        low, high = c[start - 1 : stop - 1, None, :], c[start:stop, None, :]
        fine = (low + share * (high - low)).reshape(-1, n) - first
        out = np.empty_like(fine)
        for k in range(n):
            out[:, k], memory[k] = lfilter(
                numerator[k], [1.0, -trace[k], det[k]], fine[:, k], zi=memory[k]
            )
        yield start, out + first


def stress_jump(
    model: PartHealthModel, node: int, coefficients: FloatArray
) -> tuple[float, int]:
    """Largest relative difference between the cells' own stresses and the average at ``node``."""
    from piginot.fem.backend_3d import _tet_shape_grads_ref
    from piginot.fem.inertial_loads_3d import _CORNER_XI

    mesh = model.analysis_mesh
    nodes = np.asarray(mesh.nodes, dtype=np.float64)
    cells = np.asarray(mesh.cells, dtype=np.int64)
    corners = cells[:, :4]
    touch, slot = np.nonzero(corners == node)
    u = np.einsum("k,knj->nj", coefficients, model.basis.displacement_mm)
    grad_ref = _tet_shape_grads_ref(mesh.cell_type, _CORNER_XI)
    sub = cells[touch]
    jac = np.einsum("eai,paj->epij", nodes[sub], grad_ref)
    grad = np.einsum("epji,paj->epai", np.linalg.inv(jac), grad_ref)
    g = grad[np.arange(touch.size), slot]  # (C, n_loc, 3)
    du = np.einsum("cai,caj->cji", g, u[sub])
    eps = 0.5 * (du + np.swapaxes(du, 1, 2))
    e_mod, nu = model.material.youngs_modulus_mpa, model.material.poisson_ratio
    lam = e_mod * nu / ((1.0 + nu) * (1.0 - 2.0 * nu))
    mu = e_mod / (2.0 * (1.0 + nu))
    sig = 2.0 * mu * eps + lam * np.trace(eps, axis1=1, axis2=2)[
        :, None, None
    ] * np.eye(3)
    vol = np.abs(np.linalg.det(jac[:, 0]))
    mean = np.einsum("c,cij->ij", vol, sig) / float(vol.sum())

    ref = max(float(np.linalg.norm(mean)), 1.0e-300)
    jump = max(float(np.linalg.norm(s - mean)) for s in sig) / ref
    return jump, int(touch.size)


def plane_damage(
    history: FloatArray, spec: FatigueSpec, blocks: float = 1.0
) -> list[tuple[float, float, int]]:
    """``(damage, largest range, cycles)`` on every plane at one node, for a stress history
    ``(T, 6)`` that comes ``blocks`` times."""
    from piginot.stateful.fatigue_fracture import (
        FatigueMaterialSpec,
        FatigueModel,
        MeanStressModel,
        evaluate_fatigue_life,
    )

    mat = FatigueMaterialSpec(
        name="part",
        ultimate_tensile_mpa=spec.ultimate_tensile_mpa,
        fatigue_strength_coeff_mpa=spec.surface_factor
        * spec.fatigue_strength_coeff_mpa,
        fatigue_strength_exp=spec.fatigue_strength_exp,
        endurance_limit_mpa=spec.surface_factor * spec.endurance_limit_mpa,
    )
    tensor = np.zeros((history.shape[0], 3, 3), dtype=np.float64)
    pairs = ((0, 0), (1, 1), (2, 2), (1, 2), (0, 2), (0, 1))
    for k, (i, j) in enumerate(pairs):
        tensor[:, i, j] = history[:, k]
        tensor[:, j, i] = history[:, k]
    normal = np.einsum("pi,tij,pj->pt", PLANE_NORMALS, tensor, PLANE_NORMALS)
    planes: list[tuple[float, float, int]] = []
    for p in range(PLANE_NORMALS.shape[0]):
        res = evaluate_fatigue_life(
            normal[p].tolist(),
            mat,
            model=FatigueModel.BASQUIN_SN,
            mean_stress_model=MeanStressModel.GOODMAN,
            block_repetitions=blocks,
            repeating_block=True,
        )
        rng = max((c.range_mpa for c in res.cycles), default=0.0)
        planes.append((float(res.miner_damage), float(rng), len(res.cycles)))
    return planes


def _fatigue_at(
    history: FloatArray, spec: FatigueSpec, blocks: float
) -> tuple[float, int, float, int]:
    """Worst plane at one node: ``(damage over the service, plane, largest range, cycles)``."""
    planes = plane_damage(history, spec, blocks)
    p = max(range(len(planes)), key=lambda k: planes[k][0])
    return planes[p][0], p, planes[p][1], planes[p][2]


def _envelope(values: FloatArray, times: FloatArray) -> tuple[list[float], list[float]]:
    """At most :data:`SERIES_POINTS` points, each the largest value of its stretch of the run."""
    n = values.size
    if n == 0:
        return [], []
    k = max(1, math.ceil(n / SERIES_POINTS))
    out_t: list[float] = []
    out_v: list[float] = []
    for start in range(0, n, k):
        sl = slice(start, min(start + k, n))
        j = start + int(np.argmax(values[sl]))
        out_t.append(round(float(times[j]), 4))
        out_v.append(round(float(values[j]), 6))
    return out_t, out_v


def _sha(doc: object) -> str:
    from piginot.contracts.canonical import canonical_json_bytes

    return hashlib.sha256(canonical_json_bytes(doc)).hexdigest()


#: Why a run that did not do what the service life counts says nothing about that life.
_NOT_COUNTED: Final[dict[str, tuple[str, str]]] = {
    "step": ("the run completed no step, so", "no completed step"),
    "cycle": (
        "the robot did not get to its target, so this run is not the move it would repeat and",
        "the target was not reached",
    ),
    "run": (
        "the robot fell, so this run is not one it would repeat and",
        "the robot fell",
    ),
}


def part_health_report(
    model: PartHealthModel,
    coefficients: FloatArray,
    times_s: Sequence[float],
    *,
    dt_s: float,
    steps_completed: int,
    gate: Mapping[str, Any] | None = None,
    counted: Literal["step", "cycle", "run"] = "step",
    other_runs: Mapping[str, float] | None = None,
    standing: Mapping[str, float] | None = None,
    remarks: Sequence[str] = (),
) -> dict[str, Any]:
    """The part's peak stress, fatigue damage and verdict over a run's load history.

    ``counted`` is what the service life counts: a walk's steps, an arm's cycles, each the run
    there and back, or runs like this one (a humanoid that stands through a push), of which this
    one is ``steps_completed``. The way back loads the part like the way there (reversing time
    changes no acceleration), so the run played backwards completes the cycle.

    ``other_runs`` are the peaks, as shares of the limit, that the part reached in runs that differ
    as their names say (another payload); one over the limit fails the part too. ``standing`` are
    such shares for the part at rest at named poses; they and ``remarks`` are reported.
    """
    c = np.asarray(coefficients, dtype=np.float64).reshape(-1, 12)
    t = np.asarray(times_s, dtype=np.float64)
    spec = model.spec
    basis = model.basis
    mask = model.evaluated
    limit = spec.stress_limit_mpa
    refused: list[str] = []
    failed: list[str] = []
    warnings: list[str] = [*remarks, *model.notes]
    if c.shape[0] < 2 or not bool(np.all(np.isfinite(c))):
        raise ValueError("the run recorded no usable load history for the part")

    # ---- peak stress over the run, at every node (in chunks of frames) -------------------
    felt, step_of = felt_loads(c, dt_s, basis.load_frequencies_hz)
    idx = np.flatnonzero(mask)
    n_eval = idx.size
    peak = np.zeros(n_eval, dtype=np.float64)
    when = np.zeros(n_eval, dtype=np.int64)
    rng_max = np.zeros(n_eval, dtype=np.float64)
    lo = np.full((n_eval, 6), np.inf)
    hi = np.full((n_eval, 6), -np.inf)
    peak_all = 0.0
    stress_eval = basis.stress[:, idx, :]
    for start in range(0, felt.shape[0], 256):
        chunk = felt[start : start + 256]
        sig = np.einsum("tk,knv->tnv", chunk, stress_eval)
        vm = von_mises(sig)
        j = np.argmax(vm, axis=0)
        v = vm[j, np.arange(n_eval)]
        better = v > peak
        peak[better] = v[better]
        when[better] = start + j[better]
        lo = np.minimum(lo, sig.min(axis=0))
        hi = np.maximum(hi, sig.max(axis=0))
        peak_all = max(
            peak_all,
            float(np.max(von_mises(np.einsum("tk,knv->tnv", chunk, basis.stress)))),
        )
    rng_max = np.max(hi - lo, axis=1)
    hot = int(np.argmax(peak))
    hot_node = int(basis.corner_nodes[idx[hot]])
    t_star = int(when[hot])
    peak_vm = float(peak[hot])
    utilisation = peak_vm / limit
    if utilisation > 1.0:
        failed.append(
            f"the peak von Mises stress {peak_vm:.4g} MPa is above the limit {limit:.4g} MPa "
            f"(allowable {spec.allowable_von_mises_mpa:g} MPa over safety factor "
            f"{spec.safety_factor:g})"
        )
    for what, share in (other_runs or {}).items():
        if not share <= 1.0:
            failed.append(
                f"{what} the part reaches {100.0 * share:.0f}% of its stress limit"
            )
    if peak_all > peak_vm * (1.0 + 1.0e-9):
        warnings.append(
            f"Within {model.interface_band_mm:.3g} mm of the mount and tool faces the stress "
            f"reads up to {peak_all:.4g} MPa ({100.0 * peak_all / limit:.0f}% of the limit). "
            "There the part is held rigidly and loaded through its nodes, so that value "
            "depends on the mesh and is left out of the verdict: check the real joint (bolts, "
            "a clamp, a rounded corner) on its own."
        )

    # ---- evidence: stress continuity at the hotspot and superposition -------------------
    jump, n_cells = stress_jump(model, hot_node, felt[t_star])
    if jump > STRESS_JUMP_TOLERANCE:
        refused.append(
            f"the stress at the hotspot is not resolved: the {n_cells} cells meeting there "
            f"differ from their average by up to {100.0 * jump:.0f}% (limit "
            f"{100.0 * STRESS_JUMP_TOLERANCE:.0f}%). Refine the mesh there, or round a sharp "
            "corner, which makes stress grow without bound in an elastic model"
        )

    # ---- evidence: a stress that does not hang on the part's exact frequency and damping ----
    sig_hot = np.einsum("tk,kv->tv", felt, basis.stress[:, idx[hot], :])
    component = int(np.argmax(sig_hot.max(axis=0) - sig_hot.min(axis=0)))
    band_hz = _band_frequency(
        sig_hot[:, component], dt_s * c.shape[0] / felt.shape[0], LOAD_ENERGY_FRACTION
    )
    f1 = basis.first_frequency_hz
    softer, _ = felt_loads(
        c,
        dt_s,
        SOFTER_MOUNT * basis.load_frequencies_hz,
        damping=0.5 * VIBRATION_DAMPING,
    )
    hottest = idx[np.argsort(-peak)[:FATIGUE_CANDIDATES]]
    softer_vm = float(
        np.max(von_mises(np.einsum("tk,knv->tnv", softer, basis.stress[:, hottest])))
    )
    changes = softer_vm / peak_vm - 1.0 if peak_vm > 0.0 else 0.0
    advice = (
        "Stiffen the part, move more smoothly, or model it as a flexible body "
        "(robotics.reduce_flexible_part)"
    )
    rings = (
        f"the part rings{'' if f1 is None else f' at {f1:.4g} Hz'} with its load: on a mount that "
        f"is {100.0 * (1.0 - SOFTER_MOUNT):.0f}% softer in frequency, with half the damping, "
    )
    if abs(changes) > VIBRATION_TOLERANCE:
        refused.append(
            f"{rings}its peak stress would be {softer_vm:.4g} instead of {peak_vm:.4g} MPa, and "
            f"nobody has measured either. {advice}"
        )
    elif peak_vm <= limit < softer_vm:
        refused.append(
            f"{rings}its peak stress may go from {peak_vm:.4g} to {softer_vm:.4g} MPa, over the "
            f"limit {limit:.4g} MPa. {advice}"
        )

    # ---- fatigue at the most loaded nodes -------------------------------------------------
    fatigue_doc: dict[str, Any] = {"material": spec.fatigue.document()}
    if counted == "cycle":
        fatigue_doc["cycle"] = "the run there and back"
    if steps_completed < 1:
        why, skipped = _NOT_COUNTED[counted]
        refused.append(f"{why} its damage cannot be scaled to the service life")
        fatigue_doc["skipped"] = skipped
    else:
        block = np.concatenate([felt, felt[-2:0:-1]]) if counted == "cycle" else felt
        blocks = spec.service_steps / float(steps_completed)
        cand = set(np.argsort(-peak)[:FATIGUE_CANDIDATES].tolist())
        cand |= set(np.argsort(-rng_max)[:FATIGUE_CANDIDATES].tolist())
        worst: tuple[float, int, int, float, int] = (-1.0, 0, 0, 0.0, 0)
        for j in sorted(cand):
            hist = np.einsum("tk,kv->tv", block, basis.stress[:, idx[j], :])
            dmg, plane, rng, cycles = _fatigue_at(hist, spec.fatigue, blocks)
            if dmg > worst[0]:
                worst = (dmg, j, plane, rng, cycles)
        dmg, j, plane, rng, cycles = worst
        if not math.isfinite(dmg) or dmg > spec.max_damage:
            failed.append(
                f"the fatigue damage over {spec.service_steps:.3g} {counted}s is "
                f"{'beyond 1 (static rupture in a cycle)' if not math.isfinite(dmg) else f'{dmg:.3g}'}"
                f", above the budget {spec.max_damage:g}"
            )
        per_step = dmg / spec.service_steps if math.isfinite(dmg) else math.inf
        fatigue_doc.update(
            {
                f"service_{counted}s": spec.service_steps,
                "max_damage": spec.max_damage,
                "damage": None if not math.isfinite(dmg) else dmg,
                f"damage_per_{counted}": None
                if not math.isfinite(per_step)
                else per_step,
                f"{counted}s_to_crack": (
                    None
                    if not math.isfinite(per_step)
                    else (math.inf if per_step <= 0.0 else 1.0 / per_step)
                ),
                "node": int(basis.corner_nodes[idx[j]]),
                "xyz_mm": [round(float(v), 4) for v in basis.positions_mm[idx[j]]],
                "plane_normal": [round(float(v), 4) for v in PLANE_NORMALS[plane]],
                "largest_range_mpa": round(rng, 6),
                "cycles_in_run": cycles,
                "nodes_checked": len(cand),
                "planes": int(PLANE_NORMALS.shape[0]),
                "method": (
                    "ASTM E1049 rainflow of the normal stress on 13 planes per node, the run "
                    + ("there and back " if counted == "cycle" else "")
                    + "repeated as a block; Basquin S-N with Goodman mean-stress correction; "
                    "Palmgren-Miner damage; the worst plane of the most loaded nodes; the part's own "
                    "vibration counts"
                ),
            }
        )
        life = fatigue_doc[f"{counted}s_to_crack"]
        if life is not None and math.isinf(life):
            fatigue_doc[f"{counted}s_to_crack"] = None
            fatigue_doc["below_endurance"] = True

    # ---- the loads the part saw ---------------------------------------------------------
    slowest = np.full(12, float(basis.load_frequencies_hz.min()))
    seen = felt_loads(c, dt_s, slowest)[0]
    m = seen[:, 3:].reshape(-1, 3, 3)
    alpha = (
        np.stack(
            [m[:, 2, 1] - m[:, 1, 2], m[:, 0, 2] - m[:, 2, 0], m[:, 1, 0] - m[:, 0, 1]],
            1,
        )
        / 2.0
    )
    loads = {
        "peak_specific_force_g": round(
            float(np.max(np.linalg.norm(seen[:, :3], axis=1))) / _STANDARD_G, 4
        ),
        "peak_angular_acceleration_rad_s2": round(
            float(np.max(np.linalg.norm(alpha, axis=1))), 4
        ),
        "load_band_hz": round(band_hz, 4),
        "frames": int(c.shape[0]),
        "coefficient_labels": list(COEFFICIENT_LABELS),
        "at_peak": [round(float(v), 6) for v in felt[t_star]],
    }

    st, sv = _envelope(von_mises(sig_hot), t[step_of])
    verdict: Verdict = "FAIL" if failed else ("REFUSED" if refused else "PASS")
    doc: dict[str, Any] = {
        "schema": PART_HEALTH_SCHEMA,
        "verdict": verdict,
        "reasons": failed + refused,
        "warnings": warnings,
        "limits": {
            "allowable_von_mises_mpa": spec.allowable_von_mises_mpa,
            "safety_factor": spec.safety_factor,
            "stress_limit_mpa": round(limit, 6),
        },
        "part": {
            "material": {
                "name": model.material.name,
                "youngs_modulus_mpa": model.material.youngs_modulus_mpa,
                "poisson_ratio": model.material.poisson_ratio,
                "density_kg_m3": model.material.density_kg_m3,
            },
            "mesh_cell_type": model.mesh.cell_type.value,
            "analysis_cell_type": model.analysis_mesh.cell_type.value,
            "dofs": basis.n_dofs,
            "mass_kg": round(basis.mass_t * 1000.0, 6),
            "mount_faces": list(basis.mount_faces),
            "tool_faces": list(basis.tool_faces),
            "interface_band_mm": round(model.interface_band_mm, 6),
            "nodes_judged": int(mask.sum()),
            "nodes": int(mask.size),
            "peak_near_interfaces_mpa": round(peak_all, 6),
            "carried_mass_kg": round(basis.payload_t * 1000.0, 6),
            "carried_mass_point_mm": None
            if basis.payload_point_mm is None
            else [round(v, 4) for v in basis.payload_point_mm],
            "first_frequency_hz": None if f1 is None else round(f1, 4),
        },
        "peak": {
            "von_mises_mpa": round(peak_vm, 6),
            "utilisation": round(utilisation, 6),
            "time_s": round(float(t[step_of[t_star]]), 4),
            "node": hot_node,
            "xyz_mm": [round(float(v), 4) for v in basis.positions_mm[idx[hot]]],
            "series_time_s": st,
            "series_von_mises_mpa": sv,
        },
        "evidence": {
            "stress_jump_rel": round(jump, 6),
            "stress_jump_tolerance": STRESS_JUMP_TOLERANCE,
            "cells_at_hotspot": n_cells,
            "vibration_damping": VIBRATION_DAMPING,
            "on_a_softer_mount_mpa": round(softer_vm, 6),
            "softer_mount_changes": round(changes, 6),
            "softer_mount_tolerance": VIBRATION_TOLERANCE,
            "load_energy_fraction": LOAD_ENERGY_FRACTION,
            "certificate": (
                "none: FormaMech's Prager-Synge certificate balances surface loads only, and "
                "the part's inertia is a body force, so no energy bound is claimed"
            ),
        },
        "fatigue": fatigue_doc,
        "loads": loads,
        "gate": dict(gate) if gate is not None else None,
        **({} if other_runs is None else {"other_runs": dict(other_runs)}),
        **({} if standing is None else {"standing": dict(standing)}),
        "provenance": dict(model.provenance),
        "claim_level": "discrete FEM verification",
        "scope": (
            "Small-strain linear-elastic FEM of the part held rigidly at its mount faces, loaded "
            "by its own inertia and weight and by a mass on its tool faces, from the motion of "
            "its link in the rigid-body run. Its own vibration is counted as one oscillator for "
            "each load, with an assumed damping. Peak stress and fatigue life are "
            "values of this model, not bounds, and the fatigue law is a median S-N estimate "
            "unless measured data was given. Not a validation against a physical test."
        ),
    }
    doc["receipt_sha256"] = _sha(doc)
    return doc


def _fatigue_preset(material_name: str) -> Mapping[str, float | str]:
    from piginot.certify.material_presets import FATIGUE_PRESETS, MATERIAL_PRESETS

    names = (k for k, v in MATERIAL_PRESETS.items() if v.get("name") == material_name)
    return FATIGUE_PRESETS.get(next(names, ""), {})


def alloy_family_of(material_name: str) -> AlloyFamily | None:
    """The alloy family of a preset material of the design brief, none for any other."""
    family = _fatigue_preset(material_name).get("family")
    return next((f for f in _FAMILIES if f == family), None)


def fatigue_spec_for(
    material_name: str,
    overrides: Mapping[str, Any] | None = None,
) -> FatigueSpec:
    """Fatigue law: the values given, or an estimate for a preset material of the design brief."""
    given = dict(overrides or {})
    if "fatigue_strength_coeff_mpa" in given or "fatigue_strength_exp" in given:
        missing = {
            "ultimate_tensile_mpa",
            "fatigue_strength_coeff_mpa",
            "fatigue_strength_exp",
        } - set(given)
        if missing:
            raise ValueError(f"an S-N law needs {', '.join(sorted(missing))} as well")
        return FatigueSpec(
            ultimate_tensile_mpa=float(given["ultimate_tensile_mpa"]),
            fatigue_strength_coeff_mpa=float(given["fatigue_strength_coeff_mpa"]),
            fatigue_strength_exp=float(given["fatigue_strength_exp"]),
            endurance_limit_mpa=float(given.get("endurance_limit_mpa", 0.0)),
            source="given",
            family=given.get("alloy_family") or alloy_family_of(material_name),
        )
    family = given.get("alloy_family") or alloy_family_of(material_name)
    uts = given.get("ultimate_tensile_mpa")
    if uts is None:
        uts = _fatigue_preset(material_name).get("ultimate_tensile_mpa")
    if uts is None or family is None:
        raise ValueError(
            f"no fatigue data for the material {material_name!r}: give its "
            "ultimate_tensile_mpa and alloy_family (steel, aluminium or titanium) for an "
            "estimate, or its S-N law (fatigue_strength_coeff_mpa, fatigue_strength_exp)"
        )
    spec = FatigueSpec.uniform_material_law(float(uts), family)
    if "endurance_limit_mpa" in given:
        spec = replace(
            spec,
            endurance_limit_mpa=float(given["endurance_limit_mpa"]),
            source=spec.source.replace(
                ", no endurance limit", ", endurance limit given"
            ),
        )
    return spec


__all__ = (
    "PART_HEALTH_SCHEMA",
    "PLANE_NORMALS",
    "SOFTER_MOUNT",
    "STRESS_JUMP_TOLERANCE",
    "VIBRATION_DAMPING",
    "VIBRATION_TOLERANCE",
    "FatigueSpec",
    "FeltLoads",
    "PartHealthModel",
    "PartHealthSpec",
    "PartMaterial",
    "PartStressGate",
    "alloy_family_of",
    "build_part_health_model",
    "build_part_health_models",
    "fatigue_spec_for",
    "felt_loads",
    "felt_pieces",
    "part_health_report",
    "plane_damage",
    "stress_jump",
    "surface_factor",
)
