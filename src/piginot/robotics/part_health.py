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
* **Step gate.** :class:`PartStressGate` watches the part's peak von Mises stress during the
  walk. Before each lift-off the walk asks it whether the part stayed under its allowable stress
  divided by the safety factor since the last lift-off; if not, the robot does not take the next
  step and stands on both feet instead. An arm run records the loads the same way, and the
  command filter keeps the part's stress below its limit at every tick
  (:func:`~piginot.robotics.guard_setup.with_part_limit`).
* **After the run** (:func:`part_health_report`): the peak stress and where it sits, fatigue by
  ASTM E1049 rainflow counting of the normal stress on 13 planes at the most loaded nodes, with
  Basquin's S-N law, Goodman's mean-stress correction and Palmgren-Miner damage, scaled from the
  steps walked, or an arm's move there and back, to the service life, and a verdict.

The verdict is fail-closed. It is ``FAIL`` whenever the model puts the part over its allowable
stress or its damage budget. Otherwise it is ``PASS`` only when the evidence holds: the part's own
vibration does not take it over its limit, by an estimate with its first mode, and changes the peak by
at most 15% unless the part's first natural frequency is at least five times the frequency below
which 95% of the load history's variation lies (so the quasi-static stress is valid), the FEM stress at the hotspot is
continuous between the cells that meet there to within 15% (so the mesh resolves it and it is not
a singularity), and the run completed at least one step, or the arm's move, for the fatigue scaling.
Else ``REFUSED``.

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
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Final, Literal

import numpy as np
from numpy.typing import NDArray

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
QUASI_STATIC_RATIO: Final = 5.0
"""The part's first frequency must be at least this many times the load's 95% frequency."""
LOAD_ENERGY_FRACTION: Final = 0.95
STRESS_JUMP_TOLERANCE: Final = 0.15
"""Largest relative jump of the cells' stresses at the hotspot node for a resolved peak."""
VIBRATION_TOLERANCE: Final = 0.15
"""Largest share the part's own vibration may add to the peak, by the first-mode estimate, while its
first frequency is less than ``QUASI_STATIC_RATIO`` times the load's."""
VIBRATION_DAMPING: Final = 0.02
"""Damping ratio of that mode: a bolted metal part; more damping rings less."""
_MOST_SUBSTEPS: Final = 200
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

# Uniform material law (Baeumel and Seeger, Materials Data for Cyclic Loading, Supplement 1,
# Elsevier 1990): sigma_f' and b from the ultimate tensile strength alone.
_UNIFORM_MATERIAL_LAW: Final[dict[str, tuple[float, float]]] = {
    "steel": (1.50, -0.087),
    "aluminium": (1.67, -0.095),
    "titanium": (1.67, -0.095),
}


@dataclass(frozen=True, slots=True)
class FatigueSpec:
    """Basquin S-N law ``sigma_a = sigma_f' (2 N)^b`` with a Goodman correction at ``R_m``."""

    ultimate_tensile_mpa: float
    fatigue_strength_coeff_mpa: float
    fatigue_strength_exp: float
    endurance_limit_mpa: float = 0.0
    source: str = "given"

    def __post_init__(self) -> None:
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

    def observe(self, t_s: float, state: TreeState, qdd: FloatArray) -> float:
        """Record the step's loads; returns the part's utilisation (peak stress over limit)."""
        c = load_coefficients(*self._motion(state, qdd))[0]
        self.history.append(c)
        self.times_s.append(float(t_s))
        sigma = (c @ self._stress).reshape(-1, 6)
        util = float(np.max(von_mises(sigma))) / self._limit
        if not math.isfinite(util):
            util = math.inf
        self.peak_utilisation = max(self.peak_utilisation, util)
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


def _with_vibration(
    coefficients: FloatArray, dt_s: float, frequency_hz: float
) -> FloatArray:
    """The loads as the part feels them when it rings in its first mode.

    Every load passes the response of one damped oscillator at the part's first frequency, which
    starts at rest under the first load. Loads are joined by straight lines between the steps and
    the response is exact for that, at twenty points or more per period.
    """
    from scipy.signal import (  # type: ignore[import-untyped]
        cont2discrete,
        lfilter,
        lfilter_zi,
    )

    n = min(_MOST_SUBSTEPS, max(1, math.ceil(20.0 * frequency_hz * dt_s)))
    steps = coefficients.shape[0]
    fine = np.linspace(0.0, steps - 1.0, (steps - 1) * n + 1)
    k = np.minimum(fine.astype(np.int64), steps - 2)
    share = (fine - k)[:, None]
    load = (1.0 - share) * coefficients[k] + share * coefficients[k + 1]
    w = 2.0 * math.pi * frequency_hz
    num, den, _ = cont2discrete(
        ([w * w], [1.0, 2.0 * VIBRATION_DAMPING * w, w * w]), dt_s / n, method="foh"
    )
    start = lfilter_zi(num[0], den)[:, None] * load[0]
    out: FloatArray = lfilter(num[0], den, load, axis=0, zi=start)[0]
    return out


def _stress_jump(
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


def _fatigue_at(
    history: FloatArray, spec: FatigueSpec, blocks: float
) -> tuple[float, int, float, int]:
    """Worst plane at one node: ``(damage over the service, plane, largest range, cycles)``."""
    from piginot.stateful.fatigue_fracture import (
        FatigueMaterialSpec,
        FatigueModel,
        MeanStressModel,
        evaluate_fatigue_life,
    )

    mat = FatigueMaterialSpec(
        name="part",
        ultimate_tensile_mpa=spec.ultimate_tensile_mpa,
        fatigue_strength_coeff_mpa=spec.fatigue_strength_coeff_mpa,
        fatigue_strength_exp=spec.fatigue_strength_exp,
        endurance_limit_mpa=spec.endurance_limit_mpa,
    )
    tensor = np.zeros((history.shape[0], 3, 3), dtype=np.float64)
    pairs = ((0, 0), (1, 1), (2, 2), (1, 2), (0, 2), (0, 1))
    for k, (i, j) in enumerate(pairs):
        tensor[:, i, j] = history[:, k]
        tensor[:, j, i] = history[:, k]
    normal = np.einsum("pi,tij,pj->pt", PLANE_NORMALS, tensor, PLANE_NORMALS)
    best = (0.0, 0, 0.0, 0)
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
        if res.miner_damage > best[0] or p == 0:
            best = (float(res.miner_damage), p, float(rng), len(res.cycles))
    return best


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


def part_health_report(
    model: PartHealthModel,
    coefficients: FloatArray,
    times_s: Sequence[float],
    *,
    dt_s: float,
    steps_completed: int,
    gate: Mapping[str, Any] | None = None,
    counted: Literal["step", "cycle"] = "step",
    other_runs: Mapping[str, float] | None = None,
    standing: Mapping[str, float] | None = None,
    remarks: Sequence[str] = (),
) -> dict[str, Any]:
    """The part's peak stress, fatigue damage and verdict over a run's load history.

    ``counted`` is what the service life counts: a walk's steps, or an arm's cycles, each the run
    there and back. The way back loads the part like the way there (reversing time changes no
    acceleration), so the run played backwards completes the cycle.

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
    idx = np.flatnonzero(mask)
    n_eval = idx.size
    peak = np.zeros(n_eval, dtype=np.float64)
    when = np.zeros(n_eval, dtype=np.int64)
    rng_max = np.zeros(n_eval, dtype=np.float64)
    lo = np.full((n_eval, 6), np.inf)
    hi = np.full((n_eval, 6), -np.inf)
    peak_all = 0.0
    stress_eval = basis.stress[:, idx, :]
    for start in range(0, c.shape[0], 256):
        chunk = c[start : start + 256]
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
    jump, n_cells = _stress_jump(model, hot_node, c[t_star])
    if jump > STRESS_JUMP_TOLERANCE:
        refused.append(
            f"the stress at the hotspot is not resolved: the {n_cells} cells meeting there "
            f"differ from their average by up to {100.0 * jump:.0f}% (limit "
            f"{100.0 * STRESS_JUMP_TOLERANCE:.0f}%). Refine the mesh there, or round a sharp "
            "corner, which makes stress grow without bound in an elastic model"
        )

    # ---- evidence: quasi-static validity -------------------------------------------------
    sig_hot = np.einsum("tk,kv->tv", c, basis.stress[:, idx[hot], :])
    component = int(np.argmax(sig_hot.max(axis=0) - sig_hot.min(axis=0)))
    band_hz = _band_frequency(sig_hot[:, component], dt_s, LOAD_ENERGY_FRACTION)
    f1 = basis.first_frequency_hz
    if f1 is None or not math.isfinite(f1):
        refused.append("the part's first natural frequency was not computed")
        ratio, ringing_vm, adds = None, peak_vm, 0.0
    else:
        ratio = f1 / band_hz if band_hz > 0.0 else math.inf
        ringing = _with_vibration(c, dt_s, f1)
        hottest = idx[np.argsort(-peak)[:FATIGUE_CANDIDATES]]
        ringing_vm = float(
            np.max(
                von_mises(np.einsum("tk,knv->tnv", ringing, basis.stress[:, hottest]))
            )
        )
        adds = max(ringing_vm / peak_vm - 1.0, 0.0) if peak_vm > 0.0 else 0.0
        advice = (
            "Stiffen the part, move more smoothly, or model it as a flexible body "
            "(robotics.reduce_flexible_part)"
        )
        if ratio < QUASI_STATIC_RATIO and adds > VIBRATION_TOLERANCE:
            refused.append(
                f"the part rings at {f1:.4g} Hz, only {ratio:.2g} times the {band_hz:.3g} Hz "
                f"below which {100 * LOAD_ENERGY_FRACTION:.0f}% of its load varies, and its first "
                f"mode adds about {100 * adds:.0f}% to the peak stress (at most "
                f"{100 * VIBRATION_TOLERANCE:.0f}% for a quasi-static stress to be valid). {advice}"
            )
        elif peak_vm <= limit < ringing_vm:
            refused.append(
                f"the part rings at {f1:.4g} Hz, and its first mode may take the peak stress from "
                f"{peak_vm:.4g} to about {ringing_vm:.4g} MPa, over the limit {limit:.4g} MPa. "
                f"{advice}"
            )

    # ---- fatigue at the most loaded nodes -------------------------------------------------
    fatigue_doc: dict[str, Any] = {"material": spec.fatigue.document()}
    if counted == "cycle":
        fatigue_doc["cycle"] = "the run there and back"
    if steps_completed < 1:
        refused.append(
            "the run completed no step, so its damage cannot be scaled to the service life"
            if counted == "step"
            else "the robot did not get to its target, so this run is not the move it would "
            "repeat and its damage cannot be scaled to the service life"
        )
        fatigue_doc["skipped"] = (
            "no completed step" if counted == "step" else "the target was not reached"
        )
    else:
        block = c if counted == "step" else np.concatenate([c, c[-2:0:-1]])
        blocks = spec.service_steps / float(steps_completed)
        cand = set(np.argsort(-peak)[:FATIGUE_CANDIDATES].tolist())
        cand |= set(np.argsort(-rng_max)[:FATIGUE_CANDIDATES].tolist())
        worst: tuple[float, int, int, float, int] = (-1.0, 0, 0, 0.0, 0)
        for j in sorted(cand):
            hist = (1.0 + adds) * np.einsum(
                "tk,kv->tv", block, basis.stress[:, idx[j], :]
            )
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
                    + ("" if counted == "step" else "there and back ")
                    + "repeated as a block; Basquin S-N with Goodman mean-stress correction; "
                    "Palmgren-Miner damage; the worst plane of the most loaded nodes; every stress "
                    "raised by the share the part's vibration adds to the peak"
                ),
            }
        )
        life = fatigue_doc[f"{counted}s_to_crack"]
        if life is not None and math.isinf(life):
            fatigue_doc[f"{counted}s_to_crack"] = None
            fatigue_doc["below_endurance"] = True

    # ---- the loads the part saw ---------------------------------------------------------
    m = c[:, 3:].reshape(-1, 3, 3)
    alpha = (
        np.stack(
            [m[:, 2, 1] - m[:, 1, 2], m[:, 0, 2] - m[:, 2, 0], m[:, 1, 0] - m[:, 0, 1]],
            1,
        )
        / 2.0
    )
    loads = {
        "peak_specific_force_g": round(
            float(np.max(np.linalg.norm(c[:, :3], axis=1))) / _STANDARD_G, 4
        ),
        "peak_angular_acceleration_rad_s2": round(
            float(np.max(np.linalg.norm(alpha, axis=1))), 4
        ),
        "load_band_hz": round(band_hz, 4),
        "frames": int(c.shape[0]),
        "coefficient_labels": list(COEFFICIENT_LABELS),
        "at_peak": [round(float(v), 6) for v in c[t_star]],
    }

    hot_series = von_mises(np.einsum("tk,kv->tv", c, basis.stress[:, idx[hot], :]))
    st, sv = _envelope(hot_series, t)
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
            "time_s": round(float(t[t_star]), 4),
            "node": hot_node,
            "xyz_mm": [round(float(v), 4) for v in basis.positions_mm[idx[hot]]],
            "series_time_s": st,
            "series_von_mises_mpa": sv,
        },
        "evidence": {
            "stress_jump_rel": round(jump, 6),
            "stress_jump_tolerance": STRESS_JUMP_TOLERANCE,
            "cells_at_hotspot": n_cells,
            "quasi_static_ratio": None
            if ratio is None
            else (None if math.isinf(ratio) else round(ratio, 4)),
            "quasi_static_required": QUASI_STATIC_RATIO,
            "with_vibration_mpa": round(ringing_vm, 6),
            "vibration_adds": round(adds, 6),
            "vibration_tolerance": VIBRATION_TOLERANCE,
            "vibration_damping": VIBRATION_DAMPING,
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
            "Quasi-static small-strain linear-elastic FEM of the part held rigidly at its mount "
            "faces, loaded by its own inertia and weight and by a mass on its tool faces, from "
            "the motion of its link in the rigid-body run. The part's own vibration is an "
            "estimate with its first mode. Peak stress and fatigue life are "
            "values of this model, not bounds, and the fatigue law is a median S-N estimate "
            "unless measured data was given. Not a validation against a physical test."
        ),
    }
    doc["receipt_sha256"] = _sha(doc)
    return doc


def fatigue_spec_for(
    material_name: str,
    overrides: Mapping[str, Any] | None = None,
) -> FatigueSpec:
    """Fatigue law: the values given, or an estimate for a preset material of the design brief."""
    from piginot.certify.material_presets import FATIGUE_PRESETS, MATERIAL_PRESETS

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
        )
    family = given.get("alloy_family")
    uts = given.get("ultimate_tensile_mpa")
    preset = next(
        (k for k, v in MATERIAL_PRESETS.items() if v.get("name") == material_name), None
    )
    if preset is not None and preset in FATIGUE_PRESETS:
        known = FATIGUE_PRESETS[preset]
        uts = float(known["ultimate_tensile_mpa"]) if uts is None else uts
        family = str(known["family"]) if family is None else family
    if uts is None or family is None:
        raise ValueError(
            f"no fatigue data for the material {material_name!r}: give its "
            "ultimate_tensile_mpa and alloy_family (steel, aluminium or titanium) for an "
            "estimate, or its S-N law (fatigue_strength_coeff_mpa, fatigue_strength_exp)"
        )
    spec = FatigueSpec.uniform_material_law(float(uts), family)
    if "endurance_limit_mpa" in given:
        spec = FatigueSpec(
            ultimate_tensile_mpa=spec.ultimate_tensile_mpa,
            fatigue_strength_coeff_mpa=spec.fatigue_strength_coeff_mpa,
            fatigue_strength_exp=spec.fatigue_strength_exp,
            endurance_limit_mpa=float(given["endurance_limit_mpa"]),
            source=spec.source.replace(
                ", no endurance limit", ", endurance limit given"
            ),
        )
    return spec


__all__ = (
    "PART_HEALTH_SCHEMA",
    "PLANE_NORMALS",
    "QUASI_STATIC_RATIO",
    "STRESS_JUMP_TOLERANCE",
    "VIBRATION_DAMPING",
    "VIBRATION_TOLERANCE",
    "FatigueSpec",
    "PartHealthModel",
    "PartHealthSpec",
    "PartMaterial",
    "PartStressGate",
    "build_part_health_model",
    "build_part_health_models",
    "fatigue_spec_for",
    "part_health_report",
)
