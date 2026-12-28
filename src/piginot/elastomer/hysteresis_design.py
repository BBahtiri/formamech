"""Hysteresis to part: find a bushing that has a target dynamic stiffness and loss factor.

The bushing flagship goes from a part to its behaviour: tests of a bushing give its twin and a
material card. This module goes the other way. Given the behaviour a suspension, engine mount or
robot joint needs (dynamic stiffness and loss factor at an amplitude and some frequencies, and
optionally the rate across or along the bushing) and the space it must fit in, it searches the
parametric bushing family for parts that have it, with the rubber taken from calibrated twins.

How it searches, and what each number is:

1. **Requirements.** Each target is a window on one quantity of interest (dynamic stiffness or
   loss factor, one load case, one frequency), ``value * (1 +/- tolerance)``, at one displacement
   amplitude. Targets can be typed in or read off a calibrated twin ("make a part that behaves like
   this measured bushing").
2. **Compounds.** Rubber from calibrated twins (:mod:`piginot.elastomer.compound`): the four
   bundled Paderborn bushings, or the project's own calibration. A compound may be scaled by a
   hardness factor within a range and within plausible shear moduli for filled rubber; scaling
   keeps its loss factor and amplitude dependence, which real compound grades only roughly do,
   and the result says so.
3. **Shortlist.** The loss factor of a bushing is set mostly by its rubber, not its shape: every
   compound is evaluated on the centre of the design space, and those within twice the loss
   factor tolerance (or the closest one) go on.
4. **Screen and refine.** Geometries drawn from a Halton sequence over the design space (inner and
   outer radius, length, kidney voids), then more around the best one. For each geometry and
   compound the 3D complex-modulus FEM of the bushing gives the rate at every target; because the
   rate is linear in a common scale of shear and bulk moduli, the hardness scale that best fits the
   stiffness targets follows in closed form, and the loss factor does not depend on it.
5. **Verify.** The best candidates are solved again on the design mesh (6 elements along
   instead of 4) with a tight solver tolerance, and their peak and mean shear strain amplitudes
   are computed. On the best one, the fast iterative solver is checked against the direct
   complex factorisation that the flagship uses.

A candidate PASSES when every target is inside its window and the compound is used inside its
calibrated strain and frequency range. NEAR_MISS is within twice the tolerances; FAIL is the rest.
The claim is a numerical design: FEM of a geometry that has not been built, with a compound
inferred from component tests on an assumed reference geometry. It is not a test of the part.
"""

from __future__ import annotations

import math
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Final, Literal

import numpy as np

from piginot.elastomer.compound import Compound
from piginot.elastomer.flagship import PLAUSIBLE_SHEAR_MODULUS_MPA
from piginot.geometry.bushing import BushingGeometry

DESIGN_SCHEMA: Final = "formamech.bushing-hysteresis-design-v1"
CLAIM_LEVEL: Final = "numerical-design"
TARGET_CASES: Final = ("radial_x", "radial_y", "axial")
RANK_BY: Final = ("lowest_strain", "least_rubber", "closest")
# The design mesh: 3 elements through the wall (so a void can sit in the middle third and leave
# rubber bonded to both sleeves), 24 around (so voids snap to 15 degree steps), 6 along.
DESIGN_RESOLUTION: Final = (3, 24, 6)
# The search uses 4 elements along instead of 6; the leaders are solved again on the design mesh.
SCREEN_RESOLUTION: Final = (3, 24, 4)
SCREEN_RTOL: Final = 1.0e-7
VERIFY_RTOL: Final = 1.0e-10
VOID_STEP_DEG: Final = 15.0
VOID_FRACTIONS: Final = (0.30, 0.70)
MAX_VOID_STEPS: Final = 5
NEAR_MISS_FACTOR: Final = 2.0
CANNOT_TEST: Final = (
    "The designed part has not been built or tested: every number about it is FEM with an inferred compound.",
    "The Paderborn data give no bushing dimensions, so the bundled compounds are inferred on an assumed geometry.",
    "Scaling a compound's modulus keeps its loss factor and amplitude dependence; real stiffer grades usually damp more.",
    "The rubber's bulk modulus is assumed (Poisson ratio 0.495 unless set): it shifts the designed part's loss factor by a few percent, more for thin walls.",
    "Mullins softening (first-cycle targets), housing friction and temperature are not part of the search.",
)
_VERDICT_ORDER: Final = {"PASS": 0, "NEAR_MISS": 1, "FAIL": 2}

RankBy = Literal["lowest_strain", "least_rubber", "closest"]


@dataclass(frozen=True, slots=True)
class HysteresisTarget:
    """Dynamic stiffness (and optionally loss factor) wanted at one frequency and load case."""

    frequency_hz: float
    dynamic_stiffness_n_per_mm: float
    loss_factor: float | None = None
    case: str = "radial_x"

    def __post_init__(self) -> None:
        if not (math.isfinite(self.frequency_hz) and self.frequency_hz > 0.0):
            raise ValueError("a target frequency must be positive")
        if not (
            math.isfinite(self.dynamic_stiffness_n_per_mm)
            and self.dynamic_stiffness_n_per_mm > 0.0
        ):
            raise ValueError("a target dynamic stiffness must be positive")
        if self.loss_factor is not None and not (0.0 < self.loss_factor < 2.0):
            raise ValueError("a target loss factor must lie in (0, 2)")
        if self.case not in TARGET_CASES:
            raise ValueError(f"a target case is one of {list(TARGET_CASES)}")

    @classmethod
    def from_mapping(cls, doc: Mapping[str, Any]) -> HysteresisTarget:
        eta = doc.get("loss_factor")
        return cls(
            frequency_hz=float(doc["frequency_hz"]),
            dynamic_stiffness_n_per_mm=float(doc["dynamic_stiffness_n_per_mm"]),
            loss_factor=None if eta is None else float(eta),
            case=str(doc.get("case", "radial_x")),
        )

    def document(self) -> dict[str, Any]:
        return {
            "frequency_hz": self.frequency_hz,
            "dynamic_stiffness_n_per_mm": self.dynamic_stiffness_n_per_mm,
            "loss_factor": self.loss_factor,
            "case": self.case,
        }


def _range(name: str, value: Sequence[float]) -> tuple[float, float]:
    lo, hi = (float(v) for v in value)
    if not (math.isfinite(lo) and math.isfinite(hi) and 0.0 < lo <= hi):
        raise ValueError(
            f"{name} must be a positive range [low, high] with low <= high"
        )
    return lo, hi


@dataclass(frozen=True, slots=True)
class DesignSpace:
    """The space the bushing must fit in (mm), and how much kidney void it may have."""

    inner_radius_mm: tuple[float, float] = (15.0, 15.0)
    outer_radius_mm: tuple[float, float] = (19.0, 30.0)
    length_mm: tuple[float, float] = (30.0, 70.0)
    max_void_half_angle_deg: float = 0.0
    min_wall_mm: float = 3.0

    def __post_init__(self) -> None:
        _range("inner_radius_mm", self.inner_radius_mm)
        _range("outer_radius_mm", self.outer_radius_mm)
        _range("length_mm", self.length_mm)
        if not (0.0 <= self.max_void_half_angle_deg <= VOID_STEP_DEG * MAX_VOID_STEPS):
            raise ValueError(
                f"max_void_half_angle_deg must lie in [0, {VOID_STEP_DEG * MAX_VOID_STEPS:g}]"
            )
        if not (self.min_wall_mm > 0.0):
            raise ValueError("min_wall_mm must be positive")
        if self.outer_radius_mm[1] - self.inner_radius_mm[0] < self.min_wall_mm:
            raise ValueError(
                "no bushing fits: the largest outer radius leaves less than min_wall_mm of rubber"
            )

    @property
    def max_void_steps(self) -> int:
        return int(math.floor(self.max_void_half_angle_deg / VOID_STEP_DEG + 1e-9))

    def centre(self) -> BushingGeometry:
        ri = 0.5 * sum(self.inner_radius_mm)
        ro = max(0.5 * sum(self.outer_radius_mm), ri + self.min_wall_mm)
        return _geometry(ri, ro, 0.5 * sum(self.length_mm), 0)

    def document(self) -> dict[str, Any]:
        return {
            "inner_radius_mm": list(self.inner_radius_mm),
            "outer_radius_mm": list(self.outer_radius_mm),
            "length_mm": list(self.length_mm),
            "max_void_half_angle_deg": self.max_void_half_angle_deg,
            "void_steps_deg": VOID_STEP_DEG,
            "min_wall_mm": self.min_wall_mm,
        }


@dataclass(frozen=True, slots=True)
class DesignOptions:
    amplitude_mm: float = 0.10
    stiffness_tolerance_rel: float = 0.05
    loss_factor_tolerance_rel: float = 0.10
    scale_range: tuple[float, float] = (0.5, 2.0)
    n_screen: int = 10
    n_refine: int = 5
    n_verify: int = 3
    max_compounds: int = 2
    rank_by: RankBy = "lowest_strain"
    poisson_ratio: float = 0.495

    def __post_init__(self) -> None:
        if not (self.amplitude_mm > 0.0):
            raise ValueError("amplitude_mm must be positive")
        if not (
            0.0 < self.stiffness_tolerance_rel < 1.0
            and 0.0 < self.loss_factor_tolerance_rel < 1.0
        ):
            raise ValueError("tolerances must lie in (0, 1)")
        _range("scale_range", self.scale_range)
        if not (1 <= self.n_screen <= 24 and 0 <= self.n_refine <= 12):
            raise ValueError("n_screen must lie in [1, 24] and n_refine in [0, 12]")
        if not (1 <= self.n_verify <= 5 and 1 <= self.max_compounds <= 5):
            raise ValueError("n_verify and max_compounds must lie in [1, 5]")
        if self.rank_by not in RANK_BY:
            raise ValueError(f"rank_by must be one of {list(RANK_BY)}")
        if not (0.3 <= self.poisson_ratio < 0.5):
            raise ValueError("poisson_ratio must lie in [0.3, 0.5)")


def _geometry(ri: float, ro: float, length: float, void_steps: int) -> BushingGeometry:
    if void_steps > 0:
        return BushingGeometry(
            inner_radius_mm=round(ri, 3),
            outer_radius_mm=round(ro, 3),
            length_mm=round(length, 3),
            void_half_angle_deg=VOID_STEP_DEG * void_steps,
            void_inner_fraction=VOID_FRACTIONS[0],
            void_outer_fraction=VOID_FRACTIONS[1],
            void_axis="y",
        )
    return BushingGeometry(
        inner_radius_mm=round(ri, 3),
        outer_radius_mm=round(ro, 3),
        length_mm=round(length, 3),
    )


def as_meshed_voids(geom: BushingGeometry) -> dict[str, Any] | None:
    """The kidney voids as the design mesh cuts them (whole elements): what was analysed."""
    if not geom.has_voids:
        return None
    nr, nt, _ = DESIGN_RESOLUTION
    t = geom.wall_thickness_mm
    bands = [
        i
        for i in range(nr)
        if geom.void_inner_fraction <= (i + 0.5) / nr <= geom.void_outer_fraction
    ]
    step = 360.0 / nt
    cols = [j for j in range(nt // 4) if (j + 0.5) * step <= geom.void_half_angle_deg]
    return {
        "inner_radius_mm": geom.inner_radius_mm + t * min(bands) / nr,
        "outer_radius_mm": geom.inner_radius_mm + t * (max(bands) + 1) / nr,
        "half_angle_deg": step * len(cols),
        "axis": geom.void_axis,
        "count": 2,
    }


@dataclass
class _Probe:
    """One geometry with its mesh, operators and fast complex solver."""

    geometry: BushingGeometry
    mesh: Any
    ops: Any
    solver: Any
    volume_mm3: float
    rtol: float = SCREEN_RTOL

    @classmethod
    def build(
        cls,
        geom: BushingGeometry,
        poisson_ratio: float,
        resolution: tuple[int, int, int] = SCREEN_RESOLUTION,
        *,
        rtol: float = SCREEN_RTOL,
    ) -> _Probe:
        from piginot.fem.bushing_stiffness_3d import (
            ComplexRateSolver,
            assemble_bushing_operators,
        )
        from piginot.geometry.bushing import make_bushing_mesh, rubber_volume_mm3

        nr, nt, nz = resolution
        mesh = make_bushing_mesh(geom, n_radial=nr, n_circumferential=nt, n_axial=nz)
        ops = assemble_bushing_operators(mesh)
        return cls(
            geometry=geom,
            mesh=mesh,
            ops=ops,
            solver=ComplexRateSolver(ops, poisson_ratio=poisson_ratio, rtol=rtol),
            volume_mm3=rubber_volume_mm3(mesh),
            rtol=rtol,
        )


@dataclass
class _Evaluation:
    compound: str
    scale: float
    scale_fit: float
    scale_bounds: tuple[float, float]
    shear_strain: float
    in_range: bool
    rates: list[complex]
    stiffness_errors: list[float]
    loss_errors: list[float | None]
    verdict: str
    score: float
    reasons: list[str] = field(default_factory=list)


def _scale_bounds(
    compound: Compound,
    targets: Sequence[HysteresisTarget],
    strain: float,
    opts: DesignOptions,
) -> tuple[float, float]:
    g = abs(compound.shear_modulus(targets[0].frequency_hz, strain))
    g_lo, g_hi = PLAUSIBLE_SHEAR_MODULUS_MPA
    return max(opts.scale_range[0], g_lo / g), min(opts.scale_range[1], g_hi / g)


def _evaluate(
    probe: _Probe,
    compound: Compound,
    targets: Sequence[HysteresisTarget],
    opts: DesignOptions,
    *,
    rate: Callable[[complex, float, str, float], complex] | None = None,
    clip_scale: bool = True,
) -> _Evaluation:
    """Rates at every target, the best hardness scale, the errors and the verdict."""
    strain = opts.amplitude_mm / probe.geometry.wall_thickness_mm
    bulk = compound.bulk_modulus_mpa
    rates: list[complex] = []
    in_range = True
    for t in targets:
        g = compound.shear_modulus(t.frequency_hz, strain)
        in_range = in_range and bool(compound.in_range(t.frequency_hz, strain))
        if rate is None:
            rates.append(probe.solver.rate(g, bulk, t.case))
        else:
            rates.append(rate(g, bulk, t.case, t.frequency_hz))
    logs = [
        math.log(t.dynamic_stiffness_n_per_mm / abs(k))
        for t, k in zip(targets, rates, strict=True)
    ]
    s_fit = math.exp(sum(logs) / len(logs))
    lo, hi = _scale_bounds(compound, targets, strain, opts)
    s = min(max(s_fit, lo), hi) if (clip_scale and lo <= hi) else s_fit
    ek = [
        abs(s * abs(k) / t.dynamic_stiffness_n_per_mm - 1.0)
        for t, k in zip(targets, rates, strict=True)
    ]
    el: list[float | None] = [
        None if t.loss_factor is None else abs((k.imag / k.real) / t.loss_factor - 1.0)
        for t, k in zip(targets, rates, strict=True)
    ]
    tk, tl = opts.stiffness_tolerance_rel, opts.loss_factor_tolerance_rel
    worst = max([e / tk for e in ek] + [e / tl for e in el if e is not None])
    reasons: list[str] = []
    if not in_range:
        s0, s1 = compound.strain_band
        reasons.append(
            f"nominal shear strain {100 * strain:.2f} % or a target frequency is outside "
            f"{compound.name}'s calibrated range ({100 * s0:.2f} to {100 * s1:.2f} %); the "
            "compound's physics part is used there"
        )
    if clip_scale and lo > hi:
        reasons.append(
            f"no hardness scale of {compound.name} gives a plausible shear modulus at this strain"
        )
    elif clip_scale and s != s_fit:
        reasons.append(
            f"stiffness needs {compound.name} scaled by {s_fit:.2f}, outside the allowed "
            f"{lo:.2f} to {hi:.2f} (scale range and shear modulus "
            f"{PLAUSIBLE_SHEAR_MODULUS_MPA[0]:g} to {PLAUSIBLE_SHEAR_MODULUS_MPA[1]:g} MPa)"
        )
    for t, e, k in zip(targets, ek, rates, strict=True):
        if e > tk:
            reasons.append(
                f"{t.case} at {t.frequency_hz:g} Hz: {s * abs(k):.0f} N/mm against "
                f"{t.dynamic_stiffness_n_per_mm:.0f} ({100 * e:.1f} %, window {100 * tk:.0f} %)"
            )
    for t, le, k in zip(targets, el, rates, strict=True):
        if le is not None and t.loss_factor is not None and le > tl:
            reasons.append(
                f"loss factor at {t.frequency_hz:g} Hz: {k.imag / k.real:.3f} against "
                f"{t.loss_factor:.3f} ({100 * le:.1f} %, window {100 * tl:.0f} %)"
            )
    if worst <= 1.0 and in_range and (lo <= hi or not clip_scale):
        verdict = "PASS"
    elif worst <= NEAR_MISS_FACTOR and (lo <= hi or not clip_scale):
        verdict = "NEAR_MISS"
    else:
        verdict = "FAIL"
    return _Evaluation(
        compound=compound.name,
        scale=s,
        scale_fit=s_fit,
        scale_bounds=(lo, hi),
        shear_strain=strain,
        in_range=in_range,
        rates=rates,
        stiffness_errors=ek,
        loss_errors=el,
        verdict=verdict,
        score=worst,
        reasons=reasons,
    )


def _objective(row: Mapping[str, Any], rank_by: str) -> float:
    if rank_by == "least_rubber":
        return float(row["rubber_volume_mm3"])
    if rank_by == "lowest_strain":
        rms = row.get("fem_shear_strain_rms")
        return float(rms if rms is not None else row["nominal_shear_strain"])
    return float(row["worst_error_over_window"])


def _sort_key(row: Mapping[str, Any], rank_by: str) -> tuple[int, float, float]:
    order = _VERDICT_ORDER[str(row["verdict"])]
    # A failing part is ordered by how far it misses; the others by the chosen objective.
    if order == 2:
        return (order, float(row["worst_error_over_window"]), 0.0)
    return (order, _objective(row, rank_by), float(row["worst_error_over_window"]))


def _row(
    cid: str,
    stage: str,
    probe: _Probe,
    ev: _Evaluation,
    targets: Sequence[HysteresisTarget],
    others: Sequence[_Evaluation],
    compound: Compound,
) -> dict[str, Any]:
    g = probe.geometry
    g_mod = ev.scale * compound.shear_modulus(targets[0].frequency_hz, ev.shear_strain)
    return {
        "candidate_id": cid,
        "stage": stage,
        "geometry": g.document(),
        "as_meshed_voids": as_meshed_voids(g),
        "wall_mm": g.wall_thickness_mm,
        "rubber_volume_mm3": probe.volume_mm3,
        "compound": ev.compound,
        "scale": ev.scale,
        "scale_needed": ev.scale_fit,
        "scale_bounds": list(ev.scale_bounds),
        "shear_modulus_mpa_at_first_target": {
            "storage": g_mod.real,
            "loss": g_mod.imag,
        },
        "nominal_shear_strain": ev.shear_strain,
        "in_calibrated_range": ev.in_range,
        "achieved": [
            {
                **t.document(),
                "achieved_dynamic_stiffness_n_per_mm": ev.scale * abs(k),
                "achieved_loss_factor": k.imag / k.real,
                "stiffness_error_rel": e,
                "loss_factor_error_rel": el,
            }
            for t, k, e, el in zip(
                targets, ev.rates, ev.stiffness_errors, ev.loss_errors, strict=True
            )
        ],
        "stiffness_error_max_rel": max(ev.stiffness_errors),
        "loss_factor_error_max_rel": max(
            [e for e in ev.loss_errors if e is not None], default=None
        ),
        "worst_error_over_window": ev.score,
        "verdict": ev.verdict,
        "reasons": list(ev.reasons),
        "other_compounds": [
            {
                "compound": o.compound,
                "verdict": o.verdict,
                "scale": o.scale,
                "worst_error_over_window": o.score,
            }
            for o in others
        ],
    }


def _halton(n: int, dims: int, skip: int) -> Any:
    from scipy.stats import qmc  # type: ignore[import-untyped]

    sampler = qmc.Halton(d=dims, scramble=False)
    sampler.fast_forward(1 + skip)
    return sampler.random(n)


def _sample_geometries(
    space: DesignSpace,
    n: int,
    *,
    centre: BushingGeometry | None = None,
    shrink: float = 1.0,
    skip: int = 0,
    exclude: set[tuple[float, float, float, float]] | None = None,
) -> list[BushingGeometry]:
    """Up to ``n`` valid geometries from a Halton sequence, optionally around ``centre``."""
    taken = set() if exclude is None else exclude
    boxes = [space.inner_radius_mm, space.outer_radius_mm, space.length_mm]
    if centre is not None:
        mid = (centre.inner_radius_mm, centre.outer_radius_mm, centre.length_mm)
        new_boxes = []
        for (lo, hi), m in zip(boxes, mid, strict=True):
            half = 0.5 * shrink * (hi - lo)
            new_boxes.append((max(lo, m - half), min(hi, m + half)))
        boxes = new_boxes
    max_steps = space.max_void_steps
    if centre is not None:
        c_steps = int(round(centre.void_half_angle_deg / VOID_STEP_DEG))
        v_lo, v_hi = max(0, c_steps - 1), min(max_steps, c_steps + 1)
    else:
        v_lo, v_hi = 0, max_steps
    out: list[BushingGeometry] = []
    pts = _halton(8 * n + 16, 4, skip)
    for p in pts:
        ri = boxes[0][0] + p[0] * (boxes[0][1] - boxes[0][0])
        ro_lo = max(boxes[1][0], ri + space.min_wall_mm)
        if ro_lo > boxes[1][1]:
            continue
        ro = ro_lo + p[1] * (boxes[1][1] - ro_lo)
        length = boxes[2][0] + p[2] * (boxes[2][1] - boxes[2][0])
        steps = v_lo + min(int(p[3] * (v_hi - v_lo + 1)), v_hi - v_lo)
        key = (round(ri, 3), round(ro, 3), round(length, 3), float(steps))
        if key in taken:
            continue
        taken.add(key)
        out.append(_geometry(ri, ro, length, steps))
        if len(out) == n:
            break
    return out


def _shortlist(
    compounds: Sequence[Compound],
    targets: Sequence[HysteresisTarget],
    space: DesignSpace,
    opts: DesignOptions,
) -> tuple[list[Compound], list[dict[str, Any]], _Probe]:
    """Keep the compounds whose loss factor can meet the targets on the centre geometry."""
    probe = _Probe.build(space.centre(), opts.poisson_ratio)
    rows: list[tuple[float, float, Compound, dict[str, Any]]] = []
    for c in compounds:
        ev = _evaluate(probe, c, targets, opts, clip_scale=False)
        loss = [e for e in ev.loss_errors if e is not None]
        worst_loss = max(loss) if loss else 0.0
        shape = max(
            abs(ev.scale_fit * abs(k) / t.dynamic_stiffness_n_per_mm - 1.0)
            for t, k in zip(targets, ev.rates, strict=True)
        )
        f0, f1 = c.frequency_band_hz
        freq_ok = all(f0 * 0.98 <= t.frequency_hz <= f1 * 1.02 for t in targets)
        rows.append(
            (
                worst_loss / opts.loss_factor_tolerance_rel,
                shape / opts.stiffness_tolerance_rel,
                c,
                {
                    "compound": c.name,
                    "loss_factor_error_max_rel": worst_loss if loss else None,
                    "stiffness_shape_error_max_rel": shape,
                    "loss_factor_at_targets": [k.imag / k.real for k in ev.rates],
                    "targets_inside_frequency_band": freq_ok,
                    "kept": False,
                    "reason": "",
                },
            )
        )
    rows.sort(key=lambda r: (not r[3]["targets_inside_frequency_band"], r[0], r[1]))
    kept: list[Compound] = []
    for loss_norm, _shape_norm, c, doc in rows:
        if not doc["targets_inside_frequency_band"]:
            doc["reason"] = (
                "a target frequency is outside the frequency band it was calibrated on"
            )
            continue
        if len(kept) >= opts.max_compounds:
            doc["reason"] = f"only the best {opts.max_compounds} compounds are searched"
            continue
        if loss_norm <= NEAR_MISS_FACTOR or not kept:
            kept.append(c)
            doc["kept"] = True
            doc["reason"] = (
                "loss factor within reach on the centre geometry"
                if loss_norm <= NEAR_MISS_FACTOR
                else "no compound reaches the loss factor; this one is the closest"
            )
        else:
            doc["reason"] = (
                "its loss factor misses by more than twice the tolerance: a geometry changes "
                "a bushing's loss factor only a little, so the rubber has to change"
            )
    if not kept:
        raise ValueError(
            "every target frequency must lie inside a compound's calibrated band "
            f"({', '.join(f'{c.name}: {c.frequency_band_hz[0]:.1f}-{c.frequency_band_hz[1]:.1f} Hz' for c in compounds)})"
        )
    return kept, [r[3] for r in rows], probe


def _best_on(
    probe: _Probe,
    compounds: Sequence[Compound],
    targets: Sequence[HysteresisTarget],
    opts: DesignOptions,
) -> tuple[_Evaluation, list[_Evaluation]]:
    evs = [_evaluate(probe, c, targets, opts) for c in compounds]
    evs.sort(key=lambda e: (_VERDICT_ORDER[e.verdict], e.score))
    return evs[0], evs[1:]


def targets_from_twin(
    twin: Any,
    *,
    amplitude_mm: float,
    frequencies_hz: Sequence[float],
    case: str = "radial_x",
    with_loss_factor: bool = True,
) -> list[HysteresisTarget]:
    """Targets read off a calibrated twin: 'a part that behaves like this measured bushing'."""
    out: list[HysteresisTarget] = []
    for f in frequencies_hz:
        if not twin.check_range(amplitude_mm, f):
            raise ValueError(
                f"{amplitude_mm:g} mm at {f:g} Hz is outside the twin's calibrated range "
                f"({twin.calibrated.amplitude_mm[0]:.3g}-{twin.calibrated.amplitude_mm[1]:.3g} mm, "
                f"{twin.calibrated.frequency_hz[0]:.3g}-{twin.calibrated.frequency_hz[1]:.3g} Hz)"
            )
        k = twin.complex_stiffness(amplitude_mm, f)
        out.append(
            HysteresisTarget(
                frequency_hz=float(f),
                dynamic_stiffness_n_per_mm=abs(k),
                loss_factor=(k.imag / k.real) if with_loss_factor else None,
                case=case,
            )
        )
    return out


def _ellipse(k: complex, amplitude: float, n: int = 48) -> dict[str, list[float]]:
    phi = np.linspace(0.0, 2.0 * math.pi, n + 1)
    u = amplitude * np.cos(phi)
    f = amplitude * (k.real * np.cos(phi) - k.imag * np.sin(phi))
    return {"displacement_mm": [float(v) for v in u], "force_n": [float(v) for v in f]}


def design_bushing_for_hysteresis(
    targets: Sequence[HysteresisTarget],
    compounds: Sequence[Compound],
    *,
    space: DesignSpace | None = None,
    options: DesignOptions | None = None,
    target_twin: Any = None,
    target_source: Mapping[str, Any] | None = None,
    charge: Callable[[int], None] | None = None,
    deadline: float | None = None,
) -> dict[str, Any]:
    """Search the bushing family for parts with the target behaviour. See the module docstring."""
    from piginot.fem.bushing_stiffness_3d import (
        complex_bushing_stiffness,
        shear_strain_amplitude,
    )

    sp = DesignSpace() if space is None else space
    opts = DesignOptions() if options is None else options
    if not targets:
        raise ValueError("give at least one target")
    if not compounds:
        raise ValueError("give at least one compound")
    t_start = time.monotonic()
    pay = charge or (lambda _n: None)

    def out_of_time() -> bool:
        return deadline is not None and time.monotonic() > deadline

    kept, shortlist, centre_probe = _shortlist(compounds, targets, sp, opts)
    pay(
        1
    )  # the shortlist and the screening together: about one direct solve per geometry

    probes: dict[str, _Probe] = {}
    rows: list[dict[str, Any]] = []
    skipped = 0

    def run(geoms: Sequence[BushingGeometry], stage: str) -> None:
        nonlocal skipped
        for g in geoms:
            if out_of_time():
                skipped += 1
                continue
            cid = f"c{len(rows) + 1:02d}"
            probe = (
                centre_probe
                if g == centre_probe.geometry
                else _Probe.build(g, opts.poisson_ratio)
            )
            best, others = _best_on(probe, kept, targets, opts)
            comp = next(c for c in kept if c.name == best.compound)
            rows.append(_row(cid, stage, probe, best, targets, others, comp))
            probes[cid] = probe

    taken: set[tuple[float, float, float, float]] = set()
    run(_sample_geometries(sp, opts.n_screen, exclude=taken), "screen")
    if opts.n_refine and rows:
        pay(1)
        lead = min(rows, key=lambda r: _sort_key(r, opts.rank_by))
        centre = BushingGeometry.from_mapping(lead["geometry"])
        run(
            _sample_geometries(
                sp, opts.n_refine, centre=centre, shrink=0.3, skip=97, exclude=taken
            ),
            "refine",
        )
    if not rows:
        raise TimeoutError("the time budget ran out before any candidate was evaluated")

    # ---- verify the leaders on the design mesh ------------------------------------------
    ranked = sorted(rows, key=lambda r: _sort_key(r, opts.rank_by))
    verified: list[dict[str, Any]] = []
    by_name = {c.name: c for c in kept}
    for row in ranked[: opts.n_verify]:
        if out_of_time():
            skipped += 1
            continue
        pay(1)
        probe = _Probe.build(
            BushingGeometry.from_mapping(row["geometry"]),
            opts.poisson_ratio,
            DESIGN_RESOLUTION,
            rtol=VERIFY_RTOL,
        )
        probes[row["candidate_id"]] = probe
        comp = by_name[row["compound"]]
        ev = _evaluate(probe, comp, targets, opts)
        others = [
            _evaluate(probe, c, targets, opts) for c in kept if c.name != comp.name
        ]
        vrow = _row(row["candidate_id"], "verified", probe, ev, targets, others, comp)
        agreement = max(
            abs(
                (a["achieved_dynamic_stiffness_n_per_mm"] / vrow["scale"])
                / (b["achieved_dynamic_stiffness_n_per_mm"] / row["scale"])
                - 1.0
            )
            for a, b in zip(vrow["achieved"], row["achieved"], strict=True)
        )
        t0 = targets[0]
        g0 = ev.scale * comp.shear_modulus(t0.frequency_hz, ev.shear_strain)
        _k, u0 = probe.solver.solve(g0, ev.scale * comp.bulk_modulus_mpa, t0.case)
        peak, rms = shear_strain_amplitude(
            probe.mesh,
            shear_modulus_mpa=g0,
            bulk_modulus_mpa=ev.scale * comp.bulk_modulus_mpa,
            amplitude=opts.amplitude_mm,
            case=t0.case,
            displacement=u0,
        )
        vrow["fem_shear_strain_peak"] = peak
        vrow["fem_shear_strain_rms"] = rms
        vrow["screening_agreement_rel"] = agreement
        verified.append(vrow)
    verified.sort(key=lambda r: _sort_key(r, opts.rank_by))
    best = verified[0] if verified else None

    solver_check: dict[str, Any] | None = None
    if best is not None:
        # The search's iterative solver against the direct complex factorisation of the
        # flagship, on the best design at its first target.
        probe = probes[best["candidate_id"]]
        comp = by_name[best["compound"]]
        t0 = targets[0]
        g0 = comp.shear_modulus(t0.frequency_hz, float(best["nominal_shear_strain"]))
        k_iter = probe.solver.rate(g0, comp.bulk_modulus_mpa, t0.case)
        k_dir = complex_bushing_stiffness(
            probe.mesh,
            frequencies_hz=[t0.frequency_hz],
            shear_moduli_mpa=[g0],
            bulk_modulus_mpa=comp.bulk_modulus_mpa,
            case=t0.case,
            operators=probe.ops,
        ).stiffness_n_per_mm[0]
        solver_check = {
            "candidate_id": best["candidate_id"],
            "frequency_hz": t0.frequency_hz,
            "case": t0.case,
            "iterative_vs_direct_rel": abs(k_iter / k_dir - 1.0),
            "iterative_solves": int(probe.solver.n_solves),
            "direct_fallbacks": int(probe.solver.n_direct_fallbacks),
        }

    curves: dict[str, Any] | None = None
    loops: list[dict[str, Any]] = []
    off_design: list[dict[str, Any]] = []
    if best is not None:
        probe = probes[best["candidate_id"]]
        comp = by_name[best["compound"]]
        s = float(best["scale"])
        strain = float(best["nominal_shear_strain"])
        f0, f1 = comp.frequency_band_hz
        grid = [float(v) for v in np.geomspace(f0, f1, 12)]
        main_case = targets[0].case
        ks = [
            s
            * probe.solver.rate(
                comp.shear_modulus(f, strain), comp.bulk_modulus_mpa, main_case
            )
            for f in grid
        ]
        curves = {
            "case": main_case,
            "frequency_hz": grid,
            "design_dynamic_stiffness_n_per_mm": [abs(k) for k in ks],
            "design_loss_factor": [k.imag / k.real for k in ks],
        }
        if target_twin is not None:
            kt = [target_twin.complex_stiffness(opts.amplitude_mm, f) for f in grid]
            curves["target_dynamic_stiffness_n_per_mm"] = [abs(k) for k in kt]
            curves["target_loss_factor"] = [k.imag / k.real for k in kt]
            curves["target_in_range"] = [
                bool(target_twin.check_range(opts.amplitude_mm, f)) for f in grid
            ]
        for t, a in zip(targets, best["achieved"], strict=True):
            k_d = (
                a["achieved_dynamic_stiffness_n_per_mm"]
                * complex(1.0, a["achieved_loss_factor"])
                / math.sqrt(1.0 + a["achieved_loss_factor"] ** 2)
            )
            eta_t = (
                t.loss_factor
                if t.loss_factor is not None
                else a["achieved_loss_factor"]
            )
            k_t = (
                t.dynamic_stiffness_n_per_mm
                * complex(1.0, eta_t)
                / math.sqrt(1.0 + eta_t**2)
            )
            loops.append(
                {
                    "case": t.case,
                    "frequency_hz": t.frequency_hz,
                    "amplitude_mm": opts.amplitude_mm,
                    "target": _ellipse(k_t, opts.amplitude_mm),
                    "design": _ellipse(k_d, opts.amplitude_mm),
                    "target_loss_factor_given": t.loss_factor is not None,
                    "energy_per_cycle_target_mj": math.pi
                    * opts.amplitude_mm**2
                    * k_t.imag,
                    "energy_per_cycle_design_mj": math.pi
                    * opts.amplitude_mm**2
                    * k_d.imag,
                }
            )
        # Off the design amplitude: how the part's amplitude dependence compares with the target's.
        wall = probe.geometry.wall_thickness_mm
        f_t = targets[0].frequency_hz
        for factor in (0.4, 0.6, 1.0, 1.5, 2.5):
            a = opts.amplitude_mm * factor
            g = comp.shear_modulus(f_t, a / wall)
            k_d = s * probe.solver.rate(g, comp.bulk_modulus_mpa, main_case)
            entry: dict[str, Any] = {
                "amplitude_mm": a,
                "frequency_hz": f_t,
                "design_dynamic_stiffness_n_per_mm": abs(k_d),
                "design_loss_factor": k_d.imag / k_d.real,
                "compound_in_range": bool(comp.in_range(f_t, a / wall)),
            }
            if target_twin is not None:
                inside = bool(target_twin.check_range(a, f_t))
                k_t = target_twin.complex_stiffness(a, f_t)
                entry["target_dynamic_stiffness_n_per_mm"] = abs(k_t)
                entry["target_loss_factor"] = k_t.imag / k_t.real
                entry["target_in_range"] = inside
            off_design.append(entry)

    n_pass = sum(1 for r in verified if r["verdict"] == "PASS")
    tk, tl = opts.stiffness_tolerance_rel, opts.loss_factor_tolerance_rel
    if best is None:
        statement = "No candidate was verified within the time budget."
    elif best["verdict"] == "PASS":
        statement = (
            f"{n_pass} of {len(verified)} verified candidates meet every target "
            f"(stiffness within {100 * tk:.0f} %, loss factor within {100 * tl:.0f} %). The "
            f"best, {best['candidate_id']}, is {best['geometry']['inner_radius_mm']:.1f}/"
            f"{best['geometry']['outer_radius_mm']:.1f} mm radius, "
            f"{best['geometry']['length_mm']:.1f} mm long, in {best['compound']} scaled by "
            f"{best['scale']:.2f}. Predicted by 3D FEM with an inferred compound, not tested."
        )
    else:
        statement = (
            f"No verified candidate meets every target. The closest, {best['candidate_id']} "
            f"({best['verdict']}), misses by up to {best['worst_error_over_window']:.1f} times the "
            f"tolerance: {'; '.join(best['reasons'][:2]) or 'see the rows'}."
        )
    return {
        "schema": DESIGN_SCHEMA,
        "claim": {
            "level": CLAIM_LEVEL,
            "statement": statement,
            "found_passing_design": bool(
                best is not None and best["verdict"] == "PASS"
            ),
            "cannot_test": list(CANNOT_TEST),
            "scope": (
                "A numerical design: each candidate is a 3D complex-modulus FEM of a geometry that "
                "has not been built, with rubber inferred from calibrated component tests. The "
                "search is as good as the compound, the strain mapping and the mesh; build and "
                "test the part before relying on it."
            ),
        },
        "requirements": {
            "amplitude_mm": opts.amplitude_mm,
            "source": dict(target_source or {"source": "typed in"}),
            "quantities": [
                q
                for t in targets
                for q in (
                    {
                        "quantity": "dynamic_stiffness_n_per_mm",
                        "case": t.case,
                        "frequency_hz": t.frequency_hz,
                        "value": t.dynamic_stiffness_n_per_mm,
                        "window": [
                            t.dynamic_stiffness_n_per_mm * (1.0 - tk),
                            t.dynamic_stiffness_n_per_mm * (1.0 + tk),
                        ],
                    },
                    *(
                        []
                        if t.loss_factor is None
                        else [
                            {
                                "quantity": "loss_factor",
                                "case": t.case,
                                "frequency_hz": t.frequency_hz,
                                "value": t.loss_factor,
                                "window": [
                                    t.loss_factor * (1.0 - tl),
                                    t.loss_factor * (1.0 + tl),
                                ],
                            }
                        ]
                    ),
                )
            ],
            "targets": [t.document() for t in targets],
        },
        "space": sp.document(),
        "options": {
            "stiffness_tolerance_rel": tk,
            "loss_factor_tolerance_rel": tl,
            "scale_range": list(opts.scale_range),
            "plausible_shear_modulus_mpa": list(PLAUSIBLE_SHEAR_MODULUS_MPA),
            "rank_by": opts.rank_by,
            "poisson_ratio": opts.poisson_ratio,
            "mesh_resolution": list(DESIGN_RESOLUTION),
            "screening_mesh_resolution": list(SCREEN_RESOLUTION),
        },
        "compounds": [c.document() for c in compounds],
        "shortlist": shortlist,
        "candidates": sorted(rows, key=lambda r: _sort_key(r, opts.rank_by)),
        "verified": verified,
        "best": best,
        "solver_check": solver_check,
        "curves": curves,
        "loops": loops,
        "off_design_amplitude": off_design,
        "search": {
            "n_evaluated": len(rows),
            "n_screen": sum(1 for r in rows if r["stage"] == "screen"),
            "n_refine": sum(1 for r in rows if r["stage"] == "refine"),
            "n_verified": len(verified),
            "n_skipped_for_time": skipped,
            "wall_time_s": time.monotonic() - t_start,
            "how": (
                "Halton samples over the design space, then samples in a box of 30 % of each "
                "range around the best; every geometry with every shortlisted compound by 3D "
                "complex-modulus FEM on a mesh with 4 elements along (iterative solver), the "
                "leaders again on the design mesh with 6 along and a tighter tolerance; "
                "screening_agreement_rel is how far the two differ, and solver_check compares "
                "the iterative solver with the direct factorisation on the best design."
            ),
        },
    }


def design_material_card(
    compound: Compound,
    *,
    scale: float,
    geometry: BushingGeometry,
    amplitude_mm: float,
    shape_factor_mm: float,
) -> dict[str, Any]:
    """Prony card of the scaled compound at the design's strain, for export.bushing_material."""
    from piginot.elastomer.flagship import _card_document, _card_from_response

    strain = amplitude_mm / geometry.wall_thickness_mm
    f0, f1 = compound.frequency_band_hz
    freqs = [float(v) for v in np.geomspace(f0, f1, 25)]
    g = [scale * compound.shear_modulus(f, strain) for f in freqs]
    g_inf, g_i, taus, err_k, err_l = _card_from_response(freqs, g)
    card = _card_document(
        g_inf,
        g_i,
        taus,
        bulk=scale * compound.bulk_modulus_mpa,
        design_amplitude_mm=amplitude_mm,
        band=(f0, f1),
        poisson_ratio=compound.poisson_ratio,
        shape_factor_mm=shape_factor_mm,
        err_k=err_k,
        err_l=err_l,
    )
    card["note"] = (
        f"Compound {compound.name} scaled by {scale:.3f}, at the nominal shear strain of the design "
        f"amplitude ({100 * strain:.2f} %). Valid at that amplitude only; the amplitude dependence "
        "is in the compound, not in a linear viscoelastic card."
    )
    card["compound"] = compound.name
    card["hardness_scale"] = scale
    return card


__all__ = (
    "CANNOT_TEST",
    "CLAIM_LEVEL",
    "DESIGN_RESOLUTION",
    "DESIGN_SCHEMA",
    "RANK_BY",
    "TARGET_CASES",
    "DesignOptions",
    "DesignSpace",
    "HysteresisTarget",
    "as_meshed_voids",
    "design_bushing_for_hysteresis",
    "design_material_card",
    "targets_from_twin",
)
