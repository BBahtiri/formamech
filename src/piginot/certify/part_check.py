"""Certified check of one 3D part against a stated brief (Tier 0, Tier 1.25, exact solve).

The check answers one engineering question: *does this part, held at these faces and
loaded on these faces, stay under the allowable stress with the requested safety
factor, and does it still do so when the load turns out larger or points a little
elsewhere?* It runs, in order:

1. a pre-assembly mesh health gate and the Tier 0 admissibility checks (converged,
   ``det F > 0``, exact clamp, no TET4 incompressibility locking),
2. the exact nonlinear 3D FEM solve under the nominal load,
3. the Tier 1.25 Prager-Synge certificate on the nominal field. It passes only when
   the stress behind its upper side is measured to be in equilibrium with the loads;
   otherwise its energy interval is reported as an estimate and the claim stays at
   discrete FEM verification,
4. the peak stress on finer and finer meshes until it holds
   (:mod:`piginot.certify.peak_stress_3d`). The edge of a support, where it never does, is
   set aside, and the report says so. For an inner corner that is drawn sharp the check
   says which radius it needs, and the part passes when the real one has at least that
   (``corner_radius_mm``),
5. two held-out solves on the finest of these meshes: the load scaled by an overload
   factor, and the load vectors turned by a fixed angle about one deterministic axis,
6. optionally, ranked face-normal sensitivities when the part does not pass.

Everything here is numerical agreement with the FEM model of the part. It is not an
experimental validation.
"""

from __future__ import annotations

import hashlib
import math
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any, Final, Literal

import numpy as np
from numpy.typing import NDArray

from piginot.certify.load_cycles import LoadCycles, after_cycles, in_cycles
from piginot.certify.material_presets import CRACK_GROWTH_THRESHOLDS
from piginot.certify.sharp_corners import (
    SMALLEST_REAL_RADIUS_MM,
    corner_exponent,
    radius_needed_mm,
)
from piginot.contracts import (
    CanonicalQuantity,
    MaterialSpec,
    Unit,
    canonical_json_bytes,
)
from piginot.fem.backend_3d import (
    DirichletBC3D,
    FemRequest3D,
    FemResult3D,
    Solver3D,
    TorchFemBackend3D,
    TractionBC3D,
)
from piginot.fem.pin_load_3d import pin_axis, pin_loads
from piginot.geometry.mesh3d import CanonicalMesh3D, CellType3D

if TYPE_CHECKING:
    from piginot.certify.peak_stress_3d import (
        CountedPeak,
        FinerMesh,
        PeakStudy,
        SharpCorner,
    )
    from piginot.stateful.pin_life_3d import PinLife

FloatArray = NDArray[np.float64]

PART_CHECK_SCHEMA: Final = "formamech.part-check-3d-v1"

Verdict = Literal["PASS", "NEAR_MISS", "UNPROVEN", "FAIL", "REFUSED"]
StressBasis = Literal["conservative", "nodal_peak"]
SensitivityMode = Literal["auto", "always", "never"]
PeakCheckMode = Literal["auto", "never"]

MOST_CORNERS_LISTED: Final = 12

SCOPE_STATEMENT: Final = (
    "Numerical agreement with the discrete FEM model of this part under the stated "
    "brief. A passed Tier 1.25 certificate encloses the linear-elastic strain energy; "
    "one that did not pass gives an estimate, not a bound. The safety factor rests on the "
    "peak stress, which the certificate does not bound. The report says on which meshes "
    "the peak was followed and whether it holds. In an inner corner that is drawn sharp "
    "it has none, and the radius given for it is an estimate. It is not an experimental validation, "
    "not a regulatory certificate and not a fatigue or buckling assessment."
)
#: What takes the place of the last sentence when the brief says how often the load comes.
_SCOPE_OF_CYCLES: Final = (
    "It is not an experimental validation, not a regulatory certificate and not a "
    "buckling assessment. Load cycles are counted until a crack starts, by the S-N curve "
    "of smooth test bars at the peak stress. Tests of the same part differ by a factor of two "
    "and more, and a rough, welded or corroded surface lasts much less."
)


_SCOPE_OF_PINS: Final = (
    " A pin in a hole is taken as a smooth pressure on the side it pushes: its friction, "
    "clearance and bending and a press fit are not modelled."
)
#: A peak this close to the highest stress on a hole that a pin rubs is the one of that hole.
_AT_THE_PIN: Final = 0.97


def _scope_of(requirement: PartRequirement, *, pins: bool = False) -> str:
    with_pins = _SCOPE_OF_PINS if pins else ""
    if requirement.cycles is None:
        return SCOPE_STATEMENT + with_pins
    kept = SCOPE_STATEMENT[: SCOPE_STATEMENT.index("It is not an experimental")]
    return kept + _SCOPE_OF_CYCLES + with_pins


def _sha256_doc(doc: object) -> str:
    return hashlib.sha256(canonical_json_bytes(doc)).hexdigest()


# Run-to-run noise inside the report: the time the Tier 1.25 certificate took, the
# certificate's own hash (which covers that time), and the passport hash (the passport
# is stamped with the second it was made). They stay in the report and are left out of
# the receipt, so the same part under the same brief gets the same receipt.
RECEIPT_EXCLUDED_PATHS: Final[tuple[str, ...]] = (
    "tier1_25.bound.wall_time_ms",
    "tier1_25.bound.receipt_sha256",
    "passport_sha256",
)
# Added after the receipt was taken, so they are not part of what it covers.
_ADDED_AFTER_RECEIPT: Final[tuple[str, ...]] = (
    "receipt_sha256",
    "credibility_passport",
)


def part_check_receipt(document: Mapping[str, Any]) -> str:
    """The receipt of a part-check report: SHA-256 of its canonical JSON without the volatile fields.

    Recomputing it from a saved ``part_check.json`` and comparing with its
    ``receipt_sha256`` shows that the report was not edited.
    """
    doc: dict[str, Any] = {
        k: v for k, v in document.items() if k not in _ADDED_AFTER_RECEIPT
    }
    for dotted in RECEIPT_EXCLUDED_PATHS:
        *parents, leaf = dotted.split(".")
        node: Any = doc
        for key in parents:
            child = node.get(key) if isinstance(node, dict) else None
            if not isinstance(child, dict):
                node = None
                break
            child = dict(child)
            node[key] = child
            node = child
        if isinstance(node, dict):
            node.pop(leaf, None)
    return _sha256_doc(doc)


def _finite(value: float | None) -> float | None:
    if value is None:
        return None
    v = float(value)
    return v if math.isfinite(v) else None


def neo_hookean_material_spec(
    youngs_modulus_mpa: float, poisson_ratio: float
) -> MaterialSpec:
    """Compressible Neo-Hookean material equal to linear elasticity at small strain.

    Inside the verified S4 envelope (1 to 10 000 MPa) the registered compressible
    Neo-Hookean law is used. Soft elastomers and structural metals outside it use the
    exactly equivalent decoupled Neo-Hookean through the registered Yeoh law
    (``c20 = c30 = 0``).
    """
    e_val = float(youngs_modulus_mpa)
    nu_val = float(poisson_ratio)
    if 1.0 <= e_val <= 10_000.0:
        return MaterialSpec(
            name="neo-hookean-oracle",
            model="compressible_neo_hookean",
            properties={
                "elastic_modulus": CanonicalQuantity(e_val, Unit.MPA),
                "poisson_ratio": CanonicalQuantity(nu_val, Unit.ONE),
            },
        )
    mu = e_val / (2.0 * (1.0 + nu_val))
    bulk = e_val / (3.0 * (1.0 - 2.0 * nu_val))
    return MaterialSpec(
        name="neo-hookean-metal-oracle",
        model="yeoh",
        properties={
            "c10": CanonicalQuantity(0.5 * mu, Unit.MPA),
            "c20": CanonicalQuantity(0.0, Unit.MPA),
            "c30": CanonicalQuantity(0.0, Unit.MPA),
            "bulk_modulus": CanonicalQuantity(bulk, Unit.MPA),
        },
    )


@dataclass(frozen=True, slots=True)
class PartRequirement:
    """What the part has to survive: a stress limit, a margin and the held-out loads."""

    allowable_von_mises_mpa: float
    safety_factor_target: float = 1.5
    overload_factor: float = 1.10
    direction_shift_deg: float = 10.0
    held_out_margin: float = 0.95
    near_miss_floor: float = 0.85
    #: Smallest radius that the real part has in inner corners the model draws sharp.
    corner_radius_mm: float = SMALLEST_REAL_RADIUS_MM
    #: How often the load comes, when it comes again and again.
    cycles: LoadCycles | None = None

    def __post_init__(self) -> None:
        for label, value in (
            ("allowable_von_mises_mpa", self.allowable_von_mises_mpa),
            ("safety_factor_target", self.safety_factor_target),
            ("overload_factor", self.overload_factor),
            ("corner_radius_mm", self.corner_radius_mm),
        ):
            if not math.isfinite(float(value)) or float(value) <= 0.0:
                raise ValueError(f"{label} must be finite and positive")
        if self.overload_factor < 1.0:
            raise ValueError("overload_factor must be >= 1")
        if not math.isfinite(self.direction_shift_deg) or not (
            0.0 <= self.direction_shift_deg <= 45.0
        ):
            raise ValueError("direction_shift_deg must be in [0, 45]")
        for label, value in (
            ("held_out_margin", self.held_out_margin),
            ("near_miss_floor", self.near_miss_floor),
        ):
            if not math.isfinite(float(value)) or not (0.0 < float(value) <= 1.0):
                raise ValueError(f"{label} must be in (0, 1]")

    @property
    def limit_mpa(self) -> float:
        """The peak stress at which the safety factor is 1: once, and for all load cycles."""
        once = float(self.allowable_von_mises_mpa)
        return once if self.cycles is None else min(once, self.cycles.bearable_mpa)

    def document(self) -> dict[str, Any]:
        # Only a load that comes again adds the last two, so other receipts stay as they are.
        again = (
            {}
            if self.cycles is None
            else {"limit_mpa": self.limit_mpa, "load_cycles": self.cycles.document()}
        )
        return {
            "allowable_von_mises_mpa": float(self.allowable_von_mises_mpa),
            "safety_factor_target": float(self.safety_factor_target),
            "overload_factor": float(self.overload_factor),
            "direction_shift_deg": float(self.direction_shift_deg),
            "held_out_margin": float(self.held_out_margin),
            "near_miss_floor": float(self.near_miss_floor),
            "corner_radius_mm": float(self.corner_radius_mm),
            **again,
        }


@dataclass(frozen=True, slots=True)
class ScenarioOutcome:
    """One exact solve under a nominal or held-out load."""

    name: str
    load_factor: float
    shift_deg: float
    shift_axis: tuple[float, float, float] | None
    converged: bool
    reason: str
    peak_von_mises_mpa: float
    quadrature_peak_von_mises_mpa: float | None
    stress_for_sf_mpa: float
    safety_factor: float
    min_det_f: float
    max_displacement_mm: float
    total_strain_energy_mj: float
    result_hash: str
    newton_iterations: int
    #: Where the solver started, when it had been taught the part.
    start: Mapping[str, Any] | None = None
    #: Load cycles until a crack starts at the peak stress, when the load comes again.
    cycles_until_crack: float | None = None
    #: The crack that grows at a hole that a pin rubs, when the load comes again.
    pin_hole: Mapping[str, Any] | None = None

    def document(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "load_factor": float(self.load_factor),
            "shift_deg": float(self.shift_deg),
            "shift_axis": None
            if self.shift_axis is None
            else [float(v) for v in self.shift_axis],
            "converged": self.converged,
            "reason": self.reason,
            "peak_von_mises_mpa": _finite(self.peak_von_mises_mpa),
            "quadrature_peak_von_mises_mpa": _finite(
                self.quadrature_peak_von_mises_mpa
            ),
            "stress_for_sf_mpa": _finite(self.stress_for_sf_mpa),
            "safety_factor": _finite(self.safety_factor),
            "min_det_f": _finite(self.min_det_f),
            "max_displacement_mm": _finite(self.max_displacement_mm),
            "total_strain_energy_mj": _finite(self.total_strain_energy_mj),
            "result_hash": self.result_hash,
            "newton_iterations": int(self.newton_iterations),
            **({"start": dict(self.start)} if self.start is not None else {}),
            **(
                {
                    "cycles_until_crack": _finite(self.cycles_until_crack),
                    "never_cracks": math.isinf(self.cycles_until_crack),
                    **(
                        {"pin_hole": dict(self.pin_hole)}
                        if self.pin_hole is not None
                        else {}
                    ),
                }
                if self.cycles_until_crack is not None
                else {}
            ),
        }


# ---------------------------------------------------------------------------
# Load geometry
# ---------------------------------------------------------------------------


def face_areas_mm2(mesh: CanonicalMesh3D) -> dict[str, float]:
    """Area of every tagged face from its surface triangles."""
    nodes = np.asarray(mesh.nodes, dtype=np.float64)
    tris = np.asarray(mesh.surface_triangles, dtype=np.int64)
    out: dict[str, float] = {}
    for tag, ids in mesh.semantic_face_tags.items():
        if not ids:
            out[tag] = 0.0
            continue
        sub = tris[np.asarray(ids, dtype=np.int64)]
        p0, p1, p2 = nodes[sub[:, 0]], nodes[sub[:, 1]], nodes[sub[:, 2]]
        out[tag] = float(
            np.sum(0.5 * np.linalg.norm(np.cross(p1 - p0, p2 - p0), axis=1))
        )
    return out


#: A loaded face whose area changed by less than this share is the same face on another mesh.
SAME_LOADED_AREA = 0.005


def pressure_for(pressure_mpa: float, was_mm2: float, now_mm2: float) -> float:
    """The pressure for a loaded face that a design step changed.

    Where the face got smaller, this is the pressure that keeps its total force: a design
    step must not lighten the load it is judged by. Otherwise the pressure stays.
    """
    if now_mm2 < was_mm2 * (1.0 - SAME_LOADED_AREA):
        return pressure_mpa * was_mm2 / now_mm2
    return pressure_mpa


def load_note(
    face: str, was_mm2: float, now_mm2: float, was_mpa: float, now_mpa: float
) -> str:
    """What to tell about a face with a pressure whose area changed, or "" if it did not."""
    change = now_mm2 / was_mm2 - 1.0
    if abs(change) <= SAME_LOADED_AREA:
        return ""
    size = f"{abs(change):.0%} {'smaller' if change < 0.0 else 'larger'}"
    start = (
        f"{face[:1].upper()}{face[1:]} is {size} here "
        f"({now_mm2:.4g} instead of {was_mm2:.4g} mm2)."
    )
    before_n, after_n = abs(was_mpa) * was_mm2, abs(was_mpa) * now_mm2
    if now_mpa != was_mpa:
        return (
            f"{start} So that the load does not shrink with it, it was given "
            f"{now_mpa:.3g} MPa instead of {was_mpa:.3g} MPa: the same {before_n:.4g} N, "
            f"where {was_mpa:.3g} MPa would now give only {after_n:.4g} N. If the load is "
            "a fluid pressure, this is on the safe side."
        )
    return (
        f"{start} At {was_mpa:.3g} MPa it now carries {after_n:.4g} N instead of "
        f"{before_n:.4g} N."
    )


def face_outward_normals(mesh: CanonicalMesh3D) -> dict[str, FloatArray]:
    """Unit outward normal of every tagged face, from the area-weighted surface triangles.

    The surface triangles of a mesh are wound outward, so the summed cross product of a
    face points out of the solid. For a curved face it is the mean normal, which is only
    meaningful for flat faces; callers use it for flat faces.
    """
    nodes = np.asarray(mesh.nodes, dtype=np.float64)
    tris = np.asarray(mesh.surface_triangles, dtype=np.int64)
    out: dict[str, FloatArray] = {}
    for tag, ids in mesh.semantic_face_tags.items():
        if not ids:
            continue
        sub = tris[np.asarray(ids, dtype=np.int64)]
        cross = np.cross(
            nodes[sub[:, 1]] - nodes[sub[:, 0]], nodes[sub[:, 2]] - nodes[sub[:, 0]]
        )
        vec = np.sum(cross, axis=0)
        norm = float(np.linalg.norm(vec))
        if norm > 1.0e-15:
            out[tag] = np.asarray(vec / norm, dtype=np.float64)
    return out


def net_force_n(
    tractions: Sequence[TractionBC3D], areas_mm2: Mapping[str, float]
) -> FloatArray:
    """Resultant force of the uniform tractions (traction times face area), in newton."""
    total = np.zeros(3, dtype=np.float64)
    for bc in tractions:
        area = sum(float(areas_mm2.get(tag, 0.0)) for tag in bc.face_tags)
        total += area * np.asarray(bc.traction_mpa, dtype=np.float64)
    return total


def scale_tractions(
    tractions: Sequence[TractionBC3D], factor: float
) -> tuple[TractionBC3D, ...]:
    """Every traction vector multiplied by ``factor``."""
    return tuple(
        replace(
            bc,
            traction_mpa=(
                float(bc.traction_mpa[0]) * factor,
                float(bc.traction_mpa[1]) * factor,
                float(bc.traction_mpa[2]) * factor,
            ),
        )
        for bc in tractions
    )


def shift_axis_for(
    tractions: Sequence[TractionBC3D], areas_mm2: Mapping[str, float]
) -> FloatArray:
    """Deterministic unit axis perpendicular to the load, used to turn it.

    The reference direction is the resultant force. When the loads cancel (a couple),
    the single largest force stands in. The axis is the reference crossed with the
    global axis it is least aligned with, so the same part always gets the same shift.
    """
    ref = net_force_n(tractions, areas_mm2)
    if float(np.linalg.norm(ref)) < 1.0e-12:
        best: FloatArray = np.zeros(3, dtype=np.float64)
        for bc in tractions:
            area = sum(float(areas_mm2.get(tag, 0.0)) for tag in bc.face_tags)
            cand = area * np.asarray(bc.traction_mpa, dtype=np.float64)
            if float(np.linalg.norm(cand)) > float(np.linalg.norm(best)):
                best = cand
        ref = best
    norm = float(np.linalg.norm(ref))
    if norm < 1.0e-12:
        raise ValueError("the brief has no non-zero load to turn")
    ref = ref / norm
    k = int(np.argmin(np.abs(ref)))
    unit = np.zeros(3, dtype=np.float64)
    unit[k] = 1.0
    axis = np.asarray(np.cross(ref, unit), dtype=np.float64)
    return np.asarray(axis / float(np.linalg.norm(axis)), dtype=np.float64)


def turn_axis_for(
    mesh: CanonicalMesh3D,
    tractions: Sequence[TractionBC3D],
    areas_mm2: Mapping[str, float],
) -> FloatArray:
    """The axis to turn the loads about for a check of their direction.

    Around the hole where a pin loads one, as a pin cannot push far along its hole.
    Otherwise square to the load (see :func:`shift_axis_for`).
    """
    around = pin_axis(mesh, tractions)
    return shift_axis_for(tractions, areas_mm2) if around is None else around


def rotate_tractions(
    tractions: Sequence[TractionBC3D], axis: FloatArray, angle_deg: float
) -> tuple[TractionBC3D, ...]:
    """Every traction vector turned by ``angle_deg`` about the unit ``axis`` (Rodrigues)."""
    theta = math.radians(float(angle_deg))
    c, s = math.cos(theta), math.sin(theta)
    a = np.asarray(axis, dtype=np.float64)
    out: list[TractionBC3D] = []
    for bc in tractions:
        v = np.asarray(bc.traction_mpa, dtype=np.float64)
        r = v * c + np.cross(a, v) * s + a * float(np.dot(a, v)) * (1.0 - c)
        out.append(replace(bc, traction_mpa=(float(r[0]), float(r[1]), float(r[2]))))
    return tuple(out)


# ---------------------------------------------------------------------------
# Verdict
# ---------------------------------------------------------------------------


def classify_verdict(
    *,
    requirement: PartRequirement,
    nominal_sf: float | None,
    held_out: Sequence[tuple[str, float | None, bool]],
    refused: bool,
    peak: PeakStudy | None = None,
    corners: Sequence[CornerNeed] = (),
) -> tuple[Verdict, tuple[str, ...]]:
    """Decide PASS, NEAR_MISS, UNPROVEN, FAIL or REFUSED, with the reasons in plain words.

    ``held_out`` lists ``(name, safety_factor, converged)`` for the held-out solves.
    A held-out solve counts as passed when it converged and its safety factor is at
    least ``held_out_margin`` times the target. ``peak`` says whether the stress behind
    the safety factor holds on finer meshes, and ``corners`` which radius the sharp inner
    corners need. A part that passes but for these is UNPROVEN: it may carry the load, and
    the model cannot tell. So is one whose peak could not be followed onto a single finer
    mesh, unless the caller did not want that.
    """
    verdict, reasons = _verdict_of_numbers(requirement, nominal_sf, held_out, refused)
    weak = [c for c in corners if c.radius_mm > requirement.corner_radius_mm]
    if verdict == "REFUSED" or peak is None or nominal_sf is None:
        return verdict, reasons
    missed = peak.status == "NOT_CHECKED" and not peak.not_wanted
    if verdict != "PASS":
        if verdict == "NEAR_MISS" and missed:
            reasons = (
                *reasons,
                "the peak stress could not be followed onto finer meshes, where it may be "
                f"higher ({peak.stopped})",
            )
        return verdict, (*reasons, *(_corner_text(c, requirement) for c in weak))
    if weak:
        return "UNPROVEN", (
            *(_corner_text(c, requirement) for c in weak),
            f"away from {'these corners' if len(weak) > 1 else 'this corner'}, the "
            f"{reasons[0]}",
        )
    if missed:
        return "UNPROVEN", (
            reasons[0],
            "but the peak stress behind it is that of one mesh. It could not be followed "
            f"onto finer ones, where it may be higher: {peak.stopped}",
        )
    if peak.status == "NOT_CHECKED":
        return verdict, (
            *reasons,
            "the peak stress was not followed onto finer meshes, so the margin holds for "
            f"this mesh only ({peak.stopped})",
        )
    if corners:
        most = max(corners, key=lambda c: c.radius_mm)
        reasons = (
            *reasons,
            f"the sharp inner corners carry the load with a radius of {_mm(most.radius_mm)} "
            f"or more, and {requirement.corner_radius_mm:g} mm is assumed",
        )
    rise = peak.may_still_rise_by
    lowest = nominal_sf / (1.0 + rise)
    enough = lowest >= requirement.safety_factor_target
    last = peak.on_meshes[-1].stress_mpa if peak.on_meshes else math.nan
    if peak.status == "HOLDS":
        text = (
            f"the peak stress of {last:.4g} MPa holds: it changed by "
            f"{100.0 * abs(peak.change or 0.0):.1f}% on the last finer mesh"
        )
        if enough:
            return verdict, (*reasons, text)
        return "NEAR_MISS", (
            reasons[0],
            f"{text}, and with as much again the safety factor is {lowest:.2f}",
        )
    if enough and len(peak.on_meshes) > 2:
        return verdict, (
            *reasons,
            f"the peak stress still rises ({peak.stopped}); with what it may still gain, "
            f"the safety factor is {lowest:.2f}",
        )
    return "UNPROVEN", (
        reasons[0],
        "but the peak stress behind it does not hold yet: "
        + " to ".join(f"{m.stress_mpa:.4g}" for m in peak.on_meshes)
        + f" MPa on finer meshes, and the study ended there because {peak.stopped}",
    )


@dataclass(frozen=True, slots=True)
class CornerNeed:
    """An inner corner that is drawn without a radius, and the one it needs."""

    faces: tuple[str, str]
    angle_deg: float
    xyz_mm: tuple[float, float, float]
    #: Highest stress there under each load, on elements of this size.
    element_size_mm: float
    stress_mpa: Mapping[str, float]
    #: The radius with which it keeps the margin of the requirement under every load.
    radius_mm: float

    def document(self) -> dict[str, Any]:
        return {
            "faces": list(self.faces),
            "angle_deg": round(self.angle_deg, 1),
            "xyz_mm": list(self.xyz_mm),
            "element_size_mm": self.element_size_mm,
            "stress_mpa": dict(self.stress_mpa),
            "radius_mm": self.radius_mm,
        }


def _mm(radius: float) -> str:
    """A radius rounded up to two digits, and none smaller than a hundredth."""
    if radius <= 0.01:
        return "0.01 mm"
    step = 10.0 ** (math.floor(math.log10(radius)) - 1)
    return f"{math.ceil(radius / step - 1e-9) * step:.3g} mm"


def _corner_text(corner: CornerNeed, requirement: PartRequirement) -> str:
    a, b = corner.faces
    return (
        f"the inner corner of {corner.angle_deg:.0f} degrees between {a} and {b} is drawn "
        f"without a radius. It needs about {_mm(corner.radius_mm)} to carry the load, and "
        f"{requirement.corner_radius_mm:g} mm is assumed. Draw the radius of the real part "
        "and check again, or state the smallest one it has (corner_radius_mm)"
    )


def corner_needs(
    corners: Mapping[str, Sequence[SharpCorner]], requirement: PartRequirement
) -> tuple[CornerNeed, ...]:
    """The radius that each sharp inner corner needs, the largest first.

    ``corners`` has those of each solved load, by its name.
    """

    target = requirement.safety_factor_target
    out: list[CornerNeed] = []
    for first in corners.get("nominal", ()):
        stress: dict[str, float] = {}
        radius = 0.0
        for load, all_of_them in corners.items():
            one = next((c for c in all_of_them if c.faces == first.faces), None)
            if one is None:
                continue
            margin = 1.0 if load == "nominal" else requirement.held_out_margin
            radius = max(
                radius,
                radius_needed_mm(
                    angle_deg=one.angle_deg,
                    stress_mpa=one.stress_mpa,
                    element_size_mm=one.element_size_mm,
                    allowed_mpa=requirement.limit_mpa / (margin * target),
                ),
            )
            # Its highest stress may lie at another place, with elements of another size.
            stress[load] = one.stress_mpa * (
                one.element_size_mm / first.element_size_mm
            ) ** corner_exponent(one.angle_deg)
        out.append(
            CornerNeed(
                faces=first.faces,
                angle_deg=first.angle_deg,
                xyz_mm=first.xyz_mm,
                element_size_mm=first.element_size_mm,
                stress_mpa=stress,
                radius_mm=radius,
            )
        )
    return tuple(sorted(out, key=lambda c: -c.radius_mm))


def _verdict_of_numbers(
    requirement: PartRequirement,
    nominal_sf: float | None,
    held_out: Sequence[tuple[str, float | None, bool]],
    refused: bool,
) -> tuple[Verdict, tuple[str, ...]]:
    target = float(requirement.safety_factor_target)
    if refused or nominal_sf is None or not math.isfinite(nominal_sf):
        return "REFUSED", ("a Tier 0 check failed, so no safety factor is claimed",)
    reasons: list[str] = []
    if nominal_sf >= target:
        failed: list[str] = []
        for name, sf, converged in held_out:
            need = requirement.held_out_margin * target
            if not converged or sf is None or not math.isfinite(sf):
                failed.append(f"{name}: the solve did not converge")
            elif sf < need:
                failed.append(f"{name}: safety factor {sf:.2f} is below {need:.2f}")
        if failed:
            reasons.append(
                f"nominal safety factor {nominal_sf:.2f} meets the target {target:.2f}, "
                "but a held-out load does not"
            )
            reasons.extend(failed)
            return "NEAR_MISS", tuple(reasons)
        reasons.append(
            f"nominal safety factor {nominal_sf:.2f} meets the target {target:.2f}"
        )
        if held_out:
            reasons.append("both held-out loads keep the margin")
        else:
            reasons.append(
                "the held-out loads were not run, so the margin to a changed load is unchecked"
            )
        return "PASS", tuple(reasons)
    floor = requirement.near_miss_floor * target
    if nominal_sf >= floor:
        return "NEAR_MISS", (
            f"nominal safety factor {nominal_sf:.2f} is below the target {target:.2f} "
            f"but within {100.0 * (1.0 - requirement.near_miss_floor):.0f}% of it",
        )
    return "FAIL", (
        f"nominal safety factor {nominal_sf:.2f} is below {floor:.2f}, "
        f"{100.0 * (1.0 - requirement.near_miss_floor):.0f}% under the target {target:.2f}",
    )


# ---------------------------------------------------------------------------
# The check
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class PartCheckReport:
    """Everything a check produced, including the solved fields of the nominal load."""

    verdict: Verdict
    document: dict[str, Any]
    nominal_result: FemResult3D | None
    receipt_sha256: str
    fem_solves_executed: int

    @property
    def passport_sha256(self) -> str:
        return str(self.document.get("passport_sha256", ""))


def _solve(
    backend: Solver3D,
    *,
    request_id: str,
    mesh: CanonicalMesh3D,
    material: MaterialSpec,
    dirichlet_bcs: Sequence[DirichletBC3D],
    traction_bcs: Sequence[TractionBC3D],
    load_steps: int,
    e_mpa: float,
    initial: FloatArray | None = None,
) -> FemResult3D:
    req = FemRequest3D(
        request_id=request_id,
        mesh=mesh,
        material=material,
        dirichlet_bcs=tuple(dirichlet_bcs),
        traction_bcs=tuple(traction_bcs),
        load_steps=load_steps,
        solver_tolerance=max(1.0e-9, 1.0e-12 * max(e_mpa, 1.0)),
    )
    if initial is not None:
        return backend.solve(req, initial_displacement=initial)
    return backend.solve(req)


def _outcome(
    name: str,
    res: FemResult3D,
    *,
    requirement: PartRequirement,
    stress_basis: StressBasis,
    load_factor: float = 1.0,
    shift_deg: float = 0.0,
    shift_axis: FloatArray | None = None,
    counted: CountedPeak | None = None,
    pin: PinLife | None = None,
) -> ScenarioOutcome:
    """``counted``: the peak without the places that are set aside, on a finer mesh.

    ``pin``: the crack at a hole that a pin rubs. It can only lower the safety factor.
    """
    nodal = float(res.peak_von_mises_mpa)
    gauss = (
        None
        if res.quadrature_peak_von_mises_mpa is None
        else float(res.quadrature_peak_von_mises_mpa)
    )
    if counted is not None and res.converged:
        nodal, gauss = counted.nodal_mpa, counted.quadrature_mpa
    if stress_basis == "conservative" and gauss is not None and math.isfinite(gauss):
        used = max(nodal, gauss) if math.isfinite(nodal) else gauss
    else:
        used = nodal
    known = res.converged and math.isfinite(used)
    sf = requirement.limit_mpa / max(used, 1.0e-12) if known else 0.0
    cycles = requirement.cycles
    count = None if cycles is None or not known else cycles.until_a_crack(used)
    pin_hole: dict[str, Any] | None = None
    if pin is not None and cycles is not None and count is not None:
        grown = pin.cycles()
        factor = pin.factor_for(cycles.planned)
        # The curve of smooth bars gives a rubbed hole far too long a life, and far too
        # short a one where it yields. Where the peak is there, the crack says how long.
        there = pin.on_pin_mpa >= _AT_THE_PIN * nodal and math.isfinite(grown)
        sets_the_count = there or grown < count
        count = grown if sets_the_count else count
        sf = min(sf, factor)
        pin_hole = {
            **pin.document(),
            "sets_the_count": sets_the_count,
            "load_factor_for_planned": factor,
        }
    axis_t = (
        None
        if shift_axis is None
        else (float(shift_axis[0]), float(shift_axis[1]), float(shift_axis[2]))
    )
    return ScenarioOutcome(
        name=name,
        load_factor=load_factor,
        shift_deg=shift_deg,
        shift_axis=axis_t,
        converged=bool(res.converged),
        reason=str(res.reason),
        peak_von_mises_mpa=nodal,
        quadrature_peak_von_mises_mpa=gauss,
        stress_for_sf_mpa=float(used),
        safety_factor=sf,
        min_det_f=float(res.min_det_f),
        max_displacement_mm=float(res.max_displacement_mm),
        total_strain_energy_mj=float(res.total_strain_energy_n_mm),
        result_hash=res.result_hash,
        newton_iterations=int(res.total_newton_iterations),
        start=res.start,
        cycles_until_crack=count,
        pin_hole=pin_hole,
    )


def _cycles_text(requirement: PartRequirement, nominal: ScenarioOutcome) -> str | None:
    """What the load cycles do to the limit, and how many the part takes."""
    cycles, count = requirement.cycles, nominal.cycles_until_crack
    if cycles is None or count is None:
        return None
    wanted = in_cycles(cycles.planned)
    once = requirement.allowable_von_mises_mpa
    limit = (
        f"the limit is the {requirement.limit_mpa:.3g} MPa that the material takes for "
        f"{wanted} load cycles, where it takes {once:.3g} MPa once"
        if requirement.limit_mpa < once
        else f"{wanted} load cycles do not lower the limit of {once:.3g} MPa"
    )
    pin = nominal.pin_hole
    by_growth = ""
    if pin is not None:
        grown = pin["cycles_lower_bound"]
        by_growth = (
            f"the pin rubs {pin['face_tag']}, where a crack starts early, so the load cycles "
            "there are counted by how a crack of 0.127 mm grows and not by the S-N curve: "
            + (
                "it does not grow at this load"
                if grown is None
                else f"at least {in_cycles(grown)} load cycles. This is a lower bound, not "
                "the life to expect: on test lugs of aluminium it came out 8 to 14 times "
                "short"
            )
            + f". Up to {pin['load_factor_for_planned']:.2g} times the load it lasts "
            f"the {wanted} planned cycles"
        )
        if pin["sets_the_count"]:
            return by_growth
        by_growth = f". Besides, {by_growth}"
    if math.isinf(count):
        return f"{limit}; at the peak stress no crack starts at all{by_growth}"
    return (
        f"{limit}; at the peak stress a crack starts {after_cycles(count)}{by_growth}"
    )


def _clamp_error_mm(
    mesh: CanonicalMesh3D,
    res: FemResult3D,
    dirichlet_bcs: Sequence[DirichletBC3D],
) -> float:
    """Largest departure of a prescribed node from its prescribed displacement."""
    tris = np.asarray(mesh.surface_triangles, dtype=np.int64)
    worst = 0.0
    u = np.asarray(res.nodal_displacement, dtype=np.float64)
    axis_index = {"x": 0, "y": 1, "z": 2}
    for bc in dirichlet_bcs:
        for tag in bc.face_tags:
            ids = mesh.semantic_face_tags.get(tag, ())
            if not ids:
                continue
            nodes = np.unique(tris[np.asarray(ids, dtype=np.int64)].reshape(-1))
            for comp, val in zip(bc.components, bc.values_mm, strict=True):
                diff = np.abs(u[nodes, axis_index[comp]] - float(val))
                worst = max(worst, float(np.max(diff)))
    return worst


def _same_forces(
    tractions: Sequence[TractionBC3D],
    areas_mm2: Mapping[str, float],
    mesh: CanonicalMesh3D,
) -> tuple[TractionBC3D, ...]:
    """The tractions on another mesh of the part that give each load the same force.

    A round face has a little more area on a finer mesh.
    """
    there = face_areas_mm2(mesh)
    out: list[TractionBC3D] = []
    for bc in tractions:
        was = sum(float(areas_mm2.get(tag, 0.0)) for tag in bc.face_tags)
        now = sum(float(there.get(tag, 0.0)) for tag in bc.face_tags)
        out.extend(scale_tractions((bc,), was / now if now > 0.0 else 1.0))
    return tuple(out)


def _face_at(mesh: CanonicalMesh3D, xyz: Sequence[float]) -> str:
    """The face of the part that is nearest to a place."""
    nodes = np.asarray(mesh.nodes, dtype=np.float64)
    facets = np.asarray(mesh.surface_triangles, dtype=np.int64)
    middle = nodes[facets].mean(axis=1)
    nearest = int(np.argmin(np.linalg.norm(middle - np.asarray(xyz), axis=1)))
    return next(
        (tag for tag, ids in mesh.semantic_face_tags.items() if nearest in ids),
        "interior",
    )


def _peak_warnings(
    peak: PeakStudy, hotspot: Mapping[str, Any], pinned: frozenset[str]
) -> list[str]:
    """What the reader has to know about the stress behind the safety factor.

    ``pinned``: the faces that a pin loads. Its pressure ends in nothing, so it makes no
    stress at its edge that would depend on the mesh.
    """
    out: list[str] = []
    if peak.status == "NOT_CHECKED":
        for role, why in (
            (
                "clamped",
                "A rigid clamp makes stress at its edge grow as the mesh is refined, so "
                "this number belongs to this mesh.",
            ),
            (
                "loaded",
                "A uniform traction over a face makes stress at its edge depend on the "
                "mesh.",
            ),
        ):
            if hotspot[f"on_{role}_face"] and not (
                role == "loaded" and hotspot["face_tag"] in pinned
            ):
                out.append(
                    f"The peak stress sits on the {role} face '{hotspot['face_tag']}'. "
                    f"{why} Check it with the peak followed onto finer meshes."
                )
                break
    for aside in peak.set_aside:
        if aside.kind == "sharp_corner":
            continue  # see sharp_corners, and the reasons of the verdict
        what = "support" if aside.kind == "support_edge" else "load"
        out.append(
            f"Stress within {aside.within_mm:.2g} mm of the edge of the {what} "
            f"({', '.join(aside.faces)}) is not counted. There the stress of the model has "
            f"no highest value, because an ideal {what} ends at once. Look at that edge "
            "yourself when the part may break there."
        )
    return out


def run_part_check(
    mesh: CanonicalMesh3D,
    *,
    dirichlet_bcs: Sequence[DirichletBC3D],
    traction_bcs: Sequence[TractionBC3D],
    youngs_modulus_mpa: float,
    poisson_ratio: float,
    requirement: PartRequirement,
    density_g_per_cm3: float = 7.85,
    held_out: bool = True,
    sensitivities: SensitivityMode = "auto",
    max_sensitivity_faces: int = 4,
    load_steps: int = 2,
    stress_basis: StressBasis = "conservative",
    risk_tier: str = "MEDIUM",
    artifact_name: str = "3d-part",
    provenance: Mapping[str, str] | None = None,
    charge: Callable[[int], None] | None = None,
    backend: Solver3D | None = None,
    peak_check: PeakCheckMode = "auto",
    energy_bound: bool = True,
    finer: FinerMesh | None = None,
    max_nodes: int = 50_000,
    deadline: float | None = None,
    clock: Callable[[], float] = time.monotonic,
) -> PartCheckReport:
    """Run the full check on one meshed part and return a hashed, receipt-bound report.

    ``charge(n)`` is called before ``n`` further exact solves are spent. For the
    nominal and held-out solves a refusal from it stops the check. For the finer meshes
    and the optional sensitivities it only ends or skips them, and the report says so.

    ``energy_bound``: whether to certify the energy of the nominal solve (Tier 1.25), which
    takes longer than the solves on a large mesh. Without it the claim is that of a solve.

    ``peak_check``: ``auto`` follows the peak stress onto finer meshes, ``never`` keeps to
    the mesh of the part. ``finer``, ``max_nodes``, ``deadline`` and ``clock`` are
    those of :func:`piginot.certify.peak_stress_3d.follow_peak`.
    """
    from piginot.certify.hypercircle_3d_bridge import certify_3d_elasticity_cre
    from piginot.certify.passport import (
        ContextOfUseSpec,
        CredibilityPassport,
        DecisionConsequence,
        ModelInfluence,
    )
    from piginot.certify.peak_stress_3d import follow_peak, not_checked
    from piginot.certify.receipt import VerificationTier
    from piginot.harness.circuit_breaker import audit_mesh_3d_pathology
    from piginot.harness.contracts import HarnessBudget
    from piginot.mcp.brep_sensitivity import (
        _face_normals_and_nodes,
        _locate_hotspot_face,
        _mesh_volume_mm3,
        compute_3d_face_sensitivities,
    )
    from piginot.validation.contracts import ExperimentalValidationTier

    if not dirichlet_bcs:
        raise ValueError("the part has no clamped face")
    if not traction_bcs or not any(
        any(abs(float(v)) > 0.0 for v in bc.traction_mpa) for bc in traction_bcs
    ):
        raise ValueError("the part has no non-zero load")
    cycles = requirement.cycles
    pinned = frozenset(t for bc in traction_bcs if bc.pin for t in bc.face_tags)
    family = None if cycles is None else cycles.curve.family
    if pinned and cycles is not None and family not in CRACK_GROWTH_THRESHOLDS:
        raise ValueError(
            "the load cycles of a hole that a pin rubs are counted by crack growth, which "
            "needs alloy_family: steel, aluminium or titanium"
        )
    # A load that turns around pushes the pin back against the other side of its hole.
    turns = bool(pinned) and cycles is not None and cycles.load_ratio < 0.0
    spend = charge if charge is not None else (lambda _n: None)
    be = backend if backend is not None else TorchFemBackend3D()
    material = neo_hookean_material_spec(youngs_modulus_mpa, poisson_ratio)
    areas = face_areas_mm2(mesh)
    solves = 0

    # ---- Tier 0, before any solve -------------------------------------------
    default = HarnessBudget()
    # A session that allows larger meshes allows them here as well.
    allowed = replace(default, max_dofs=max(default.max_dofs, 3 * max_nodes))
    audit = audit_mesh_3d_pathology(
        mesh.nodes, mesh.cells, budget=allowed, raise_on_failure=False
    )
    locking_ok = True
    locking_reason = "no locking risk"
    if mesh.cell_type is CellType3D.TET4 and float(poisson_ratio) >= 0.45:
        locking_ok = False
        locking_reason = "TET4 locks at nu >= 0.45; use TET10"
    tier0: dict[str, Any] = {
        "mesh_health": audit.document(),
        "incompressibility_locking": {"ok": locking_ok, "reason": locking_reason},
    }
    refused_reasons: list[str] = []
    if not audit.passed:
        refused_reasons.append(f"mesh refused before any solve: {audit.reason}")
    if not locking_ok:
        refused_reasons.append(locking_reason)

    outcomes: list[ScenarioOutcome] = []
    nom_out: ScenarioOutcome | None = None
    nominal: FemResult3D | None = None
    cre_doc: dict[str, Any] | None = None
    cre_passed = False
    cre_evidence: Any = None
    cre_admissibility: dict[str, Any] | None = None
    cre_dual: dict[str, Any] | None = None
    hotspot: dict[str, Any] | None = None
    sens_doc: dict[str, Any] | None = None
    warnings: list[str] = []
    n_held = 2 if held_out else 0
    peak = not_checked("the check was refused before")
    corners: tuple[CornerNeed, ...] = ()
    cre_energy: float | None = None

    face_map = _face_normals_and_nodes(mesh)
    volume_mm3 = _mesh_volume_mm3(mesh)
    mass_g = volume_mm3 * density_g_per_cm3 * 1.0e-3

    if not refused_reasons:
        spend(1 + n_held)
        nominal = _solve(
            be,
            request_id="part-check-nominal",
            mesh=mesh,
            material=material,
            dirichlet_bcs=dirichlet_bcs,
            traction_bcs=traction_bcs,
            load_steps=load_steps,
            e_mpa=float(youngs_modulus_mpa),
        )
        solves += 1
        nom_out = _outcome(
            "nominal", nominal, requirement=requirement, stress_basis=stress_basis
        )
        clamp_err = _clamp_error_mm(mesh, nominal, dirichlet_bcs)
        tier0["converged"] = {"ok": bool(nominal.converged), "reason": nominal.reason}
        tier0["positive_jacobian"] = {
            "ok": bool(nominal.min_det_f > 0.0),
            "min_det_f": _finite(nominal.min_det_f),
        }
        tier0["clamp_compliance"] = {
            "ok": bool(clamp_err <= 1.0e-9 + 1.0e-9 * nom_out.max_displacement_mm),
            "max_error_mm": _finite(clamp_err),
        }
        if not nominal.converged:
            refused_reasons.append(
                f"the nominal solve did not converge: {nominal.reason}"
            )
        if not nominal.min_det_f > 0.0:
            refused_reasons.append(
                "an element inverted (det F <= 0) in the nominal solve"
            )
        if not tier0["clamp_compliance"]["ok"]:
            refused_reasons.append("a clamped face moved: the support is not exact")

    if nominal is not None and not refused_reasons:
        # ---- Tier 1.25 on the nominal field ---------------------------------
        cre = None
        if energy_bound:
            cre = certify_3d_elasticity_cre(
                mesh,
                nominal.nodal_displacement,
                youngs_modulus_mpa=float(youngs_modulus_mpa),
                poisson_ratio=float(poisson_ratio),
                traction_bcs=traction_bcs,
                dirichlet_bcs=dirichlet_bcs,
                qoi_name="total_strain_energy",
                qoi_unit="mJ",
            )
            cre_passed = bool(cre.bound.passed_tolerance)
            cre_doc = cre.bound.document()
            cre_evidence = cre.to_cre_evidence()
            cre_admissibility = cre.static_admissibility.document()
            cre_dual = cre.dual_stress_document()

        # ---- the peak stress on finer meshes ---------------------------------
        def solve_on(other: CanonicalMesh3D, start: FloatArray) -> FemResult3D:
            spend(1)
            return _solve(
                be,
                request_id="part-check-finer-mesh",
                mesh=other,
                material=material,
                dirichlet_bcs=dirichlet_bcs,
                traction_bcs=_same_forces(traction_bcs, areas, other),
                load_steps=1,
                e_mpa=float(youngs_modulus_mpa),
                initial=start,
            )

        def unhealthy(other: CanonicalMesh3D) -> str | None:
            found = audit_mesh_3d_pathology(
                other.nodes, other.cells, budget=allowed, raise_on_failure=False
            )
            return None if found.passed else str(found.reason)

        loaded_tags = {t for bc in traction_bcs for t in bc.face_tags}
        if peak_check == "never":
            peak = not_checked("the call asked for that", not_wanted=True)
        else:
            peak = follow_peak(
                mesh,
                nominal,
                dirichlet_bcs=dirichlet_bcs,
                loaded_faces=sorted(loaded_tags),
                solve=solve_on,
                finer=finer,
                nodal_only=stress_basis == "nodal_peak",
                max_nodes=max_nodes,
                refuse=unhealthy,
                deadline=deadline,
                # A pin that is pushed back takes one more solve for every load.
                solves_after=2 * n_held + 1 if turns else n_held,
                clock=clock,
            )
            solves += peak.solves
        if peak.solves == 0 and peak.status != "NOT_CHECKED":
            peak = not_checked(peak.stopped or "no finer mesh was solved")
        checked = peak.finest_mesh or mesh
        solution = peak.finest_result or nominal
        loads = _same_forces(traction_bcs, areas, checked)
        counted = None if peak.finest is None else peak.peak_of(solution)

        def pin_of(
            res: FemResult3D, under: tuple[TractionBC3D, ...], name: str
        ) -> PinLife | None:
            """The crack at a hole that a pin rubs, under one of the loads."""
            nonlocal solves
            if not pinned or cycles is None or family is None or not res.converged:
                return None
            from piginot.stateful.pin_life_3d import pin_hole_life

            def life(
                solved: FemResult3D, loads_of: tuple[TractionBC3D, ...], ratio: float
            ) -> PinLife | None:
                return pin_hole_life(
                    checked,
                    solved.nodal_displacement,
                    solved.nodal_von_mises_mpa,
                    loads_of,
                    youngs_modulus_mpa=float(youngs_modulus_mpa),
                    poisson_ratio=float(poisson_ratio),
                    family=family,
                    load_ratio=ratio,
                )

            found = life(res, under, cycles.load_ratio)
            if not turns:
                return found
            back = scale_tractions(under, cycles.load_ratio)
            left_out = (
                f"In the {name} load, the side of the hole that the pin is pushed back "
                "against was not counted: "
            )
            try:  # only the side that the pin presses on may be selected
                pin_loads(checked, back)
            except ValueError as exc:
                warnings.append(f"{left_out}{exc}")
                return found
            spend(1)
            pushed_back = _solve(
                be,
                request_id=f"part-check-{name}-pushed-back",
                mesh=checked,
                material=material,
                dirichlet_bcs=dirichlet_bcs,
                traction_bcs=back,
                load_steps=load_steps,
                e_mpa=float(youngs_modulus_mpa),
                initial=cycles.load_ratio * res.nodal_displacement,
            )
            solves += 1
            if not pushed_back.converged:
                warnings.append(f"{left_out}its solve did not converge.")
                return found
            # All of this way of the cycle pulls, from nothing.
            other = life(pushed_back, back, 0.0)
            lives = [p for p in (found, other) if p is not None]
            if not lives:
                return None
            shortest = min(lives, key=lambda p: p.cycles())
            return replace(shortest, on_pin_mpa=max(p.on_pin_mpa for p in lives))

        nom_out = _outcome(
            "nominal",
            solution,
            requirement=requirement,
            stress_basis=stress_basis,
            counted=counted,
            pin=pin_of(solution, loads, "nominal"),
        )
        cre_energy = float(nominal.total_strain_energy_n_mm)

        hot_tag, hot_node, hot_xyz = _locate_hotspot_face(
            mesh, nominal.nodal_von_mises_mpa, face_map
        )
        if peak.on_meshes:
            hot_xyz = peak.on_meshes[-1].xyz_mm
            hot_tag = _face_at(checked, hot_xyz)
            hot_node = int(
                np.argmin(np.linalg.norm(np.asarray(mesh.nodes) - hot_xyz, axis=1))
            )
        clamped_tags = {t for bc in dirichlet_bcs for t in bc.face_tags}
        hotspot = {
            "face_tag": hot_tag,
            "node_index": int(hot_node),
            "xyz_mm": [float(v) for v in hot_xyz],
            "on_clamped_face": hot_tag in clamped_tags,
            "on_loaded_face": hot_tag in loaded_tags,
        }
        warnings.extend(_peak_warnings(peak, hotspot, pinned))
        if cre is None:
            pass
        elif not cre_passed and cre.dual_stress_method == "recovered":
            why = cre.dual_stress_note or "no balanced stress was built"
            warnings.append(
                "The Tier 1.25 energy interval is an estimate, not a bound: a stress "
                f"in exact balance with the loads could not be built here ({why}), so "
                "its upper side uses a recovered stress whose traction on the faces is "
                "off by up to "
                f"{100.0 * cre.static_admissibility.relative_neumann_violation:.0f}% "
                "of the peak stress. The claim stays at discrete FEM verification."
            )
        elif not cre_passed and not cre.bound.admissibility.passed:
            warnings.append(
                "The Tier 1.25 energy interval is an estimate, not a bound: the stress "
                "behind its upper side failed the balance check, so the claim stays at "
                "discrete FEM verification."
            )
        elif not cre_passed:
            warnings.append(
                "The Tier 1.25 certificate did not reach its tolerance on this mesh, so "
                "the claim stays at discrete FEM verification."
            )

        # ---- held-out loads --------------------------------------------------
        def peak_under(res: FemResult3D, when: str) -> CountedPeak | None:
            if peak.finest is None or not res.converged:
                return None
            found = peak.peak_of(res)
            if found.quadrature_xyz_mm and not peak.followed(found.quadrature_xyz_mm):
                x, y, z = found.quadrature_xyz_mm
                warnings.append(
                    f"The peak stress {when} is at another place, ({x:.4g}, {y:.4g}, "
                    f"{z:.4g}) mm, where the mesh was not made finer. It may be higher there."
                )
            return found

        at_corners = {"nominal": peak.corners(solution)}
        if held_out:
            over = scale_tractions(loads, requirement.overload_factor)
            res_o = _solve(
                be,
                request_id="part-check-overload",
                mesh=checked,
                material=material,
                dirichlet_bcs=dirichlet_bcs,
                traction_bcs=over,
                load_steps=load_steps,
                e_mpa=float(youngs_modulus_mpa),
                initial=requirement.overload_factor * solution.nodal_displacement,
            )
            solves += 1
            counted_o = peak_under(res_o, "with the load turned up")
            if res_o.converged:
                at_corners["overload"] = peak.corners(res_o)
            outcomes.append(
                _outcome(
                    "overload",
                    res_o,
                    requirement=requirement,
                    stress_basis=stress_basis,
                    load_factor=requirement.overload_factor,
                    counted=counted_o,
                    pin=pin_of(res_o, over, "overload"),
                )
            )
            axis = turn_axis_for(checked, traction_bcs, areas)
            shifted = rotate_tractions(loads, axis, requirement.direction_shift_deg)
            res_s = _solve(
                be,
                request_id="part-check-direction-shift",
                mesh=checked,
                material=material,
                dirichlet_bcs=dirichlet_bcs,
                traction_bcs=shifted,
                load_steps=load_steps,
                e_mpa=float(youngs_modulus_mpa),
                initial=solution.nodal_displacement,
            )
            solves += 1
            counted_s = peak_under(res_s, "with the load turned")
            if res_s.converged:
                at_corners["direction_shift"] = peak.corners(res_s)
            outcomes.append(
                _outcome(
                    "direction_shift",
                    res_s,
                    requirement=requirement,
                    stress_basis=stress_basis,
                    shift_deg=requirement.direction_shift_deg,
                    shift_axis=axis,
                    counted=counted_s,
                    pin=pin_of(res_s, shifted, "direction_shift"),
                )
            )

        corners = corner_needs(at_corners, requirement)

    if nom_out is not None:
        outcomes.insert(0, nom_out)
    nominal_sf = next((o.safety_factor for o in outcomes if o.name == "nominal"), None)
    verdict, reasons = classify_verdict(
        requirement=requirement,
        nominal_sf=nominal_sf,
        held_out=[
            (o.name, o.safety_factor, o.converged)
            for o in outcomes
            if o.name != "nominal"
        ],
        refused=bool(refused_reasons),
        peak=peak,
        corners=corners,
    )
    if refused_reasons:
        reasons = tuple(refused_reasons)
    elif nom_out is not None and (said := _cycles_text(requirement, nom_out)):
        reasons = (*reasons, said)
    if not refused_reasons and cycles is not None and cycles.curve.estimated:
        # The limit and the count both rest on the curve, so this is said with either.
        from piginot.robotics.part_life_used import estimated_curve_warning

        warnings.append(estimated_curve_warning(cycles.curve.family))

    # ---- sensitivities: only when asked for, or when the part does not pass ---
    want_sens = sensitivities == "always" or (
        sensitivities == "auto" and verdict in ("NEAR_MISS", "FAIL")
    )
    if want_sens and nominal is not None and hotspot is not None:
        clamped_tags = {t for bc in dirichlet_bcs for t in bc.face_tags}
        loaded_tags = {t for bc in traction_bcs for t in bc.face_tags}
        hot = np.asarray(hotspot["xyz_mm"], dtype=np.float64)
        nodes_arr = np.asarray(mesh.nodes, dtype=np.float64)
        ranked: list[tuple[float, str]] = []
        for tag, (_, f_nodes, _area) in face_map.items():
            if tag in clamped_tags or tag in loaded_tags:
                continue
            dist = float(np.min(np.linalg.norm(nodes_arr[f_nodes] - hot, axis=1)))
            ranked.append((dist, tag))
        ranked.sort()
        cand = [t for _, t in ranked[: max(0, int(max_sensitivity_faces))]]
        if cand:
            try:
                spend(len(cand))
            except ValueError as exc:
                sens_doc = {"skipped": f"solve budget: {exc}"}
            else:
                report = compute_3d_face_sensitivities(
                    mesh,
                    material=material,
                    dirichlet_bcs=dirichlet_bcs,
                    traction_bcs=traction_bcs,
                    objective="peak_von_mises",
                    density_g_per_cm3=density_g_per_cm3,
                    candidate_face_tags=cand,
                    load_steps=load_steps,
                    baseline_result=nominal,
                    counted_nodes=peak.counted_nodes(mesh) if peak.set_aside else None,
                )
                solves += report.fem_solves_executed
                sens_doc = {
                    "objective": "peak_von_mises",
                    "candidate_faces": cand,
                    "face_sensitivities": [
                        f.document() for f in report.face_sensitivities
                    ],
                    "note": (
                        "Free faces nearest the hotspot, each moved along its normal "
                        "by a small step; loaded and clamped faces are left alone."
                    ),
                }
        else:
            sens_doc = {"skipped": "no free face to move"}

    # ---- the claim -----------------------------------------------------------
    tier = (
        VerificationTier.HYPERCIRCLE_CERTIFIED
        if cre_passed
        else VerificationTier.DISCRETE_FEM_VERIFIED
    )
    influence = ModelInfluence.HIGH if risk_tier == "HIGH" else ModelInfluence.MEDIUM
    consequence = (
        DecisionConsequence.HIGH if risk_tier == "HIGH" else DecisionConsequence.MEDIUM
    )
    scope = _scope_of(requirement, pins=bool(pinned))
    passport_doc: dict[str, Any] | None = None
    passport_sha = ""
    if nominal is not None and cre_evidence is not None:
        passport = CredibilityPassport(
            passport_id=f"part-check-{mesh.mesh_id[:12]}",
            artifact_name=artifact_name,
            artifact_version="1.0.0",
            context_of_use=ContextOfUseSpec(
                intended_use="Check one 3D part against a stated brief.",
                question_of_interest=(
                    f"Does peak von Mises stay <= {requirement.limit_mpa:g} MPa "
                    f"with safety factor >= {requirement.safety_factor_target:g}, "
                    "including the held-out loads?"
                ),
                operational_envelope=(
                    f"3D solid {artifact_name}; E={youngs_modulus_mpa:g} MPa, "
                    f"nu={poisson_ratio:g}."
                ),
                model_influence=influence,
                decision_consequence=consequence,
            ),
            numerical_claim_level="NOT_VERIFIED",
            verification_tier=tier,
            experimental_validation_tier=ExperimentalValidationTier.UNVALIDATED,
            limitations=(scope, *reasons),
            provenance_digests={
                "mesh_id": mesh.mesh_id,
                "fem_result_hash": nominal.result_hash,
                **{str(k): str(v) for k, v in (provenance or {}).items()},
            },
            deterministic_cre=cre_evidence,
        )
        passport_doc = passport.document()
        passport_sha = passport.passport_sha256

    document: dict[str, Any] = {
        "schema": PART_CHECK_SCHEMA,
        "verdict": verdict,
        "reasons": list(reasons),
        "warnings": warnings,
        "requirement": requirement.document(),
        "material": {
            "youngs_modulus_mpa": float(youngs_modulus_mpa),
            "poisson_ratio": float(poisson_ratio),
            "density_g_per_cm3": float(density_g_per_cm3),
            "model": material.model,
            "stress_basis": stress_basis,
        },
        "part": {
            "mesh_id": mesh.mesh_id,
            "cell_type": mesh.cell_type.value,
            "n_nodes": len(mesh.nodes),
            "n_cells": len(mesh.cells),
            "dof_count": 3 * len(mesh.nodes),
            "volume_mm3": float(volume_mm3),
            "mass_g": float(mass_g),
            "clamped_faces": sorted({t for bc in dirichlet_bcs for t in bc.face_tags}),
            "loaded_faces": sorted({t for bc in traction_bcs for t in bc.face_tags}),
            "net_force_n": [float(v) for v in net_force_n(traction_bcs, areas)],
        },
        "tier0": tier0,
        "tier1_25": None
        if cre_doc is None
        else {
            "passed_tolerance": cre_passed,
            # Of the solve on the part's own mesh, which the interval belongs to.
            "solved_energy_mj": cre_energy,
            "bound": cre_doc,
            "static_admissibility": cre_admissibility,
            "dual_stress": cre_dual,
        },
        "scenarios": [o.document() for o in outcomes],
        "peak_stress": peak.document(),
        # The ones that need the largest radius first.
        "sharp_corners": [c.document() for c in corners[:MOST_CORNERS_LISTED]],
        "hotspot": hotspot,
        "sensitivities": sens_doc,
        "claim": {
            "verification_tier": tier.value if hasattr(tier, "value") else str(tier),
            "experimental_validation_tier": "UNVALIDATED",
            "scope": scope,
        },
        "provenance": {str(k): str(v) for k, v in (provenance or {}).items()},
        "fem_solves_executed": solves,
        "passport_sha256": passport_sha,
        "receipt_excludes": list(RECEIPT_EXCLUDED_PATHS),
    }
    receipt = part_check_receipt(document)
    out_doc = dict(document)
    out_doc["receipt_sha256"] = receipt
    if passport_doc is not None:
        out_doc["credibility_passport"] = passport_doc
    return PartCheckReport(
        verdict=verdict,
        document=out_doc,
        nominal_result=nominal,
        receipt_sha256=receipt,
        fem_solves_executed=solves,
    )


__all__ = (
    "PART_CHECK_SCHEMA",
    "SCOPE_STATEMENT",
    "PartCheckReport",
    "RECEIPT_EXCLUDED_PATHS",
    "PartRequirement",
    "ScenarioOutcome",
    "classify_verdict",
    "face_areas_mm2",
    "face_outward_normals",
    "net_force_n",
    "neo_hookean_material_spec",
    "part_check_receipt",
    "rotate_tractions",
    "run_part_check",
    "scale_tractions",
    "shift_axis_for",
    "turn_axis_for",
)
