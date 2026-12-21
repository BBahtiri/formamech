"""Soft soles from FEM: how hard a rubber sole pad pushes back as the floor presses into it.

A humanoid's feet are rarely bare metal: a sole of rubber or foam a few millimetres thick sits
between the foot and the floor. How stiff that pad is depends strongly on its shape, not only on
its material: a thin pad of nearly incompressible rubber is held at its faces and cannot bulge, so
it is several times stiffer than ``E A / h``. :func:`sole_pad_law` measures that with the
finite-strain contact FEM of the tactile pad (``fem.solve_sdf_contact_3d``): the floor, a rigid
flat plate wider than the pad, presses the patch of sole around one contact point at four depths,
and a force law ``F = a d + b d^2`` is fitted through the results. The walk's and stand's floors and
MuJoCo then use that law at each sole point (:class:`SoleLaw`).

Only the normal direction is soft: the soles still hold the floor by Coulomb friction and no tangential
give, and the pad's own mass and rate dependence are left out (the damping is a stated ratio).
"""

from __future__ import annotations

import hashlib
import math
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Final

import numpy as np
from numpy.typing import NDArray

from piginot.contracts.canonical import canonical_json_bytes
from piginot.robotics.floating_base import ContactPoint

FloatArray = NDArray[np.float64]

SOLE_SCHEMA: Final = "formamech.sole-pad-v1"
GRAVITY_M_S2: Final = 9.80665
MM_PER_M: Final = 1000.0
DEPTH_FRACTIONS: Final = (0.02, 0.05, 0.1, 0.2)
"""Depths of the FEM cases as fractions of the pad's thickness."""
MAX_STRAIN: Final = 0.2
"""The law is measured up to this compression of the pad; past it the fit is extrapolated."""
FEM_SOLVES: Final = len(DEPTH_FRACTIONS)


@dataclass(frozen=True, slots=True)
class SolePad:
    """A sole pad bonded under each foot (mm, MPa)."""

    thickness_mm: float = 6.0
    youngs_modulus_mpa: float = 3.0
    poisson_ratio: float = 0.45
    damping_ratio: float = 0.3

    def check(self) -> None:
        if not (0.5 <= self.thickness_mm <= 50.0):
            raise ValueError("thickness_mm must be in [0.5, 50] mm")
        if not (0.05 <= self.youngs_modulus_mpa <= 2000.0):
            raise ValueError("youngs_modulus_mpa must be in [0.05, 2000] MPa")
        if not (0.0 <= self.poisson_ratio <= 0.49):
            raise ValueError("poisson_ratio must be in [0, 0.49]")
        if not (0.0 <= self.damping_ratio <= 2.0):
            raise ValueError("damping_ratio must be in [0, 2]")


@dataclass(frozen=True, slots=True)
class SoleLaw:
    """Force of the floor on one sole point against how far the floor presses into the pad."""

    linear_n_per_m: float  # a
    quadratic_n_per_m2: float  # b
    damping_n_s_per_m: float
    max_depth_m: float  # the deepest FEM case; beyond it the law is extrapolated

    def force(self, depth_m: FloatArray) -> FloatArray:
        d = np.maximum(np.asarray(depth_m, dtype=np.float64), 0.0)
        return np.asarray(
            self.linear_n_per_m * d + self.quadratic_n_per_m2 * d * d, dtype=np.float64
        )

    def stiffness(self, depth_m: FloatArray) -> FloatArray:
        d = np.maximum(np.asarray(depth_m, dtype=np.float64), 0.0)
        return np.asarray(
            self.linear_n_per_m + 2.0 * self.quadratic_n_per_m2 * d, dtype=np.float64
        )

    def depth_at(self, force_n: float) -> float:
        """How far the floor presses into the pad under ``force_n`` (m)."""
        a, b, f = self.linear_n_per_m, self.quadratic_n_per_m2, max(force_n, 0.0)
        if abs(b) < 1.0e-12 * a:
            return f / a
        return (-a + math.sqrt(a * a + 4.0 * b * f)) / (2.0 * b)


def sole_patch_m(
    points: Sequence[ContactPoint], feet: Sequence[str]
) -> tuple[float, float]:
    """The patch of sole each contact point carries (x, y in the foot frame, m).

    The sole is the rectangle the foot's points span; each of its ``n`` points carries an equal
    patch of the same shape. Refuses a foot whose points do not span an area.
    """
    patches: list[tuple[float, float]] = []
    for foot in feet:
        pts = np.array([c.point_m for c in points if c.link == foot], dtype=np.float64)
        if pts.shape[0] < 3:
            raise ValueError(f"foot {foot!r} has fewer than 3 sole points")
        span = pts[:, :2].max(0) - pts[:, :2].min(0)
        if float(span.min()) <= 1.0e-4:
            raise ValueError(f"the sole points of foot {foot!r} do not span an area")
        side = math.sqrt(pts.shape[0])
        patches.append((float(span[0]) / side, float(span[1]) / side))
    return min(p[0] for p in patches), min(p[1] for p in patches)


def _fit(depths_m: FloatArray, forces_n: FloatArray) -> tuple[float, float, float]:
    """``F = a d + b d^2`` by least squares through the origin, and its largest relative miss."""
    basis = np.stack([depths_m, depths_m * depths_m], axis=1)
    (a, b), *_ = np.linalg.lstsq(basis, forces_n, rcond=None)
    miss = np.abs(basis @ np.array([a, b]) - forces_n) / np.abs(forces_n)
    return float(a), float(b), float(miss.max())


def _sha(doc: object) -> str:
    return hashlib.sha256(canonical_json_bytes(doc)).hexdigest()


def sole_pad_law(
    pad: SolePad,
    *,
    points: Sequence[ContactPoint],
    feet: Sequence[str],
    mass_kg: float,
    friction_mu: float = 0.8,
) -> dict[str, Any]:
    """Measure the force law of ``pad`` under one sole point with the contact FEM.

    ``mass_kg`` is the robot's; it sets the load the report checks the pad against (the whole
    weight on one foot) and the damping, ``2 * damping_ratio * sqrt(k m)`` with ``k`` the pad's
    stiffness at that load and ``m`` the robot's mass shared over the foot's points.
    """
    from piginot.fem.diff_contact_3d import SdfPrimitiveKind
    from piginot.robotics.tactile import TactileSensorSpec, simulate_tactile_probe_fem

    pad.check()
    if mass_kg <= 0.0:
        raise ValueError("mass_kg must be positive")
    patch_x, patch_y = sole_patch_m(points, feet)
    width_mm, length_mm = MM_PER_M * patch_x, MM_PER_M * patch_y
    spec = TactileSensorSpec(
        name="sole-pad",
        width_x_mm=width_mm,
        length_y_mm=length_mm,
        thickness_z_mm=pad.thickness_mm,
        youngs_modulus_mpa=pad.youngs_modulus_mpa,
        poisson_ratio=pad.poisson_ratio,
        friction_mu=friction_mu,
        mesh_div_xyz=(4, 4, 2),
    )
    # The floor: a rigid flat plate wider than the patch, so the whole patch is pressed.
    plate_mm = 0.5 * max(width_mm, length_mm) + 5.0 * pad.thickness_mm
    t0 = time.perf_counter()
    samples: list[dict[str, Any]] = []
    for k, frac in enumerate(DEPTH_FRACTIONS):
        depth_mm = frac * pad.thickness_mm
        try:
            probe = simulate_tactile_probe_fem(
                spec,
                case_id=f"sole-{k}",
                probe_x_mm=0.5 * width_mm,
                probe_y_mm=0.5 * length_mm,
                depth_mm=depth_mm,
                indenter_radius_mm=plate_mm,
                indenter_kind=SdfPrimitiveKind.BOX,
                load_steps=2,
            )
        except RuntimeError as err:
            raise ValueError(
                f"the contact FEM of the sole pad did not converge at {100 * frac:.0f}% "
                f"compression ({err}); try a thicker or stiffer pad"
            ) from err
        samples.append(
            {
                "depth_mm": round(depth_mm, 6),
                "force_n": round(abs(float(probe.wrench_6d[2])), 6),
                "peak_von_mises_mpa": round(float(probe.peak_von_mises_mpa), 6),
                "fem_wall_time_s": round(float(probe.fem_wall_time_s), 3),
            }
        )
    depths = np.array([s["depth_mm"] for s in samples]) / MM_PER_M
    forces = np.array([s["force_n"] for s in samples])
    if not np.all(forces > 0.0):
        raise ValueError("the contact FEM found no force on the sole pad")
    a, b, fit_miss = _fit(depths, forces)
    n_foot = min(sum(1 for c in points if c.link == f) for f in feet)
    point_load = mass_kg * GRAVITY_M_S2 / n_foot  # the whole weight on one foot
    probe_law = SoleLaw(a, b, 0.0, float(depths[-1]))
    sink = probe_law.depth_at(point_load)
    if sink > float(depths[-1]):
        raise ValueError(
            f"the pad would compress {100 * sink / (pad.thickness_mm / MM_PER_M):.0f}% under "
            f"the robot's weight on one foot, past the {100 * MAX_STRAIN:.0f}% the law is "
            "measured to; use a thicker or stiffer pad"
        )
    k_load = float(probe_law.stiffness(np.array(sink)))
    damping = _damping(probe_law, pad.damping_ratio, mass_kg, n_foot)
    simple = (
        pad.youngs_modulus_mpa
        * 1.0e6
        * patch_x
        * patch_y
        / (pad.thickness_mm / MM_PER_M)
    )
    doc: dict[str, Any] = {
        "schema": SOLE_SCHEMA,
        "pad": {
            "thickness_mm": pad.thickness_mm,
            "youngs_modulus_mpa": pad.youngs_modulus_mpa,
            "poisson_ratio": pad.poisson_ratio,
            "damping_ratio": pad.damping_ratio,
        },
        "patch_mm": [round(width_mm, 3), round(length_mm, 3)],
        "feet": list(feet),
        "points_per_foot": n_foot,
        "mass_kg": round(mass_kg, 6),
        "fem": {
            "capability": "fem.solve_sdf_contact_3d",
            "element": "TET10, compressible neo-Hookean, base bonded",
            "floor": "rigid flat plate wider than the patch, frictionless in compression",
            "cases": samples,
            "fem_solves": FEM_SOLVES,
            "wall_time_s": round(time.perf_counter() - t0, 3),
        },
        "law": {
            "form": "F = a d + b d^2 per sole point, d the depth the floor presses in",
            "a_n_per_mm": round(a / MM_PER_M, 6),
            "b_n_per_mm2": round(b / MM_PER_M**2, 6),
            "fit_max_error": round(fit_miss, 6),
            "valid_to_depth_mm": round(float(depths[-1]) * MM_PER_M, 6),
            "damping_n_s_per_m": round(damping, 6),
        },
        "one_foot_load_n": round(point_load, 6),
        "one_foot_sink_mm": round(sink * MM_PER_M, 6),
        "stiffness_at_load_n_per_mm": round(k_load / MM_PER_M, 6),
        "confinement_factor": round(a / simple, 4),
        "scope": (
            "Finite-strain FEM of the sole patch around one contact point pressed by a rigid flat "
            "floor, with the pad bonded to the foot. Normal force only: the sole holds the floor by "
            "Coulomb friction and no tangential give; the pad's mass and rate dependence are not "
            "modelled, the damping is from the stated ratio. Numerical results of a model, not a "
            "test of the real sole."
        ),
    }
    doc["receipt_sha256"] = _sha(doc)
    return doc


def _damping(law: SoleLaw, damping_ratio: float, mass_kg: float, n_foot: int) -> float:
    """``2 zeta sqrt(k m)``: ``k`` at the whole weight on one foot, ``m`` shared over its points."""
    point_load = mass_kg * GRAVITY_M_S2 / n_foot
    k = float(law.stiffness(np.array(law.depth_at(point_load))))
    return 2.0 * damping_ratio * math.sqrt(k * mass_kg / n_foot)


def sole_law(
    doc: Mapping[str, Any],
    *,
    points: Sequence[ContactPoint],
    feet: Sequence[str],
    mass_kg: float,
) -> SoleLaw:
    """The :class:`SoleLaw` of a :func:`sole_pad_law` report, for a run on ``points``.

    Refuses a report measured for other feet or sole points. The damping is worked out again for
    ``mass_kg``, so a run with a payload keeps the stated damping ratio.
    """
    if doc.get("schema") != SOLE_SCHEMA:
        raise ValueError(f"not a sole pad report (schema {doc.get('schema')!r})")
    if list(doc["feet"]) != list(feet):
        raise ValueError(
            f"the sole pad was measured for the feet {', '.join(doc['feet'])}, not "
            f"{', '.join(feet)}; run robotics.sole_pad again"
        )
    patch = sole_patch_m(points, feet)
    if any(
        abs(MM_PER_M * p - float(q)) > 1.0e-3
        for p, q in zip(patch, doc["patch_mm"], strict=True)
    ):
        raise ValueError(
            "the sole pad was measured for other sole points; run robotics.sole_pad again"
        )
    law = doc["law"]
    base = SoleLaw(
        linear_n_per_m=float(law["a_n_per_mm"]) * MM_PER_M,
        quadratic_n_per_m2=float(law["b_n_per_mm2"]) * MM_PER_M**2,
        damping_n_s_per_m=0.0,
        max_depth_m=float(law["valid_to_depth_mm"]) / MM_PER_M,
    )
    damping = _damping(
        base, float(doc["pad"]["damping_ratio"]), mass_kg, int(doc["points_per_foot"])
    )
    return SoleLaw(
        base.linear_n_per_m, base.quadratic_n_per_m2, damping, base.max_depth_m
    )


__all__ = (
    "FEM_SOLVES",
    "SOLE_SCHEMA",
    "SoleLaw",
    "SolePad",
    "sole_law",
    "sole_pad_law",
    "sole_patch_m",
)
