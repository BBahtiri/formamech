"""Will the robot hold this object? A grasp check for fingertips or a two-handed hold.

The robot touches an object at two or more points, each on one of its links. Every contact pushes
along its inward normal (from the contact point towards the object centre) with the grasp force,
and the contacts share the rest of the load equally: the object's weight, its acceleration and
whatever part of the squeeze does not cancel out. That gives each contact a normal and a tangential
force. The grasp holds by friction while every contact stays inside its Coulomb cone,
``|Ft| <= mu * Fn``, and the check reports how close the worst contact is to the edge, the
smallest squeeze that would hold, and the joint torques the robot needs for that grasp at this
pose against its effort limits.

Gross slip is only the last stage of losing a grasp. A soft pad starts to slip at its edge well
before the whole contact slides. With ``tactile=True`` the worst contact is solved with the
finite-strain contact FEM of the tactile pad (``piginot.robotics.tactile``): the pad is pressed
to the contact's normal force, then sheared until half of it slips. The check reports the
tangential force at which that happens and how much of the contact is already slipping at the tangential force
the grasp needs, which is what a grasp controller watches to tighten its grasp in time.

A pinch between two contacts has one more way to fail: an object whose centre of mass is off
its centre (``object_com_offset_mm``) twists about the line through the two contacts, and point
contacts hold no twist about that line at all. Soft fingertips do, by friction over their contact
patch. With ``tactile=True`` the twist each pad holds comes from the same FEM press: ``mu`` times
the pad's taxel forces at their distance from the centre of pressure.

The load split is the equal-share model, not the solution of a statically indeterminate grasp:
a real hand can redistribute load between fingers. The pad is the built-in tactile pad with the
given material, pressed by a sphere of the object's radius. With ``fingertip`` the check reads the
law of the robot's own fingertip instead (:mod:`piginot.robotics.fingertip`), without another FEM
solve, and also finds the smallest squeeze its pads hold at. Results are model numbers, not
measurements.
"""

from __future__ import annotations

import hashlib
import math
from collections.abc import Mapping, Sequence
from typing import Any, Final

import numpy as np
from numpy.typing import NDArray

from piginot.contracts.canonical import canonical_json_bytes
from piginot.robotics.fingertip import HALF_SLIPS, FingertipLaw
from piginot.robotics.rigid_body import (
    STANDARD_GRAVITY_M_S2,
    DynamicsUnavailableError,
    KinematicTree,
)
from piginot.robotics.robot_model import RobotModel

FloatArray = NDArray[np.float64]

GRASP_SCHEMA: Final = "formamech.robot-grasp-check-v1"
MM_PER_M: Final = 1000.0
MAX_CONTACTS: Final = 10
# The largest squeeze the search for the smallest holding grasp force looks at, per contact.
_MAX_SEARCH_GRASP_N: Final = 1.0e5
# The pad is solved up to this fraction of its thickness; deeper than that the brick mesh of the
# tactile model is no longer a fair stand-in for a fingertip.
_MAX_DEPTH_FRACTION: Final = 0.5
_FORCE_TOLERANCE: Final = 0.05
_MAX_PRESS_SOLVES: Final = 4
# A press that misses the wanted normal force by more than this is refused, not reported.
_PRESS_REFUSE: Final = 0.15
# A tiny shear turns friction on for the press, so the depth matches the sheared steps.
_PRESS_SHEAR_MM: Final = 0.002
# A taxel counts as slipping at this fraction of its Coulomb limit (the contact solver enforces
# the limit with a penalty, so taxels that slide sit just below or above one).
_AT_LIMIT: Final = 0.95
# The grasp is reported as lost on the pad once this share of its normal force is at the limit.
_SLIDING_SHARE: Final = HALF_SLIPS
# Points of the shear curve read off a measured fingertip, and of the search for its squeeze.
_CURVE_POINTS: Final = 12
_SEARCH_POINTS: Final = 80
# Shear steps added, each twice as long as the one before, while the pad still sticks.
_EXTRA_SHEAR_STEPS: Final = 2
# Most FEM solves one pad check spends: the presses, the planned shears and the extra ones.
PAD_CHECK_MAX_SOLVES: Final = _MAX_PRESS_SOLVES + 5 + _EXTRA_SHEAR_STEPS


def _sha(doc: object) -> str:
    return hashlib.sha256(canonical_json_bytes(doc)).hexdigest()


def _unit(v: FloatArray) -> FloatArray:
    return v / float(np.linalg.norm(v))


def contact_forces(
    normals: FloatArray, grasp_force_n: float, load_n: FloatArray
) -> FloatArray:
    """Force each contact puts on the object (N, world frame), rows in contact order.

    Each contact squeezes with ``grasp_force_n`` along its inward normal and the contacts share
    the remaining load equally, so the forces always balance ``load_n`` exactly.
    """
    n = normals.shape[0]
    squeeze = grasp_force_n * normals
    rest = (load_n - squeeze.sum(axis=0)) / n
    return np.asarray(squeeze + rest[None, :], dtype=np.float64)


def friction_ratios(
    normals: FloatArray, forces: FloatArray, friction_mu: float
) -> tuple[FloatArray, FloatArray, FloatArray]:
    """Normal force, tangential force and ``|Ft| / (mu Fn)`` per contact (inf if it lets go)."""
    fn = np.einsum("ij,ij->i", forces, normals)
    ft = np.linalg.norm(forces - fn[:, None] * normals, axis=1)
    ratio = np.full(fn.shape, math.inf)
    pushing = fn > 1e-9
    ratio[pushing] = ft[pushing] / (friction_mu * fn[pushing])
    return fn, ft, ratio


def smallest_holding_grasp(
    normals: FloatArray, load_n: FloatArray, friction_mu: float
) -> float | None:
    """Smallest grasp force per contact (N) that keeps every contact in its friction cone.

    ``None`` when no squeeze up to the search limit holds the object, for example when the
    contacts do not oppose each other.
    """

    def worst(f: float) -> float:
        return float(
            friction_ratios(normals, contact_forces(normals, f, load_n), friction_mu)[
                2
            ].max()
        )

    if worst(0.0) <= 1.0:
        return 0.0
    if worst(_MAX_SEARCH_GRASP_N) > 1.0:
        return None
    lo, hi = 0.0, _MAX_SEARCH_GRASP_N
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        if worst(mid) <= 1.0:
            hi = mid
        else:
            lo = mid
        if hi - lo <= 1e-6 * max(1.0, hi):
            break
    return hi


def _pad_spec(
    youngs_modulus_mpa: float, poisson_ratio: float, friction_mu: float
) -> Any:
    from piginot.robotics.tactile import TactileSensorSpec

    return TactileSensorSpec(
        name="grasp-pad",
        youngs_modulus_mpa=float(youngs_modulus_mpa),
        poisson_ratio=float(poisson_ratio),
        friction_mu=float(friction_mu),
        mesh_div_xyz=(3, 4, 1),
    )


def _probe(
    spec: Any, depth_mm: float, radius_mm: float, shear_mm: float, tag: str
) -> Any:
    from piginot.robotics.tactile import simulate_tactile_probe_fem

    return simulate_tactile_probe_fem(
        spec,
        case_id=tag,
        probe_x_mm=0.5 * spec.width_x_mm,
        probe_y_mm=0.5 * spec.length_y_mm,
        depth_mm=depth_mm,
        shear_dx_mm=shear_mm,
        indenter_radius_mm=radius_mm,
        load_steps=2,
    )


def _slipping_share(sample: Any, friction_mu: float) -> float:
    """Share of the pad's normal force carried by taxels at the friction limit (0 to 1)."""
    f = np.asarray(sample.taxel_forces_n, dtype=np.float64)
    fn = np.abs(f[..., 2])
    ft = np.hypot(f[..., 0], f[..., 1])
    total = float(fn.sum())
    if total <= 0.0:
        return 0.0
    active = fn > 1.0e-5
    at_limit = np.zeros_like(fn, dtype=bool)
    at_limit[active] = ft[active] >= _AT_LIMIT * friction_mu * fn[active]
    return float(fn[at_limit].sum() / total)


def twist_capacity(sample: Any, spec: Any, friction_mu: float) -> dict[str, float]:
    """How much twist about its normal one pressed pad holds before it spins (N mm).

    Fully sliding under its pressure, each part of the contact resists with ``mu`` times its
    normal force at its distance from the centre of pressure, so the pad holds
    ``mu * sum(|f_n,i| r_i)``, summed over the taxels of the FEM's pressed pad. The patch radius
    is that of a disc of the loaded taxels' area. Both are at the taxel grid's resolution.
    """
    f = np.asarray(sample.taxel_forces_n, dtype=np.float64)
    fn = np.abs(f[..., 2])
    gx, gy = fn.shape
    dx = spec.width_x_mm / gx
    dy = spec.length_y_mm / gy
    xs = (np.arange(gx) + 0.5) * dx
    ys = (np.arange(gy) + 0.5) * dy
    cx, cy = np.meshgrid(xs, ys, indexing="ij")
    total = float(fn.sum())
    if total <= 0.0:
        return {
            "patch_radius_mm": 0.0,
            "twist_capacity_n_mm": 0.0,
            "pressed_force_n": 0.0,
        }
    x0 = float((fn * cx).sum() / total)
    y0 = float((fn * cy).sum() / total)
    r = np.hypot(cx - x0, cy - y0)
    loaded = fn > 0.02 * float(fn.max())
    return {
        "patch_radius_mm": float(math.sqrt(float(loaded.sum()) * dx * dy / math.pi)),
        "twist_capacity_n_mm": float(friction_mu * (fn * r).sum()),
        "pressed_force_n": total,
    }


def pad_slip_check(
    *,
    normal_force_n: float,
    tangential_force_n: float,
    object_radius_mm: float,
    youngs_modulus_mpa: float,
    poisson_ratio: float,
    friction_mu: float,
    shear_steps: int = 6,
) -> dict[str, Any]:
    """Press the tactile pad to ``normal_force_n``, shear it until half of it slips, and compare.

    The pad is pressed with friction on (a nearly incompressible pad whose surface cannot spread
    sideways is stiffer than a frictionless one), so the depth is found for that state. The shear
    sweep then reports, per step, the tangential force and the share of the contact at the
    friction limit, the tangential force at which half the contact slips, and how much of the
    contact is already slipping at the tangential force the grasp needs.
    """
    if shear_steps < 3:
        raise ValueError("shear_steps must be at least 3")
    spec = _pad_spec(youngs_modulus_mpa, poisson_ratio, friction_mu)
    max_depth = _MAX_DEPTH_FRACTION * spec.thickness_z_mm
    e_star = youngs_modulus_mpa / (1.0 - poisson_ratio**2)
    # Hertz for a sphere on a half-space as the first guess, then a secant on log(F) - log(d).
    depth = (3.0 * normal_force_n / (4.0 * e_star * math.sqrt(object_radius_mm))) ** (
        2.0 / 3.0
    )
    depth = min(max(depth, 0.02), max_depth)
    solves = 0
    history: list[tuple[float, float]] = []
    while True:
        sample = _probe(
            spec, depth, object_radius_mm, _PRESS_SHEAR_MM, f"grasp-press-{solves}"
        )
        solves += 1
        force = abs(float(sample.wrench_6d[2]))
        history.append((depth, force))
        error = force / normal_force_n - 1.0 if normal_force_n > 0.0 else 0.0
        if (
            abs(error) <= _FORCE_TOLERANCE
            or solves >= _MAX_PRESS_SOLVES
            or force <= 0.0
        ):
            break
        slope = 1.5
        if len(history) >= 2:
            (d0, f0), (d1, f1) = history[-2], history[-1]
            if d1 != d0 and f1 != f0 and f0 > 0.0:
                slope = min(max(math.log(f1 / f0) / math.log(d1 / d0), 0.5), 4.0)
        nxt = min(depth * (normal_force_n / force) ** (1.0 / slope), max_depth)
        if nxt == depth:
            break
        depth = nxt
    if abs(error) > _PRESS_REFUSE:
        return {
            "available": False,
            "reason": (
                f"the pad could not be pressed to {normal_force_n:.3g} N: at {depth:.3g} mm "
                f"(the limit is {_MAX_DEPTH_FRACTION:.0%} of its {spec.thickness_z_mm:.3g} mm "
                f"thickness) it carries {force:.3g} N. Use a stiffer pad material or a smaller "
                "grasp force"
            ),
            "fem_solves": solves,
        }
    # First shear step at a fifth of what a Hertz-like contact needs to slide (about mu times
    # the depth). The pad softens as its edge starts to slip, so the sweep ends at three times the
    # shear that would slide it at that first stiffness, and is extended while it still sticks.
    first = max(0.2 * friction_mu * depth, 0.01)
    probe1 = _probe(spec, depth, object_radius_mm, first, "grasp-shear-1")
    solves += 1
    k_t = math.hypot(*probe1.wrench_6d[:2]) / first
    end = max(
        3.0 * friction_mu * force / k_t if k_t > 0.0 else 6.0 * first, 2.0 * first
    )
    shears = [0.0] + [float(v) for v in np.linspace(first, end, int(shear_steps) - 1)]
    samples = [sample, probe1]
    for i, s in enumerate(shears[2:], start=2):
        samples.append(_probe(spec, depth, object_radius_mm, s, f"grasp-shear-{i}"))
        solves += 1
    step = shears[-1] - shears[-2]
    for _ in range(_EXTRA_SHEAR_STEPS):
        if _slipping_share(samples[-1], friction_mu) >= _SLIDING_SHARE:
            break
        step *= 2.0
        shears.append(shears[-1] + step)
        samples.append(
            _probe(
                spec,
                depth,
                object_radius_mm,
                shears[-1],
                f"grasp-shear-{len(shears) - 1}",
            )
        )
        solves += 1
    tangential = [0.0] + [float(math.hypot(*sm.wrench_6d[:2])) for sm in samples[1:]]
    normal = [abs(float(sm.wrench_6d[2])) for sm in samples]
    share = [0.0] + [_slipping_share(sm, friction_mu) for sm in samples[1:]]
    sliding = share[-1] >= _SLIDING_SHARE
    sliding_force: float | None = None
    if sliding:
        # First step at which half the contact slips, interpolated from the step before it.
        k = next(i for i, v in enumerate(share) if v >= _SLIDING_SHARE)
        sliding_force = float(
            np.interp(_SLIDING_SHARE, share[k - 1 : k + 1], tangential[k - 1 : k + 1])
        )
    need = float(tangential_force_n)
    reach = next((i for i, v in enumerate(tangential) if v >= need), None)
    share_at_need: float | None
    if reach is None:
        share_at_need = 1.0 if sliding else None
    elif reach == 0:
        share_at_need = share[0]
    else:
        # Between the last step below the needed force and the first one at or above it.
        lo, hi = tangential[reach - 1], tangential[reach]
        frac = (need - lo) / (hi - lo) if hi > lo else 1.0
        share_at_need = float(
            share[reach - 1] + frac * (share[reach] - share[reach - 1])
        )
    margin = None if sliding_force is None else 1.0 - need / sliding_force
    return {
        "available": True,
        "pad": spec.document(),
        "object_radius_mm": float(object_radius_mm),
        "target_normal_force_n": float(normal_force_n),
        "depth_mm": float(depth),
        "pressed_normal_force_n": float(force),
        "press_force_error": float(error),
        "shear_mm": shears,
        "tangential_force_n": tangential,
        "normal_force_n": normal,
        "slipping_share": share,
        "half_slips_within_sweep": bool(sliding),
        "half_slip_tangential_force_n": sliding_force,
        "required_tangential_force_n": need,
        "slipping_share_at_required": share_at_need,
        "pad_margin": margin,
        "pad_holds": None if sliding_force is None else bool(need < sliding_force),
        "twist": twist_capacity(samples[0], spec, friction_mu),
        "fem_solves": solves,
        "scope": (
            "Finite-strain contact FEM of the built-in tactile pad (18 x 24 x 4 mm brick, "
            "neo-Hookean) pressed by a rigid sphere of the object's radius at fixed depth and "
            "sheared along one axis. At fixed depth the normal force falls as the pad is "
            "sheared, so the pad slides below mu times the grasp force: a cautious number for a "
            "hand that keeps its squeeze. The slipping share is the part of the normal force carried "
            f"by taxels at {_AT_LIMIT:.0%} or more of the Coulomb limit; the pad margin is against "
            "the tangential force at which half the contact slips. Not the robot's own "
            "fingertip geometry."
        ),
    }


def _required_twist(
    positions_mm: FloatArray, offset_mm: FloatArray, load_n: FloatArray
) -> tuple[FloatArray, float]:
    """The line through two contacts and the twist the load puts about it (N mm)."""
    axis = _unit(positions_mm[1] - positions_mm[0])
    # The object pushes on the hand with -load at its centre of mass; the fingers hold the
    # opposite moment about the object centre.
    return axis, float(abs(np.cross(offset_mm, load_n) @ axis))


def _smallest_on_pads(
    law: FingertipLaw,
    normals: FloatArray,
    load_n: FloatArray,
    twist_n_mm: float,
) -> dict[str, Any] | None:
    """Smallest squeeze (N per contact) at which the measured pads hold, or ``None``.

    Only squeezes at which every contact pushes within the measured range count. ``at_range_end``
    says that the pads already hold at the lowest of them, so less may do too.
    """

    def state(force: float) -> tuple[bool, bool]:
        fn, ft, _ = friction_ratios(
            normals, contact_forces(normals, force, load_n), law.friction_mu
        )
        pads = [law.at(float(f)) for f in fn]
        inside = all(p.inside_range for p in pads)
        stick = all(
            float(t) < p.half_slip_tangential_force_n
            for t, p in zip(ft, pads, strict=True)
        )
        held = sum(p.twist_capacity_n_mm for p in pads)
        return inside, stick and twist_n_mm <= held

    lo, hi = law.range_n
    before: float | None = None
    for force in np.geomspace(0.5 * lo, 2.0 * hi, _SEARCH_POINTS):
        inside, holds = state(float(force))
        if not inside:
            before = None
            continue
        if not holds:
            before = float(force)
            continue
        if before is None:
            return {"grasp_force_n": float(force), "at_range_end": True}
        a, b = before, float(force)
        for _ in range(40):
            mid = 0.5 * (a + b)
            if state(mid)[1]:
                b = mid
            else:
                a = mid
        return {"grasp_force_n": b, "at_range_end": False}
    return None


def own_pad_check(
    law: FingertipLaw, normal_n: FloatArray, tangential_n: FloatArray
) -> dict[str, Any]:
    """The contact nearest to slipping on the robot's own fingertips, read off the measured law.

    ``contact`` is its index. That can be another contact than the one friction alone names,
    since a harder squeezed pad uses more of its friction before half of it slips.
    """
    pads = [law.at(float(f)) for f in normal_n]
    unknown = [i for i, p in enumerate(pads) if not p.inside_range]
    worst = (
        unknown[0]
        if unknown
        else max(
            range(len(pads)),
            key=lambda i: float(tangential_n[i]) / pads[i].half_slip_tangential_force_n,
        )
    )
    pad, normal_force_n = pads[worst], float(normal_n[worst])
    lo, hi = law.range_n
    if not pad.inside_range:
        ask = normal_force_n if normal_force_n > hi else 2.0 * normal_force_n
        return {
            "available": False,
            "own_fingertip": True,
            "contact": worst,
            "reason": (
                f"a contact pushes with {normal_force_n:.3g} N, outside the {lo:.3g} to "
                f"{hi:.3g} N your fingertip was measured at: run robotics.fingertip_pad with "
                f"squeeze_force_n {math.ceil(ask * 10.0) / 10.0:g}"
            ),
            "fem_solves": 0,
        }
    half = pad.half_slip_tangential_force_n
    need = float(tangential_n[worst])
    curve = [float(v) for v in np.linspace(0.0, half, _CURVE_POINTS)]
    doc = law.document
    return {
        "available": True,
        "own_fingertip": True,
        "contact": worst,
        "measured_range_n": [lo, hi],
        "fingertip_receipt_sha256": doc["receipt_sha256"],
        "pad": {
            **doc["material"],
            "friction_mu": law.friction_mu,
            "thickness_z_mm": doc["geometry"]["thickness_mm"],
        },
        "object_radius_mm": law.object_radius_mm,
        "target_normal_force_n": float(normal_force_n),
        "depth_mm": pad.depth_mm,
        "pressed_normal_force_n": float(normal_force_n),
        "press_force_error": 0.0,
        "shear_mm": [law.shear_mm(normal_force_n, t) for t in curve],
        "tangential_force_n": curve,
        "slipping_share": [law.slipping_share(normal_force_n, t) for t in curve],
        "half_slips_within_sweep": True,
        "half_slip_tangential_force_n": half,
        "required_tangential_force_n": need,
        "slipping_share_at_required": (
            law.slipping_share(normal_force_n, need) if need < half else 1.0
        ),
        "pad_margin": 1.0 - need / half,
        "pad_holds": bool(need < half),
        "twist": {
            "patch_radius_mm": pad.patch_radius_mm,
            "twist_capacity_n_mm": pad.twist_capacity_n_mm,
            "pressed_force_n": float(normal_force_n),
        },
        "fem_solves": 0,
        "scope": (
            "Read off the law measured on your fingertip with robotics.fingertip_pad, "
            f"interpolated between its squeezes of {lo:.3g} to {hi:.3g} N. {doc['scope']}"
        ),
    }


def _twist_check(
    positions_mm: FloatArray,
    normal_forces_n: FloatArray,
    offset_mm: FloatArray,
    load_n: FloatArray,
    tactile: Mapping[str, Any] | None,
    law: FingertipLaw | None = None,
) -> dict[str, Any]:
    """Twist about the line through two contacts: what the load needs and the pads hold."""
    if positions_mm.shape[0] != 2:
        return {
            "checked": False,
            "reason": (
                "three or more contacts can hold a twist with their forces; the twist check is "
                "for a two-contact pinch"
            ),
        }
    axis, need = _required_twist(positions_mm, offset_mm, load_n)
    out: dict[str, Any] = {
        "checked": True,
        "axis": [float(v) for v in axis],
        "required_n_mm": need,
        "point_contacts_hold_n_mm": 0.0,
        "holds_with_point_contacts": bool(need <= 1.0e-9),
    }
    pad = None if tactile is None else tactile.get("twist")
    if pad is None:
        out["pads"] = None
        out["holds"] = out["holds_with_point_contacts"]
        if need > 1.0e-9:
            out["note"] = (
                "two point contacts cannot hold a twist about the line through them; "
                + (
                    "switch on tactile to check what the fingertip pads hold"
                    if tactile is None
                    else "the pad check did not run (see tactile.reason)"
                )
            )
        return out
    if law is not None:
        caps = [law.at(float(f)).twist_capacity_n_mm for f in normal_forces_n]
        held = float(sum(caps))
        out["pads"] = {
            "capacity_n_mm": caps,
            "holds_n_mm": held,
            "patch_radius_mm": float(pad["patch_radius_mm"]),
            "method": (
                "friction times the pressure under your fingertip at its distance from the "
                "centre of pressure, from robotics.fingertip_pad at each contact's normal force"
            ),
        }
        out["holds"] = bool(need <= held)
        out["margin"] = None if held <= 0.0 else float(1.0 - need / held)
        return out
    pressed = float(pad["pressed_force_n"])
    # Each pad scaled from the FEM's pressed pad by its own normal force, as a Hertz contact
    # (twist capacity ~ F a ~ F^(4/3)).
    caps = [
        float(pad["twist_capacity_n_mm"])
        * (max(float(f), 0.0) / pressed) ** (4.0 / 3.0)
        if pressed > 0.0
        else 0.0
        for f in normal_forces_n
    ]
    held = float(sum(caps))
    out["pads"] = {
        "capacity_n_mm": caps,
        "holds_n_mm": held,
        "patch_radius_mm": float(pad["patch_radius_mm"]),
        "method": (
            "mu times the FEM pad's taxel forces at their distance from the centre of pressure, "
            "scaled to each contact's normal force as a Hertz contact"
        ),
    }
    cap = float(pad["twist_capacity_n_mm"])
    if pressed > 0.0 and cap > 0.0:
        # The normal force per pad at which the two pads together hold the twist, by the same
        # Hertz scaling: a starting point for the squeeze, not an FEM result of its own.
        out["pads"]["normal_force_to_hold_n"] = float(
            pressed * (need / (len(caps) * cap)) ** 0.75
        )
    out["holds"] = bool(need <= held)
    out["margin"] = None if held <= 0.0 else float(1.0 - need / held)
    return out


def grasp_check(
    model: RobotModel,
    q: FloatArray,
    *,
    contacts: Sequence[Mapping[str, Any]],
    object_mass_kg: float,
    grasp_force_n: float,
    friction_mu: float,
    object_acceleration_m_s2: Sequence[float] = (0.0, 0.0, 0.0),
    object_center_mm: Sequence[float] | None = None,
    object_radius_mm: float = 30.0,
    safety_factor: float = 1.5,
    tactile: bool = False,
    pad_youngs_modulus_mpa: float = 0.25,
    pad_poisson_ratio: float = 0.48,
    joint_values: list[float] | None = None,
    object_com_offset_mm: Sequence[float] | None = None,
    fingertip: FingertipLaw | None = None,
) -> dict[str, Any]:
    """Check whether the robot at joint positions ``q`` (internal units) holds the object.

    ``object_com_offset_mm`` puts the object's centre of mass off its centre; with two contacts
    the twist that offset load puts about the line through them is checked against what the
    fingertip pads hold (``tactile``), since point contacts hold none. ``fingertip`` puts the
    robot's own measured fingertip in place of the built-in pad; it holds for the object radius
    and the friction it was measured with.
    """
    if not 2 <= len(contacts) <= MAX_CONTACTS:
        raise ValueError(f"a grasp needs between 2 and {MAX_CONTACTS} contacts")
    for name, value in (
        ("object_mass_kg", object_mass_kg),
        ("grasp_force_n", grasp_force_n),
    ):
        if not math.isfinite(value) or value < 0.0:
            raise ValueError(f"{name} must be finite and non-negative")
    if not math.isfinite(friction_mu) or friction_mu <= 0.0:
        raise ValueError("friction_mu must be positive")
    if not math.isfinite(object_radius_mm) or object_radius_mm <= 0.0:
        raise ValueError("object_radius_mm must be positive")
    if not math.isfinite(safety_factor) or safety_factor < 1.0:
        raise ValueError("safety_factor must be at least 1")
    if fingertip is not None:
        for name, asked, measured in (
            ("friction_mu", friction_mu, fingertip.friction_mu),
            ("object_radius_mm", object_radius_mm, fingertip.object_radius_mm),
        ):
            if not math.isclose(asked, measured, rel_tol=0.02):
                raise ValueError(
                    f"your fingertip was measured with {name} {measured:g}, not {asked:g}; "
                    f"leave {name} out to use the measured one, or run robotics.fingertip_pad "
                    f"again with {name} {asked:g}"
                )
    accel = np.asarray([float(v) for v in object_acceleration_m_s2], dtype=np.float64)
    if accel.shape != (3,) or not np.all(np.isfinite(accel)):
        raise ValueError("object_acceleration_m_s2 must be three finite numbers")
    offset = np.asarray(
        [0.0, 0.0, 0.0]
        if object_com_offset_mm is None
        else [float(v) for v in object_com_offset_mm],
        dtype=np.float64,
    )
    if offset.shape != (3,) or not np.all(np.isfinite(offset)):
        raise ValueError("object_com_offset_mm must be three finite numbers")

    from piginot.robotics.robot_runs import robot_drawing

    tree = KinematicTree(model)
    names: list[str] = []
    points_mm: list[list[float]] = []
    jacobians: list[FloatArray] = []
    positions: list[FloatArray] = []
    for i, c in enumerate(contacts):
        link = str(c.get("link", ""))
        model.link(link)  # refuses an unknown link with its name
        raw = c.get("point_mm", (0.0, 0.0, 0.0))
        pt = [float(v) for v in raw]
        if len(pt) != 3 or not all(math.isfinite(v) for v in pt):
            raise ValueError(f"contact {i + 1}: point_mm must be three finite numbers")
        pos, jlin, _ = tree.point_jacobian(
            q, link, (pt[0] / MM_PER_M, pt[1] / MM_PER_M, pt[2] / MM_PER_M)
        )
        names.append(link)
        points_mm.append(pt)
        positions.append(pos[0].numpy().astype(np.float64) * MM_PER_M)
        jacobians.append(jlin[0].numpy().astype(np.float64))
    p = np.stack(positions)
    centre = (
        p.mean(axis=0)
        if object_center_mm is None
        else np.asarray([float(v) for v in object_center_mm], dtype=np.float64)
    )
    if centre.shape != (3,) or not np.all(np.isfinite(centre)):
        raise ValueError("object_center_mm must be three finite numbers")
    to_centre = centre[None, :] - p
    dist = np.linalg.norm(to_centre, axis=1)
    if float(dist.min()) < 1.0:
        k = int(dist.argmin())
        raise ValueError(
            f"contact {k + 1} on {names[k]} sits at the object centre, so it has no inward "
            "direction: give object_center_mm or move the contact points apart"
        )
    normals = np.stack([_unit(v) for v in to_centre])
    gravity = np.asarray(STANDARD_GRAVITY_M_S2, dtype=np.float64)
    load = object_mass_kg * (accel - gravity)

    forces = contact_forces(normals, grasp_force_n, load)
    fn, ft, ratio = friction_ratios(normals, forces, friction_mu)
    worst = int(np.argmax(ratio))
    holds = bool(np.all(ratio <= 1.0))
    min_grasp = smallest_holding_grasp(normals, load, friction_mu)
    imbalance = float(np.linalg.norm(grasp_force_n * normals.sum(axis=0)))

    contact_rows = []
    for i in range(len(names)):
        contact_rows.append(
            {
                "link": names[i],
                "point_mm": points_mm[i],
                "position_mm": [float(v) for v in p[i]],
                "inward_normal": [float(v) for v in normals[i]],
                "force_on_object_n": [float(v) for v in forces[i]],
                "normal_force_n": float(fn[i]),
                "tangential_force_n": float(ft[i]),
                "friction_ratio": None
                if not math.isfinite(ratio[i])
                else float(ratio[i]),
                "lets_go": bool(fn[i] <= 1e-9),
            }
        )

    # Torque at each joint for this grasp: hold the arm against gravity and push on the object.
    # The object pushes each contact back with -f, so the joints supply J^T f on top of gravity.
    tau_contact = np.zeros(model.dof, dtype=np.float64)
    for jac, f in zip(jacobians, forces, strict=True):
        tau_contact += jac.T @ f
    joints = [j.name for j in model.moving_joints]
    limits = [j.effort_limit for j in model.moving_joints]
    torques: dict[str, Any]
    try:
        tree.check_dynamics_ready()
    except DynamicsUnavailableError as exc:
        tau = tau_contact
        torques = {"includes_gravity": False, "gravity_unavailable_reason": str(exc)}
    else:
        tau = (
            tree.gravity_torques(q, payload_kg=0.0)[0].numpy().astype(np.float64)
            + tau_contact
        )
        torques = {"includes_gravity": True}
    util = [
        None if lim is None or lim <= 0.0 else float(abs(t) / lim)
        for t, lim in zip(tau, limits, strict=True)
    ]
    known = [u for u in util if u is not None]
    busiest = (
        joints[int(np.argmax([-1.0 if u is None else u for u in util]))]
        if known
        else None
    )
    torques.update(
        {
            "joints": joints,
            "torques": [float(v) for v in tau],
            "contact_torques": [float(v) for v in tau_contact],
            "torque_units": [
                "N" if j.kind == "prismatic" else "N m" for j in model.moving_joints
            ],
            "effort_limits": [None if v is None else float(v) for v in limits],
            "utilisation": util,
            "worst_utilisation": max(known) if known else None,
            "busiest_joint": busiest,
            "within_effort_limits": all(u <= 1.0 for u in known) if known else None,
        }
    )

    doc: dict[str, Any] = {
        "schema": GRASP_SCHEMA,
        "robot": model.name,
        "model_sha256": model.model_sha256,
        "joint_positions": joint_values,
        "object": {
            "mass_kg": float(object_mass_kg),
            "acceleration_m_s2": [float(v) for v in accel],
            "center_mm": [float(v) for v in centre],
            "center_given": object_center_mm is not None,
            "radius_mm": float(object_radius_mm),
            "load_n": [float(v) for v in load],
        },
        "grasp_force_n": float(grasp_force_n),
        "friction_mu": float(friction_mu),
        "contacts": contact_rows,
        "worst_contact": worst,
        "worst_friction_ratio": None
        if not math.isfinite(ratio[worst])
        else float(ratio[worst]),
        "friction_margin": None
        if not math.isfinite(ratio[worst])
        else float(1.0 - ratio[worst]),
        "holds": holds,
        "squeeze_imbalance_n": imbalance,
        "min_grasp_force_n": min_grasp,
        "safety_factor": float(safety_factor),
        "recommended_grasp_force_n": None
        if min_grasp is None
        else float(min_grasp * safety_factor),
        "joint_torques": torques,
        "drawing": robot_drawing(model, tree, q),
    }
    if tactile or fingertip is not None:
        if not holds:
            doc["tactile"] = {
                "available": False,
                "reason": (
                    "the grasp already slips as a whole at this force, so partial slip on the pad "
                    "is not checked: raise grasp_force_n to at least the smallest holding force"
                ),
                "fem_solves": 0,
            }
        elif fingertip is not None:
            doc["tactile"] = own_pad_check(fingertip, fn, ft)
        else:
            doc["tactile"] = pad_slip_check(
                normal_force_n=float(fn[worst]),
                tangential_force_n=float(ft[worst]),
                object_radius_mm=float(object_radius_mm),
                youngs_modulus_mpa=float(pad_youngs_modulus_mpa),
                poisson_ratio=float(pad_poisson_ratio),
                friction_mu=float(friction_mu),
            )
    doc["object"]["com_offset_mm"] = [float(v) for v in offset]
    doc["twist"] = _twist_check(p, fn, offset, load, doc.get("tactile"), fingertip)
    if fingertip is not None:
        twist = _required_twist(p, offset, load)[1] if len(names) == 2 else 0.0
        from_pads = _smallest_on_pads(fingertip, normals, load, twist)
        doc["tactile"]["pads_hold_from"] = from_pads
        # Pads let go before points would, so the squeeze to use is measured from the pads.
        doc["recommended_grasp_force_n"] = (
            None
            if from_pads is None
            else float(from_pads["grasp_force_n"] * safety_factor)
        )
    doc["scope"] = (
        "Static grasp at one pose: each contact squeezes along its inward normal and the contacts "
        "share the rest of the load equally (not a statically indeterminate grasp solution). "
        "Gross slip from the Coulomb cone; joint torques from the contact Jacobians plus gravity, "
        "against the effort limits in the robot file."
        + (
            " Partial slip from the tactile pad FEM (see tactile.scope)."
            if tactile and fingertip is None
            else " Partial slip on your own fingertip (see tactile.scope)."
            if fingertip is not None
            else ""
        )
    )
    doc["receipt_sha256"] = _sha(doc)
    return doc


__all__ = (
    "GRASP_SCHEMA",
    "twist_capacity",
    "PAD_CHECK_MAX_SOLVES",
    "contact_forces",
    "friction_ratios",
    "grasp_check",
    "own_pad_check",
    "pad_slip_check",
    "smallest_holding_grasp",
)
