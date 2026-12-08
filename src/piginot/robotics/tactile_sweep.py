"""Slip onset of an elastomer tactile pad under growing shear.

A robot hand holds an object while the load on it changes. The question the controller needs
answered is how far the contact can be sheared before part of it starts to slip. This sweeps the
shear of a rigid probe pressed into the pad, solves the finite-strain contact FEM at each step and
reports, for every taxel, the ratio of tangential force to the Coulomb limit ``mu * |Fn|``. A ratio
of one means that taxel is at the limit of the friction model.
"""

from __future__ import annotations

import hashlib
from typing import Any

import numpy as np

from piginot.contracts.canonical import canonical_json_bytes


def _onset(shear: list[float], slip: list[float]) -> float | None:
    """Shear at which the worst taxel first reaches the Coulomb limit, interpolated linearly."""
    for i in range(1, len(slip)):
        if slip[i] >= 1.0 > slip[i - 1]:
            span = slip[i] - slip[i - 1]
            frac = (1.0 - slip[i - 1]) / span if span > 0.0 else 0.0
            return float(shear[i - 1] + frac * (shear[i] - shear[i - 1]))
    return float(shear[0]) if slip and slip[0] >= 1.0 else None


def tactile_slip_sweep(
    *,
    youngs_modulus_mpa: float = 0.25,
    poisson_ratio: float = 0.48,
    friction_mu: float = 0.65,
    probe_x_mm: float = 9.0,
    probe_y_mm: float = 12.0,
    depth_mm: float = 0.6,
    indenter_radius_mm: float = 4.0,
    shear_max_mm: float = 1.2,
    steps: int = 7,
) -> dict[str, Any]:
    """Sweep the shear from zero to ``shear_max_mm`` along x and report slip at each step."""
    from piginot.robotics.tactile import TactileSensorSpec, simulate_tactile_probe_fem

    if steps < 2:
        raise ValueError("steps must be at least 2")
    spec = TactileSensorSpec(
        youngs_modulus_mpa=float(youngs_modulus_mpa),
        poisson_ratio=float(poisson_ratio),
        friction_mu=float(friction_mu),
        mesh_div_xyz=(3, 4, 1),
    )
    shears = [float(v) for v in np.linspace(0.0, float(shear_max_mm), int(steps))]
    slip: list[float] = []
    normal: list[float] = []
    tangential: list[float] = []
    wall: list[float] = []
    last = None
    for i, shear in enumerate(shears):
        sample = simulate_tactile_probe_fem(
            spec,
            case_id=f"slip-sweep-{i}",
            probe_x_mm=float(probe_x_mm),
            probe_y_mm=float(probe_y_mm),
            depth_mm=float(depth_mm),
            shear_dx_mm=shear,
            indenter_radius_mm=float(indenter_radius_mm),
            load_steps=2,
        )
        fx, fy, fz = sample.wrench_6d[:3]
        slip.append(float(sample.max_slip_ratio))
        normal.append(float(abs(fz)))
        tangential.append(float(np.hypot(fx, fy)))
        wall.append(float(sample.fem_wall_time_s))
        last = sample
    assert last is not None

    forces = np.asarray(last.taxel_forces_n, dtype=np.float64)
    fn = np.abs(forces[..., 2])
    ft = np.hypot(forces[..., 0], forces[..., 1])
    active = fn > 1.0e-5
    ratio = np.zeros_like(fn)
    ratio[active] = ft[active] / (spec.friction_mu * fn[active])
    onset = _onset(shears, slip)
    doc: dict[str, Any] = {
        "schema": "formamech.tactile-slip-sweep-v1",
        "friction_mu": spec.friction_mu,
        "shear_mm": shears,
        "max_slip_ratio": slip,
        "normal_force_n": normal,
        "tangential_force_n": tangential,
        "slip_onset_shear_mm": onset,
        "slipping_at_max_shear": slip[-1] >= 1.0,
        "friction_margin_at_max_shear": float(1.0 - slip[-1]),
        "taxel_grid": [int(forces.shape[0]), int(forces.shape[1])],
        "taxel_normal_force_n": fn.tolist(),
        "taxel_slip_ratio": ratio.tolist(),
        "probe_xy_mm": [float(probe_x_mm), float(probe_y_mm)],
        "pad_mm": [spec.width_x_mm, spec.length_y_mm],
        "fem_wall_time_s": float(sum(wall)),
    }
    doc["receipt_sha256"] = hashlib.sha256(canonical_json_bytes(doc)).hexdigest()
    return doc


__all__ = ("tactile_slip_sweep",)
