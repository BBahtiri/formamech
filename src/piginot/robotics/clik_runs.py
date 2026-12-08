"""Steer a tendon-driven continuum arm to a target tip position with shape-space CLIK.

This is the runnable form of :class:`~piginot.robotics.clik_3d.OperatorClikController` on the
exact finite-rotation Cosserat backbone, the same model behind ``fem.solve_tendon_continuum_3d``.
It exists so that the arm analysed on the Analysis page can be controlled with the same geometry
and material, with an optional spherical obstacle that the backbone must keep clear of.
"""

from __future__ import annotations

import hashlib
import math
from collections.abc import Sequence
from typing import Any

import numpy as np
from numpy.typing import NDArray

from piginot.contracts.canonical import canonical_json_bytes

FloatArray = NDArray[np.float64]

TENDON_COUNT = 4


def _cached(shape_model: Any) -> Any:
    """Reuse the last evaluation: a CLIK step evaluates the shape it just moved to again next step."""
    last: dict[str, Any] = {}

    def evaluate(q: FloatArray) -> tuple[FloatArray, FloatArray]:
        key = np.asarray(q, dtype=np.float64).tobytes()
        if last.get("key") == key:
            return last["value"]  # type: ignore[no-any-return]
        value = shape_model(q)
        last["key"] = key
        last["value"] = value
        return value  # type: ignore[no-any-return]

    return evaluate


def steer_tendon_arm(
    *,
    length_mm: float = 180.0,
    num_disks: int = 4,
    youngs_modulus_mpa: float = 58_000.0,
    poisson_ratio: float = 0.33,
    outer_radius_mm: float = 1.1,
    inner_radius_mm: float = 0.0,
    target_tip_mm: Sequence[float] | None = None,
    reach_tensions_n: Sequence[float] | None = None,
    start_tensions_n: Sequence[float] = (0.5, 0.5, 0.0, 0.0),
    max_tension_n: float = 15.0,
    iterations: int = 10,
    tolerance_mm: float = 1.0,
    obstacle_center_mm: Sequence[float] | None = None,
    obstacle_radius_mm: float = 10.0,
    safety_filter: bool = True,
    safety_margin_mm: float = 0.5,
    max_clearance_loss_per_step: float = 0.5,
    gain_kp: float = 0.75,
    damping_lambda: float = 0.4,
    max_step_norm: float = 4.0,
) -> dict[str, Any]:
    """Run the controller for ``iterations`` steps and return everything needed to plot it."""
    from piginot.fem.tendon_3d import CosseratBackboneSpec
    from piginot.robotics.adaptive_cbf import (
        AdaptiveConformalBarrierSpec,
        AdaptiveConformalCbfFilter,
    )
    from piginot.robotics.clik_3d import (
        OperatorClikConfig,
        OperatorClikController,
        SphereObstacle3D,
        make_cosserat_backbone_shape_model,
    )

    if not 0.0 < max_clearance_loss_per_step <= 1.0:
        raise ValueError("max_clearance_loss_per_step must be in (0, 1]")
    if target_tip_mm is not None and reach_tensions_n is not None:
        raise ValueError("give target_tip_mm or reach_tensions_n, not both")
    spec = CosseratBackboneSpec(
        length_mm=float(length_mm),
        num_disks=int(num_disks),
        youngs_modulus_mpa=float(youngs_modulus_mpa),
        poisson_ratio=float(poisson_ratio),
        outer_radius_mm=float(outer_radius_mm),
        inner_radius_mm=float(inner_radius_mm),
    )
    model = _cached(make_cosserat_backbone_shape_model(spec))
    q: NDArray[np.float64] = np.asarray(start_tensions_n, dtype=np.float64).reshape(
        TENDON_COUNT
    )
    if np.any(q < 0.0) or np.any(q > max_tension_n):
        raise ValueError("start_tensions_n must lie between 0 and max_tension_n")

    if target_tip_mm is not None:
        target: NDArray[np.float64] = np.asarray(
            target_tip_mm, dtype=np.float64
        ).reshape(3)
        target_source = "position"
    else:
        reach = np.asarray(
            (5.0, 2.0, 0.0, 0.0) if reach_tensions_n is None else reach_tensions_n,
            dtype=np.float64,
        ).reshape(TENDON_COUNT)
        if np.any(reach < 0.0) or np.any(reach > max_tension_n):
            raise ValueError("reach_tensions_n must lie between 0 and max_tension_n")
        target = np.asarray(model(reach)[0][-1], dtype=np.float64)
        target_source = "reachable_pose"

    obstacles: tuple[SphereObstacle3D, ...] = ()
    cbf: AdaptiveConformalCbfFilter | None = None
    if obstacle_center_mm is not None:
        obstacles = (
            SphereObstacle3D(
                name="obstacle",
                center_mm=(
                    float(obstacle_center_mm[0]),
                    float(obstacle_center_mm[1]),
                    float(obstacle_center_mm[2]),
                ),
                radius_mm=float(obstacle_radius_mm),
            ),
        )
        if safety_filter:
            cbf = AdaptiveConformalCbfFilter(
                (
                    AdaptiveConformalBarrierSpec(
                        name="obstacle",
                        safety_limit=0.0,
                        base_margin=float(safety_margin_mm),
                    ),
                ),
                u_min=np.zeros(TENDON_COUNT),
                u_max=np.full(TENDON_COUNT, float(max_tension_n)),
                safe_hold_action=np.zeros(TENDON_COUNT),
                # The barrier lets the clearance shrink by at most (gamma * dt) of itself per update.
                # One CLIK iteration is a large quasi-static move, not a 10 ms control tick, so the
                # time constant is set from the loss one iteration may use.
                dt_s=float(max_clearance_loss_per_step) / 5.0,
            )

    ctrl = OperatorClikController(
        model,
        u_min=np.zeros(TENDON_COUNT),
        u_max=np.full(TENDON_COUNT, float(max_tension_n)),
        config=OperatorClikConfig(
            gain_kp=float(gain_kp),
            damping_lambda=float(damping_lambda),
            max_step_norm=float(max_step_norm),
        ),
    )

    initial_shape = np.asarray(model(q)[0], dtype=np.float64)
    tip_error = [float(np.linalg.norm(target - initial_shape[-1]))]
    tensions = [[float(v) for v in q]]
    tips = [[float(v) for v in initial_shape[-1]]]
    clearance: list[float | None] = [
        float(min(o.min_clearance_mm(initial_shape) for o in obstacles))
        if obstacles
        else None
    ]
    states: list[str] = ["initial"]
    step_ms: list[float] = []
    final_shape = initial_shape
    for _ in range(int(iterations)):
        out = ctrl.step(q, target, obstacles=obstacles, adaptive_cbf=cbf)
        q = np.asarray(out.q_next, dtype=np.float64)
        final_shape = np.asarray(out.shape_points_mm, dtype=np.float64)
        tip_error.append(float(out.tip_error_mm))
        tensions.append([float(v) for v in q])
        tips.append([float(v) for v in out.tip_pos_mm])
        clearance.append(
            float(out.min_obstacle_clearance_mm)
            if math.isfinite(out.min_obstacle_clearance_mm)
            else None
        )
        states.append(str(out.cbf_state.value))
        step_ms.append(float(out.step_time_ms))

    doc: dict[str, Any] = {
        "schema": "formamech.tendon-arm-clik-run-v1",
        "target_tip_mm": [float(v) for v in target],
        "target_source": target_source,
        "tip_error_mm": tip_error,
        "tensions_n": tensions,
        "tip_mm": tips,
        "min_obstacle_clearance_mm": clearance,
        "safety_state": states,
        "initial_shape_mm": initial_shape.tolist(),
        "final_shape_mm": final_shape.tolist(),
        "obstacle": (
            None
            if not obstacles
            else {
                "center_mm": [float(v) for v in obstacles[0].center_mm],
                "radius_mm": float(obstacles[0].radius_mm),
                "body_clearance_mm": float(obstacles[0].body_clearance_mm),
            }
        ),
        "safety_filter_active": cbf is not None,
        "max_tension_n": float(max_tension_n),
        "tolerance_mm": float(tolerance_mm),
        "reached": tip_error[-1] <= float(tolerance_mm),
        "collided": bool(obstacles)
        and any(c is not None and c < 0.0 for c in clearance),
        "mean_step_ms": float(sum(step_ms) / len(step_ms)) if step_ms else 0.0,
    }
    doc["receipt_sha256"] = hashlib.sha256(canonical_json_bytes(doc)).hexdigest()
    return doc


__all__ = ("steer_tendon_arm",)
