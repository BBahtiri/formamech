"""Dry (Coulomb) joint friction inside a time step: real sticking, no smoothed sign function.

A joint with Coulomb friction ``F`` resists motion with ``F`` while it moves and with whatever
holds it still, up to ``F``, while it does not. A smoothed law lets a loaded joint creep; an
explicit one makes it chatter. Here friction is part of the velocity solve of the step instead:
with ``A v = r`` the implicit velocity equation of a step without dry friction (``A`` the mass
matrix plus the implicit damping terms, ``r`` in N m s), the step with friction finds ``v`` and the
friction impulse ``p`` with

    A v + p = r,   p_j = L_j sign(v_j) where v_j != 0,   |p_j| <= L_j where v_j = 0,

``L = dt F``. That is the optimality condition of a small convex problem (for symmetric ``A``), so
it has one solution. Friction can stop a joint within the step and never pushes it the other way.

:func:`solve_with_dry_friction` finds which joints stick by block principal pivoting: a few linear
solves for the whole batch, each correcting every joint that was put in the wrong set. A batch
entry that has not settled after a few rounds is corrected one joint at a time, which ends for a
positive definite ``A`` (Judice and Pires, Computers & Operations Research 21, 1994).
:func:`friction_feed_forward` is the torque a controller that knows the friction adds to overcome
it, and :class:`FrictionCompensator` keeps track of the direction to add it in.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Any, Final

import numpy as np
import torch
from numpy.typing import NDArray

from piginot.robotics.robot_model import RobotModel

if TYPE_CHECKING:
    from piginot.robotics.rigid_body import KinematicTree

FloatArray = NDArray[np.float64]
Tensor = torch.Tensor

FEED_FORWARD_SPEED: Final = 0.02
"""Planned joint speed (rad/s, m/s for sliders) at which the feed-forward reaches all of ``F``."""
INTENT_TIME_S: Final = 0.05
"""How long a planned joint acceleration counts towards where the joint is meant to go."""
_BLOCK_ROUNDS: Final = 10
_MAX_ROUNDS: Final = 2000


def solve_with_dry_friction(
    a: Tensor, r: Tensor, impulse_limit: Tensor
) -> tuple[Tensor, Tensor]:
    """Velocities ``(B, n)`` and friction impulses ``(B, n)`` of ``A v + p = r`` with dry friction.

    ``a`` is ``(B, n, n)``, ``r`` is ``(B, n)`` and ``impulse_limit`` (``dt F``, zero where a joint
    has no dry friction) is ``(n,)`` or ``(B, n)``.
    """
    limit = impulse_limit.expand_as(r)
    has = limit > 0.0
    free = torch.linalg.solve(a, r)
    if not bool(has.any()):
        return free, torch.zeros_like(r)
    diag = torch.diagonal(a, dim1=-2, dim2=-1)
    eye = torch.eye(a.shape[-1], dtype=a.dtype, device=a.device)

    def velocities(sign: Tensor) -> Tensor:
        """The velocities when joints with ``sign`` zero stick and the others see ``-L sign``."""
        slides = (~has | (sign != 0.0)).to(a.dtype)
        # Sticking joints drop out of the system with v = 0.
        reduced = a * slides[:, :, None] * slides[:, None, :] + eye * (
            1.0 - slides[:, :, None]
        )
        out: Tensor = torch.linalg.solve(reduced, (r - limit * sign) * slides)
        return out

    # Start with every joint sliding the way it would without friction.
    sign = torch.where(has, torch.sign(free), torch.zeros_like(free)).detach()
    order = torch.arange(1, a.shape[-1] + 1, device=a.device)
    for k in range(_MAX_ROUNDS):
        v = velocities(sign)
        # A slider that turned round sticks; a sticking joint asked for more than L slides.
        test = r - (a @ v[:, :, None])[..., 0] + diag * v
        new = torch.where(
            has & (test.abs() > limit), torch.sign(test), torch.zeros_like(sign)
        ).detach()
        wrong = new != sign
        if not bool(wrong.any()):
            return v, torch.where(
                has, r - (a @ v[:, :, None])[..., 0], torch.zeros_like(r)
            )
        if k >= _BLOCK_ROUNDS:
            # One joint at a time, and a slider that turned round first sticks.
            wrong &= order == (wrong * order).amax(dim=1, keepdim=True)
            new = torch.where(sign == 0.0, new, 0.0)
        sign = torch.where(wrong, new, sign)
    raise FloatingPointError(
        "the joint friction of a step did not settle; reduce dt_s or check the masses, "
        "inertias and friction values in the robot file"
    )


def friction_feed_forward(
    friction: FloatArray, planned_speed: FloatArray
) -> FloatArray:
    """Torque that overcomes the known dry friction in the direction the plan moves each joint.

    All of ``F`` from ``FEED_FORWARD_SPEED`` on, proportionally less below it, so a joint that is
    meant to stand still is not pushed back and forth.
    """
    return np.asarray(
        friction * np.clip(planned_speed / FEED_FORWARD_SPEED, -1.0, 1.0),
        dtype=np.float64,
    )


class FrictionCompensator:
    """The feed-forward of a controller that plans accelerations, for joints that may stick.

    The direction to push in is where the controller *means* to move each joint: its planned
    velocity changes summed over the last ``INTENT_TIME_S``. The measured velocity will not do,
    because a joint that sticks has none, and a single step's plan is too small to free it.
    """

    def __init__(self, friction: FloatArray) -> None:
        self.friction = np.asarray(friction, dtype=np.float64)
        self.intended: FloatArray | None = None

    def plan(self, speed: FloatArray, planned_change: FloatArray, dt_s: float) -> None:
        """Take in one step: the measured joint speed and the change the controller asks for."""
        before = speed if self.intended is None else self.intended
        leak = math.exp(-dt_s / INTENT_TIME_S)
        self.intended = np.asarray(
            leak * (before + planned_change) + (1.0 - leak) * speed, dtype=np.float64
        )

    def torque(self, speed: FloatArray) -> FloatArray:
        """The torque to add now; ``speed`` stands in until a step was planned."""
        return friction_feed_forward(
            self.friction, speed if self.intended is None else self.intended
        )


def friction_power(tree: KinematicTree, qd: FloatArray) -> FloatArray:
    """Heat (W) each joint's dry and viscous friction makes at joint velocities ``qd``."""
    return np.asarray(
        tree.friction.numpy() * np.abs(qd) + tree.damping.numpy() * qd * qd,
        dtype=np.float64,
    )


def friction_scope(model: RobotModel) -> str:
    """One sentence for a run's scope: what its joint friction is and what the controller knows."""
    if not any(j.friction > 0.0 for j in model.moving_joints):
        return "The robot has no dry joint friction, so none acts. "
    return "The joints' dry (Coulomb) friction acts, and the controller knows its exact values. "


def friction_summary(model: RobotModel) -> dict[str, Any]:
    """The joint friction a run used, per moving joint: N m and N m s/rad (N, N s/m for sliders)."""
    joints = model.moving_joints
    return {
        "applied": any(j.friction > 0.0 for j in joints),
        "coulomb": [float(j.friction) for j in joints],
        "viscous": [float(j.damping) for j in joints],
    }


__all__ = (
    "FEED_FORWARD_SPEED",
    "INTENT_TIME_S",
    "FrictionCompensator",
    "friction_feed_forward",
    "friction_power",
    "friction_scope",
    "friction_summary",
    "solve_with_dry_friction",
)
