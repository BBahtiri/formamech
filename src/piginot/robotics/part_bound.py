"""The stress limit of a mounted part as rows of the balance QP.

A humanoid's balance QP (:mod:`piginot.robotics.humanoid_balance`) chooses the joints' accelerations
every step. They load a part on one of its links: the twelve loads that fix the part's stress
(:mod:`piginot.fem.inertial_loads_3d`) are affine in them, and so is the stress. So the part's limit
becomes a few linear rows of that QP, and the robot moves its joints so that the part stays below it,
in the same solve that keeps the balance.

* **Nodes.** Only the nodes where the peak sits under thousands of loads are looked at, and the
  limit kept is lowered by what they miss (:func:`pick_nodes`).
* **Planes.** Von Mises stress is the length of a vector that is affine in the accelerations. At each
  of the most loaded nodes a plane touches the allowed ball in the direction of the stress. It cuts
  off nothing that is allowed. The stress turns little from one step to the next, so the direction
  that the last solution gives is nearly always good enough; when it is not, the step is solved once
  more with planes at the new stress too.
* **What cannot be kept.** A robot that slips or is pushed may have no way to keep its balance and
  the limit. The rows share one slack with a price, so the QP always has an answer, and the run
  says how often the limit had to give way.
* **Weight.** No motion of a joint takes the weight off for long, but falling does for a moment. So
  the QP is never asked for less stress than the part has in its pose at rest, and a little more
  (:data:`REST_ROOM`): a robot that may not add any at all cannot move its CoM, and falls.

What the QP plans is not all that the part feels: a foot that lands and a push from outside come on
top. The margin is for them.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Final, NamedTuple

import numpy as np
from numpy.typing import NDArray

from piginot.robotics.compiled import compiled
from piginot.robotics.rigid_body import STANDARD_GRAVITY_M_S2, KinematicTree
from piginot.robotics.tree_state import TreeState

if TYPE_CHECKING:
    from piginot.robotics.part_health import PartHealthModel

FloatArray = NDArray[np.float64]

PART_BOUND_SCHEMA: Final = "formamech.part-bound-v1"
PART_MARGIN_SHARE: Final = 0.15
"""Kept clear of the part's stress limit: a robot that lags its target or lands on a foot loads the
part more than the controller planned, and the part rings a little on top."""
PLANES: Final = 4
"""Nodes with a row in the QP, in the first solve of a step and again in the second."""
ROWS: Final = 2 * PLANES + 1
"""Rows of the part in the QP: the planes of both solves and the slack's own bound."""
SLACK_PRICE: Final = 100.0
"""Price of going over the limit kept, per share of the part's limit. Ten times the price kept the
plan closer to the limit but not the part: the CoM strayed three times as far, walks stopped, and a
robot that sways more puts its feet down harder."""
SLACK_CURVATURE: Final = 10.0
REST_ROOM: Final = 0.05
"""What the part may take beyond its stress at rest, as a share of that, whatever its limit. Walks
and pushes with no room at all ended in falls that did not happen without the part's limit; none did
with 5 %."""
SECOND_SOLVE: Final = 1.0e-3
"""Share of the limit by which the stress may pass what the first solve kept before a second."""

_PEAK_SHARE: Final = 0.99
_MOST_NODES: Final = 160
_LOADS: Final = 4096


def scaled_deviator(stress: FloatArray) -> FloatArray:
    """Voigt stresses ``(..., 6)`` as five numbers whose length is the von Mises stress."""
    xx, yy, zz, yz, xz, xy = np.moveaxis(stress, -1, 0)
    root3 = math.sqrt(3.0)
    out: FloatArray = np.stack(
        [
            xx - 0.5 * (yy + zz),
            0.5 * root3 * (yy - zz),
            root3 * yz,
            root3 * xz,
            root3 * xy,
        ],
        axis=-1,
    )
    return out


def pick_nodes(
    every: FloatArray, loads: Callable[[int], FloatArray]
) -> tuple[list[int], float]:
    """The few nodes that reach the peak stress of all, and the share of it they reach at least.

    ``every`` is the scaled deviatoric stress ``(12, nodes, 5)`` per unit of each load and
    ``loads(seed)`` gives load vectors ``(B, 12)`` spread over what the part may see. Nodes are taken
    in where the peak sits until they reach 99 % of it under every load, and are then judged on loads
    that did not choose them, too.
    """

    def peaks(seed: int) -> tuple[FloatArray, FloatArray, NDArray[np.int64]]:
        """Loads, the part's peak stress under each, and the node where it sits."""
        c = loads(seed)
        top, where = np.empty(len(c)), np.empty(len(c), dtype=np.int64)
        for start in range(0, len(c), 64):
            field = np.tensordot(c[start : start + 64], every, axes=1)
            size = np.linalg.norm(field, axis=2)
            node = np.argmax(size, axis=1)
            where[start : start + 64] = node
            top[start : start + 64] = size[np.arange(len(size)), node]
        return c, top, where

    def reached(c: FloatArray, nodes: Sequence[int]) -> FloatArray:
        field = np.tensordot(c, every[:, list(nodes)], axes=1)
        out: FloatArray = np.linalg.norm(field, axis=2).max(axis=1)
        return out

    c, top, where = peaks(0)
    kept = [int(where[int(np.argmax(top))])]
    found = reached(c, kept)
    while len(kept) < _MOST_NODES:
        worst = int(np.argmin(found / top))
        if found[worst] >= _PEAK_SHARE * top[worst]:
            break
        kept.append(int(where[worst]))
        found = np.maximum(found, reached(c, kept[-1:]))
    fresh, fresh_top, _ = peaks(1)
    share = min(
        float(np.min(found / top)), float(np.min(reached(fresh, kept) / fresh_top))
    )
    return kept, share


def any_motion(seed: int) -> FloatArray:
    """Loads on a part that is thrown about in any pose, from hardly to 3 g."""
    from piginot.fem.inertial_loads_3d import load_coefficients

    rng = np.random.default_rng(seed)
    way = rng.normal(size=(_LOADS, 3))
    way /= np.linalg.norm(way, axis=1)[:, None]
    g = abs(float(STANDARD_GRAVITY_M_S2[2]))
    force = g * (0.3 + 2.7 * rng.random((_LOADS, 1))) * way
    alpha = 40.0 * rng.random((_LOADS, 1)) * rng.normal(size=(_LOADS, 3))
    omega = 3.0 * rng.random((_LOADS, 1)) * rng.normal(size=(_LOADS, 3))
    return load_coefficients(omega, alpha, force)


@compiled
def _stress_now(
    turn: FloatArray,
    place: FloatArray,
    moves: FloatArray,
    motion: FloatArray,
    velocity: FloatArray,
    drift: FloatArray,
    gravity: FloatArray,
    per_load: FloatArray,
) -> tuple[FloatArray, FloatArray, FloatArray]:
    """The nodes' stress at rest and at ``qdd = 0``, and how the part moves with each joint.

    ``turn`` takes the part's axes to the world's and ``place`` is its origin from the common point
    of the spatial vectors. ``per_load`` ``(12, 5 P)`` is the stress for a unit of each load. The
    last result holds the angular and the linear acceleration of the part's origin, in its own
    axes, per unit of each joint's: ``(6, n)``.
    """
    n = motion.shape[0]
    back = turn.T.copy()
    x, y, z = place[0], place[1], place[2]
    lever = np.array(
        [[0.0, z, -y], [-z, 0.0, x], [y, -x, 0.0]]
    )  # v x place = lever @ v
    spin = motion[:, :3].copy() * moves.reshape(-1, 1)
    swing = motion[:, 3:].copy() * moves.reshape(-1, 1) + spin @ lever.T.copy()
    slopes = np.zeros((6, n))
    slopes[:3] = back @ spin.T.copy()
    slopes[3:] = back @ swing.T.copy()
    omega, alpha = velocity[:3].copy(), drift[:3].copy()
    speed = velocity[3:] + lever @ omega
    a, b, c = omega[0], omega[1], omega[2]
    whirl = np.array(
        [[0.0, -c, b], [c, 0.0, -a], [-b, a, 0.0]]
    )  # omega x v = whirl @ v
    force = drift[3:] + lever @ alpha + whirl @ speed - gravity
    w, e = back @ omega, back @ alpha
    loads = np.zeros((2, 12))
    loads[0, :3] = -(back @ gravity)
    loads[1, :3] = back @ force
    square = (w * w).sum()
    for i in range(3):
        for j in range(3):
            loads[1, 3 + 3 * i + j] = w[i] * w[j]
        loads[1, 3 + 4 * i] -= square
    loads[1, 4] -= e[2]
    loads[1, 5] += e[1]
    loads[1, 6] += e[2]
    loads[1, 8] -= e[0]
    loads[1, 9] -= e[1]
    loads[1, 10] += e[0]
    stress = loads @ per_load
    return stress[0].copy(), stress[1].copy(), slopes


@compiled
def _planes(
    base: FloatArray,
    per_motion: FloatArray,
    slopes: FloatArray,
    stress: FloatArray,
    allowed: float,
    count: int,
) -> tuple[FloatArray, FloatArray]:
    """Rows and upper bounds on ``qdd`` that touch the allowed ball at the most loaded nodes.

    Always ``count`` rows; one without a node, or at a node without stress, holds for anything.
    """
    nodes = base.size // 5
    rows = np.zeros((count, slopes.shape[1]))
    most = np.full(count, np.inf)
    by_node = stress.reshape(nodes, 5)
    size = np.sqrt((by_node * by_node).sum(axis=1))
    # Equal to a billionth counts as equal, so that rounding does not choose between mirror images.
    order = np.sort(
        np.argsort(-np.rint(1.0e9 * size), kind="mergesort")[: min(count, nodes)]
    )
    for k in range(order.size):
        node = int(order[k])
        if size[node] <= 0.0:
            continue
        toward = by_node[node] / size[node]
        lean = per_motion[:, 5 * node : 5 * node + 5].copy() @ toward
        rows[k] = lean @ slopes
        most[k] = allowed - (base[5 * node : 5 * node + 5] * toward).sum()
    return rows, most


def _largest(stress: FloatArray) -> float:
    by_node = stress.reshape(-1, 5)
    return float(np.sqrt((by_node * by_node).sum(axis=1)).max())


class PartNow(NamedTuple):
    """The part at one state of the robot; stresses are shares of its limit, five numbers a node."""

    base: FloatArray  # (5 P,) with the joints' accelerations at zero
    slopes: FloatArray  # (6, n) how the part's own acceleration changes with them
    allowed: float  # the share the controller may load it to


@dataclass(frozen=True)
class PartBound:
    """The part a robot carries and the stress its controller keeps it below."""

    link: str
    material: str
    limit_mpa: float
    held_mpa: float
    margin_share: float
    peak_share: float  # what the nodes kept reach of the peak of all, at least
    carried_kg: float
    nodes_mm: FloatArray  # (P, 3) in the part's frame
    stress: FloatArray  # (12, P, 5) MPa per unit of each load; its length is von Mises
    mesh_sha256: str
    provenance: Mapping[str, Any]

    def document(self) -> dict[str, Any]:
        return {
            "schema": PART_BOUND_SCHEMA,
            "link": self.link,
            "material": self.material,
            "limit_mpa": self.limit_mpa,
            "held_mpa": self.held_mpa,
            "margin_share": self.margin_share,
            "peak_share": self.peak_share,
            "carried_kg": self.carried_kg,
            "nodes_mm": self.nodes_mm.tolist(),
            "stress": self.stress.tolist(),
            "mesh_sha256": self.mesh_sha256,
            "provenance": dict(self.provenance),
        }

    @staticmethod
    def from_document(doc: Mapping[str, Any]) -> PartBound:
        if doc.get("schema") != PART_BOUND_SCHEMA:
            raise ValueError("this is not a part's stress limit for the controller")
        bound = PartBound(
            link=str(doc["link"]),
            material=str(doc["material"]),
            limit_mpa=float(doc["limit_mpa"]),
            held_mpa=float(doc["held_mpa"]),
            margin_share=float(doc["margin_share"]),
            peak_share=float(doc["peak_share"]),
            carried_kg=float(doc["carried_kg"]),
            nodes_mm=np.array(doc["nodes_mm"], dtype=np.float64).reshape(-1, 3),
            stress=np.array(doc["stress"], dtype=np.float64).reshape(12, -1, 5),
            mesh_sha256=str(doc["mesh_sha256"]),
            provenance=dict(doc["provenance"]),
        )
        if not 0.0 < bound.held_mpa <= bound.limit_mpa < math.inf:
            raise ValueError("the part needs 0 < held_mpa <= limit_mpa")
        if (
            bound.stress.size == 0
            or bound.stress.shape[1] != len(bound.nodes_mm)
            or not bool(np.all(np.isfinite(bound.stress)))
        ):
            raise ValueError("the part needs finite stresses at one node or more")
        return bound


def build_part_bound(
    part: PartHealthModel, link: str, *, margin_share: float = PART_MARGIN_SHARE
) -> PartBound:
    """The limit of ``part``, fixed to ``link``, for the balance QP.

    The controller keeps ``margin_share`` of the limit clear, and what the nodes it looks at may
    miss of the peak.
    """
    if not 0.0 <= margin_share < 0.9:
        raise ValueError("the part's margin must be in [0, 0.9)")
    every = scaled_deviator(part.basis.stress[:, part.evaluated])
    kept, share = pick_nodes(every, any_motion)
    limit = part.spec.stress_limit_mpa
    return PartBound(
        link=link,
        material=part.material.name,
        limit_mpa=limit,
        held_mpa=limit * share * (1.0 - margin_share),
        margin_share=float(margin_share),
        peak_share=share,
        carried_kg=round(1000.0 * part.basis.payload_t, 9),
        nodes_mm=part.basis.positions_mm[part.evaluated][kept],
        stress=every[:, kept],
        mesh_sha256=str(part.provenance.get("mesh_sha256", "")),
        provenance=dict(part.provenance),
    )


class PartRows:
    """A :class:`PartBound` on one robot: where the part is, how loaded, and its rows of the QP."""

    def __init__(self, bound: PartBound, tree: KinematicTree) -> None:
        frame = tree.frames[bound.link]
        if frame.body < 0:
            raise ValueError(f"the part on {bound.link!r} does not move with the robot")
        self.bound = bound
        self.body = frame.body
        self.rotation = np.array(frame.offset.r, dtype=np.float64).reshape(3, 3)
        self.position = np.array(frame.offset.p, dtype=np.float64)
        self.moves = np.ascontiguousarray(
            tree._ancestors.numpy()[frame.body], dtype=np.float64
        )
        self.held = bound.held_mpa / bound.limit_mpa
        shares = bound.stress / bound.limit_mpa
        self.per_load = np.ascontiguousarray(shares.reshape(12, -1))
        # Three angular accelerations, then three linear ones, as loads.
        unit = np.zeros((6, 12))
        unit[0, 8], unit[0, 10] = -1.0, 1.0
        unit[1, 5], unit[1, 9] = 1.0, -1.0
        unit[2, 4], unit[2, 6] = -1.0, 1.0
        unit[3:, :3] = np.eye(3)
        self.per_motion = np.ascontiguousarray(unit @ self.per_load)
        self._gravity = np.array(STANDARD_GRAVITY_M_S2, dtype=np.float64)

    def now(self, state: TreeState) -> PartNow:
        turn = state.body_rotation[self.body]
        rest, base, slopes = _stress_now(
            np.ascontiguousarray(turn @ self.rotation),
            state.body_position_m[self.body]
            + turn @ self.position
            - np.asarray(state.origin_m),
            self.moves,
            state.joint_motion,
            state.body_velocity[self.body].copy(),
            state.body_drift[self.body].copy(),
            self._gravity,
            self.per_load,
        )
        allowed = max(self.held, (1.0 + REST_ROOM) * _largest(rest))
        return PartNow(base, slopes, allowed)

    def stress(self, now: PartNow, qdd: FloatArray) -> FloatArray:
        """Every node's stress for the joint accelerations ``qdd``, as :class:`PartNow` has it."""
        out: FloatArray = now.base + (now.slopes @ qdd) @ self.per_motion
        return out

    def largest(self, stress: FloatArray) -> float:
        """The von Mises stress of the most loaded node."""
        return _largest(stress)

    def planes(self, now: PartNow, stress: FloatArray) -> tuple[FloatArray, FloatArray]:
        """The rows on ``qdd`` and their upper bounds, for a solution with ``stress``."""
        return _planes(
            now.base, self.per_motion, now.slopes, stress, now.allowed, PLANES
        )


__all__ = (
    "PART_BOUND_SCHEMA",
    "PART_MARGIN_SHARE",
    "PLANES",
    "REST_ROOM",
    "ROWS",
    "SECOND_SOLVE",
    "SLACK_CURVATURE",
    "SLACK_PRICE",
    "PartBound",
    "PartNow",
    "PartRows",
    "build_part_bound",
    "any_motion",
    "pick_nodes",
    "scaled_deviator",
)
