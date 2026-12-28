"""How many steps does the part on a robot last, over walks that differ?

:mod:`~piginot.robotics.part_health` counts the damage of one walk and repeats it over the
service life. A robot does not walk like that: it carries more or less, takes longer or quicker
steps, and gets pushed. An S-N curve is steep, so a tenth more stress takes about two thirds of
the life, and the few hard walks decide how long the part lasts.

:func:`part_life` therefore walks the robot many times. Each walk has its own payload, step
length, pace and push, spread evenly over the ranges that the person gives. Every walk is the
same free-floating walk with the same controller as :func:`~piginot.robotics.humanoid_walk.walk_run`,
and the part's stress comes from the motion of its link as in ``part_health``.

* **One place, all walks.** Damage adds up where it is done. The walks' damage is summed at the
  same node and on the same plane, and the worst of these sums is the life of the part.
* **Cycles from one walk to the next.** The part unloads and loads again when the payload
  changes. So the life counts the cycles of all walks one after the other, not only inside each.
* **How sure it is.** The walks are drawn again and again from those that were walked
  (bootstrap), which gives the range in which the life likely lies for walks like these.

The verdict is fail-closed. ``FAIL``: a walk takes the part over its stress limit, or the damage
is over its budget. ``REFUSED``: the evidence of a walk does not hold (see ``part_health``),
fewer than two thirds of the walks got there, or the likely range crosses the budget. Else ``PASS``.

Claim: numerical results of the FEM model of the part on the rigid-body model of the robot, for
walks inside the ranges given. Not a prediction for other motions, and not a physical test.
"""

from __future__ import annotations

import math
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Any, Final

import numpy as np
from numpy.typing import NDArray

from piginot.certify.load_cycles import MOST_COUNTED
from piginot.robotics.humanoid_balance import Push, _sha
from piginot.robotics.humanoid_walk import (
    GaitSpec,
    Payload,
    WalkSetup,
    set_up_walk,
    simulate_walk,
)
from piginot.robotics.part_bound import build_part_bound
from piginot.robotics.part_health import (
    PLANE_NORMALS,
    SOFTER_MOUNT,
    STRESS_JUMP_TOLERANCE,
    VIBRATION_TOLERANCE,
    PartHealthModel,
    PartStressGate,
    felt_loads,
    part_health_report,
    plane_damage,
)
from piginot.robotics.robot_model import RobotModel
from piginot.robotics.robot_runs import PART_LINK_NAME

FloatArray = NDArray[np.float64]
Span = tuple[float, float]

PART_LIFE_SCHEMA: Final = "formamech.part-life-v1"
#: Share of the walks that has to get there for a verdict.
ENOUGH_WALKS: Final = 2.0 / 3.0
FEWEST_WALKS: Final = 8
#: The likely range of the life leaves out this share of the draws at each end.
_TAIL: Final = 0.05
_DRAWS: Final = 2000
#: Places where all walks are counted one after the other.
_WORST_PLACES: Final = 6
_PRIMES: Final = (2, 3, 5, 7, 11, 13)


@dataclass(frozen=True, slots=True)
class WalkRanges:
    """Between which values the walks differ. A range with equal ends does not vary."""

    payload_kg: Span
    step_length_m: Span
    single_support_s: Span
    push_n: float  # the hardest push; each walk has one between none and this
    push_link: str
    push_duration_s: float = 0.1
    push_point_m: tuple[float, float, float] = (0.0, 0.0, 0.0)

    def __post_init__(self) -> None:
        for name in ("payload_kg", "step_length_m", "single_support_s"):
            low, high = getattr(self, name)
            if not (math.isfinite(low) and math.isfinite(high) and low <= high):
                raise ValueError(f"{name} needs a lowest value and one not below it")
        if self.payload_kg[0] < 0.0 or self.payload_kg[1] > 100.0:
            raise ValueError("payload_kg must be from 0 to 100 kg")
        if not 0.0 <= self.push_n <= 5000.0:
            raise ValueError("push_n must be from 0 to 5000 N")
        if not 0.0 < self.push_duration_s <= 2.0:
            raise ValueError("push_duration_s must be above 0 and at most 2 s")


@dataclass(frozen=True, slots=True)
class DrawnWalk:
    """One of the walks: what the robot carries, how it steps and how it is pushed."""

    payload_kg: float
    step_length_m: float
    single_support_s: float
    push_n: float
    push_direction_deg: float
    #: When the push comes, as a share of the time from the first lift-off to the last landing.
    push_at: float

    def push(self, setup: WalkSetup, ranges: WalkRanges) -> Push | None:
        if self.push_n <= 0.0:
            return None
        begins = setup.plan.steps[0].liftoff_s
        ends = setup.plan.steps[-1].touchdown_s - ranges.push_duration_s
        way = math.radians(self.push_direction_deg)
        return Push(
            link=ranges.push_link,
            force_n=(self.push_n * math.cos(way), self.push_n * math.sin(way), 0.0),
            start_s=round(begins + self.push_at * max(ends - begins, 0.0), 3),
            duration_s=ranges.push_duration_s,
            point_m=ranges.push_point_m,
        )


def draw_walks(ranges: WalkRanges, count: int, seed: int = 0) -> list[DrawnWalk]:
    """``count`` walks spread evenly over the ranges, the same ones for the same ``seed``.

    A Halton sequence with a random shift: each range is covered evenly, also together with the
    others, where plain random numbers would leave gaps with so few walks.
    """
    shift = np.random.default_rng(seed).random(len(_PRIMES))

    def share(k: int, dimension: int) -> float:
        base, scale, out = _PRIMES[dimension], 1.0, float(shift[dimension])
        while k:
            scale /= base
            k, digit = divmod(k, base)
            out += digit * scale
        return out % 1.0

    def within(span: Span, at: float) -> float:
        value = round(span[0] + at * (span[1] - span[0]), 5)
        return min(max(value, span[0]), span[1])

    return [
        DrawnWalk(
            payload_kg=within(ranges.payload_kg, share(k, 0)),
            step_length_m=within(ranges.step_length_m, share(k, 1)),
            single_support_s=round(within(ranges.single_support_s, share(k, 2)), 3),
            push_n=round(ranges.push_n * share(k, 3), 2),
            push_direction_deg=round(360.0 * share(k, 4), 1),
            push_at=round(share(k, 5), 4),
        )
        for k in range(1, count + 1)
    ]


def middle_walk(ranges: WalkRanges) -> DrawnWalk:
    """The one walk that a single check would take: the middle of the ranges and no push."""
    return DrawnWalk(
        payload_kg=round(sum(ranges.payload_kg) / 2.0, 5),
        step_length_m=round(sum(ranges.step_length_m) / 2.0, 5),
        single_support_s=round(sum(ranges.single_support_s) / 2.0, 3),
        push_n=0.0,
        push_direction_deg=0.0,
        push_at=0.0,
    )


@dataclass(frozen=True, slots=True)
class PartWithPayload:
    """The part's stress model for any mass on it, from the lightest to the heaviest of a few that
    were solved (:func:`payloads_to_solve`).

    The mass adds its weight and inertia to the loads and nothing to the stiffness, so stress and
    deflection go in a straight line with it. What rings after each load follows from that: the
    load's work is a square and what moves with it a cube of the mass, which four masses fix. The
    part's first natural frequency ``f`` is neither. By Rayleigh's quotient ``1 / f^2`` is the
    largest of many straight lines in the mass, one for each shape the part can take, so a straight
    line between two solved masses gives an ``f`` that is never too high.
    """

    solved: tuple[PartHealthModel, ...]  # the lightest payload first

    @property
    def heavy(self) -> PartHealthModel:
        return self.solved[-1]

    def at(self, payload_kg: float) -> PartHealthModel:
        if len(self.solved) == 1:  # the part itself carries the same in every walk
            return self.heavy
        mass_t = payload_kg * 1.0e-3
        masses = np.array([m.basis.payload_t for m in self.solved])
        if not masses[0] <= mass_t * (1.0 + 1.0e-9) or not mass_t <= masses[-1] * (
            1.0 + 1.0e-9
        ):
            raise ValueError(
                f"the part was not solved for a payload of {payload_kg:g} kg"
            )
        k = int(np.clip(np.searchsorted(masses, mass_t), 1, len(masses) - 1))
        a, b = self.solved[k - 1].basis, self.solved[k].basis
        share = (mass_t - a.payload_t) / (b.payload_t - a.payload_t)
        # Lagrange's polynomial through all solved masses.
        weights = np.array(
            [
                np.prod(
                    np.delete(mass_t - masses, j) / np.delete(masses[j] - masses, j)
                )
                for j in range(len(masses))
            ]
        )
        work = np.array([m.basis.load_work_n_mm for m in self.solved])
        moving = (
            work / np.array([m.basis.load_frequencies_hz for m in self.solved]) ** 2
        )
        basis = replace(
            b,
            stress=a.stress + share * (b.stress - a.stress),
            displacement_mm=a.displacement_mm
            + share * (b.displacement_mm - a.displacement_mm),
            payload_t=mass_t,
            first_frequency_hz=_between(
                a.first_frequency_hz, b.first_frequency_hz, share
            ),
            load_frequencies_hz=np.sqrt((weights @ work) / (weights @ moving)),
            load_work_n_mm=weights @ work,
        )
        return replace(self.heavy, basis=basis)


def payloads_to_solve(most_kg: float) -> tuple[float, ...]:
    """The payloads that :class:`PartWithPayload` needs for all from none to ``most_kg``."""
    return (
        (0.0, most_kg / 3.0, 2.0 * most_kg / 3.0, most_kg) if most_kg > 0.0 else (0.0,)
    )


def _between(
    light_hz: float | None, heavy_hz: float | None, share: float
) -> float | None:
    if light_hz is None or heavy_hz is None:
        return None
    return float(((1.0 - share) / light_hz**2 + share / heavy_hz**2) ** -0.5)


@dataclass(frozen=True, slots=True, eq=False)
class _Walked:
    walk: DrawnWalk
    push: Push | None
    on_part_kg: float  # none when the robot carries the payload elsewhere
    run: dict[str, Any]
    felt: FloatArray  # (T, 12) loads on the part with its own vibration
    health: dict[str, Any]
    seconds: float  # from the first lift-off to the last landing

    @property
    def steps(self) -> int:
        return int(self.run["steps_completed"])

    @property
    def softer_mount_changes(self) -> float:
        """How much the peak stress would change on a softer mount with less damping."""
        return float(self.health["evidence"]["softer_mount_changes"])

    @property
    def counts(self) -> bool:
        """Whether its damage counts. What a fall does to the part is not in this model."""
        return self.run["fell"] is None and self.steps > 0


def _capped(steps: float) -> float:
    return min(steps, MOST_COUNTED)


def part_life(
    model: RobotModel,
    part: PartWithPayload,
    ranges: WalkRanges,
    *,
    setup: Mapping[str, Any],
    payload_link: str,
    payload_offset_m: tuple[float, float, float] = (0.0, 0.0, 0.0),
    gate_m: float = 0.02,
    controller_margin: float | None = None,
    walks: int = 24,
    seed: int = 0,
    stop_at: float = math.inf,
    clock: Callable[[], float] = time.perf_counter,
) -> dict[str, Any]:
    """Walk ``model`` with the part on it ``walks`` times and add up what they do to the part.

    ``setup``: the arguments of :func:`~piginot.robotics.humanoid_walk.set_up_walk` that all walks
    share. With ``controller_margin`` the balance controller keeps the part below its stress limit
    in every walk, less this share. ``stop_at``: a reading of ``clock`` after which no walk starts;
    the walks done by then count.
    """
    began = clock()
    if not FEWEST_WALKS <= walks <= 200:
        raise ValueError(f"walks must be from {FEWEST_WALKS} to 200")
    if not any(p.link == PART_LINK_NAME for p in model.mounted_parts):
        raise ValueError(
            "no part is mounted on this robot: mount the meshed part with "
            "robotics.mount_part_on_robot first"
        )
    gait: GaitSpec = setup.get("gait") or GaitSpec()
    dt_s = float(setup.get("dt_s", 0.002))
    on_part = payload_link == PART_LINK_NAME

    def go(walk: DrawnWalk) -> _Walked:
        try:
            ready = set_up_walk(
                model,
                **{
                    **setup,
                    "gait": replace(
                        gait,
                        step_length_m=walk.step_length_m,
                        single_support_s=walk.single_support_s,
                    ),
                    "payload": Payload(payload_link, walk.payload_kg, payload_offset_m)
                    if walk.payload_kg > 0.0
                    else None,
                },
            )
        except ValueError as exc:
            raise ValueError(
                f"a walk with {1000.0 * walk.step_length_m:g} mm steps, "
                f"{walk.single_support_s:g} s on one foot and {walk.payload_kg:g} kg cannot "
                f"be planned: {exc}"
            ) from exc
        on_part_kg = walk.payload_kg if on_part else 0.0
        there = part.at(on_part_kg)
        gate = PartStressGate(model=there, tree=ready.robot.tree, link=PART_LINK_NAME)
        push = walk.push(ready, ranges)
        run = simulate_walk(
            ready.plant(),
            ready.q0,
            ready.plan,
            effort_limits=ready.robot.effort,
            dt_s=dt_s,
            gate_m=gate_m,
            part_gate=gate,
            part_bound=None
            if controller_margin is None
            else build_part_bound(
                there, PART_LINK_NAME, margin_share=controller_margin
            ),
            push=push,
        )
        loads = gate.coefficients()
        done = int(run["steps_completed"])
        health = part_health_report(
            there, loads, gate.times_s, dt_s=dt_s, steps_completed=max(done, 1)
        )
        plan = ready.plan.steps
        seconds = plan[done - 1].touchdown_s - plan[0].liftoff_s if done else 0.0
        felt, _ = felt_loads(loads, dt_s, there.basis.load_frequencies_hz)
        return _Walked(walk, push, on_part_kg, run, felt, health, seconds)

    single = go(middle_walk(ranges))
    done: list[_Walked] = []
    longest = clock() - began
    for walk in draw_walks(ranges, walks, seed):
        started = clock()
        if started + longest > stop_at:
            break
        done.append(go(walk))
        longest = max(longest if len(done) > 1 else 0.0, clock() - started)
    counted = [w for w in done if w.counts]
    if len(counted) < FEWEST_WALKS:
        raise ValueError(
            f"only {len(counted)} of the {len(done)} walks that were tried got a step done "
            f"without a fall, and a life needs at least {FEWEST_WALKS}"
            + (
                f". The time of the call ended after {len(done)} of {walks} walks"
                if len(done) < walks
                else ": give shorter steps, a lighter payload or a weaker push"
            )
        )
    doc = _report(model, part, ranges, single, done, counted, asked=walks, seed=seed)
    doc["payload_link"] = payload_link
    doc["steps_per_walk"] = gait.steps
    doc["wall_time_s"] = round(clock() - began, 3)
    doc["receipt_sha256"] = _sha(doc)
    return doc


@dataclass(frozen=True, slots=True)
class _Damage:
    """What the walks do to the part, at the node and on the plane where they do the most."""

    node: int
    plane: int
    per_walk: FloatArray  # (W,)
    total: float  # of all walks one after the other
    low: float  # likely range of the damage per step
    high: float
    per_step: float


def _add_up(part: PartWithPayload, counted: Sequence[_Walked], seed: int) -> _Damage:
    basis = part.heavy.basis
    spec = part.heavy.spec.fatigue
    nodes = sorted(
        {int(w.health["fatigue"]["node"]) for w in counted}
        | {int(w.health["peak"]["node"]) for w in counted}
    )
    rows = np.searchsorted(basis.corner_nodes, nodes)
    histories: list[FloatArray] = []  # one (T, places, 6) for each walk
    for w in counted:
        stress = part.at(w.on_part_kg).basis.stress[:, rows, :]
        histories.append(np.einsum("tk,knv->tnv", w.felt, stress))
    done = np.array(
        [
            [[d for d, _, _ in plane_damage(h[:, n], spec)] for n in range(len(rows))]
            for h in histories
        ]
    )  # (W, places, planes)
    steps = np.array([w.steps for w in counted], dtype=np.float64)
    summed = done.sum(axis=0)
    # The cycles from one walk to the next count too, so the walks go one after the other.
    places = np.argsort(-np.nan_to_num(summed.max(axis=1), posinf=np.finfo(float).max))
    best = (-1.0, 0, 0)
    for n in places[:_WORST_PLACES].tolist():
        joined = plane_damage(np.concatenate([h[:, n] for h in histories]), spec)
        for p, (damage, _, _) in enumerate(joined):
            # Never less than the walks on their own.
            best = max(best, (max(damage, float(summed[n, p])), n, p))
    total, n, p = best
    per_step = total / float(steps.sum())
    if not math.isfinite(total):
        return _Damage(nodes[n], p, done[:, n, p], total, total, total, total)
    if total <= 0.0:
        return _Damage(nodes[n], p, done[:, n, p], 0.0, 0.0, 0.0, 0.0)
    picks = np.random.default_rng(seed).multinomial(
        len(counted), np.full(len(counted), 1.0 / len(counted)), size=_DRAWS
    )
    drawn = (picks @ done.reshape(len(counted), -1)).max(axis=1) / (picks @ steps)
    between = total / max(float(summed[n, p]), 1.0e-300)
    low, high = np.quantile(drawn, [_TAIL, 1.0 - _TAIL]) * between
    return _Damage(
        node=nodes[n],
        plane=p,
        per_walk=done[:, n, p],
        total=total,
        low=min(float(low), per_step),
        high=max(float(high), per_step),
        per_step=per_step,
    )


def _wear(
    ranges: WalkRanges, counted: Sequence[_Walked], damage: FloatArray
) -> list[dict[str, Any]]:
    """How closely the damage of a step goes with what differs between the walks."""
    from scipy.stats import rankdata  # type: ignore[import-untyped]

    steps = np.array([w.steps for w in counted], dtype=np.float64)
    each = rankdata(damage / steps)
    # Beyond this, 19 of 20 sets of walks without any link would show less.
    clear = 1.96 / math.sqrt(max(len(counted) - 1, 1))
    out = []
    for name, span in (
        ("payload_kg", ranges.payload_kg),
        ("step_length_m", ranges.step_length_m),
        ("single_support_s", ranges.single_support_s),
        ("push_n", (0.0, ranges.push_n)),
    ):
        if span[1] <= span[0]:
            continue
        values = rankdata([getattr(w.walk, name) for w in counted])
        rho = 0.0
        if np.ptp(each) > 0.0 and np.ptp(values) > 0.0:
            rho = float(np.corrcoef(values, each)[0, 1])
        out.append(
            {"what": name, "rank_correlation": round(rho, 3), "clear": abs(rho) > clear}
        )
    return sorted(out, key=lambda r: -abs(float(r["rank_correlation"])))


def _report(
    model: RobotModel,
    part: PartWithPayload,
    ranges: WalkRanges,
    single: _Walked,
    done: Sequence[_Walked],
    counted: Sequence[_Walked],
    *,
    asked: int,
    seed: int,
) -> dict[str, Any]:
    spec = part.heavy.spec
    damage = _add_up(part, counted, seed)
    service = spec.service_steps
    budget = spec.max_damage
    got_there = sum(bool(w.run["walked"]) for w in done)
    fell = sum(w.run["fell"] is not None for w in done)
    hardest = max(counted, key=lambda w: float(w.health["peak"]["utilisation"]))
    failed: list[str] = []
    refused: list[str] = []
    warnings: list[str] = list(part.heavy.notes)

    peak = hardest.health["peak"]
    if peak["utilisation"] > 1.0:
        over = sum(float(w.health["peak"]["utilisation"]) > 1.0 for w in counted)
        failed.append(
            f"{over} of {len(counted)} walks take the part over its stress limit of "
            f"{spec.stress_limit_mpa:.4g} MPa, up to {peak['von_mises_mpa']:.4g} MPa"
        )
    spent = damage.per_step * service
    likely = (damage.low * service, damage.high * service)
    if spent > budget:
        failed.append(
            f"the fatigue damage over {service:.3g} steps is "
            + ("beyond 1 in a single cycle" if math.isinf(spent) else f"{spent:.3g}")
            + f", above the budget {budget:g}"
        )
    elif likely[1] > budget:
        refused.append(
            f"the fatigue damage over {service:.3g} steps is likely between {likely[0]:.2g} "
            f"and {likely[1]:.2g}, on both sides of the budget {budget:g}. More walks make "
            "that range narrower"
        )

    jump = max(float(w.health["evidence"]["stress_jump_rel"]) for w in counted)
    if jump > STRESS_JUMP_TOLERANCE:
        refused.append(
            f"the stress at the hotspot is not resolved: the elements that meet there differ "
            f"by up to {100.0 * jump:.0f}% (limit {100.0 * STRESS_JUMP_TOLERANCE:.0f}%). "
            "Refine the mesh there, or round a sharp corner"
        )
    ringing = max(counted, key=lambda w: abs(w.softer_mount_changes))
    changes = ringing.softer_mount_changes
    unsure = sum(abs(w.softer_mount_changes) > VIBRATION_TOLERANCE for w in counted)
    if unsure:
        rung, at_hz = ringing.health, ringing.health["part"]["first_frequency_hz"]
        refused.append(
            f"in {unsure} of {len(counted)} walks the part rings with its load: with "
            f"{ringing.on_part_kg:.3g} kg on it"
            + ("" if at_hz is None else f", at {at_hz:.4g} Hz")
            + f", its peak stress is {rung['peak']['von_mises_mpa']:.4g} MPa, and "
            f"{rung['evidence']['on_a_softer_mount_mpa']:.4g} MPa on a mount that is "
            f"{100.0 * (1.0 - SOFTER_MOUNT):.0f}% softer in frequency, with half the damping. "
            "Nobody has measured either. Stiffen the part, or model it as a flexible body "
            "(robotics.reduce_flexible_part)"
        )
    softest = max(
        (w.health["evidence"]["on_a_softer_mount_mpa"] for w in counted), default=0.0
    )
    if not unsure and peak["utilisation"] <= 1.0 and softest > spec.stress_limit_mpa:
        refused.append(
            f"the part rings with its load: on a mount that is "
            f"{100.0 * (1.0 - SOFTER_MOUNT):.0f}% softer in frequency, with half the damping, "
            f"its peak stress would go to {softest:.4g} MPa, over the limit "
            f"{spec.stress_limit_mpa:.4g} MPa. Stiffen the part, or give it a wider margin"
        )
    if got_there < ENOUGH_WALKS * len(done):
        refused.append(
            f"only {got_there} of {len(done)} walks got there ({fell} fell), so the walks "
            "that count are the easy ones: give shorter steps, a lighter payload or a weaker "
            "push"
        )
    elif fell:
        warnings.append(
            f"{fell} of {len(done)} walks fell. What a fall does to the part is not counted."
        )
    if len(done) < asked:
        warnings.append(
            f"The time of the call ended after {len(done)} of the {asked} walks."
        )

    finite = damage.per_walk[np.isfinite(damage.per_walk)]
    total = float(finite.sum())
    shares = (
        np.where(np.isfinite(damage.per_walk), damage.per_walk, total)
        / max(total, 1.0e-300)
        if total > 0.0
        else np.zeros(len(counted))
    )
    # Beyond what is counted, no other set of walks would change the answer.
    settled = damage.high * MOST_COUNTED <= 1.0
    if float(shares.max(initial=0.0)) > 0.5 and not failed and not settled:
        warnings.append(
            f"One walk does {100.0 * float(shares.max()):.0f}% of the damage, so the life can "
            "change a lot with other walks. More walks make it firmer."
        )
    share_of = dict(zip(map(id, counted), shares.tolist(), strict=True))

    def life(per_step: float) -> float | None:
        """Steps until a crack, none when the first cycle is too much."""
        if not math.isfinite(per_step):
            return None
        return MOST_COUNTED if per_step <= 0.0 else _capped(1.0 / per_step)

    one = single.health["fatigue"].get("damage_per_step")
    alone = math.inf if one is None else float(one)
    steps = sum(w.steps for w in counted)
    pace = sum(w.seconds for w in counted) / steps
    here = life(damage.per_step)
    row = int(np.searchsorted(part.heavy.basis.corner_nodes, damage.node))
    worst = counted[int(np.argmax(shares))]
    return {
        "schema": PART_LIFE_SCHEMA,
        "robot": model.name,
        "model_sha256": model.model_sha256,
        "verdict": "FAIL" if failed else ("REFUSED" if refused else "PASS"),
        "reasons": failed + refused,
        "warnings": warnings,
        "life": {
            "steps_to_crack": here,
            "likely_from": life(damage.high),
            "likely_to": life(damage.low),
            "likely_share": round(1.0 - 2.0 * _TAIL, 3),
            "walking_hours": None
            if here is None or here >= MOST_COUNTED
            else round(here * pace / 3600.0, 3),
            "most_counted": MOST_COUNTED,
            "service_steps": service,
            "max_damage": budget,
            "damage": spent if math.isfinite(spent) else None,
            "likely_damage": [v if math.isfinite(v) else None for v in likely],
            "node": damage.node,
            "xyz_mm": [round(float(v), 4) for v in part.heavy.basis.positions_mm[row]],
            "plane_normal": [round(float(v), 4) for v in PLANE_NORMALS[damage.plane]],
        },
        "one_walk": {
            "steps_to_crack": life(alone),
            # How much more damage a step does in the walks that differ.
            "times_the_damage": float(f"{damage.per_step / alone:.4g}")
            if 0.0 < alone < math.inf and math.isfinite(damage.per_step)
            else None,
            **_walk_doc(single, None),
        },
        "wear": _wear(ranges, counted, damage.per_walk),
        "peak": {
            "von_mises_mpa": peak["von_mises_mpa"],
            "utilisation": peak["utilisation"],
            "xyz_mm": peak["xyz_mm"],
            "stress_limit_mpa": round(spec.stress_limit_mpa, 6),
        },
        "walks": [_walk_doc(w, share_of.get(id(w))) for w in done],
        "worst_walk": done.index(worst) + 1,
        "walks_asked": asked,
        "walks_counted": len(counted),
        "walks_that_got_there": got_there,
        "walks_that_fell": fell,
        "steps_walked": steps,
        "seed": seed,
        "ranges": {
            "payload_kg": list(ranges.payload_kg),
            "step_length_mm": [round(1000.0 * v, 3) for v in ranges.step_length_m],
            "single_support_s": list(ranges.single_support_s),
            "push_n": [0.0, ranges.push_n],
            "push_link": ranges.push_link,
            "push_duration_s": ranges.push_duration_s,
        },
        "part": single.health["part"] | {"carried_mass_kg": None},
        "fatigue_material": spec.fatigue.document(),
        "evidence": {
            "stress_jump_rel": round(jump, 6),
            "stress_jump_tolerance": STRESS_JUMP_TOLERANCE,
            "softer_mount_changes": round(changes, 6),
            "softer_mount_tolerance": VIBRATION_TOLERANCE,
        },
        "provenance": dict(part.heavy.provenance),
        "claim_level": "discrete FEM verification",
        "scope": (
            "Rigid-body walks on a flat floor inside the ranges given, and linear-elastic FEM "
            "of the part held rigidly at its mount faces, whose own vibration is counted as one "
            "oscillator for each load, with an assumed damping. Stairs, falls, "
            "running and other motions are not in it. The likely range says how much the life "
            "changes with other walks like these. It does not cover the scatter of the "
            "material, which alone is a factor of two and more. Not a validation against a "
            "physical test."
        ),
    }


def _walk_doc(w: _Walked, share: float | None) -> dict[str, Any]:
    """One walk: what was different in it, how it went and what it did to the part."""
    run, health = w.run, w.health
    fell, stopped = run["fell"], run["stopped"]
    if fell is not None:
        end = f"fell: {fell['reason']}"
    elif stopped is not None:
        end = f"stopped: {stopped['reason']}"
    else:
        end = "got there"
    push = w.push
    return {
        "payload_kg": w.walk.payload_kg,
        "step_length_mm": round(1000.0 * w.walk.step_length_m, 3),
        "single_support_s": w.walk.single_support_s,
        "push_n": w.walk.push_n,
        "push_direction_deg": w.walk.push_direction_deg if push else None,
        "push_force_n": [round(v, 4) for v in push.force_n] if push else None,
        "push_start_s": push.start_s if push else None,
        "steps": w.steps,
        "walked": bool(run["walked"]),
        "end": end,
        "peak_von_mises_mpa": health["peak"]["von_mises_mpa"],
        "utilisation": health["peak"]["utilisation"],
        # Of the damage of all walks at the place where the part cracks first.
        "damage_share": None if share is None else round(share, 6),
    }


__all__ = (
    "PART_LIFE_SCHEMA",
    "DrawnWalk",
    "PartWithPayload",
    "WalkRanges",
    "draw_walks",
    "middle_walk",
    "part_life",
    "payloads_to_solve",
)
