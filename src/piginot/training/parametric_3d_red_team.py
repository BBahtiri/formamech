"""Red-team search for a parametric 3D surrogate bundle: try to break it, confirm with FEM.

Qualification of a ``formamech.parametric-3d-bundle-v1`` bundle compares the
surrogate with exact FEM on a few designs drawn at random from the parameter
envelope, and grants ``HOLDOUT_VERIFIED`` when the *mean* error stays under a
limit. Random holdouts measure the typical error; they are a poor way to find the
worst one. This module searches for it on purpose.

:func:`red_team_parametric_3d` works in two stages:

1. **Screen (no FEM).** Many designs inside the envelope (a scrambled Sobol
   sample plus the corners of the parameter box) are built from CAD and served
   by the surrogate in fast mode. A design the surrogate refuses (its own
   out-of-distribution check) is a correct fail-closed refusal, not a
   counterexample, and is not attacked further. For the rest, the screen keeps
   the out-of-distribution distance, which says how far the design sits from
   what the surrogate was trained on.
2. **Attack (a fixed budget of exact FEM solves).** Each probe solves one design
   with exact FEM and compares the surrogate with it: the relative L2 error of
   the displacement field, and the relative errors of the peak von Mises stress
   and of the largest displacement. The first probes go to the designs farthest
   from the training data and then spread out; after that a small Gaussian
   process on the logarithm of the measured error picks the next design by an
   upper confidence bound, and fresh candidates are screened around the worst
   design found so far. This is Bayesian falsification: it spends the budget
   where the surrogate is most likely to be wrong.

A probe whose error exceeds a declared tolerance is a **counterexample**. Each
one gets its own content-hashed receipt (bundle, design, both answers, the
tolerances, the solver) and a **fence**: a box around the design, a declared
fraction of each parameter's range wide. Predictions inside a fence carry
``NOT_VERIFIED`` whatever qualification granted. Outside the fences the
qualification claim is unchanged.

Scope and honesty rules:

* A search that finds nothing raises no claim. Not finding a counterexample in a
  few solves is not evidence that none exists.
* A fence is a neighbourhood chosen by the caller, not a proven failure region;
  the surrogate may also be wrong outside it.
* Everything is numerical agreement with the discrete FEM model (the bundle's
  own mesh), never experimental validation.
"""

from __future__ import annotations

import enum
import hashlib
import itertools
import math
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Final

import numpy as np
from numpy.typing import NDArray

from piginot.cad.parametric_3d import (
    ParametricInstance3D,
    ParametricTopology3DError,
    TopologyStabilityGuard3D,
)
from piginot.contracts import canonical_json_bytes
from piginot.training.parametric_3d_bundle_info import fence_containing
from piginot.training.parametric_3d_engine import (
    Parametric3DBundle,
    predict_parametric_3d,
)

if TYPE_CHECKING:
    from piginot.fem.backend_3d import Solver3D

PARAMETRIC_3D_RED_TEAM_SCHEMA: Final = "formamech.parametric-3d-red-team-v1"
RED_TEAM_COUNTEREXAMPLE_SCHEMA: Final = "formamech.red-team-counterexample-v1"

RED_TEAM_SCOPE: Final = (
    "A budgeted search for designs inside the parameter envelope where the surrogate "
    "disagrees with exact FEM on the bundle's own mesh. A counterexample is a measured "
    "disagreement beyond the declared tolerance. Finding none in a few solves is not "
    "evidence that none exists and raises no claim. Fences are declared neighbourhoods, "
    "not proven failure regions. Not experimental validation."
)

RED_TEAM_CLAIM_EFFECT: Final = (
    "Predictions inside a fenced region are NOT_VERIFIED whatever qualification "
    "granted. Outside the fences the qualification claim is unchanged. A search that "
    "finds nothing never raises a claim."
)

FloatArray = NDArray[np.float64]

_MAX_CORNER_DIM: Final = 4
_INITIAL_SPREAD_PROBES: Final = 3
_LOCAL_CANDIDATES: Final = 6
_UCB_KAPPA: Final = 2.0
_GP_NOISE: Final = 1.0e-4
_ERROR_FLOOR: Final = 1.0e-6
_DUPLICATE_TOL: Final = 1.0e-9


class RedTeamVerdict(enum.StrEnum):
    """Outcome of a search, from most to least severe."""

    COUNTEREXAMPLES_FOUND = "COUNTEREXAMPLES_FOUND"
    INCOMPLETE = "INCOMPLETE"
    NONE_FOUND = "NONE_FOUND"


class ProbeStatus(enum.StrEnum):
    """What one exact FEM probe showed."""

    COUNTEREXAMPLE = "COUNTEREXAMPLE"
    WITHIN_TOLERANCE = "WITHIN_TOLERANCE"
    REFERENCE_FAILED = "REFERENCE_FAILED"
    NOT_COMPARED = "NOT_COMPARED"


def _positive(label: str, value: object, *, upper: float | None = None) -> float:
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(float(value))
        or float(value) <= 0.0
    ):
        raise ValueError(f"{label} must be finite and positive")
    if upper is not None and float(value) > upper:
        raise ValueError(f"{label} must be at most {upper}")
    return float(value)


def _int_in(label: str, value: object, lo: int, hi: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or not lo <= value <= hi:
        raise ValueError(f"{label} must be an integer in {lo}..{hi}")
    return int(value)


@dataclass(frozen=True, slots=True)
class RedTeamConfig:
    """Declared search protocol and tolerances. The tolerances are the caller's choice."""

    fem_budget: int = 12
    screen_count: int = 64
    seed: int = 0
    max_field_error: float = 0.25
    max_peak_stress_error: float = 0.25
    max_displacement_error: float = 0.25
    fence_half_width: float = 0.1
    # Designs to check first (for example ones an agent or an engineer suspects),
    # in parameter units. They are screened and probed like any other design and
    # count against ``fem_budget``.
    proposed_designs: tuple[Mapping[str, float], ...] = ()

    def __post_init__(self) -> None:
        _int_in("fem_budget", self.fem_budget, 1, 64)
        _int_in("screen_count", self.screen_count, 8, 1024)
        if (
            isinstance(self.seed, bool)
            or not isinstance(self.seed, int)
            or self.seed < 0
        ):
            raise ValueError("seed must be a nonnegative integer")
        for label in (
            "max_field_error",
            "max_peak_stress_error",
            "max_displacement_error",
        ):
            object.__setattr__(
                self, label, _positive(label, getattr(self, label), upper=10.0)
            )
        object.__setattr__(
            self,
            "fence_half_width",
            _positive("fence_half_width", self.fence_half_width, upper=0.5),
        )
        if len(self.proposed_designs) > 16:
            raise ValueError("at most 16 proposed designs")
        designs: list[dict[str, float]] = []
        for design in self.proposed_designs:
            if not isinstance(design, Mapping) or not design:
                raise ValueError("every proposed design must be a non-empty mapping")
            clean: dict[str, float] = {}
            for name, value in design.items():
                v = _finite(value)
                if v is None:
                    raise ValueError(f"proposed design value {name!r} must be finite")
                clean[str(name)] = v
            designs.append(clean)
        object.__setattr__(self, "proposed_designs", tuple(designs))

    def tolerances(self) -> dict[str, float]:
        return {
            "displacement_field_rel_l2": self.max_field_error,
            "peak_von_mises_rel": self.max_peak_stress_error,
            "max_displacement_rel": self.max_displacement_error,
        }

    def document(self) -> dict[str, Any]:
        return {
            "fem_budget": self.fem_budget,
            "screen_count": self.screen_count,
            "seed": self.seed,
            "tolerances": self.tolerances(),
            "fence_half_width": self.fence_half_width,
            "proposed_designs": [
                {k: float(v) for k, v in sorted(d.items())}
                for d in self.proposed_designs
            ],
        }


@dataclass(slots=True)
class _Candidate:
    """One design that the surrogate accepted in the screen."""

    x: FloatArray
    parameters: dict[str, float]
    origin: str
    instance: ParametricInstance3D
    ood_distance: float
    ood_threshold: float
    fast_max_displacement_mm: float | None
    fast_peak_von_mises_mpa: float | None
    probed: bool = False
    # Why a lineage design is checked (a base counterexample, a design the base
    # refused); None for designs of this search's own screen.
    note: str | None = None
    # The bundle this one was retrained from refused this design; retraining moved
    # the out-of-distribution limit, so it is now answered for the first time.
    base_refused: bool = False


@dataclass(frozen=True, slots=True)
class RedTeamLineage:
    """The bundle a retrained bundle came from, for the search to re-check first.

    ``base`` is the base bundle when it is still there and unchanged, ``base_report``
    its own red-team report if it had one. ``note`` says why either is missing.
    """

    base_bundle_hash: str
    base: Parametric3DBundle | None = None
    base_report: Mapping[str, Any] | None = None
    note: str | None = None


@dataclass(slots=True)
class _Screen:
    candidates: list[_Candidate] = field(default_factory=list)
    screened: int = 0
    refused: int = 0
    unbuildable: int = 0
    refused_examples: list[dict[str, Any]] = field(default_factory=list)
    over_dof_limit: int = 0


@dataclass(slots=True)
class _TimeLimit:
    """When the search must stop so the call returns before its wall-time limit.

    ``deadline`` is a :func:`time.monotonic` time. The screen may use up to a third
    of the time left; an exact solve starts only when the slowest one so far would
    still end before the deadline.
    """

    deadline: float
    started: float
    solve_seconds: list[float] = field(default_factory=list)
    stopped: bool = False

    @property
    def allowance_s(self) -> float:
        return round(max(0.0, self.deadline - self.started), 3)

    @property
    def screen_deadline(self) -> float:
        return self.started + (self.deadline - self.started) / 3.0

    @property
    def seconds_per_solve(self) -> float | None:
        if not self.solve_seconds:
            return None
        return round(max(self.solve_seconds), 3)

    def room_for_a_solve(self) -> bool:
        now = time.monotonic()
        needed = max(self.solve_seconds, default=0.0)
        if now + needed > self.deadline:
            self.stopped = True
        return not self.stopped


@dataclass(frozen=True, slots=True)
class Parametric3DRedTeamReport:
    """Hashed result of one red-team search, bound to a bundle by content hash."""

    bundle_hash: str
    config: RedTeamConfig
    envelope: tuple[Mapping[str, Any], ...]
    screen: Mapping[str, Any]
    probes: tuple[Mapping[str, Any], ...]
    counterexamples: tuple[Mapping[str, Any], ...]
    fences: tuple[Mapping[str, Any], ...]
    summary: Mapping[str, Any]
    verdict: RedTeamVerdict
    findings: tuple[str, ...]
    reference_solver: Mapping[str, Any] | None = None

    @property
    def counterexample_count(self) -> int:
        return len(self.counterexamples)

    def document(self) -> dict[str, Any]:
        doc: dict[str, Any] = {
            "schema": PARAMETRIC_3D_RED_TEAM_SCHEMA,
            "bundle_hash": self.bundle_hash,
            "config": self.config.document(),
            "envelope": [dict(e) for e in self.envelope],
            "screen": dict(self.screen),
            "probes": [dict(p) for p in self.probes],
            "counterexamples": [dict(c) for c in self.counterexamples],
            "fences": [dict(f) for f in self.fences],
            "summary": dict(self.summary),
            "verdict": self.verdict.value,
            "findings": list(self.findings),
            "claim_effect": RED_TEAM_CLAIM_EFFECT,
            "scope": RED_TEAM_SCOPE,
        }
        if self.reference_solver is not None:
            doc["reference_solver"] = dict(self.reference_solver)
        return doc

    @property
    def report_hash(self) -> str:
        return hashlib.sha256(canonical_json_bytes(self.document())).hexdigest()


# --------------------------------------------------------------------------- #
# Small numerical helpers
# --------------------------------------------------------------------------- #


def _finite(value: object) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    v = float(value)
    return v if math.isfinite(v) else None


def _relative(predicted: float | None, reference: float | None) -> float | None:
    if predicted is None or reference is None:
        return None
    scale = abs(reference)
    if scale <= 0.0:
        return None
    return abs(predicted - reference) / scale


class _LogErrorGP:
    """Gaussian process on log(error score) over the unit box, RBF kernel.

    Deliberately tiny: a few dozen points at most, hyperparameters fixed from the
    data (signal scale) and the dimension (length scale), so the choice of the
    next probe is deterministic and cheap.
    """

    def __init__(self, x: FloatArray, y: FloatArray) -> None:
        self.x = x
        self.mean = float(np.mean(y))
        spread = float(np.std(y))
        self.scale = spread if spread > 1.0e-9 else 1.0
        self.length = 0.3 * math.sqrt(x.shape[1])
        z = (y - self.mean) / self.scale
        k = self._kernel(x, x) + _GP_NOISE * np.eye(x.shape[0])
        self.chol = np.linalg.cholesky(k)
        self.alpha = np.linalg.solve(self.chol.T, np.linalg.solve(self.chol, z))

    def _kernel(self, a: FloatArray, b: FloatArray) -> FloatArray:
        d2 = np.sum((a[:, None, :] - b[None, :, :]) ** 2, axis=-1)
        out: FloatArray = np.exp(-0.5 * d2 / self.length**2)
        return out

    def ucb(self, q: FloatArray, kappa: float) -> FloatArray:
        ks = self._kernel(q, self.x)
        mu = ks @ self.alpha
        v = np.linalg.solve(self.chol, ks.T)
        var = np.clip(1.0 - np.sum(v * v, axis=0), 0.0, None)
        out: FloatArray = self.mean + self.scale * (mu + kappa * np.sqrt(var))
        return out


# --------------------------------------------------------------------------- #
# Screening
# --------------------------------------------------------------------------- #


def _to_parameters(bundle: Parametric3DBundle, x: FloatArray) -> dict[str, float]:
    return {
        p.name: float(p.lower + float(x[i]) * (p.upper - p.lower))
        for i, p in enumerate(bundle.spec.parameters)
    }


def _normalize_design(
    bundle: Parametric3DBundle, design: Mapping[str, float]
) -> tuple[FloatArray | None, str]:
    """Unit-box coordinates of a proposed design, or ``(None, why)``.

    A proposal must name every parameter and stay inside the envelope: outside it
    the surrogate refuses by design, so there is nothing to falsify.
    """
    names = [p.name for p in bundle.spec.parameters]
    unknown = sorted(set(design) - set(names))
    if unknown:
        return None, f"unknown parameter(s): {', '.join(unknown)}"
    missing = [n for n in names if n not in design]
    if missing:
        return None, f"missing parameter(s): {', '.join(missing)}"
    x = np.empty(len(names), dtype=np.float64)
    for i, p in enumerate(bundle.spec.parameters):
        v = float(design[p.name])
        if not p.lower <= v <= p.upper:
            return None, (
                f"{p.name}={v:g} is outside the envelope [{p.lower:g}, {p.upper:g}]; "
                "the surrogate refuses there by design"
            )
        x[i] = (v - p.lower) / (p.upper - p.lower)
    return x, ""


def _screen_one(
    bundle: Parametric3DBundle,
    guard: TopologyStabilityGuard3D,
    x: FloatArray,
    origin: str,
    screen: _Screen,
) -> _Candidate | None:
    screen.screened += 1
    params = _to_parameters(bundle, x)
    try:
        inst = guard.build_and_verify(
            params, instance_id=f"red-team-{screen.screened:04d}"
        )
    except (ParametricTopology3DError, ValueError, RuntimeError):
        screen.unbuildable += 1
        return None
    rep = predict_parametric_3d(
        bundle, params, mode="fast", instance=inst, emit_receipt=False
    )
    if not rep.accepted:
        screen.refused += 1
        if len(screen.refused_examples) < 5:
            screen.refused_examples.append(
                {"parameters": params, "reason": str(rep.reason)}
            )
        return None
    ood = rep.ood_report
    return _Candidate(
        x=np.asarray(x, dtype=np.float64),
        parameters=params,
        origin=origin,
        instance=inst,
        ood_distance=0.0 if ood is None else float(ood.mahalanobis_distance),
        ood_threshold=0.0 if ood is None else float(ood.threshold),
        fast_max_displacement_mm=_finite(rep.max_displacement_mm),
        fast_peak_von_mises_mpa=_finite(rep.quadrature_peak_von_mises_mpa),
    )


def _initial_points(dim: int, count: int, seed: int) -> list[tuple[FloatArray, str]]:
    from scipy.stats import qmc  # type: ignore[import-untyped]

    points: list[tuple[FloatArray, str]] = []
    if dim <= _MAX_CORNER_DIM:
        for corner in itertools.product((0.0, 1.0), repeat=dim):
            points.append((np.asarray(corner, dtype=np.float64), "corner"))
    sobol = qmc.Sobol(d=dim, scramble=True, seed=seed)
    sample = np.asarray(sobol.random(count), dtype=np.float64)
    points.extend((row, "screen") for row in sample)
    return points


def _local_points(
    centre: FloatArray, half_width: float, rng: np.random.Generator
) -> list[FloatArray]:
    out: list[FloatArray] = []
    for _ in range(_LOCAL_CANDIDATES):
        step = rng.uniform(-2.0 * half_width, 2.0 * half_width, size=centre.shape)
        out.append(np.clip(centre + step, 0.0, 1.0))
    return out


# --------------------------------------------------------------------------- #
# Probe selection
# --------------------------------------------------------------------------- #


def _min_distance(x: FloatArray, others: Sequence[FloatArray]) -> float:
    if not others:
        return math.inf
    return float(min(np.linalg.norm(x - o) for o in others))


def _inside_any(
    x: FloatArray, centres: Sequence[FloatArray], half_width: float
) -> bool:
    return any(bool(np.all(np.abs(x - c) <= half_width)) for c in centres)


def _pick_next(
    pool: Sequence[_Candidate],
    probed_x: Sequence[FloatArray],
    probed_y: Sequence[float],
    fenced: Sequence[FloatArray],
    half_width: float,
    newly_accepted_left: int = 0,
) -> tuple[_Candidate, str] | None:
    open_ = [
        c
        for c in pool
        if not c.probed and _min_distance(c.x, probed_x) > _DUPLICATE_TOL
    ]
    proposed = [c for c in open_ if c.origin == "proposed"]
    if proposed:
        return proposed[0], "proposed design"
    # After retraining, the base bundle's counterexamples are checked first: they
    # show whether retraining fixed what it was trained on.
    lineage = [c for c in open_ if c.origin == "lineage"]
    if lineage:
        return lineage[0], lineage[0].note or "re-checked from the base bundle"
    # A region already fenced is NOT_VERIFIED; another probe there maps nothing new,
    # so the rest of the budget goes to regions not yet known to fail.
    unfenced = [c for c in open_ if not _inside_any(c.x, fenced, half_width)]
    open_ = unfenced
    if not open_:
        return None
    # Then designs the base refused and this bundle now answers (retraining can widen
    # the out-of-distribution limit), farthest from the training data first.
    newly = [c for c in open_ if c.base_refused]
    if newly and newly_accepted_left > 0:
        return max(newly, key=lambda c: c.ood_distance), (
            "refused by the base bundle, answered after retraining"
        )
    if not probed_x:
        # Farthest from the training data first.
        return max(open_, key=lambda c: (c.ood_distance, -float(np.sum(c.x)))), (
            "farthest from training data"
        )
    if len(probed_y) < _INITIAL_SPREAD_PROBES:
        # Spread out, weighted toward the edge of the training data.
        def spread(c: _Candidate) -> float:
            rel = c.ood_distance / c.ood_threshold if c.ood_threshold > 0 else 0.0
            return _min_distance(c.x, probed_x) * (1.0 + rel)

        return max(open_, key=spread), "spread across the envelope"
    gp = _LogErrorGP(np.stack(list(probed_x)), np.asarray(probed_y, dtype=np.float64))
    xs = np.stack([c.x for c in open_])
    scores = gp.ucb(xs, _UCB_KAPPA)
    best = int(np.argmax(scores))
    return open_[best], "most likely to be wrong (Gaussian-process bound)"


# --------------------------------------------------------------------------- #
# Probing with exact FEM
# --------------------------------------------------------------------------- #


def _probe(
    bundle: Parametric3DBundle,
    cand: _Candidate,
    *,
    index: int,
    why: str,
    config: RedTeamConfig,
    backend: Solver3D | None,
) -> dict[str, Any]:
    tolerances = config.tolerances()
    doc: dict[str, Any] = {
        "index": index,
        "origin": cand.origin,
        "why": why,
        "parameters": {k: float(v) for k, v in sorted(cand.parameters.items())},
        "normalized": [float(v) for v in cand.x],
        **({"base_refused": True} if cand.base_refused else {}),
        "surrogate": {
            "max_displacement_mm": cand.fast_max_displacement_mm,
            "peak_von_mises_mpa": cand.fast_peak_von_mises_mpa,
            "ood_distance": cand.ood_distance,
            "ood_threshold": cand.ood_threshold,
        },
    }
    try:
        rep = predict_parametric_3d(
            bundle,
            cand.parameters,
            mode="exact",
            backend=backend,
            instance=cand.instance,
            emit_receipt=False,
        )
    except (ValueError, RuntimeError, np.linalg.LinAlgError) as exc:
        doc["fem"] = {"solved": False, "reason": f"{type(exc).__name__}: {exc}"}
        doc["errors"] = None
        doc["score"] = None
        doc["status"] = ProbeStatus.REFERENCE_FAILED.value
        return doc
    fem = rep.fem_result
    solved = bool(
        rep.accepted
        and fem is not None
        and fem.converged
        and rep.displacement_rel_l2_error is not None
    )
    doc["fem"] = {
        "solved": solved,
        "max_displacement_mm": _finite(rep.max_displacement_mm),
        "peak_von_mises_mpa": _finite(rep.quadrature_peak_von_mises_mpa),
        "reason": None if solved else str(rep.reason),
    }
    if not solved:
        doc["errors"] = None
        doc["score"] = None
        doc["status"] = ProbeStatus.REFERENCE_FAILED.value
        return doc
    errors = {
        "displacement_field_rel_l2": _finite(rep.displacement_rel_l2_error),
        "peak_von_mises_rel": _relative(
            cand.fast_peak_von_mises_mpa, _finite(rep.quadrature_peak_von_mises_mpa)
        ),
        "max_displacement_rel": _relative(
            cand.fast_max_displacement_mm, _finite(rep.max_displacement_mm)
        ),
    }
    ratios = {k: v / tolerances[k] for k, v in errors.items() if v is not None}
    doc["errors"] = errors
    if errors["displacement_field_rel_l2"] is None or not ratios:
        # The solve converged but the field error is not a finite number: nothing
        # was compared, so this probe can neither pass nor fail.
        doc["score"] = None
        doc["worst_quantity"] = None
        doc["status"] = ProbeStatus.NOT_COMPARED.value
        return doc
    score = max(ratios.values())
    doc["score"] = score
    doc["worst_quantity"] = max(ratios.items(), key=lambda kv: kv[1])[0]
    doc["status"] = (
        ProbeStatus.COUNTEREXAMPLE.value
        if score > 1.0
        else ProbeStatus.WITHIN_TOLERANCE.value
    )
    return doc


def _counterexample(
    probe: Mapping[str, Any],
    *,
    number: int,
    bundle_hash: str,
    config: RedTeamConfig,
    reference: Mapping[str, Any],
) -> dict[str, Any]:
    body = {
        "schema": RED_TEAM_COUNTEREXAMPLE_SCHEMA,
        "id": f"cx-{number:02d}",
        "bundle_hash": bundle_hash,
        "parameters": dict(probe["parameters"]),
        "surrogate": dict(probe["surrogate"]),
        "fem": dict(probe["fem"]),
        "errors": dict(probe["errors"]),
        "score": probe["score"],
        "worst_quantity": probe.get("worst_quantity"),
        "tolerances": config.tolerances(),
        "reference_solver": dict(reference),
    }
    return {**body, "sha256": hashlib.sha256(canonical_json_bytes(body)).hexdigest()}


def _fence(
    bundle: Parametric3DBundle,
    cx: Mapping[str, Any],
    x: Sequence[float],
    half_width: float,
) -> dict[str, Any]:
    lower: dict[str, float] = {}
    upper: dict[str, float] = {}
    for i, p in enumerate(bundle.spec.parameters):
        lo = max(0.0, float(x[i]) - half_width)
        hi = min(1.0, float(x[i]) + half_width)
        lower[p.name] = float(p.lower + lo * (p.upper - p.lower))
        upper[p.name] = float(p.lower + hi * (p.upper - p.lower))
    return {
        "counterexample_id": cx["id"],
        "counterexample_sha256": cx["sha256"],
        "lower": lower,
        "upper": upper,
        "score": cx["score"],
        "worst_quantity": cx.get("worst_quantity"),
        "claim_level": "NOT_VERIFIED",
    }


# --------------------------------------------------------------------------- #
# Summary and findings
# --------------------------------------------------------------------------- #


def _worst(probes: Sequence[Mapping[str, Any]], key: str) -> float | None:
    vals = [
        float(p["errors"][key])
        for p in probes
        if p.get("errors") and p["errors"].get(key) is not None
    ]
    return max(vals) if vals else None


def _pct(x: float | None) -> str:
    return "n/a" if x is None else f"{100.0 * x:.1f}%"


def _fmt_params(params: Mapping[str, float]) -> str:
    return ", ".join(f"{k}={v:.3g}" for k, v in sorted(params.items()))


def _assess(
    probes: Sequence[Mapping[str, Any]],
    counterexamples: Sequence[Mapping[str, Any]],
    screen: _Screen,
    config: RedTeamConfig,
    qualification: Mapping[str, Any] | None,
    *,
    carried: int = 0,
    time_limit: _TimeLimit | None = None,
) -> tuple[RedTeamVerdict, tuple[str, ...], dict[str, Any]]:
    compared = {ProbeStatus.COUNTEREXAMPLE.value, ProbeStatus.WITHIN_TOLERANCE.value}
    # Probes kept from an earlier search are evidence (worst errors) but were not
    # spent by this one, so they never count toward this search's budget.
    earlier = [p for p in probes if p.get("carried")]
    probes = [p for p in probes if not p.get("carried")]
    solved = [p for p in probes if p["status"] in compared]
    every_solved = [*solved, *(p for p in earlier if p.get("status") in compared)]
    failed = sum(p["status"] == ProbeStatus.REFERENCE_FAILED.value for p in probes)
    not_compared = sum(p["status"] == ProbeStatus.NOT_COMPARED.value for p in probes)
    new = counterexamples[carried:]
    stopped = time_limit is not None and time_limit.stopped
    worst_score = max(
        (float(p["score"]) for p in every_solved if p.get("score") is not None),
        default=None,
    )
    summary: dict[str, Any] = {
        "probes": len(probes),
        "carried_probes": len(earlier),
        "probes_solved": len(solved),
        "reference_failures": failed,
        "not_compared": not_compared,
        "fem_budget": config.fem_budget,
        "counterexamples": len(counterexamples),
        "new_counterexamples": len(new),
        "carried_counterexamples": carried,
        "worst_score": worst_score,
        "worst_field_error": _worst(every_solved, "displacement_field_rel_l2"),
        "worst_peak_stress_error": _worst(every_solved, "peak_von_mises_rel"),
        "worst_displacement_error": _worst(every_solved, "max_displacement_rel"),
        "screened_designs": screen.screened,
        "refused_by_surrogate": screen.refused,
        "unbuildable": screen.unbuildable,
        "stopped_at_time_limit": stopped,
    }
    if stopped and time_limit is not None:
        # Timing enters the report only when it changed the outcome, so a search
        # that ran its whole budget hashes the same on every run.
        summary["time_limit_s"] = time_limit.allowance_s
        summary["seconds_per_solve"] = time_limit.seconds_per_solve
    findings: list[str] = []
    if stopped and time_limit is not None:
        per = time_limit.seconds_per_solve
        findings.append(
            f"The search stopped before the call's time limit after {len(probes)} of "
            f"{config.fem_budget} budgeted exact solves"
            + (f" (about {per:.0f} s each)" if per is not None else "")
            + ", so it is incomplete and only the solves it ran were charged. Run it "
            "again on the same bundle to continue: the next search keeps these "
            "probes, does not solve them again and starts where this one stopped."
        )
    if earlier:
        findings.append(
            f"{len(earlier)} probe(s) from the earlier search of this bundle are kept "
            "and were not solved again; the worst errors below include them."
        )
    complete = failed == 0 and not_compared == 0 and len(solved) == config.fem_budget
    if new:
        worst = max(new, key=lambda c: float(c["score"]))
        findings.append(
            f"{len(new)} of {len(solved)} exact solves found the surrogate "
            "outside the declared tolerance inside the envelope. The worst, "
            f"{worst['id']} at {_fmt_params(worst['parameters'])}, misses FEM by "
            f"{_pct(worst['errors'].get('displacement_field_rel_l2'))} on the "
            f"displacement field and {_pct(worst['errors'].get('peak_von_mises_rel'))} "
            "on the peak von Mises stress at the Gauss points."
        )
    if carried:
        findings.append(
            f"{carried} counterexample(s) from the earlier search of this bundle are "
            "kept with their fences; a new search never lifts a fence, only "
            "retraining does. This search spent its budget outside them."
        )
    if counterexamples:
        findings.append(
            "Predictions inside the fenced regions are NOT_VERIFIED. Retraining with "
            "the counterexample designs added, then qualifying and searching again, "
            "is the way to lift a fence."
        )
        verdict = RedTeamVerdict.COUNTEREXAMPLES_FOUND
    elif not solved and stopped:
        verdict = RedTeamVerdict.INCOMPLETE
    elif not solved:
        findings.append(
            "No probe could be compared with FEM (no design was accepted by the "
            "surrogate, or every reference solve failed), so nothing was tested."
        )
        verdict = RedTeamVerdict.INCOMPLETE
    elif not complete:
        if not stopped:
            findings.append(
                f"No counterexample, but only {len(solved)} of the {config.fem_budget} "
                "budgeted exact solves could be compared, so the search is incomplete. "
                f"The worst error found is {_pct(summary['worst_field_error'])} on the "
                "displacement field."
            )
        verdict = RedTeamVerdict.INCOMPLETE
    else:
        findings.append(
            f"No counterexample in {len(solved)} exact solves; the worst error found "
            f"is {_pct(summary['worst_field_error'])} on the displacement field. This "
            "does not show that the surrogate is within tolerance everywhere, and it "
            "raises no claim."
        )
        verdict = RedTeamVerdict.NONE_FOUND
    if failed:
        findings.append(
            f"{failed} probe(s) could not be compared because the reference solve "
            "failed; they are not counted as counterexamples."
        )
    if not_compared:
        findings.append(
            f"{not_compared} probe(s) solved but gave no finite error to compare; "
            "they count neither as passing nor as counterexamples."
        )
    if len(probes) < config.fem_budget and not stopped:
        findings.append(
            f"The search ran out of unfenced designs after {len(probes)} of "
            f"{config.fem_budget} solves; screen more designs (screen_count) to "
            "spend the rest."
        )
    if screen.refused:
        findings.append(
            f"{screen.refused} of {screen.screened} screened designs were refused by "
            "the surrogate's own out-of-distribution check. That is the fail-closed "
            "guard working, not a counterexample."
        )
    if qualification is not None and summary["worst_field_error"] is not None:
        q_mean = _finite(qualification.get("mean_displacement_rel_l2"))
        q_count = qualification.get("holdout_count")
        if q_mean is not None:
            findings.append(
                f"Qualification measured a mean field error of {_pct(q_mean)} on "
                f"{q_count} random designs; the worst error this search found is "
                f"{_pct(summary['worst_field_error'])}."
            )
            summary["qualification_mean_field_error"] = q_mean
            summary["qualification_holdout_count"] = q_count
    return verdict, tuple(findings), summary


# --------------------------------------------------------------------------- #
# Public entry point
# --------------------------------------------------------------------------- #


def _dofs(cand: _Candidate) -> int:
    return 3 * len(cand.instance.imported.mesh.nodes)


def _carried(
    bundle: Parametric3DBundle, previous: Mapping[str, Any] | None
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[FloatArray]]:
    """Counterexamples, fences and fenced points kept from an earlier report."""
    if previous is None:
        return [], [], []
    if previous.get("bundle_hash") != bundle.bundle_hash:
        raise ValueError("the earlier red-team report belongs to a different bundle")
    cxs = [dict(c) for c in previous.get("counterexamples", [])]
    fences = [dict(f) for f in previous.get("fences", [])]
    points: list[FloatArray] = []
    for cx in cxs:
        x, _ = _normalize_design(bundle, cx["parameters"])
        if x is not None:
            points.append(x)
    return cxs, fences, points


def _carried_probes(
    bundle: Parametric3DBundle, previous: Mapping[str, Any] | None
) -> list[tuple[dict[str, Any], FloatArray]]:
    """Probes of an earlier report, kept so a new search continues where it stopped.

    They are not solved again: their designs count as already probed and their
    measured errors steer the search. A probe whose design no longer normalizes into
    this envelope is dropped (it cannot be placed).
    """
    if previous is None:
        return []
    kept: list[tuple[dict[str, Any], FloatArray]] = []
    for probe in previous.get("probes", []):
        if not isinstance(probe, Mapping) or not isinstance(
            probe.get("parameters"), Mapping
        ):
            continue
        x, _ = _normalize_design(bundle, probe["parameters"])
        if x is None:
            continue
        kept.append(({**dict(probe), "carried": True}, x))
    return kept


def _accepted_by(base: Parametric3DBundle, cand: _Candidate) -> bool:
    """Whether the base bundle answers a design (its out-of-distribution check)."""
    try:
        rep = predict_parametric_3d(
            base,
            cand.parameters,
            mode="fast",
            instance=cand.instance,
            emit_receipt=False,
        )
    except (ValueError, RuntimeError):
        return False
    return bool(rep.accepted)


def _screen_lineage(
    bundle: Parametric3DBundle,
    guard: TopologyStabilityGuard3D,
    screen: _Screen,
    lineage: RedTeamLineage | None,
) -> dict[str, Any]:
    """Screen the base bundle's counterexamples, to be checked before anything else."""
    out: dict[str, Any] = {"base_counterexamples": [], "not_answered": []}
    if lineage is None or lineage.base_report is None:
        return out
    for cx in lineage.base_report.get("counterexamples", []):
        params = dict(cx.get("parameters", {}))
        cx_id = str(cx.get("id", "?"))
        x, why_not = _normalize_design(bundle, params)
        if x is None:
            out["not_answered"].append({"id": cx_id, "reason": why_not})
            continue
        cand = _screen_one(bundle, guard, x, "lineage", screen)
        if cand is None:
            out["not_answered"].append(
                {"id": cx_id, "reason": "refused or unbuildable after retraining"}
            )
            continue
        cand.note = f"counterexample {cx_id} of the base bundle, re-checked"
        screen.candidates.append(cand)
        out["base_counterexamples"].append({"id": cx_id, "x": cand.x})
    return out


def _lineage_outcome(
    bundle: Parametric3DBundle,
    lineage: RedTeamLineage,
    lineage_doc: Mapping[str, Any],
    screen: _Screen,
    probes: Sequence[Mapping[str, Any]],
) -> tuple[dict[str, Any], list[str]]:
    """What the search found about the base bundle's problems, and the OOD change."""
    by_x = {tuple(np.round(p["normalized"], 12)): p for p in probes}
    rechecked: list[dict[str, Any]] = []
    for item in lineage_doc.get("base_counterexamples", []):
        probe = by_x.get(tuple(np.round(item["x"], 12)))
        rechecked.append(
            {
                "base_counterexample_id": item["id"],
                "status": "NOT_PROBED" if probe is None else probe["status"],
                "score": None if probe is None else probe.get("score"),
                "probe_index": None if probe is None else probe["index"],
            }
        )
    base_threshold = (
        None if lineage.base is None else float(lineage.base.ood_detector.threshold)
    )
    threshold = float(bundle.ood_detector.threshold)
    newly = [c for c in screen.candidates if c.base_refused]
    newly_probed = [p for p in probes if p.get("base_refused")]
    newly_wrong = [
        p for p in newly_probed if p["status"] == ProbeStatus.COUNTEREXAMPLE.value
    ]
    summary: dict[str, Any] = {
        "base_bundle_hash": lineage.base_bundle_hash,
        "base_available": lineage.base is not None,
        "base_report_available": lineage.base_report is not None,
        "note": lineage.note,
        "base_ood_threshold": base_threshold,
        "ood_threshold": threshold,
        "base_counterexamples_rechecked": rechecked,
        "base_counterexamples_not_answered": list(lineage_doc.get("not_answered", [])),
        "newly_answered_screened": len(newly) if lineage.base is not None else None,
        "newly_answered_probed": len(newly_probed),
        "newly_answered_wrong": len(newly_wrong),
    }
    findings: list[str] = []
    if lineage.note:
        findings.append(
            f"Retrained from bundle {lineage.base_bundle_hash[:12]}: {lineage.note}."
        )
    if rechecked:
        fixed = sum(
            r["status"] == ProbeStatus.WITHIN_TOLERANCE.value for r in rechecked
        )
        still = sum(r["status"] == ProbeStatus.COUNTEREXAMPLE.value for r in rechecked)
        findings.append(
            f"Of the {len(rechecked)} counterexamples of the base bundle checked "
            f"again, {fixed} are now within tolerance and {still} are still wrong"
            + (
                f"; {len(rechecked) - fixed - still} could not be compared."
                if len(rechecked) - fixed - still
                else "."
            )
        )
    if base_threshold is not None and threshold > base_threshold * (1.0 + 1e-9):
        findings.append(
            "Retraining widened the out-of-distribution limit from "
            f"{base_threshold:.2f} to {threshold:.2f}: {len(newly)} screened designs "
            "the base refused are now answered. "
            + (
                f"{len(newly_probed)} of them were checked with FEM and "
                f"{len(newly_wrong)} are wrong."
                if newly_probed
                else "None of them was checked with FEM in this search."
            )
        )
    return summary, findings


def red_team_parametric_3d(
    bundle: Parametric3DBundle,
    *,
    config: RedTeamConfig | None = None,
    backend: Solver3D | None = None,
    qualification: Mapping[str, Any] | None = None,
    solve_guard: Callable[[int], None] | None = None,
    dof_guard: Callable[[int], None] | None = None,
    previous: Mapping[str, Any] | None = None,
    lineage: RedTeamLineage | None = None,
    charge: Callable[[int], None] | None = None,
    deadline: float | None = None,
) -> Parametric3DRedTeamReport:
    """Search a 3D bundle's envelope for designs where it disagrees with exact FEM.

    The screen spends no FEM solve. Before the first exact solve, ``dof_guard`` is
    called with the largest DOF count among the screened designs and
    ``solve_guard`` once with ``config.fem_budget`` (the most the search will
    spend), so a caller can refuse a search it cannot afford. ``charge`` is then
    called with 1 before each exact solve, so a caller that passes it pays only for
    the solves that ran (its ``solve_guard`` should then check, not reserve). The
    harness passes its own checks.

    ``deadline`` is a :func:`time.monotonic` time by which the search must return
    (the harness passes a share of its per-call wall-time limit). The screen stops
    early when it has used a third of the time left, and no exact solve starts
    unless the slowest one so far would end before the deadline. A search stopped
    this way is ``INCOMPLETE``, says so, and keeps what it measured; searching again
    with ``previous`` continues from there.

    ``backend`` is the reference solver (the in-house FEM when ``None``), the same
    choice qualification takes; the report and every counterexample name it.
    ``qualification`` is the bundle's qualification report, if any, used only to
    put the worst error found next to the mean error qualification measured.

    ``previous`` is an earlier, verified report for the same bundle (see
    :func:`~piginot.training.parametric_3d_bundle_info.read_red_team`). Its
    counterexamples and fences are kept unchanged and the new search spends its
    budget outside them: searching again never lifts a fence. Its probes are kept
    too (marked ``carried``): their designs are not solved again and their errors
    steer the new search, so a search stopped at a time limit continues.

    ``lineage`` names the bundle this one was retrained from. The search then checks
    first, within its budget, the base bundle's counterexamples (did retraining fix
    them?), then up to a third of the budget on designs the base refused and this
    bundle answers (retraining can widen the out-of-distribution limit), and reports
    both, with the change of the limit, under ``summary["lineage"]``.
    """
    from piginot.reference_solvers import in_house_reference_document

    cfg = RedTeamConfig() if config is None else config
    reference = (
        dict(getattr(backend, "info", None) or {})
        if backend is not None
        else in_house_reference_document()
    ) or {"id": str(getattr(backend, "backend_name", "custom"))}
    rng = np.random.default_rng(cfg.seed)
    guard = TopologyStabilityGuard3D(bundle.spec)
    dim = len(bundle.spec.parameters)
    carried_cx, carried_fences, carried_x = _carried(bundle, previous)
    earlier = _carried_probes(bundle, previous)
    clock = _TimeLimit(deadline, time.monotonic()) if deadline is not None else None

    screen = _Screen()
    rejected_proposals: list[dict[str, Any]] = []
    for design in cfg.proposed_designs:
        x_prop, why_not = _normalize_design(bundle, design)
        if x_prop is None:
            rejected_proposals.append({"parameters": dict(design), "reason": why_not})
            continue
        cand = _screen_one(bundle, guard, x_prop, "proposed", screen)
        if cand is not None:
            screen.candidates.append(cand)
    lineage_doc = _screen_lineage(bundle, guard, screen, lineage)
    screen_stopped = False
    for x, origin in _initial_points(dim, cfg.screen_count, cfg.seed):
        if clock is not None and time.monotonic() > clock.screen_deadline:
            screen_stopped = True
            break
        cand = _screen_one(bundle, guard, x, origin, screen)
        if cand is not None:
            screen.candidates.append(cand)
    base_ok = lineage is not None and lineage.base is not None
    if base_ok and lineage is not None and lineage.base is not None:
        for cand in screen.candidates:
            if cand.origin in ("screen", "corner"):
                cand.base_refused = not _accepted_by(lineage.base, cand)
    newly_accepted_left = max(1, cfg.fem_budget // 3) if base_ok else 0

    max_dofs = max((_dofs(c) for c in screen.candidates), default=0)
    if screen.candidates:
        if dof_guard is not None:
            dof_guard(max_dofs)
        if solve_guard is not None:
            solve_guard(cfg.fem_budget)

    probes: list[dict[str, Any]] = [doc for doc, _ in earlier]
    probed_x: list[FloatArray] = [x for _, x in earlier]
    probed_y: list[float] = []
    fenced: list[FloatArray] = list(carried_x)
    worst_x: FloatArray | None = None
    worst_y = -math.inf
    for doc, x in earlier:
        score = doc.get("score")
        y = (
            math.log(max(float(score), _ERROR_FLOOR))
            if isinstance(score, (int, float)) and math.isfinite(score)
            else (float(np.mean(probed_y)) if probed_y else 0.0)
        )
        probed_y.append(y)
        if doc.get("status") == ProbeStatus.WITHIN_TOLERANCE.value and y > worst_y:
            worst_y, worst_x = y, x
    first_index = len(earlier)
    for index in range(first_index, first_index + cfg.fem_budget):
        if clock is not None and not clock.room_for_a_solve():
            break
        # Climb toward the worst near-miss: fresh candidates around it, screened
        # without FEM. Once it is a counterexample its region is fenced and the
        # search moves on, so this only refines designs not yet known to fail.
        if (
            worst_x is not None
            and index >= _INITIAL_SPREAD_PROBES
            and not _inside_any(worst_x, fenced, cfg.fence_half_width)
        ):
            for x in _local_points(worst_x, cfg.fence_half_width, rng):
                cand = _screen_one(bundle, guard, x, "local", screen)
                # Only designs within the DOF count already checked are solved.
                if cand is not None and _dofs(cand) <= max_dofs:
                    screen.candidates.append(cand)
                elif cand is not None:
                    screen.over_dof_limit += 1
        picked = _pick_next(
            screen.candidates,
            probed_x,
            probed_y,
            fenced,
            cfg.fence_half_width,
            newly_accepted_left,
        )
        if picked is None:
            break
        cand, why = picked
        cand.probed = True
        if cand.base_refused and cand.origin != "lineage":
            newly_accepted_left -= 1
        if charge is not None:
            charge(1)
        solve_started = time.monotonic()
        doc = _probe(bundle, cand, index=index, why=why, config=cfg, backend=backend)
        if clock is not None:
            clock.solve_seconds.append(time.monotonic() - solve_started)
        probes.append(doc)
        probed_x.append(cand.x)
        score = doc.get("score")
        # A failed reference still informs the search (it is not a low error), so it
        # enters the process at the current mean rather than being dropped.
        y = (
            math.log(max(float(score), _ERROR_FLOOR))
            if score is not None
            else (float(np.mean(probed_y)) if probed_y else 0.0)
        )
        probed_y.append(y)
        if doc["status"] == ProbeStatus.COUNTEREXAMPLE.value:
            fenced.append(cand.x)
        elif score is not None and y > worst_y:
            worst_y = y
            worst_x = cand.x

    counterexamples: list[dict[str, Any]] = list(carried_cx)
    fences: list[dict[str, Any]] = list(carried_fences)
    for probe in probes:
        if probe.get("carried") or probe["status"] != ProbeStatus.COUNTEREXAMPLE.value:
            continue
        cx = _counterexample(
            probe,
            number=len(counterexamples) + 1,
            bundle_hash=bundle.bundle_hash,
            config=cfg,
            reference=reference,
        )
        probe["counterexample_id"] = cx["id"]
        counterexamples.append(cx)
        fences.append(_fence(bundle, cx, probe["normalized"], cfg.fence_half_width))

    verdict, findings, summary = _assess(
        probes,
        counterexamples,
        screen,
        cfg,
        qualification,
        carried=len(carried_cx),
        time_limit=clock,
    )
    if screen_stopped:
        findings = (
            *findings,
            f"The screen stopped after {screen.screened} designs to leave time for "
            "exact solves before the call's time limit.",
        )
    if lineage is not None:
        lineage_summary, lineage_findings = _lineage_outcome(
            bundle,
            lineage,
            lineage_doc,
            screen,
            [p for p in probes if not p.get("carried")],
        )
        summary["lineage"] = lineage_summary
        findings = (*lineage_findings, *findings)
    envelope = tuple(
        {
            "name": p.name,
            "lower": float(p.lower),
            "upper": float(p.upper),
            "unit": str(p.unit),
        }
        for p in bundle.spec.parameters
    )
    screen_doc = {
        "screened": screen.screened,
        "accepted": len(screen.candidates),
        "refused": screen.refused,
        "unbuildable": screen.unbuildable,
        "refused_examples": list(screen.refused_examples),
        "proposed": len(cfg.proposed_designs),
        "proposed_outside_envelope": rejected_proposals,
        "local_over_dof_limit": screen.over_dof_limit,
        "stopped_at_time_limit": screen_stopped,
    }
    return Parametric3DRedTeamReport(
        bundle_hash=bundle.bundle_hash,
        config=cfg,
        envelope=envelope,
        screen=screen_doc,
        probes=tuple(probes),
        counterexamples=tuple(counterexamples),
        fences=tuple(fences),
        summary=summary,
        verdict=verdict,
        findings=findings,
        reference_solver=reference,
    )


__all__ = (
    "PARAMETRIC_3D_RED_TEAM_SCHEMA",
    "RED_TEAM_CLAIM_EFFECT",
    "RED_TEAM_COUNTEREXAMPLE_SCHEMA",
    "RED_TEAM_SCOPE",
    "Parametric3DRedTeamReport",
    "ProbeStatus",
    "RedTeamConfig",
    "RedTeamLineage",
    "RedTeamVerdict",
    "fence_containing",
    "red_team_parametric_3d",
)
