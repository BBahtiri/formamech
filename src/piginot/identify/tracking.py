"""Track the loads of a sensor log over time: Kalman filter, RTS smoother, sensor faults.

The per-moment replay (:mod:`piginot.identify.replay`) reads every moment of a
log on its own. Real logs carry more than that: the load at one moment is close
to the load at the next, so neighbouring moments inform each other, and a sensor
that comes loose shows up as a reading that suddenly disagrees with what the
others predict. This module uses both.

Model
-----
The unknowns ``theta`` are the loads of one explanation of the readings (where
the part is held and which faces are loaded, chosen by the per-moment twin).
They follow a random walk, ``theta_k = theta_{k-1} + w_k`` with
``w_k ~ N(0, dt_k * diag(q**2))``, and the readings respond quasi-statically,
``y_k = G theta_k + v_k`` with ``G`` the exact linear FEM response of the part
at the sensors and ``v_k`` the channel noise plus the model error of each
reading (the same terms as the per-moment twin). Quasi-static means the part's
inertia is neglected: right when the loads change slowly compared with the
part's first natural frequency, as in a test rig or a structure in service
under slowly varying loads; not for impacts or resonance.

The load-change rate ``q`` is not guessed: it is the value on a grid that makes
the readings most likely (the innovation likelihood), with each moment's term
capped so a fault cannot drive the choice.

Faults
------
Each moment's innovation ``nu = y - G theta_pred`` is tested against its
covariance ``S``: ``nu' S^-1 nu`` above the ``1 - p`` quantile of the
chi-square law with as many degrees of freedom as readings means the readings
disagree with the prediction more than the noise allows. The channel with the
largest standardized innovation is left out and the test repeated; if the rest
agree, that moment is updated without it and the channel is flagged. If they
still disagree, the moment is refused and the loads carry over from the
prediction, with their band widening.

Scope: numerical inference under the linear-elastic FEM model of the part with a
random-walk load model; not experimental validation.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Final

import numpy as np
from numpy.typing import NDArray

from piginot.identify.contracts import ObservationError

FloatArray = NDArray[np.float64]

TRACKING_SCHEMA: Final = "formamech.sensor-load-tracking-v1"
TRACKING_SCOPE: Final = (
    "Numerical inference over time under the linear-elastic FEM model of the part: the "
    "loads follow a random walk whose rate is fitted to the log, and the part responds "
    "quasi-statically (no inertia), which holds when the loads change slowly compared "
    "with the part's first natural frequency. Smoothed loads use the whole log, before "
    "and after each moment; filtered loads use only the moments up to it. A refused "
    "moment or a flagged sensor is a disagreement with the model, not a diagnosis of the "
    "sensor. Comparing with load cells is a check of the twin on this log, not an "
    "experimental validation."
)
MAX_TRACK_ROWS: Final = 20_000
_Z90: Final = 1.6448536269514722
# Load-change rates tried, as a share of each unknown's scale per sample step.
_RATE_GRID: Final = tuple(float(v) for v in np.logspace(-4.0, 0.5, 13))


@dataclass(frozen=True)
class TrackerModel:
    """What the tracker needs about one explanation of the readings.

    ``g`` is ``(m, p)``: reading ``i`` (canonical units: strain or mm) per unit
    of unknown ``j`` (N for a force component, MPa for a pressure).
    ``noise_sigma`` is the channel noise (``m``), ``model_error_fraction`` the
    model error of each reading as a share of it (``m``), ``open_part`` the
    standard deviation of ``g`` left by a calibration (``(m, p)``, zeros if
    none), ``scale`` the size of each unknown used to set the rate grid and the
    initial spread (``p``).
    """

    g: FloatArray
    noise_sigma: FloatArray
    model_error_fraction: FloatArray
    open_part: FloatArray
    scale: FloatArray
    kinds: NDArray[Any]
    sensor_ids: tuple[str, ...]

    def __post_init__(self) -> None:
        m, p = self.g.shape
        if p < 1 or m < 1:
            raise ObservationError(
                "the tracker needs at least one reading and one load"
            )
        for name, arr, shape in (
            ("noise_sigma", self.noise_sigma, (m,)),
            ("model_error_fraction", self.model_error_fraction, (m,)),
            ("open_part", self.open_part, (m, p)),
            ("scale", self.scale, (p,)),
        ):
            if arr.shape != shape:
                raise ObservationError(
                    f"{name} has shape {arr.shape}, expected {shape}"
                )
        if not np.all(np.isfinite(self.noise_sigma)) or np.any(self.noise_sigma <= 0.0):
            raise ObservationError(
                "every channel needs a positive noise level for tracking; state "
                "noise_sigma_microstrain or noise_sigma_mm"
            )
        if not np.all(np.isfinite(self.scale)) or np.any(self.scale <= 0.0):
            raise ObservationError("every load needs a positive scale for tracking")


@dataclass(frozen=True)
class TrackStep:
    """One moment of the tracked log."""

    verdict: str  # TRACKED, TRACKED_WITHOUT, REFUSED, NO_READING
    used: NDArray[np.bool_]  # channels used in the update
    excluded: tuple[int, ...]  # channels left out by the fault test
    nis: float | None  # normalized innovation squared of the readings used
    dof: int
    reason: str | None


@dataclass(frozen=True)
class TrackResult:
    """Filtered and smoothed loads at every tracked row, with the fault record."""

    times_s: FloatArray
    filtered_mean: FloatArray  # (n, p)
    filtered_cov: FloatArray  # (n, p, p)
    smoothed_mean: FloatArray
    smoothed_cov: FloatArray
    steps: tuple[TrackStep, ...]
    rate_share: float
    rate_per_step: FloatArray  # q * sqrt(dt_ref), per unknown
    log_likelihood: float
    rate_grid: tuple[tuple[float, float], ...]  # (share, capped log-likelihood)
    false_alarm: float
    standardized_innovation: FloatArray  # (n, m), NaN where not used


def chi2_quantile(dof: int, prob: float) -> float:
    """Quantile of the chi-square law (scipy when present, else Wilson-Hilferty)."""
    try:
        from scipy.stats import chi2  # type: ignore[import-untyped]

        return float(chi2.ppf(prob, dof))
    except ImportError:  # pragma: no cover - scipy is part of the fem extra
        from statistics import NormalDist

        z = NormalDist().inv_cdf(prob)
        k = float(dof)
        return k * (1.0 - 2.0 / (9.0 * k) + z * math.sqrt(2.0 / (9.0 * k))) ** 3


def _reading_sigma(model: TrackerModel, y: FloatArray, theta: FloatArray) -> FloatArray:
    """Noise plus model error of each reading at one moment (as the per-moment twin)."""
    scale_w = np.zeros(y.size)
    for kind in ("strain", "displacement"):
        sel = (model.kinds == kind) & np.isfinite(y)
        if np.any(sel):
            floor = 0.1 * float(np.sqrt(np.mean(y[sel] ** 2)))
            scale_w[sel] = np.maximum(np.abs(y[sel]), floor)
    var = model.noise_sigma**2 + (model.model_error_fraction * scale_w) ** 2
    if np.any(model.open_part):
        var = var + (model.open_part**2) @ (theta**2)
    return np.asarray(np.sqrt(var), dtype=np.float64)


def _innovation(
    g: FloatArray, r_sd: FloatArray, p_pred: FloatArray, nu: FloatArray
) -> tuple[float, FloatArray, FloatArray, float]:
    """NIS, gain, posterior covariance and log det S for one update (information form).

    ``S = G P G' + R``; with ``R`` diagonal, Woodbury keeps every step ``O(m p^2)``.
    """
    gw = g / r_sd[:, None]
    nuw = nu / r_sd
    p_inv = np.linalg.inv(p_pred)
    info = p_inv + gw.T @ gw
    chol = np.linalg.cholesky(info)
    rhs = gw.T @ nuw
    tmp = np.linalg.solve(chol.T, np.linalg.solve(chol, rhs))
    nis = float(nuw @ nuw - rhs @ tmp)
    inv_chol = np.linalg.inv(chol)
    post = inv_chol.T @ inv_chol
    gain = post @ gw.T / r_sd[None, :]
    sign, logdet_p = np.linalg.slogdet(p_pred)
    logdet_s = (
        2.0 * float(np.sum(np.log(r_sd)))
        + float(logdet_p)
        + 2.0 * float(np.sum(np.log(np.diag(chol))))
    )
    return nis, gain, post, logdet_s


def _run_filter(
    model: TrackerModel,
    y: FloatArray,
    dt: FloatArray,
    q: FloatArray,
    x0: FloatArray,
    p0: FloatArray,
    *,
    false_alarm: float,
    isolate: bool,
    deadline: float | None = None,
    clock: Callable[[], float] | None = None,
) -> tuple[
    FloatArray, FloatArray, FloatArray, FloatArray, list[TrackStep], float, FloatArray
]:
    n, m = y.shape
    p = model.g.shape[1]
    xf = np.zeros((n, p))
    pf = np.zeros((n, p, p))
    xp = np.zeros((n, p))
    pp = np.zeros((n, p, p))
    steps: list[TrackStep] = []
    z_std = np.full((n, m), np.nan)
    loglik = 0.0
    x = x0.copy()
    cov = p0.copy()
    q2 = q**2
    thresholds: dict[int, float] = {}

    def limit(dof: int) -> float:
        if dof not in thresholds:
            thresholds[dof] = chi2_quantile(dof, 1.0 - false_alarm)
        return thresholds[dof]

    for k in range(n):
        if deadline is not None and clock is not None and clock() > deadline:
            raise TimeoutError
        cov = cov + float(dt[k]) * np.diag(q2)
        xp[k], pp[k] = x, cov
        avail = np.isfinite(y[k])
        if not np.any(avail):
            steps.append(
                TrackStep("NO_READING", avail, (), None, 0, "no channel has a reading")
            )
            xf[k], pf[k] = x, cov
            continue
        r_sd = _reading_sigma(model, y[k], x)
        used = avail.copy()
        excluded: list[int] = []
        verdict = "TRACKED"
        reason: str | None = None
        while True:
            idx = np.nonzero(used)[0]
            g_u = model.g[idx]
            nu = y[k, idx] - g_u @ x
            nis, gain, post, logdet_s = _innovation(g_u, r_sd[idx], cov, nu)
            dof = int(idx.size)
            if nis <= limit(dof) or not isolate:
                break
            if dof <= 1:
                verdict, reason = (
                    "REFUSED",
                    (
                        f"the readings disagree with the predicted loads (NIS {nis:.1f} above "
                        f"{limit(dof):.1f}) and no channel is left to check them"
                    ),
                )
                break
            s_diag = np.einsum("ij,jk,ik->i", g_u, cov, g_u) + r_sd[idx] ** 2
            worst = int(idx[int(np.argmax(np.abs(nu) / np.sqrt(s_diag)))])
            trial = used.copy()
            trial[worst] = False
            t_idx = np.nonzero(trial)[0]
            nu_t = y[k, t_idx] - model.g[t_idx] @ x
            nis_t, *_ = _innovation(model.g[t_idx], r_sd[t_idx], cov, nu_t)
            if nis_t <= limit(int(t_idx.size)):
                used = trial
                excluded.append(worst)
                verdict = "TRACKED_WITHOUT"
                continue
            verdict, reason = (
                "REFUSED",
                (
                    f"the readings disagree with the predicted loads (NIS {nis:.1f} above "
                    f"{limit(dof):.1f}) and leaving out the furthest-off channel does not "
                    "explain it; the loads may have jumped, or more than one channel is off"
                ),
            )
            break
        # Each moment's term is capped so one outlier cannot pick the load-change rate.
        loglik += -0.5 * (
            min(nis, limit(dof)) + logdet_s + dof * math.log(2.0 * math.pi)
        )
        if verdict == "REFUSED":
            steps.append(
                TrackStep(
                    verdict, np.zeros(m, dtype=bool), tuple(excluded), nis, dof, reason
                )
            )
            xf[k], pf[k] = x, cov
            continue
        idx = np.nonzero(used)[0]
        nu = y[k, idx] - model.g[idx] @ x
        s_diag = (
            np.einsum("ij,jk,ik->i", model.g[idx], cov, model.g[idx]) + r_sd[idx] ** 2
        )
        z_std[k, idx] = nu / np.sqrt(s_diag)
        x = x + gain @ nu
        cov = 0.5 * (post + post.T)
        xf[k], pf[k] = x, cov
        steps.append(TrackStep(verdict, used, tuple(excluded), nis, dof, reason))
    return xf, pf, xp, pp, steps, loglik, z_std


def _smooth(
    xf: FloatArray, pf: FloatArray, xp: FloatArray, pp: FloatArray
) -> tuple[FloatArray, FloatArray]:
    """Rauch-Tung-Striebel smoother for the random walk (transition = identity)."""
    n = xf.shape[0]
    xs = xf.copy()
    ps = pf.copy()
    for k in range(n - 2, -1, -1):
        c = np.linalg.solve(pp[k + 1].T, pf[k].T).T
        xs[k] = xf[k] + c @ (xs[k + 1] - xp[k + 1])
        pk = pf[k] + c @ (ps[k + 1] - pp[k + 1]) @ c.T
        ps[k] = 0.5 * (pk + pk.T)
    return xs, ps


def track_loads(
    model: TrackerModel,
    readings: FloatArray,
    times_s: FloatArray,
    *,
    initial_mean: FloatArray | None = None,
    false_alarm: float = 1.0e-3,
    rate_share: float | None = None,
    deadline: float | None = None,
    clock: Callable[[], float] | None = None,
) -> TrackResult:
    """Filter and smooth the loads over ``readings`` (``(n, m)``, NaN = gap).

    ``rate_share`` fixes the load-change rate per sample step as a share of each
    unknown's scale; ``None`` fits it to the log.
    """
    y = np.asarray(readings, dtype=np.float64)
    t = np.asarray(times_s, dtype=np.float64)
    if y.ndim != 2 or y.shape[1] != model.g.shape[0]:
        raise ObservationError(
            f"readings must be (moments, {model.g.shape[0]} channels), got {y.shape}"
        )
    if t.shape != (y.shape[0],) or y.shape[0] < 3:
        raise ObservationError("tracking needs at least three moments with their times")
    if not 0.0 < false_alarm < 0.5:
        raise ObservationError("false_alarm must lie between 0 and 0.5")
    steps_dt = np.diff(t)
    if np.any(steps_dt < 0.0):
        raise ObservationError("times must not go backwards")
    positive = steps_dt[steps_dt > 0.0]
    dt_ref = float(np.median(positive)) if positive.size else 1.0
    # The random walk's variance grows with time: dt in units of the typical step.
    dt = np.concatenate([[1.0], steps_dt / dt_ref])
    p = model.g.shape[1]
    x0 = (
        np.zeros(p)
        if initial_mean is None
        else np.asarray(initial_mean, dtype=np.float64)
    )
    p0 = np.diag((3.0 * model.scale) ** 2)

    grid: list[tuple[float, float]] = []
    if rate_share is None:
        best = (-math.inf, _RATE_GRID[0])
        for share in _RATE_GRID:
            *_, ll, _z = _run_filter(
                model,
                y,
                dt,
                share * model.scale,
                x0,
                p0,
                false_alarm=false_alarm,
                isolate=False,
                deadline=deadline,
                clock=clock,
            )
            grid.append((share, float(ll)))
            if ll > best[0]:
                best = (ll, share)
        share = best[1]
    else:
        if not (math.isfinite(rate_share) and rate_share > 0.0):
            raise ObservationError("rate_share must be a positive number")
        share = float(rate_share)
    q = share * model.scale
    xf, pf, xp, pp, steps, ll, z_std = _run_filter(
        model,
        y,
        dt,
        q,
        x0,
        p0,
        false_alarm=false_alarm,
        isolate=True,
        deadline=deadline,
        clock=clock,
    )
    xs, ps = _smooth(xf, pf, xp, pp)
    return TrackResult(
        times_s=t,
        filtered_mean=xf,
        filtered_cov=pf,
        smoothed_mean=xs,
        smoothed_cov=ps,
        steps=tuple(steps),
        rate_share=share,
        rate_per_step=q,
        log_likelihood=float(ll),
        rate_grid=tuple(grid),
        false_alarm=float(false_alarm),
        standardized_innovation=z_std,
    )


def consistency(result: TrackResult) -> dict[str, Any]:
    """Whether the innovations behave like the stated noise (the NIS check).

    For a consistent filter each moment's NIS follows a chi-square law with as
    many degrees of freedom as readings used, so about 2.5% fall above its
    97.5% quantile and 2.5% below its 2.5% quantile. Too many above means the
    readings move more than the noise and model error allow: the bands are too
    narrow, and the status says so. Too many below means the stated noise or
    model error is larger than the log shows: the bands are wider than needed
    (conservative). A channel whose standardized innovations average far from
    zero has a systematic offset against the model, which a calibration with
    known loads would measure.
    """
    above = 0
    below = 0
    tested = 0
    for st in result.steps:
        if st.nis is None or st.verdict == "REFUSED":
            continue
        tested += 1
        if st.nis > chi2_quantile(st.dof, 0.975):
            above += 1
        elif st.nis < chi2_quantile(st.dof, 0.025):
            below += 1
    n = max(tested, 1)
    share_above = above / n
    share_below = below / n
    # Upper end of the 95% range of the share of moments above, for ``tested``
    # binomial trials with probability 2.5%.
    allowed = min(0.025 + 2.0 * math.sqrt(0.025 * 0.975 / n), 1.0)
    z = result.standardized_innovation
    biased: list[dict[str, Any]] = []
    for j in range(z.shape[1]):
        col = z[:, j][np.isfinite(z[:, j])]
        if col.size < 10:
            continue
        mean = float(np.mean(col))
        # Innovations of a random-walk filter are close to white, so the mean of n of
        # them has a spread of about 1/sqrt(n).
        if abs(mean) > 4.0 / math.sqrt(col.size) and abs(mean) > 0.5:
            biased.append(
                {
                    "channel": j,
                    "mean_standardized_innovation": mean,
                    "moments": int(col.size),
                }
            )
    return {
        "moments_tested": tested,
        "share_above_97_5": share_above,
        "share_below_2_5": share_below,
        "expected_share_each_side": 0.025,
        "allowed_share_above": allowed,
        "consistent": tested > 0 and share_above <= allowed,
        "conservative": share_below > allowed,
        "biased_channels": biased,
    }


def channel_faults(
    result: TrackResult, sensor_ids: Sequence[str]
) -> list[dict[str, Any]]:
    """Every channel the fault test left out, when and how often."""
    out: list[dict[str, Any]] = []
    tested = [i for i, st in enumerate(result.steps) if st.verdict != "NO_READING"]
    for j, sid in enumerate(sensor_ids):
        hits = [i for i in tested if j in result.steps[i].excluded]
        if not hits:
            continue
        after = [i for i in tested if i >= hits[0]]
        share_after = len(hits) / max(len(after), 1)
        out.append(
            {
                "sensor_id": sid,
                "moments_left_out": len(hits),
                "first_t_s": float(result.times_s[hits[0]]),
                "last_t_s": float(result.times_s[hits[-1]]),
                "share_after_first": share_after,
                # Left out at most moments since it first was: it stays off, as a
                # loose or broken sensor does, rather than one spike.
                "persistent": share_after >= 0.5 and len(hits) >= 3,
            }
        )
    return out


def summarize_tracking(
    result: TrackResult, sensor_ids: Sequence[str]
) -> dict[str, Any]:
    counts: dict[str, int] = {}
    for st in result.steps:
        counts[st.verdict] = counts.get(st.verdict, 0) + 1
    return {
        "moments": len(result.steps),
        "verdicts": dict(sorted(counts.items())),
        "rate_share_per_step": result.rate_share,
        "rate_fitted": bool(result.rate_grid),
        "rate_grid": [
            {"share": s, "capped_log_likelihood": ll} for s, ll in result.rate_grid
        ],
        "false_alarm": result.false_alarm,
        "log_likelihood": result.log_likelihood,
        "consistency": consistency(result),
        "channel_faults": channel_faults(result, sensor_ids),
    }


def magnitude_band(
    vec: FloatArray, cov: FloatArray
) -> tuple[float, tuple[float, float]]:
    """Magnitude of a force and its 90% band, from the spread along its direction."""
    mag = float(np.linalg.norm(vec))
    if mag <= 0.0:
        half = _Z90 * float(np.sqrt(np.max(np.diag(cov))))
        return 0.0, (0.0, half)
    d = vec / mag
    half = _Z90 * float(np.sqrt(max(float(d @ cov @ d), 0.0)))
    return mag, (max(mag - half, 0.0), mag + half)


def face_loads(
    columns: Sequence[Any],
    mean: FloatArray,
    cov: FloatArray,
    area_of: Callable[[str], float],
    normal_of: Callable[[str], FloatArray],
) -> list[dict[str, Any]]:
    """Force on each loaded face, in the shape of the replay's per-moment loads."""
    out: list[dict[str, Any]] = []
    faces = list(dict.fromkeys(c.face_tag for c in columns))
    for face in faces:
        idx = [j for j, c in enumerate(columns) if c.face_tag == face]
        kinds = {columns[j].kind for j in idx}
        if kinds == {"pressure"}:
            j = idx[0]
            area = float(area_of(face))
            n = np.asarray(normal_of(face), dtype=np.float64)
            jac = (-area * n)[:, None]  # force per MPa
            vec = jac[:, 0] * float(mean[j])
            fcov = jac @ np.array([[cov[j, j]]]) @ jac.T
            kind = "pressure"
        else:
            order = {c: k for k, c in enumerate("xyz")}
            idx = sorted(idx, key=lambda jj: order[columns[jj].component])
            vec = np.asarray(mean[idx], dtype=np.float64)
            fcov = np.asarray(cov[np.ix_(idx, idx)], dtype=np.float64)
            kind = "force"
        sd = np.sqrt(np.maximum(np.diag(fcov), 0.0))
        mag, band = magnitude_band(vec, fcov)
        out.append(
            {
                "face_tag": face,
                "kind": kind,
                "force_n": [float(v) for v in vec],
                "force_90_n": [
                    [float(v - _Z90 * s), float(v + _Z90 * s)]
                    for v, s in zip(vec, sd, strict=True)
                ],
                "magnitude_n": mag,
                "magnitude_90_n": [band[0], band[1]],
            }
        )
    return out


def tracking_frames(
    result: TrackResult,
    rows: Sequence[int],
    columns: Sequence[Any],
    area_of: Callable[[str], float],
    normal_of: Callable[[str], FloatArray],
    sensor_ids: Sequence[str],
    peak_of: Callable[[FloatArray], float] | None = None,
) -> list[dict[str, Any]]:
    """One record per tracked row: smoothed and filtered loads, verdict, left-out channels."""
    frames: list[dict[str, Any]] = []
    for k, st in enumerate(result.steps):
        smoothed = face_loads(
            columns, result.smoothed_mean[k], result.smoothed_cov[k], area_of, normal_of
        )
        filtered = face_loads(
            columns, result.filtered_mean[k], result.filtered_cov[k], area_of, normal_of
        )
        frames.append(
            {
                "row": int(rows[k]),
                "t_s": float(result.times_s[k]),
                "verdict": st.verdict,
                "reason": st.reason,
                "left_out": [sensor_ids[j] for j in st.excluded],
                "nis": st.nis,
                "readings_used": int(np.count_nonzero(st.used)),
                "loads": smoothed,
                "filtered_magnitude_n": {
                    ld["face_tag"]: ld["magnitude_n"] for ld in filtered
                },
                "peak_von_mises_mpa": None
                if peak_of is None
                else float(peak_of(result.smoothed_mean[k])),
            }
        )
    return frames


def track_rows(
    times_s: FloatArray,
    rows: Sequence[int] | NDArray[np.intp],
    max_rows: int = MAX_TRACK_ROWS,
) -> NDArray[np.intp]:
    """Rows of the window to track, thinned evenly beyond ``max_rows``."""
    arr = np.asarray(rows, dtype=np.intp)
    if arr.size > max_rows:
        arr = np.unique(
            arr[np.linspace(0, arr.size - 1, max_rows).round().astype(np.intp)]
        )
    return arr


def reference_frames(
    frames: Sequence[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    """Tracked frames in the shape :func:`~piginot.identify.replay.compare_references` reads."""
    return [
        {
            **dict(fr),
            "verdict": "IDENTIFIED"
            if fr["verdict"] in ("TRACKED", "TRACKED_WITHOUT")
            else fr["verdict"],
            "unloaded_upper_90_n": {},
        }
        for fr in frames
    ]


__all__ = (
    "MAX_TRACK_ROWS",
    "TRACKING_SCHEMA",
    "TRACKING_SCOPE",
    "TrackResult",
    "TrackStep",
    "TrackerModel",
    "channel_faults",
    "chi2_quantile",
    "consistency",
    "face_loads",
    "magnitude_band",
    "reference_frames",
    "summarize_tracking",
    "track_loads",
    "track_rows",
    "tracking_frames",
)
