"""Sensor Twin: the loads and the full field of a part from a few sensor readings.

Each hypothesis says where the part is held and which faces carry load, and
how each loaded face is loaded (an arbitrary force, or a normal pressure). For
every hypothesis the readings are fitted with a Gaussian linear model on the
exact FEM responses of the part:

* the prior on each load is broad and centred on zero, so the data decide;
* the noise is the sigma the file states, or an estimate that says where it
  came from;
* the posterior gives a mean, a covariance and draws, and the draws carry the
  spread into the stress everywhere, including where nothing is measured.

Hypotheses are compared on readings they did not see (five folds, so each
fold holds out a fifth of the sensors; readings of one DIC point stay
together). Among those that predict held-out readings equally well, the one
with the fewest unknowns wins. The verdict is ``IDENTIFIED`` only when that
choice is unique, every load is fixed by the data, the held-out misfit is
consistent with the noise and the answer stays in the linear-elastic range;
otherwise ``AMBIGUOUS`` or ``REFUSED`` with the reasons.
"""

from __future__ import annotations

import itertools
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Final

import numpy as np
from numpy.typing import NDArray

from piginot.identify.contracts import (
    IDENTIFICATION_REPORT_SCHEMA,
    IdentificationVerdict,
    ObservationError,
    SensorObservation,
    SensorReading,
    identification_receipt,
)
from piginot.identify.response import (
    LinearPartModel,
    LoadColumn,
    PointLocator,
    SensorOperator,
    build_sensor_operator,
    describe_support,
    parse_support,
    von_mises_from_voigt,
)

FloatArray = NDArray[np.float64]

SENSOR_TWIN_KIND: Final = "sensor-twin"
EPISTEMIC_SCOPE: Final = (
    "Numerical inference: the loads and field that best explain these readings under "
    "a linear-elastic FEM model of the part with the stated supports and material. "
    "Not a measurement of the field, not an experimental validation (experimental_"
    "validation = False) and not valid beyond small strain and the elastic range."
)


@dataclass(frozen=True)
class TwinSettings:
    """Decision rules of the Sensor Twin. The defaults are the proposed G1 values."""

    folds: int = 5
    equal_relative: float = 0.05
    equal_absolute: float = 0.05
    max_heldout_misfit: float = 2.0
    informed_ratio: float = 0.3
    max_principal_strain: float = 0.005
    prior_force_n: float = 1.0e4
    draws: int = 200
    seed: int = 0
    noise_sigma_strain: float | None = None
    noise_sigma_mm: float | None = None
    # The FEM model of the part is not exact (mesh, geometry, how the clamp really
    # holds). This share of each reading is added to its noise, so a model error
    # of that size is not mistaken for a wrong explanation.
    model_error_fraction: float = 0.02
    # Readings of the real part per reading of the model, measured on a test with
    # known loads (see :func:`calibrate`). It scales the model's response at the
    # sensors and its displacements; stresses follow the loads.
    response_scale: float = 1.0
    # Model error per sensor id, measured by :func:`calibrate`; a sensor not listed
    # gets ``model_error_fraction``. A gage where the model is worse counts less.
    model_error_by_sensor: Mapping[str, float] = field(default_factory=dict)


@dataclass(frozen=True)
class Hypothesis:
    """Where the part is held, which faces are loaded and how."""

    hypothesis_id: str
    support_index: int
    clamped_faces: tuple[str, ...]
    load_faces: tuple[str, ...]
    parametrization: str  # "force" (3 unknowns per face) or "pressure" (1 per face)

    @property
    def columns(self) -> tuple[LoadColumn, ...]:
        cols: list[LoadColumn] = []
        for f in self.load_faces:
            if self.parametrization == "force":
                cols.extend(LoadColumn(f, "force", c) for c in "xyz")
            else:
                cols.append(LoadColumn(f, "pressure"))
        return tuple(cols)

    @property
    def n_params(self) -> int:
        return len(self.columns)

    def label(self) -> str:
        how = "a force on" if self.parametrization == "force" else "a pressure on"
        faces = ", ".join(self.load_faces)
        held = ", ".join(describe_support(c) for c in self.clamped_faces)
        return f"{how} {faces}; held at {held}"


def enumerate_hypotheses(
    support_sets: Sequence[Sequence[str]],
    candidate_load_faces: Sequence[str],
    *,
    max_faces: int = 2,
    max_hypotheses: int = 64,
) -> tuple[Hypothesis, ...]:
    """Every support set times every non-empty set of up to ``max_faces`` loaded faces, force or pressure."""
    faces = tuple(dict.fromkeys(candidate_load_faces))
    if not faces:
        raise ObservationError("name at least one face that may carry the load")
    if not support_sets:
        raise ObservationError("name at least one set of clamped faces")
    out: list[Hypothesis] = []
    for s_idx, support in enumerate(support_sets):
        clamped = tuple(dict.fromkeys(support))
        held = {parse_support(c)[0] for c in clamped}
        usable = tuple(f for f in faces if f not in held)
        for size in range(1, min(max_faces, len(usable)) + 1):
            for subset in itertools.combinations(usable, size):
                for how in ("pressure", "force"):
                    out.append(
                        Hypothesis(
                            hypothesis_id=f"H{len(out) + 1:02d}",
                            support_index=s_idx,
                            clamped_faces=clamped,
                            load_faces=subset,
                            parametrization=how,
                        )
                    )
    if not out:
        raise ObservationError("every candidate load face is also held")
    if len(out) > max_hypotheses:
        raise ObservationError(
            f"{len(out)} hypotheses is more than {max_hypotheses}; name fewer candidate "
            "load faces or support sets"
        )
    return tuple(out)


@dataclass
class _Fit:
    mean: FloatArray
    cov: FloatArray
    prior_std: FloatArray
    chi2: float
    log_evidence: float


def _fit(a: FloatArray, b: FloatArray, prior_std: FloatArray) -> _Fit:
    """Gaussian posterior of ``theta`` for whitened ``b = a theta + e``, ``e ~ N(0, I)``."""
    prec = a.T @ a + np.diag(1.0 / prior_std**2)
    chol = np.linalg.cholesky(prec)
    rhs = a.T @ b
    mean = np.linalg.solve(chol.T, np.linalg.solve(chol, rhs))
    inv_chol = np.linalg.inv(chol)
    cov = inv_chol.T @ inv_chol
    resid = a @ mean - b
    chi2 = float(resid @ resid)
    # log N(b; 0, I + A S A^T) through the matrix determinant lemma.
    logdet = 2.0 * float(np.sum(np.log(np.diag(chol)))) + float(
        np.sum(np.log(prior_std**2))
    )
    quad = float(b @ b - rhs @ mean)
    log_ev = -0.5 * (quad + logdet + b.size * math.log(2.0 * math.pi))
    return _Fit(mean=mean, cov=cov, prior_std=prior_std, chi2=chi2, log_evidence=log_ev)


def _face_forces(
    h: Hypothesis,
    model: LinearPartModel,
    mean: FloatArray,
    cov: FloatArray | None,
) -> dict[str, tuple[FloatArray, float]]:
    """Resultant force (N) on each loaded face of ``h``, with its spread when ``cov`` is given."""
    out: dict[str, tuple[FloatArray, float]] = {}
    k = 0
    for face in h.load_faces:
        if h.parametrization == "force":
            vec = np.asarray(mean[k : k + 3], dtype=np.float64)
            sd = (
                0.0
                if cov is None
                else float(np.sqrt(np.trace(cov[k : k + 3, k : k + 3])))
            )
            k += 3
        else:
            area = model.face_area_mm2(face)
            vec = -float(mean[k]) * area * np.asarray(model.face_normal(face))
            sd = 0.0 if cov is None else float(np.sqrt(cov[k, k])) * area
            k += 1
        out[face] = (vec, sd)
    return out


def _describe(c: LoadColumn) -> str:
    if c.kind == "force":
        return f"the {c.component} component of the force on {c.face_tag}"
    return f"the pressure on {c.face_tag}"


def _spread(h: Hypothesis, fit: _Fit) -> FloatArray:
    """Posterior spread of each unknown, relative to its prior and to the load on its face.

    A value near zero means the readings pin the unknown down; a value near one
    or above means the answer for it is mostly prior or noise.
    """
    post = np.sqrt(np.diag(fit.cov))
    out = post / fit.prior_std
    k = 0
    for _face in h.load_faces:
        n = 3 if h.parametrization == "force" else 1
        scale = float(np.linalg.norm(fit.mean[k : k + n]))
        rel = post[k : k + n] / max(scale, 1.0e-300)
        out[k : k + n] = np.maximum(out[k : k + n], rel)
        k += n
    return out


def _folds(groups: Sequence[str], k: int, seed: int) -> list[NDArray[np.intp]]:
    uniq = sorted(set(groups))
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(uniq))
    fold_of_group = {uniq[g]: int(i % k) for i, g in enumerate(order)}
    fold = np.array([fold_of_group[g] for g in groups])
    return [np.nonzero(fold == f)[0] for f in range(k) if np.any(fold == f)]


@dataclass
class TwinOutcome:
    """The report document and the nodal fields of the selected hypothesis."""

    report: dict[str, Any]
    fields: dict[str, FloatArray] = field(default_factory=dict)
    proposed_brief: dict[str, Any] | None = None

    @property
    def verdict(self) -> IdentificationVerdict:
        return IdentificationVerdict(self.report["verdict"])


def _noise(
    obs: SensorObservation, settings: TwinSettings
) -> tuple[FloatArray, dict[str, Any], NDArray[np.bool_]]:
    """Per-reading sigma, how it was obtained, and which readings still need an estimate."""
    sig = np.full(obs.count, np.nan)
    sources: dict[str, Any] = {}
    file_est = obs.noise_estimate.get("sigma") if obs.noise_estimate else None
    for i, r in enumerate(obs.readings):
        if r.sigma is not None:
            sig[i] = r.sigma
            sources[r.kind] = "stated in the sensor file"
        elif r.kind == "strain" and settings.noise_sigma_strain is not None:
            sig[i] = settings.noise_sigma_strain
            sources[r.kind] = "given as an argument"
        elif r.kind == "displacement" and settings.noise_sigma_mm is not None:
            sig[i] = settings.noise_sigma_mm
            sources[r.kind] = "given as an argument"
        elif r.kind == "strain" and file_est is not None:
            sig[i] = float(file_est)
            sources[r.kind] = str(
                obs.noise_estimate.get("method", "estimated from the file")
            )
    return sig, sources, np.isnan(sig)


def reconstruct(
    models: Sequence[LinearPartModel],
    operator: SensorOperator,
    obs: SensorObservation,
    hypotheses: Sequence[Hypothesis],
    *,
    allowable_von_mises_mpa: float | None = None,
    settings: TwinSettings | None = None,
) -> TwinOutcome:
    """Rank ``hypotheses`` against the readings and reconstruct the selected one."""
    cfg = settings or TwinSettings()
    m = obs.count
    if len({r.group or r.sensor_id for r in obs.readings}) < 2 or m < 3:
        raise ObservationError(
            f"{m} reading(s) cannot be checked against each other; at least three, from "
            "two or more sensors, are needed"
        )
    values = np.array([r.value for r in obs.readings])
    kinds = np.array([r.kind for r in obs.readings])
    groups = [r.group for r in obs.readings]
    h_mat = operator.matrix

    # Responses of every hypothesis, reused across folds.
    scale = float(cfg.response_scale)
    if not (math.isfinite(scale) and scale > 0.0):
        raise ObservationError("response_scale must be a positive number")

    def design(h: Hypothesis) -> FloatArray:
        model = models[h.support_index]
        u_cols = np.stack([model.response(c)[0] for c in h.columns], axis=1)
        return np.asarray(scale * (h_mat @ u_cols), dtype=np.float64)

    designs = {h.hypothesis_id: design(h) for h in hypotheses}

    sigma, sources, need = _noise(obs, cfg)
    if np.any(need):
        # Estimate what the file does not state from the most flexible hypothesis.
        widest = max(hypotheses, key=lambda h: h.n_params)
        g = designs[widest.hypothesis_id]
        theta, *_ = np.linalg.lstsq(g, values, rcond=None)
        resid = values - g @ theta
        for kind in ("strain", "displacement"):
            mask = need & (kinds == kind)
            if not np.any(mask):
                continue
            sel = kinds == kind
            dof = max(int(sel.sum()) - widest.n_params, 1)
            est = math.sqrt(float(np.sum(resid[sel] ** 2)) / dof)
            floor = 1.0e-3 * float(np.sqrt(np.mean(values[sel] ** 2)) or 1.0)
            sigma[mask] = max(est, floor, 1.0e-12)
            sources[kind] = (
                "estimated from the residual of the most flexible hypothesis; the "
                "held-out check is weaker than with a stated sigma"
            )

    noise_sigma = sigma.copy()
    fractions = np.array(
        [
            float(cfg.model_error_by_sensor.get(r.sensor_id, cfg.model_error_fraction))
            for r in obs.readings
        ]
    )
    if np.any(fractions > 0.0):
        for kind in ("strain", "displacement"):
            sel = kinds == kind
            if not np.any(sel):
                continue
            rms = float(np.sqrt(np.mean(values[sel] ** 2)))
            floor = 0.1 * rms
            model_sd = fractions[sel] * np.maximum(np.abs(values[sel]), floor)
            sigma[sel] = np.sqrt(sigma[sel] ** 2 + model_sd**2)
    b = values / sigma
    folds = _folds(groups, max(2, min(cfg.folds, len(set(groups)))), cfg.seed)

    def prior_for(h: Hypothesis) -> FloatArray:
        model = models[h.support_index]
        out = []
        for c in h.columns:
            if c.kind == "force":
                out.append(cfg.prior_force_n)
            else:
                out.append(cfg.prior_force_n / model.face_area_mm2(c.face_tag))
        return np.array(out, dtype=np.float64)

    rows: list[dict[str, Any]] = []
    fits: dict[str, _Fit] = {}
    heldout_z: dict[str, FloatArray] = {}
    for h in hypotheses:
        a = designs[h.hypothesis_id] / sigma[:, None]
        prior = prior_for(h)
        full = _fit(a, b, prior)
        fits[h.hypothesis_id] = full
        z = np.full(m, np.nan)
        z_cal = np.full(m, np.nan)
        for test in folds:
            train = np.setdiff1d(np.arange(m), test)
            if train.size == 0:
                continue
            f = _fit(a[train], b[train], prior)
            z[test] = a[test] @ f.mean - b[test]
            # Predictive spread: the noise plus what the training readings left open.
            var = 1.0 + np.einsum("ij,jk,ik->i", a[test], f.cov, a[test])
            z_cal[test] = z[test] / np.sqrt(var)
        heldout_z[h.hypothesis_id] = z_cal
        ratio = _spread(h, full)
        rows.append(
            {
                "hypothesis_id": h.hypothesis_id,
                "label": h.label(),
                "clamped_faces": list(h.clamped_faces),
                "load_faces": list(h.load_faces),
                "parametrization": h.parametrization,
                "n_params": h.n_params,
                "heldout_misfit_ratio": float(np.sqrt(np.nanmean(z**2))),
                "heldout_calibrated_misfit": float(np.sqrt(np.nanmean(z_cal**2))),
                "fit_misfit_ratio": float(math.sqrt(full.chi2 / m)),
                "log_evidence": float(full.log_evidence),
                "worst_relative_spread": float(np.max(ratio)),
                "every_load_informed": bool(np.all(ratio < cfg.informed_ratio))
                and m >= h.n_params + 2,
            }
        )

    def _lack(row: Mapping[str, Any]) -> str:
        h_r = next(h for h in hypotheses if h.hypothesis_id == row["hypothesis_id"])
        if m < h_r.n_params + 2:
            return f"{m} readings are too few for its {h_r.n_params} unknowns"
        spread_r = _spread(h_r, fits[h_r.hypothesis_id])
        return "the readings do not fix " + ", ".join(
            _describe(c)
            for c, rr in zip(h_r.columns, spread_r, strict=True)
            if rr >= cfg.informed_ratio
        )

    # An explanation whose loads the readings cannot fix is no answer, however well
    # it scores: its extra freedom fits the noise. Rank the ones the data fix; only
    # when there is none does an unfixed one go forward, to be refused.
    fixed = [r for r in rows if r["every_load_informed"]]
    pool = fixed or rows
    best_cv = min(r["heldout_misfit_ratio"] for r in pool)
    # "As good as the best" allows for the sampling noise of the held-out score
    # itself (about score / sqrt(2 m) for m readings), the one-standard-error rule.
    limit = best_cv * (1.0 + cfg.equal_relative) + max(
        cfg.equal_absolute, best_cv / math.sqrt(2.0 * m)
    )
    equals = [r for r in pool if r["heldout_misfit_ratio"] <= limit]
    for r in rows:
        r["within_tolerance_of_best"] = r in equals
    simplest = min(r["n_params"] for r in equals)
    tied = sorted(
        (r for r in equals if r["n_params"] == simplest),
        key=lambda r: r["heldout_misfit_ratio"],
    )
    chosen_row = tied[0]
    chosen = next(
        h for h in hypotheses if h.hypothesis_id == chosen_row["hypothesis_id"]
    )
    for r in rows:
        r["selected"] = r is chosen_row
    # Explanations the readings cannot pin down still count against a unique answer:
    # one that is no more complex and fits the readings as well means the loads are
    # not singled out by the data.
    explain_limit = 1.0 + 2.0 / math.sqrt(m)
    unfixed = [r for r in rows if not r["every_load_informed"] and r is not chosen_row]
    rivals = [
        r
        for r in unfixed
        if r["n_params"] <= chosen_row["n_params"]
        and r["fit_misfit_ratio"] <= explain_limit
    ]
    better_unfixed = [
        r["hypothesis_id"] for r in unfixed if r["heldout_misfit_ratio"] < best_cv
    ]
    rows.sort(
        key=lambda r: (
            not r["within_tolerance_of_best"],
            r["n_params"],
            r["heldout_misfit_ratio"],
        )
    )

    fit = fits[chosen.hypothesis_id]
    model = models[chosen.support_index]
    reasons: list[str] = []
    warnings: list[str] = []
    verdict = IdentificationVerdict.IDENTIFIED

    if m < chosen.n_params + 2:
        reasons.append(
            f"{m} readings cannot fix {chosen.n_params} unknown loads and still leave "
            "readings to check them; add sensors"
        )
    ratio = _spread(chosen, fit)
    weak = [
        _describe(c)
        for c, rr in zip(chosen.columns, ratio, strict=True)
        if rr >= cfg.informed_ratio
    ]
    if weak:
        reasons.append(
            "the readings do not fix "
            + ", ".join(weak)
            + f" (spread above {cfg.informed_ratio:.0%} of the load on that face); add a "
            "sensor that responds to that load, away from the clamped faces"
        )
    if chosen_row["heldout_calibrated_misfit"] > cfg.max_heldout_misfit:
        z_sel = np.nan_to_num(heldout_z[chosen.hypothesis_id])
        worst = [
            f"{obs.readings[i].sensor_id} ({abs(z_sel[i]):.1f})"
            for i in np.argsort(-np.abs(z_sel))[:3]
            if abs(z_sel[i]) > cfg.max_heldout_misfit
        ]
        reasons.append(
            "no hypothesis predicts the held-out readings within their expected spread "
            f"(held-out misfit {chosen_row['heldout_calibrated_misfit']:.2f} times it); the real "
            "support or load is probably not among the hypotheses, or the sensor "
            "positions, directions or units are off"
            + (f"; furthest off: {', '.join(worst)}" if worst else "")
            + ". A gage close to a clamp or a sharp corner sees stresses a coarse mesh "
            "does not resolve"
        )
    if fixed and rivals and chosen_row["fit_misfit_ratio"] <= explain_limit:
        shown = sorted(rivals, key=lambda r: r["fit_misfit_ratio"])[:2]
        reasons.append(
            "the readings are explained just as well by "
            + "; ".join(f"{r['label']} ({_lack(r)})" for r in shown)
            + ", so the loads are not singled out; add sensors that tell these apart, "
            "away from the clamped faces"
        )
    if fixed and better_unfixed:
        warnings.append(
            "more flexible explanations score better on held-out readings but the readings "
            "cannot fix their loads: " + ", ".join(better_unfixed)
        )
    if len(tied) > 1:
        others = [r["hypothesis_id"] for r in tied[1:]]
        warnings.append(
            "equally simple hypotheses explain the readings as well: "
            + ", ".join(others)
        )

    # Fields of the selected hypothesis, with the spread carried by posterior draws.
    cols = chosen.columns
    u_basis = scale * np.stack([model.response(c)[0] for c in cols], axis=1)
    s_basis = np.stack([model.response(c)[1] for c in cols], axis=0)  # (p, n, 6)
    u_mean = u_basis @ fit.mean
    s_mean = np.einsum("p,pnk->nk", fit.mean, s_basis)
    vm_mean = von_mises_from_voigt(s_mean)
    rng = np.random.default_rng(cfg.seed)
    draws = rng.multivariate_normal(
        fit.mean, fit.cov, size=cfg.draws, method="cholesky"
    )
    vm_draws = von_mises_from_voigt(np.einsum("dp,pnk->dnk", draws, s_basis))
    u_draws = (u_basis @ draws.T).T.reshape(cfg.draws, -1, 3)
    prior_draws = rng.normal(size=(cfg.draws, len(cols))) * fit.prior_std
    vm_prior = von_mises_from_voigt(np.einsum("dp,pnk->dnk", prior_draws, s_basis))
    vm_std = vm_draws.std(axis=0)
    prior_std_vm = vm_prior.std(axis=0)
    informed = np.clip(1.0 - vm_std / np.maximum(prior_std_vm, 1.0e-30), 0.0, 1.0)
    peak_draws = vm_draws.max(axis=1)
    peak_mean = float(vm_mean.max())
    max_strain = model.max_principal_strain(s_mean)

    # The regime checks speak about the part only when the explanation holds.
    explained = not reasons
    if (
        explained
        and allowable_von_mises_mpa is not None
        and peak_mean > allowable_von_mises_mpa
    ):
        reasons.append(
            f"the reconstructed peak von Mises stress {peak_mean:.1f} MPa is above the "
            f"allowable {allowable_von_mises_mpa:.1f} MPa, so the part may have yielded "
            "and the linear-elastic model behind this answer no longer holds"
        )
    if explained and max_strain > cfg.max_principal_strain:
        reasons.append(
            f"the reconstructed principal strain {max_strain:.4f} is beyond small strain "
            f"({cfg.max_principal_strain}); superposition no longer holds"
        )
    tied_peaks: dict[str, float] = {}
    for r in tied:
        h = next(x for x in hypotheses if x.hypothesis_id == r["hypothesis_id"])
        _, s_h = combined_response(
            models[h.support_index], h.columns, fits[h.hypothesis_id].mean
        )
        tied_peaks[h.hypothesis_id] = float(von_mises_from_voigt(s_h).max())
    if len(tied) > 1:
        spread = (max(tied_peaks.values()) - min(tied_peaks.values())) / max(
            max(tied_peaks.values()), 1.0e-30
        )
        warnings.append(
            f"the equally good explanations give peak von Mises stresses within {spread:.0%} "
            "of each other"
        )
    if (
        reasons
        and better_unfixed
        and not any(r["hypothesis_id"] in better_unfixed for r in rivals)
    ):
        # Say first what would have explained the readings, and what it lacks.
        top = min(
            (r for r in rows if r["hypothesis_id"] in better_unfixed),
            key=lambda r: r["heldout_misfit_ratio"],
        )
        reasons.insert(
            0,
            f"the explanation that fits the readings best, {top['label']}, cannot be pinned "
            f"down: {_lack(top)}; add sensors that respond to it, away from the clamped faces",
        )
    most = max(h.n_params for h in hypotheses)
    if reasons and m < most + 2 and not any("too few" in r for r in reasons):
        reasons.insert(
            0,
            f"{m} readings are too few to test explanations with up to {most} unknown "
            f"loads; at least {most + 2} are needed, and more spread over the part help",
        )
    # An answer is unique only if nothing else the readings allow would change it.
    # Simplicity picks the selected explanation, but simplicity is a preference, not
    # evidence: another explanation that fits the readings and is not rejected by the
    # held-out check (or cannot be checked with this few readings) and that moves a
    # load or the peak stress by more than the selected answer's own band makes the
    # answer depend on an assumption the readings do not test.
    alternatives: list[dict[str, Any]] = []
    if not reasons and len(tied) == 1:
        peak_lo, peak_hi = np.percentile(peak_draws, [5.0, 95.0])
        chosen_forces = _face_forces(chosen, model, fit.mean, fit.cov)
        total = sum(float(np.linalg.norm(v)) for v, _ in chosen_forces.values())
        slack = cfg.model_error_fraction
        for r in rows:
            if r is chosen_row or r["n_params"] >= m:
                continue
            if r["fit_misfit_ratio"] > explain_limit:
                continue
            checked = r["every_load_informed"]
            if checked and r["heldout_calibrated_misfit"] > cfg.max_heldout_misfit:
                continue
            h = next(x for x in hypotheses if x.hypothesis_id == r["hypothesis_id"])
            alt_fit = fits[h.hypothesis_id]
            # Only an alternative whose loads the readings do fix says something
            # definite; one with loads left open is the rivals rule's concern.
            if not bool(np.all(_spread(h, alt_fit) < cfg.informed_ratio)):
                continue
            alt_model = models[h.support_index]
            _, s_alt = combined_response(alt_model, h.columns, alt_fit.mean)
            alt_peak = float(von_mises_from_voigt(s_alt).max())
            alt_forces = _face_forces(h, alt_model, alt_fit.mean, alt_fit.cov)
            moved: list[str] = []
            for face in sorted(set(chosen_forces) | set(alt_forces)):
                v_c, sd_c = chosen_forces.get(face, (np.zeros(3), 0.0))
                v_a, sd_a = alt_forces.get(face, (np.zeros(3), 0.0))
                band = 1.645 * math.hypot(sd_c, sd_a) + slack * total
                gap = abs(float(np.linalg.norm(v_a)) - float(np.linalg.norm(v_c)))
                if gap > band:
                    moved.append(
                        f"{face} {np.linalg.norm(v_a):.0f} N instead of "
                        f"{np.linalg.norm(v_c):.0f} N"
                    )
            peak_out = not (
                peak_lo * (1.0 - slack) <= alt_peak <= peak_hi * (1.0 + slack)
            )
            if not moved and not peak_out:
                continue
            alternatives.append(
                {
                    "hypothesis_id": h.hypothesis_id,
                    "label": r["label"],
                    "peak_von_mises_mpa": alt_peak,
                    "fit_misfit_ratio": r["fit_misfit_ratio"],
                    "checked_by_held_out_readings": checked,
                    "why_not_ruled_out": (
                        "it passes the held-out check too" if checked else _lack(r)
                    ),
                    "loads_that_differ": moved,
                }
            )
        alternatives.sort(key=lambda x: -abs(x["peak_von_mises_mpa"] - peak_mean))

    if reasons:
        verdict = IdentificationVerdict.REFUSED
    elif len(tied) > 1:
        verdict = IdentificationVerdict.AMBIGUOUS
        reasons.append(
            "more than one equally simple explanation fits the readings; add a sensor "
            "that tells them apart, or fix the load faces in the brief"
        )
    elif alternatives:
        verdict = IdentificationVerdict.AMBIGUOUS
        a0 = alternatives[0]
        detail = "; ".join(a0["loads_that_differ"][:2])
        reasons.append(
            f"the readings also fit {a0['label']} ({a0['why_not_ruled_out']}), which puts "
            f"the peak von Mises stress at {a0['peak_von_mises_mpa']:.1f} MPa against "
            f"{peak_mean:.1f} MPa for the selected explanation"
            + (f" and the loads at {detail}" if detail else "")
            + "; the readings cannot tell these apart. Add sensors that respond to the "
            "difference, or narrow the candidate load faces and supports"
        )
        for alt in alternatives:
            tied_peaks[alt["hypothesis_id"]] = alt["peak_von_mises_mpa"]

    loads: list[dict[str, Any]] = []
    sd = np.sqrt(np.diag(fit.cov))
    k = 0
    for face in chosen.load_faces:
        area = model.face_area_mm2(face)
        if chosen.parametrization == "force":
            mean = fit.mean[k : k + 3]
            std = sd[k : k + 3]
            loads.append(
                {
                    "face_tag": face,
                    "kind": "force",
                    "force_n": [float(v) for v in mean],
                    "force_std_n": [float(v) for v in std],
                    "force_90_n": [
                        [float(a - 1.645 * s), float(a + 1.645 * s)]
                        for a, s in zip(mean, std, strict=True)
                    ],
                    "magnitude_n": float(np.linalg.norm(mean)),
                    "area_mm2": area,
                }
            )
            k += 3
        else:
            p = float(fit.mean[k])
            ps = float(sd[k])
            normal = model.face_normal(face)
            loads.append(
                {
                    "face_tag": face,
                    "kind": "pressure",
                    "pressure_mpa": p,
                    "pressure_std_mpa": ps,
                    "pressure_90_mpa": [p - 1.645 * ps, p + 1.645 * ps],
                    "equivalent_force_n": [float(-p * area * v) for v in normal],
                    "magnitude_n": abs(p) * area,
                    "area_mm2": area,
                }
            )
            k += 1

    predicted = operator.apply(u_mean)
    z_ho = heldout_z[chosen.hypothesis_id]
    sensors = [
        {
            "sensor_id": r.sensor_id,
            "kind": r.kind,
            "position_mm": list(r.position_mm),
            "direction": list(r.direction),
            "measured": float(r.value),
            "predicted": float(predicted[i]),
            "sigma": float(sigma[i]),
            "z": float((predicted[i] - r.value) / sigma[i]),
            "heldout_z": None if math.isnan(z_ho[i]) else float(z_ho[i]),
        }
        for i, r in enumerate(obs.readings)
    ]

    safety = None
    if allowable_von_mises_mpa is not None and peak_mean > 0.0:
        lo, hi = np.percentile(peak_draws, [5.0, 95.0])
        safety = {
            "allowable_von_mises_mpa": float(allowable_von_mises_mpa),
            "safety_factor": float(allowable_von_mises_mpa / peak_mean),
            "safety_factor_90": [
                float(allowable_von_mises_mpa / max(hi, 1.0e-30)),
                float(allowable_von_mises_mpa / max(lo, 1.0e-30)),
            ],
        }

    u_mag = np.linalg.norm(u_mean.reshape(-1, 3), axis=1)
    report: dict[str, Any] = {
        "schema": IDENTIFICATION_REPORT_SCHEMA,
        "kind": SENSOR_TWIN_KIND,
        "verdict": verdict.value,
        "reasons": reasons,
        "warnings": warnings,
        "observation": {
            "sha256": obs.observation_sha256,
            "count": m,
            "kinds": obs.kinds(),
            "source": dict(obs.source),
            "noise": {
                kind: {
                    "source": src,
                    "median_sigma": float(np.median(noise_sigma[kinds == kind])),
                    "median_sigma_with_model_error": float(
                        np.median(sigma[kinds == kind])
                    ),
                }
                for kind, src in sorted(sources.items())
            },
            "model_error_fraction": cfg.model_error_fraction,
        },
        "settings": {
            "folds": len(folds),
            "equal_relative": cfg.equal_relative,
            "equal_absolute": cfg.equal_absolute,
            "max_heldout_misfit": cfg.max_heldout_misfit,
            "informed_ratio": cfg.informed_ratio,
            "max_principal_strain": cfg.max_principal_strain,
            "prior_force_n": cfg.prior_force_n,
            "model_error_fraction": cfg.model_error_fraction,
            "response_scale": scale,
            "draws": cfg.draws,
            "seed": cfg.seed,
        },
        "candidates": rows,
        "selected": chosen.hypothesis_id,
        "estimate": {
            "loads": loads,
            "peak_von_mises_mpa": {
                "mean": peak_mean,
                "p05": float(np.percentile(peak_draws, 5.0)),
                "p95": float(np.percentile(peak_draws, 95.0)),
            },
            "max_displacement_mm": float(u_mag.max()),
            "max_principal_strain": max_strain,
            "safety": safety,
            "informed_fraction_of_nodes": float(np.mean(informed > 0.5)),
            "peak_von_mises_of_equal_explanations_mpa": tied_peaks,
        },
        "plausible_alternatives": alternatives,
        "sensors": sensors,
        "heldout": {
            "misfit_ratio": chosen_row["heldout_misfit_ratio"],
            "calibrated_misfit": chosen_row["heldout_calibrated_misfit"],
            "fit_misfit_ratio": chosen_row["fit_misfit_ratio"],
        },
        "epistemic_scope": EPISTEMIC_SCOPE,
        "experimental_validation": False,
    }
    report["receipt_sha256"] = identification_receipt(report)

    fields = {
        "nodal_displacement": u_mean.reshape(-1, 3),
        "nodal_von_mises_mpa": vm_mean,
        "nodal_von_mises_std_mpa": vm_std,
        "nodal_displacement_std_mm": np.linalg.norm(
            u_draws - u_mean.reshape(1, -1, 3), axis=2
        ).std(axis=0),
        "nodal_data_informed": informed,
    }

    proposed = None
    if verdict is not IdentificationVerdict.REFUSED:
        faces: list[dict[str, Any]] = []
        for spec in chosen.clamped_faces:
            tag, comps = parse_support(spec)
            if len(comps) == 3:
                faces.append({"face_tag": tag, "role": "clamped"})
            else:
                faces.append(
                    {"face_tag": tag, "role": "supported", "fixed": list(comps)}
                )
        for ld in loads:
            if ld["kind"] == "force":
                faces.append(
                    {
                        "face_tag": ld["face_tag"],
                        "role": "loaded",
                        "force_n": [round(v, 6) for v in ld["force_n"]],
                    }
                )
            else:
                faces.append(
                    {
                        "face_tag": ld["face_tag"],
                        "role": "loaded",
                        "pressure_mpa": round(ld["pressure_mpa"], 9),
                    }
                )
        proposed = {"faces": faces}
    return TwinOutcome(report=report, fields=fields, proposed_brief=proposed)


CALIBRATION_SCHEMA: Final = "formamech.sensor-twin-calibration-v1"


@dataclass(frozen=True)
class KnownLoadCase:
    """Readings taken while known loads act on the part: a proof-load or a lab test."""

    observation: SensorObservation
    model: LinearPartModel
    columns: tuple[LoadColumn, ...]
    amplitudes: tuple[float, ...]


def calibrate(cases: Sequence[KnownLoadCase]) -> dict[str, Any]:
    """How far the model is from the part, measured on readings under known loads.

    One factor maps the model's readings onto the measured ones (a stiffness or a
    gage factor the model does not have). What remains after that factor, less the
    sensor noise, is the model error, as a share of each reading in the same form
    the twin adds it: ``f * max(|y|, 0.1 * rms)``. Both go into :class:`TwinSettings`
    as ``response_scale`` and ``model_error_fraction``.
    """
    if not cases:
        raise ObservationError("calibration needs at least one test with known loads")
    measured: list[FloatArray] = []
    predicted: list[FloatArray] = []
    sigmas: list[FloatArray] = []
    floors: list[FloatArray] = []
    ids: list[str] = []
    for case in cases:
        obs = case.observation
        operator = build_sensor_operator(case.model.mesh, obs.readings)
        u, _ = combined_response(case.model, case.columns, case.amplitudes)
        y = np.array([r.value for r in obs.readings], dtype=np.float64)
        kinds = np.array([r.kind for r in obs.readings])
        floor = np.zeros_like(y)
        for kind in ("strain", "displacement"):
            sel = kinds == kind
            if np.any(sel):
                floor[sel] = 0.1 * float(np.sqrt(np.mean(y[sel] ** 2)))
        measured.append(y)
        predicted.append(operator.apply(u))
        sigmas.append(
            np.array([r.sigma or 0.0 for r in obs.readings], dtype=np.float64)
        )
        floors.append(np.maximum(np.abs(y), floor))
        ids.extend(r.sensor_id for r in obs.readings)
    y_all = np.concatenate(measured)
    p_all = np.concatenate(predicted)
    s_all = np.concatenate(sigmas)
    w_all = np.concatenate(floors)
    if y_all.size < 3:
        raise ObservationError("calibration needs at least three readings")
    denom = float(p_all @ p_all)
    if denom <= 0.0:
        raise ObservationError(
            "the known loads give no response at the sensors; check the load faces"
        )
    scale = float(p_all @ y_all) / denom
    if not (0.5 <= scale <= 2.0):
        raise ObservationError(
            f"the part reads {scale:.2f} times what the model predicts for the known "
            "loads; more than a factor of two points to a wrong unit, sensor position, "
            "material or support rather than a model error"
        )

    def share(resid: FloatArray, sel: NDArray[np.bool_] | None = None) -> float:
        # Maximum likelihood of r_i ~ N(0, sigma_i^2 + f^2 w_i^2): readings the noise
        # swamps say little about f, readings well above it say a lot.
        mask = np.ones(resid.size, dtype=bool) if sel is None else sel
        grid = np.concatenate(([0.0], np.logspace(-4.0, 0.5, 451)))
        var = s_all[None, mask] ** 2 + (grid[:, None] * w_all[None, mask]) ** 2
        var = np.maximum(var, 1.0e-300)
        loglik = -0.5 * np.sum(np.log(var) + resid[None, mask] ** 2 / var, axis=1)
        return float(grid[int(np.argmax(loglik))])

    resid = y_all - scale * p_all
    per_sensor = []
    for sid in dict.fromkeys(ids):
        sel = np.array([i == sid for i in ids])
        per_sensor.append(
            {
                "sensor_id": sid,
                "readings": int(sel.sum()),
                # With a handful of readings a sensor's own share is noise; it then
                # takes the shared one.
                "model_error_fraction": max(share(resid, sel), 0.005)
                if sel.sum() >= 10
                else None,
                "rms_relative_residual": float(
                    np.sqrt(
                        np.mean((resid[sel] / np.maximum(w_all[sel], 1.0e-300)) ** 2)
                    )
                ),
            }
        )
    fraction = max(share(resid), 0.005)
    doc: dict[str, Any] = {
        "schema": CALIBRATION_SCHEMA,
        "response_scale": scale,
        "model_error_fraction": fraction,
        "model_error_fraction_without_scale": share(y_all - p_all),
        "cases": len(cases),
        "readings": int(y_all.size),
        "per_sensor": per_sensor,
        "note": (
            "The scale maps the model's readings onto the part's; the model error is "
            "what remains of each reading after it, less the stated sensor noise. The "
            "per-sensor residuals include the noise."
        ),
    }
    doc["receipt_sha256"] = identification_receipt(doc)
    return doc


def combined_response(
    model: LinearPartModel,
    columns: Sequence[LoadColumn],
    amplitudes: Sequence[float] | FloatArray,
) -> tuple[FloatArray, FloatArray]:
    """Displacement and nodal stress of ``sum(amplitude * unit load)``."""
    u = np.zeros(model.n_dofs)
    s = np.zeros((model.n_nodes, 6))
    for c, a in zip(columns, amplitudes, strict=True):
        du, ds = model.response(c)
        u += float(a) * du
        s += float(a) * ds
    return u, s


def simulate_readings(
    model: LinearPartModel,
    operator: SensorOperator,
    columns: Sequence[LoadColumn],
    amplitudes: Sequence[float],
) -> FloatArray:
    """Noise-free readings of the load ``sum(amplitude * unit load)``."""
    return operator.apply(combined_response(model, columns, amplitudes)[0])


def _surface_candidates(
    model: LinearPartModel, exclude_faces: Sequence[str]
) -> tuple[NDArray[np.intp], FloatArray, list[str]]:
    """Corner nodes inside one tagged face (not on its edges), their outward normals and face tags."""
    mesh = model.mesh
    pts = np.asarray(mesh.nodes, dtype=np.float64)
    tris = np.asarray(mesh.surface_triangles, dtype=np.int64)
    cross = np.cross(
        pts[tris[:, 1]] - pts[tris[:, 0]], pts[tris[:, 2]] - pts[tris[:, 0]]
    )
    owner: dict[int, set[str]] = {}
    normal = np.zeros_like(pts)
    for tag, tri_ids in mesh.semantic_face_tags.items():
        for t in tri_ids:
            for nid in tris[t]:
                owner.setdefault(int(nid), set()).add(tag)
                normal[int(nid)] += cross[t]
    skip = set(exclude_faces)
    nodes = sorted(
        n for n, tags in owner.items() if len(tags) == 1 and not (tags & skip)
    )
    if not nodes:
        raise ObservationError("no free face is left to carry a sensor")
    idx = np.asarray(nodes, dtype=np.intp)
    nrm = normal[idx]
    nrm /= np.maximum(np.linalg.norm(nrm, axis=1, keepdims=True), 1.0e-30)
    return idx, nrm, [next(iter(owner[int(n)])) for n in idx]


def place_sensors(
    model: LinearPartModel,
    columns: Sequence[LoadColumn],
    amplitudes: Sequence[float],
    *,
    count: int,
    kind: str = "strain",
    exclude_faces: Sequence[str] = (),
    gage_length_mm: float = 5.0,
    seed: int = 0,
) -> list[SensorReading]:
    """Spread ``count`` sensors over the free faces, each pointing where the load strains it most.

    Positions are a farthest-point sample of the surface nodes away from face
    edges, from ``exclude_faces`` (typically the clamped and loaded faces) and at
    least two gage lengths or two elements from the clamped faces.
    A strain gage points along the in-plane principal strain of the given
    load, the way one would bond it; a displacement sensor points along the
    displacement there. The readings carry value 0; fill them with
    :func:`simulate_readings`.
    """
    if count < 1:
        raise ObservationError("place at least one sensor")
    if kind not in {"strain", "displacement"}:
        raise ObservationError("sensor kind must be strain or displacement")
    idx, nrm, tags = _surface_candidates(model, exclude_faces)
    pts = np.asarray(model.mesh.nodes, dtype=np.float64)[idx]
    locator = PointLocator(model.mesh)
    tol = 0.01 * locator.h
    # Keep clear of the clamp: right next to it the stress is singular and depends on
    # the mesh, so a gage there tells more about the model than about the load.
    from scipy.spatial import cKDTree  # type: ignore[import-untyped]

    from piginot.fem.backend_3d import face_node_indices_3d

    clamp_nodes = np.asarray(model.mesh.nodes, dtype=np.float64)[
        list(face_node_indices_3d(model.mesh, model.held_tags))
    ]
    clear = max(2.0 * gage_length_mm, 2.0 * locator.h)
    if clamp_nodes.size:
        d_clamp, _ = cKDTree(clamp_nodes).query(pts)
        while clear > 1.0e-9 and not np.any(d_clamp >= clear):
            clear *= 0.5
        keep = d_clamp >= clear
        idx, nrm, pts = idx[keep], nrm[keep], pts[keep]
        tags = [t for t, k in zip(tags, keep, strict=True) if k]
    u, sig = combined_response(model, columns, amplitudes)
    eps = model.strain_tensors(sig[idx])

    def direction(c: int) -> FloatArray:
        n = nrm[c]
        if kind == "strain":
            proj = np.eye(3) - np.outer(n, n)
            w, v = np.linalg.eigh(proj @ eps[c] @ proj)
            d = v[:, int(np.argmax(np.abs(w)))]
        else:
            d = u.reshape(-1, 3)[idx[c]]
            if float(np.linalg.norm(d)) < 1.0e-30:
                d = n
        d = d / max(float(np.linalg.norm(d)), 1.0e-30)
        # A fixed sign makes files stable: first non-zero component positive.
        nz = d[np.abs(d) > 1.0e-9]
        return np.asarray(-d if nz.size and nz[0] < 0.0 else d, dtype=np.float64)

    def fits(c: int, d: FloatArray) -> bool:
        if kind != "strain" or gage_length_mm <= 0.0:
            return True
        half = 0.5 * gage_length_mm * d
        return locator.inside(pts[c] + half, tol) and locator.inside(pts[c] - half, tol)

    rng = np.random.default_rng(seed)
    order = rng.permutation(len(idx))
    start = next((int(c) for c in order if fits(int(c), direction(int(c)))), None)
    if start is None:
        raise ObservationError(
            f"no gage of {gage_length_mm:g} mm fits on the free faces; use a shorter gage"
        )
    chosen = [start]
    dirs = [direction(start)]
    dist = np.linalg.norm(pts - pts[start], axis=1)
    while len(chosen) < count:
        nxt = int(np.argmax(dist))
        if dist[nxt] <= 0.0:
            break
        d = direction(nxt)
        if not fits(nxt, d):
            dist[nxt] = -1.0  # never again: the gage would overhang an edge
            continue
        chosen.append(nxt)
        dirs.append(d)
        dist = np.minimum(dist, np.linalg.norm(pts - pts[nxt], axis=1))
    out: list[SensorReading] = []
    for k, (c, d) in enumerate(zip(chosen, dirs, strict=True)):
        out.append(
            SensorReading(
                sensor_id=f"{'SG' if kind == 'strain' else 'D'}{k + 1:02d}",
                kind="strain" if kind == "strain" else "displacement",
                position_mm=(float(pts[c][0]), float(pts[c][1]), float(pts[c][2])),
                direction=(float(d[0]), float(d[1]), float(d[2])),
                value=0.0,
                gage_length_mm=gage_length_mm if kind == "strain" else 0.0,
                group=f"{tags[c]}:{k + 1}",
            )
        )
    return out


__all__ = (
    "EPISTEMIC_SCOPE",
    "SENSOR_TWIN_KIND",
    "Hypothesis",
    "TwinOutcome",
    "TwinSettings",
    "enumerate_hypotheses",
    "combined_response",
    "place_sensors",
    "reconstruct",
    "simulate_readings",
)
