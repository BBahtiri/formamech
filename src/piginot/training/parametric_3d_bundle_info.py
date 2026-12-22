"""Inspection and qualification sidecar for ``formamech.parametric-3d-bundle-v1``.

The 3D bundle is a directory (``bundle.json`` plus weights) written by
:func:`piginot.training.parametric_3d_engine.save_parametric_3d_bundle`. Its
manifest hashes the weights, so it cannot be altered silently, but it is written
at training time and so always carries ``NOT_VERIFIED``: a claim has to be
earned afterwards against held-out solves.

That earned claim lives next to the bundle in ``qualification.json`` (the
report from :func:`qualify_parametric_3d_bundle`, which names the bundle it
belongs to by content hash). The sidecar is not part of the bundle manifest, so
qualifying never changes the bundle's own hashes, and a sidecar copied to a
different bundle is ignored because the hashes disagree.

A second sidecar, ``discretization_check.json``, holds the mesh-size sensitivity
report from :func:`piginot.training.parametric_3d_discretization.check_parametric_3d_discretization`
under the same rule: it names its bundle by content hash, lives outside the
bundle manifest and is ignored when the hashes disagree. It adds evidence about
remeshing and never changes the claim level granted by qualification.

A third sidecar, ``red_team.json``, holds the report of a red-team search from
:func:`piginot.training.parametric_3d_red_team.red_team_parametric_3d` under the
same binding rule. Unlike the other two it can lower a claim, locally: a design
inside one of its fences (a box around an FEM-confirmed counterexample) is
``NOT_VERIFIED`` whatever qualification granted. It never raises a claim. Because
removing or breaking it could otherwise raise the claim back, it is read fail
closed: the file carries the SHA-256 of its own report, every counterexample the
hash of its body and every fence the hash of its counterexample, and a file that
fails any check raises :class:`RedTeamReportInvalid`, which callers turn into
``NOT_VERIFIED`` for the whole bundle (and a refused FMU export). This catches
corruption and hand edits; it is not a signature.

Scope: numerical agreement with the discrete FEM model on unseen designs, never
experimental validation.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import TYPE_CHECKING, Any, Final

from piginot.contracts import canonical_json_bytes

if TYPE_CHECKING:
    from piginot.training.parametric_3d_red_team import RedTeamLineage

PARAMETRIC_3D_MANIFEST_NAME: Final = "bundle.json"
QUALIFICATION_NAME: Final = "qualification.json"
DISCRETIZATION_NAME: Final = "discretization_check.json"
RED_TEAM_NAME: Final = "red_team.json"
NOT_VERIFIED: Final = "NOT_VERIFIED"

SCOPE_NOTE: Final = (
    "Numerical agreement with the discrete finite-element model on unseen designs "
    "inside the parameter envelope; not experimental validation."
)


def is_parametric_3d_bundle(path: Path | str) -> bool:
    """True when ``path`` is a directory holding a parametric 3D bundle manifest."""
    from piginot.training.parametric_3d_engine import PARAMETRIC_3D_BUNDLE_SCHEMA

    manifest = Path(path) / PARAMETRIC_3D_MANIFEST_NAME
    if not manifest.is_file():
        return False
    try:
        doc = json.loads(manifest.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    return isinstance(doc, dict) and doc.get("schema") == PARAMETRIC_3D_BUNDLE_SCHEMA


def write_qualification(bundle_dir: Path | str, document: dict[str, Any]) -> Path:
    """Store a qualification report beside the bundle it names."""
    out = Path(bundle_dir) / QUALIFICATION_NAME
    out.write_bytes(canonical_json_bytes(document) + b"\n")
    return out


def read_qualification(
    bundle_dir: Path | str, *, bundle_hash: str
) -> tuple[dict[str, Any] | None, str | None]:
    """The sidecar report for this bundle, or ``(None, why)`` when none applies."""
    from piginot.training.parametric_3d_engine import (
        PARAMETRIC_3D_QUALIFICATION_SCHEMA,
    )

    path = Path(bundle_dir) / QUALIFICATION_NAME
    if not path.is_file():
        return None, "no qualification report"
    try:
        doc = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        return None, f"qualification report unreadable: {exc}"
    if (
        not isinstance(doc, dict)
        or doc.get("schema") != PARAMETRIC_3D_QUALIFICATION_SCHEMA
    ):
        return None, "qualification report has an unexpected schema"
    if doc.get("bundle_hash") != bundle_hash:
        return None, "qualification report belongs to a different bundle"
    return doc, None


def write_discretization_check(
    bundle_dir: Path | str, document: dict[str, Any]
) -> Path:
    """Store a discretization check report beside the bundle it names."""
    out = Path(bundle_dir) / DISCRETIZATION_NAME
    out.write_bytes(canonical_json_bytes(document) + b"\n")
    return out


def read_discretization_check(
    bundle_dir: Path | str, *, bundle_hash: str
) -> tuple[dict[str, Any] | None, str | None]:
    """The discretization report for this bundle, or ``(None, why)`` when none applies."""
    from piginot.training.parametric_3d_discretization import (
        PARAMETRIC_3D_DISCRETIZATION_SCHEMA,
    )

    path = Path(bundle_dir) / DISCRETIZATION_NAME
    if not path.is_file():
        return None, "no discretization check"
    try:
        doc = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        return None, f"discretization check unreadable: {exc}"
    if (
        not isinstance(doc, dict)
        or doc.get("schema") != PARAMETRIC_3D_DISCRETIZATION_SCHEMA
    ):
        return None, "discretization check has an unexpected schema"
    if doc.get("bundle_hash") != bundle_hash:
        return None, "discretization check belongs to a different bundle"
    return doc, None


def discretization_summary(report: dict[str, Any] | None) -> dict[str, Any] | None:
    """The few fields of a discretization report worth showing next to a claim."""
    if report is None:
        return None
    summary = report.get("summary")
    summary = summary if isinstance(summary, dict) else {}
    return {
        "verdict": report.get("verdict"),
        "passed": bool(report.get("passed")),
        "spec_mesh_size_mm": report.get("spec_mesh_size_mm"),
        "tested_mesh_sizes_mm": summary.get("tested_mesh_sizes_mm"),
        "design_count": summary.get("design_count"),
        "worst_surrogate_error": summary.get("worst_surrogate_error"),
        "worst_surrogate_spread": summary.get("worst_surrogate_spread"),
        "worst_reference_drift_at_spec_mesh": summary.get(
            "worst_reference_drift_at_spec_mesh"
        ),
        "findings": report.get("findings"),
        "sha256": hashlib.sha256(canonical_json_bytes(report)).hexdigest(),
    }


class RedTeamReportInvalid(ValueError):
    """A ``red_team.json`` exists beside the bundle but cannot be trusted."""


def _sha256(document: dict[str, Any]) -> str:
    return hashlib.sha256(canonical_json_bytes(document)).hexdigest()


def write_red_team(bundle_dir: Path | str, document: dict[str, Any]) -> Path:
    """Store a red-team report beside the bundle it names, with its own hash."""
    body = {k: v for k, v in document.items() if k != "report_sha256"}
    out = Path(bundle_dir) / RED_TEAM_NAME
    out.write_bytes(
        canonical_json_bytes({**body, "report_sha256": _sha256(body)}) + b"\n"
    )
    return out


def _check_red_team(doc: dict[str, Any]) -> str | None:
    """Why a parsed red-team report cannot be trusted, or ``None`` when it can."""
    body = {k: v for k, v in doc.items() if k != "report_sha256"}
    if doc.get("report_sha256") != _sha256(body):
        return "its report_sha256 does not match its content"
    cxs = doc.get("counterexamples")
    fences = doc.get("fences")
    if not isinstance(cxs, list) or not isinstance(fences, list):
        return "counterexamples or fences are missing"
    by_sha: dict[str, dict[str, Any]] = {}
    for cx in cxs:
        if not isinstance(cx, dict):
            return "a counterexample is not an object"
        cx_body = {k: v for k, v in cx.items() if k != "sha256"}
        if cx.get("sha256") != _sha256(cx_body):
            return f"counterexample {cx.get('id')!r} does not match its sha256"
        by_sha[str(cx["sha256"])] = cx
    if len(fences) != len(by_sha):
        return "the number of fences differs from the number of counterexamples"
    fenced: set[str] = set()
    for fence in fences:
        if not isinstance(fence, dict):
            return "a fence is not an object"
        cx = by_sha.get(str(fence.get("counterexample_sha256")))
        params = None if cx is None else cx.get("parameters")
        if not isinstance(params, dict):
            return "a fence names no counterexample of this report"
        if fence_containing({"fences": [fence]}, params) is None:
            return f"the fence of {cx.get('id') if cx else '?'!r} does not hold it"
        fenced.add(str(fence["counterexample_sha256"]))
    if fenced != set(by_sha):
        return "a counterexample has no fence"
    return None


def check_red_team_report(doc: Mapping[str, Any]) -> tuple[bool, tuple[str, ...]]:
    """Check a red-team report on its own: schema, report hash, receipts, fences.

    The same checks :func:`read_red_team` applies before it trusts a sidecar,
    without needing the bundle; for ``verify_receipt`` and other readers handed
    only the file.
    """
    from piginot.training.parametric_3d_red_team import PARAMETRIC_3D_RED_TEAM_SCHEMA

    if not isinstance(doc, Mapping):
        return False, ("a red-team report must be a JSON object",)
    if doc.get("schema") != PARAMETRIC_3D_RED_TEAM_SCHEMA:
        return False, (
            f"unexpected schema {doc.get('schema')!r}; "
            f"expected {PARAMETRIC_3D_RED_TEAM_SCHEMA!r}",
        )
    problem = _check_red_team(dict(doc))
    return (problem is None), (() if problem is None else (problem,))


def inspect_bundle_dir(bundle_dir: Path | str) -> dict[str, Any]:
    """Inspect any FormaMech bundle directory: a parametric 3D bundle or a 2D one.

    One code path for every surface (the ``surrogate.inspect_bundle`` capability and
    the MCP ``inspect_bundle`` tool), so they never disagree on the same bundle.
    """
    if is_parametric_3d_bundle(bundle_dir):
        return inspect_parametric_3d_bundle(bundle_dir)
    from piginot.bundle import inspect as inspect_bundle
    from piginot.bundle import load_bundle

    return dict(inspect_bundle(load_bundle(bundle_dir)))


def read_red_team(
    bundle_dir: Path | str, *, bundle_hash: str
) -> tuple[dict[str, Any] | None, str | None]:
    """The red-team report for this bundle, or ``(None, why)`` when none applies.

    Raises :class:`RedTeamReportInvalid` when ``red_team.json`` exists but cannot
    be read, has another schema, or fails its hash checks: its fences are then
    unknown, so callers must not treat the bundle as having no red team.
    """
    from piginot.training.parametric_3d_red_team import PARAMETRIC_3D_RED_TEAM_SCHEMA

    path = Path(bundle_dir) / RED_TEAM_NAME
    if not path.is_file():
        return None, "no red-team search"
    try:
        doc = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise RedTeamReportInvalid(f"{RED_TEAM_NAME} is unreadable: {exc}") from exc
    if not isinstance(doc, dict) or doc.get("schema") != PARAMETRIC_3D_RED_TEAM_SCHEMA:
        raise RedTeamReportInvalid(f"{RED_TEAM_NAME} has an unexpected schema")
    if doc.get("bundle_hash") != bundle_hash:
        return None, "red-team report belongs to a different bundle"
    problem = _check_red_team(doc)
    if problem is not None:
        raise RedTeamReportInvalid(f"{RED_TEAM_NAME} cannot be trusted: {problem}")
    return doc, None


def red_team_summary(report: dict[str, Any] | None) -> dict[str, Any] | None:
    """The few fields of a red-team report worth showing next to a claim."""
    if report is None:
        return None
    summary = report.get("summary")
    summary = summary if isinstance(summary, dict) else {}
    fences = report.get("fences")
    return {
        "verdict": report.get("verdict"),
        "probes": summary.get("probes"),
        "counterexamples": summary.get("counterexamples"),
        "fences": len(fences) if isinstance(fences, list) else 0,
        "worst_field_error": summary.get("worst_field_error"),
        "worst_peak_stress_error": summary.get("worst_peak_stress_error"),
        "findings": report.get("findings"),
        "sha256": hashlib.sha256(canonical_json_bytes(report)).hexdigest(),
    }


def fence_containing(
    report: Mapping[str, Any] | None, parameters: Mapping[str, float]
) -> dict[str, Any] | None:
    """The first fence of ``report`` that holds ``parameters``, or ``None``.

    Works on the stored document (``red_team.json``) so every surface (harness,
    Workbench, FMU) applies the same rule. A design is inside a fence when every
    parameter the fence names lies within its bounds.
    """
    if report is None:
        return None
    fences = report.get("fences")
    if not isinstance(fences, list):
        return None
    for fence in fences:
        if not isinstance(fence, dict):
            continue
        lower = fence.get("lower")
        upper = fence.get("upper")
        if not isinstance(lower, dict) or not isinstance(upper, dict) or not lower:
            continue
        inside = True
        for name, lo in lower.items():
            hi = upper.get(name)
            value = parameters.get(name)
            if value is None or hi is None or not lo <= float(value) <= hi:
                inside = False
                break
        if inside:
            return dict(fence)
    return None


def claim_at_design(
    qualification: dict[str, Any] | None,
    red_team: dict[str, Any] | None,
    parameters: dict[str, float],
) -> tuple[str, dict[str, Any] | None]:
    """The claim a prediction at ``parameters`` may carry, and the fence that lowered it.

    Qualification grants the bundle-wide claim; a red-team fence holding the design
    lowers it to ``NOT_VERIFIED`` there. Nothing here ever raises a claim.
    """
    claim = verified_claim_level(qualification)
    fence = fence_containing(red_team, parameters)
    if fence is not None:
        return NOT_VERIFIED, fence
    return claim, None


def certified_check_policy(
    red_team: Mapping[str, Any] | None,
    fence: Mapping[str, Any] | None,
    error_tolerance: float | None = None,
    *,
    fences_unknown: bool = False,
) -> tuple[float, str, str | None]:
    """How a ``certified`` answer at one design is checked: ``(tolerance, source, why)``.

    The tolerance its own error estimates are judged against is the caller's, else
    the tightest one the bundle's red team searched with, else the default that
    qualification and the red team share (``source`` names which). ``why`` is set
    when the design lies inside a red-team fence: exact FEM already showed the
    surrogate wrong there, so the checked answer must fall back to FEM. With
    ``fences_unknown`` (a ``red_team.json`` that cannot be trusted) no design can be
    shown to lie outside a fence, so every checked answer falls back. Every surface
    (harness, CLI) applies this one rule.
    """
    from piginot.training.parametric_3d_engine import DEFAULT_CERTIFIED_ERROR_TOLERANCE

    why: str | None = None
    if fence is not None:
        why = (
            f"inside red-team fence {fence.get('counterexample_id')}, where exact FEM "
            "showed the surrogate wrong"
        )
    elif fences_unknown:
        why = "the red-team report cannot be trusted, so its fences are unknown"
    if error_tolerance is not None:
        return float(error_tolerance), "argument", why
    declared: list[float] = []
    config = None if red_team is None else red_team.get("config")
    tolerances = config.get("tolerances") if isinstance(config, Mapping) else None
    if isinstance(tolerances, Mapping):
        for value in tolerances.values():
            if isinstance(value, (int, float)) and not isinstance(value, bool):
                v = float(value)
                if math.isfinite(v) and v > 0.0:
                    declared.append(v)
    if declared:
        return min(declared), "red_team", why
    return DEFAULT_CERTIFIED_ERROR_TOLERANCE, "default", why


def verified_claim_level(qualification: dict[str, Any] | None) -> str:
    """The claim a qualification report grants; ``NOT_VERIFIED`` unless it passed."""
    if qualification is None or qualification.get("passed") is not True:
        return NOT_VERIFIED
    return str(qualification.get("granted_claim_level", NOT_VERIFIED))


def inspect_parametric_3d_bundle(bundle_dir: Path | str) -> dict[str, Any]:
    """Verify the bundle's digests, then say what it serves and what it has earned."""
    from piginot.training.parametric_3d_engine import load_parametric_3d_bundle

    root = Path(bundle_dir).resolve()
    bundle = load_parametric_3d_bundle(root)  # raises on any digest mismatch
    raw = json.loads((root / PARAMETRIC_3D_MANIFEST_NAME).read_text(encoding="utf-8"))
    qualification, qualification_note = read_qualification(
        root, bundle_hash=bundle.bundle_hash
    )
    verified = verified_claim_level(qualification)
    discretization, discretization_note = read_discretization_check(
        root, bundle_hash=bundle.bundle_hash
    )
    red_team_invalid = False
    try:
        red_team, red_team_note = read_red_team(root, bundle_hash=bundle.bundle_hash)
    except RedTeamReportInvalid as exc:
        # Fences unknown: nothing about this bundle is verified until it is fixed.
        red_team, red_team_note, red_team_invalid = None, str(exc), True
        verified = NOT_VERIFIED

    files: dict[str, dict[str, Any]] = {}
    for name in sorted(p.name for p in root.iterdir() if p.is_file()):
        data = (root / name).read_bytes()
        files[name] = {"sha256": hashlib.sha256(data).hexdigest(), "bytes": len(data)}

    spec = bundle.spec
    return {
        "format": str(raw["schema"]),
        "name": spec.name,
        "template": spec.template_name,
        "bundle_hash": bundle.bundle_hash,
        "manifest_sha256": str(raw["manifest_sha256"]),
        "integrity": "verified",
        "claim_level": verified,
        "trained_claim_level": bundle.claim_level,
        "qualification": None
        if qualification is None
        else {
            "passed": bool(qualification.get("passed")),
            "granted_claim_level": str(qualification.get("granted_claim_level")),
            "holdout_count": qualification.get("holdout_count"),
            "ood_probe_count": qualification.get("ood_probe_count"),
            "ood_refusal_rate": qualification.get("ood_refusal_rate"),
            "mean_displacement_rel_l2": qualification.get("mean_displacement_rel_l2"),
            "max_displacement_rel_l2": qualification.get("max_displacement_rel_l2"),
            "mean_error_limit": qualification.get("mean_error_limit"),
            # The peak stress is measured on the same held-out designs; it decides
            # the pass only when a limit was set.
            "peak_stress_error": (
                (qualification.get("physical_unit_errors") or {}).get(
                    "quadrature_peak_von_mises_mpa"
                )
            ),
            "peak_stress_error_limit": qualification.get("peak_stress_error_limit"),
            "reason": qualification.get("reason"),
            "sha256": hashlib.sha256(canonical_json_bytes(qualification)).hexdigest(),
        },
        "qualification_note": qualification_note,
        "discretization": discretization_summary(discretization),
        "discretization_note": discretization_note,
        "red_team": red_team_summary(red_team),
        "red_team_note": red_team_note,
        "red_team_invalid": red_team_invalid,
        "envelope": {
            "parameters": [
                {
                    "name": p.name,
                    "lower": float(p.lower),
                    "upper": float(p.upper),
                    "initial": float(p.initial),
                    "unit": str(p.unit),
                }
                for p in spec.parameters
            ],
            "fixed_constants": {
                k: float(v) for k, v in dict(spec.fixed_constants).items()
            },
            "mesh_size_mm": float(spec.mesh_size_mm),
        },
        "model": {
            "material_model": bundle.physics.material_model,
            "training_mode": bundle.training_mode,
            "train_count": bundle.train_count,
            "dtype": str(raw.get("dtype")),
            "final_loss": bundle.loss_history[-1] if bundle.loss_history else None,
            "qois": [
                "max_displacement_mm",
                "peak_von_mises_mpa",
                "compliance_n_mm",
                "volume_mm3",
                "min_det_f",
            ],
            "embedded_neural_material": "neural_material_file" in raw,
        },
        "files": files,
        "scope": SCOPE_NOTE,
    }


def retrained_from(bundle_dir: Path | str) -> dict[str, Any] | None:
    """The base bundle a bundle's manifest names, or ``None`` when it was trained afresh."""
    manifest_path = Path(bundle_dir) / PARAMETRIC_3D_MANIFEST_NAME
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    origin = manifest.get("retrained_from") if isinstance(manifest, dict) else None
    return dict(origin) if isinstance(origin, dict) else None


def read_lineage(
    bundle_dir: Path | str,
    *,
    resolve: Callable[[str], Path] | None = None,
) -> RedTeamLineage | None:
    """The bundle this one was retrained from, for the red team to re-check first.

    ``None`` for a bundle that was not retrained from another (no ``retrained_from``
    in its manifest). Otherwise the base bundle is loaded only if it is still there
    and its hash is the one recorded; its red-team report is read under the usual
    rules. What is missing is named in ``note``, never silently skipped.
    ``resolve`` turns the recorded folder into a path (the harness keeps it inside
    the workspace); by default it is taken relative to the current folder, then as a
    sibling of ``bundle_dir``.
    """
    from piginot.training.parametric_3d_engine import load_parametric_3d_bundle
    from piginot.training.parametric_3d_red_team import RedTeamLineage

    origin = retrained_from(bundle_dir)
    if origin is None:
        return None
    base_hash = str(origin.get("bundle_hash", ""))
    rel = str(origin.get("bundle_dir", ""))
    if resolve is not None:
        try:
            candidates = [resolve(rel)]
        except (ValueError, PermissionError) as exc:
            return RedTeamLineage(base_hash, note=f"base bundle {rel!r}: {exc}")
    else:
        candidates = [Path(rel), Path(bundle_dir).parent / Path(rel).name]
    base_dir = next(
        (c for c in candidates if (c / PARAMETRIC_3D_MANIFEST_NAME).is_file()), None
    )
    if base_dir is None:
        return RedTeamLineage(
            base_hash,
            note=f"the base bundle {rel!r} is no longer there, so its "
            "counterexamples and refused designs were not re-checked",
        )
    try:
        base = load_parametric_3d_bundle(base_dir)
    except (OSError, ValueError, KeyError) as exc:
        return RedTeamLineage(
            base_hash,
            note=f"the base bundle {rel!r} could not be loaded ({exc}), so it was "
            "not re-checked",
        )
    if base.bundle_hash != base_hash:
        return RedTeamLineage(
            base_hash,
            note=f"the bundle now at {rel!r} is not the one this was retrained from",
        )
    try:
        report, _ = read_red_team(base_dir, bundle_hash=base_hash)
    except RedTeamReportInvalid as exc:
        return RedTeamLineage(
            base_hash, base=base, note=f"the base bundle's {exc}; not re-checked"
        )
    return RedTeamLineage(base_hash, base=base, base_report=report)


__all__ = (
    "DISCRETIZATION_NAME",
    "NOT_VERIFIED",
    "PARAMETRIC_3D_MANIFEST_NAME",
    "QUALIFICATION_NAME",
    "RED_TEAM_NAME",
    "SCOPE_NOTE",
    "RedTeamReportInvalid",
    "certified_check_policy",
    "check_red_team_report",
    "claim_at_design",
    "discretization_summary",
    "fence_containing",
    "inspect_bundle_dir",
    "inspect_parametric_3d_bundle",
    "is_parametric_3d_bundle",
    "read_discretization_check",
    "read_lineage",
    "read_qualification",
    "read_red_team",
    "red_team_summary",
    "retrained_from",
    "verified_claim_level",
    "write_discretization_check",
    "write_qualification",
    "write_red_team",
)
