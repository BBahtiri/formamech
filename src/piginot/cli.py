"""``piginot`` command line.

Framework commands work on any bundle or store: ``bundle verify``, ``predict``,
``inspect`` and ``store prune``. Campaign commands (``family compile``,
``pilot``, ``campaign``, ``simulate``, ``train``, ``verify``,
``holdout-reveal`` and ``bundle build``) are provided by a campaign plugin
named with ``--campaign``: an entry point in the ``piginot.campaigns`` group,
a ``module:attribute`` path, or a bare name resolved as
``campaigns.<name>.cli:COMMANDS``. A plugin maps command names to callables
taking the remaining arguments and returning an exit code.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import math
import os
import sys
from collections.abc import Callable, Mapping, Sequence
from importlib.metadata import entry_points
from pathlib import Path
from typing import Any, cast

from piginot import __version__
from piginot.contracts.canonical import canonical_json_bytes
from piginot.store import ObjectStore, StoreError

CAMPAIGN_COMMANDS = (
    "family compile",
    "pilot",
    "campaign",
    "simulate",
    "train",
    "verify",
    "holdout-reveal",
    "bundle build",
)
PLUGIN_GROUP = "piginot.campaigns"
EXIT_OK = 0
EXIT_ERROR = 1
EXIT_REFUSED = 2
EXIT_SCIENTIFIC_REFUSED = 3

CampaignCommand = Callable[[list[str]], int]


class PluginError(LookupError):
    """The campaign plugin or one of its commands cannot be resolved."""


def _program(args: argparse.Namespace) -> str:
    return str(getattr(args, "program", "piginot"))


def resolve_campaign(name: str, search_path: Path | None = None) -> Mapping[str, Any]:
    """The command table of a campaign plugin."""

    if search_path is not None and str(search_path) not in sys.path:
        sys.path.insert(0, str(search_path))
    target: str | None = None
    if ":" in name:
        target = name
    else:
        for entry in entry_points(group=PLUGIN_GROUP):
            if entry.name == name:
                return cast(Mapping[str, Any], entry.load())
        target = f"campaigns.{name}.cli:COMMANDS"
    module_name, _, attribute = target.partition(":")
    try:
        module = importlib.import_module(module_name)
        table = getattr(module, attribute)
    except (ImportError, AttributeError) as exc:
        raise PluginError(f"campaign plugin {name!r} is not importable: {exc}") from exc
    if not isinstance(table, Mapping):
        raise PluginError(f"campaign plugin {name!r} is not a command table")
    return table


def _emit(document: object, output: Path | None) -> None:
    text = json.dumps(document, indent=2, sort_keys=True, allow_nan=False)
    if output is None:
        print(text)
    else:
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(text + "\n", encoding="utf-8")


def _bundle_refusal(exc: Exception) -> dict[str, object]:
    from piginot.bundle import REQUIRED_LIMITATION_PARAGRAPH, BundleIntegrityError

    codes = (
        [code.value for code in exc.reason_codes]
        if isinstance(exc, BundleIntegrityError)
        else ["BUNDLE_UNREADABLE"]
    )
    return {
        "verdict": "BUNDLE_REFUSED",
        "reason_codes": codes,
        "detail": str(exc),
        "claim_level": "NOT_VERIFIED",
        "limitations": REQUIRED_LIMITATION_PARAGRAPH,
    }


def parse_request(document: object) -> tuple[dict[str, object], list[object] | None]:
    """Inputs as canonical quantities; anything malformed is kept for refusal."""

    from piginot.contracts import Quantity, Unit

    if not isinstance(document, dict):
        return {}, None
    raw_inputs = document.get("inputs")
    inputs: dict[str, object] = {}
    if isinstance(raw_inputs, dict):
        for name, value in raw_inputs.items():
            try:
                quantity = Quantity(value["value"], Unit(value["unit"]))
                inputs[name] = quantity.to_canonical()
            except (KeyError, TypeError, ValueError):
                inputs[name] = value
    queries = document.get("queries")
    if queries is None or isinstance(queries, list):
        return inputs, queries
    return inputs, [queries]


def _predict_option_error(args: argparse.Namespace) -> str | None:
    """Reject option combinations that would otherwise be silently ignored."""

    if args.mode != "certified" and (args.escalate or args.tolerance is not None):
        return "--escalate and --tolerance apply to --mode certified only"
    if args.tolerance is not None:
        if not args.escalate:
            return "--tolerance needs --escalate"
        if not math.isfinite(args.tolerance) or args.tolerance <= 0.0:
            return "--tolerance must be a finite positive number"
    return None


def _attach_trust_report(
    document: dict[str, Any], bundle: Any, *, mode: str
) -> dict[str, Any]:
    """Attach a versioned ``CADTrustReport`` without altering serving semantics."""
    from piginot.certify.trust_report import (
        DiscretizationErrorRecord,
        GeometryErrorRecord,
        QoITrustResult,
        SurrogateErrorRecord,
        build_cad_trust_report,
        reduce_qoi_trust_status,
    )

    in_env = document.get("verdict") == "IN_DOMAIN"
    cert = (
        document.get("certificate")
        if isinstance(document.get("certificate"), dict)
        else None
    )
    solve_failed = document.get("serving_path") == "SOLVE_FAILED"
    surr = SurrogateErrorRecord(
        verdict=str(cert.get("verdict", "UNAVAILABLE")) if cert else "UNAVAILABLE",
        eta_energy=cert.get("eta_energy") if cert else None,
        dwr_estimate=None,
        newton_qoi_change=None,
        dirichlet_deviation=float(cert.get("dirichlet_deviation", 0.0))
        if cert
        else 0.0,
        guards=dict(cert.get("guards", {})) if cert else {},
    )
    disc = DiscretizationErrorRecord(
        reference_status="MEASURED_CHANGES_ONLY" if mode != "fast" else "NOT_EVALUATED",
        element_order=2,
        dof_count=int(cert.get("dof_count", 0)) if cert else 0,
    )
    geom = GeometryErrorRecord(
        cad_source_hash=None,
        declared_curve_tolerance_mm=None,
        achieved_max_chord_error_mm=None,
        remesh_status="FIXED_BUNDLE_MESH",
    )
    status, reason = reduce_qoi_trust_status(
        in_parameter_envelope=in_env,
        in_geometry_envelope=in_env,
        solve_failed=solve_failed,
        surrogate=surr,
        discretization=disc,
        singular_or_reentrant=False,
        indicators_qualified=False,
    )
    qoi_res = QoITrustResult(
        qoi_name="bundle_field_summary",
        qoi_kind="regional_average_stress",
        unit="MPa",
        predicted_value=None,
        corrected_value=None,
        status=status,
        reason=reason,
        geometry=geom,
        discretization=disc,
        surrogate=surr,
    )
    claim = str(document.get("claim_level", "NOT_VERIFIED"))
    report = build_cad_trust_report(
        problem_hash=str(getattr(bundle.manifest, "manifest_sha256", "unknown")),
        mesh_id=str(getattr(bundle.reference_mesh, "mesh_id", "unknown")),
        cad_source_hash=None,
        bundle_digest=str(getattr(bundle.manifest, "manifest_sha256", "")),
        claim_level=claim,
        qoi_results=(qoi_res,),
    )
    return {
        **document,
        "trust_report": report.document(),
        "trust_report_sha256": report.report_hash,
    }


def _predict(args: argparse.Namespace) -> int:
    from piginot.bundle import BundleIntegrityError, load_bundle, predict
    from piginot.cad.parametric_marker import is_parametric_bundle_dir

    sig_path = getattr(args, "signature", None)
    if sig_path is not None:
        from piginot.security.sigstore_provenance import (
            SignatureVerificationError,
            verify_bundle_signature,
        )

        try:
            verify_bundle_signature(
                args.bundle,
                sig_path,
                identity=getattr(args, "identity", None),
                identity_provider=getattr(args, "identity_provider", None),
                public_key_path=getattr(args, "public_key", None),
                raise_on_failure=True,
            )
        except (SignatureVerificationError, OSError, ValueError) as exc:
            _emit(
                {
                    "verdict": "REFUSED",
                    "reason_codes": ["SIGNATURE_VERIFICATION_FAILED"],
                    "detail": str(exc),
                },
                getattr(args, "output", None),
            )
            return EXIT_ERROR

    if getattr(args, "cad_params", None) is not None or is_parametric_bundle_dir(
        args.bundle
    ):
        # The parametric stack needs FEM; a fixed-geometry bundle does not.
        from piginot.cad.parametric_adapter import (
            PARAMETRIC_QUALIFICATION_SCHEMA,
            load_parametric_bundle,
            predict_parametric_cad,
        )

        problem = _predict_option_error(args)
        if problem is not None:
            print(f"{_program(args)}: {problem}", file=sys.stderr)
            return EXIT_ERROR
        if getattr(args, "cad_params", None) is None:
            print(
                f"{_program(args)} predict: parametric bundle requires --cad-params",
                file=sys.stderr,
            )
            return EXIT_ERROR
        try:
            p_bundle = load_parametric_bundle(args.bundle)
        except (OSError, json.JSONDecodeError, KeyError, TypeError, ValueError) as exc:
            print(f"{_program(args)} predict: {exc}", file=sys.stderr)
            return EXIT_ERROR
        if getattr(args, "require_qualified", False):
            from piginot.contracts.state_machine import ClaimLevel as ContractClaimLevel

            try:
                p_min_claim = ContractClaimLevel(
                    str(
                        getattr(
                            args,
                            "min_claim",
                            ContractClaimLevel.DEVELOPMENT_VERIFIED.value,
                        )
                    )
                )
                granted = ContractClaimLevel(p_bundle.claim_level)
                q_path = getattr(args, "qualification_manifest", None)
                if q_path is None:
                    cand = Path(args.bundle) / "parametric-qualification.json"
                    if cand.is_file():
                        q_path = cand
                if q_path is not None:
                    q_doc = json.loads(Path(q_path).read_text(encoding="utf-8"))
                    if (
                        not isinstance(q_doc, dict)
                        or q_doc.get("schema") != PARAMETRIC_QUALIFICATION_SCHEMA
                    ):
                        raise ValueError(
                            f"expected {PARAMETRIC_QUALIFICATION_SCHEMA!r} manifest"
                        )
                    if q_doc.get("bundle_hash") != p_bundle.bundle_hash:
                        raise ValueError(
                            "parametric qualification manifest bundle_hash mismatch"
                        )
                    if q_doc.get("passed") is not True:
                        raise ValueError(
                            "parametric qualification manifest did not pass"
                        )
                    granted = ContractClaimLevel(
                        str(q_doc.get("claim_level", "NOT_VERIFIED"))
                    )
                if not granted.satisfies(p_min_claim):
                    raise ValueError(
                        f"parametric bundle claim_level {granted.value!r} does not satisfy "
                        f"required minimum {p_min_claim.value!r}"
                    )
            except (OSError, json.JSONDecodeError, ValueError) as exc:
                print(f"{_program(args)} predict: {exc}", file=sys.stderr)
                return EXIT_REFUSED
        try:
            raw_params = json.loads(args.cad_params.read_text(encoding="utf-8"))
            if not isinstance(raw_params, dict):
                raise ValueError("--cad-params JSON must be a parameter mapping")
            report = predict_parametric_cad(
                p_bundle,
                parameters={str(k): float(v) for k, v in raw_params.items()},
                mode=args.mode,
            )
        except (OSError, json.JSONDecodeError, KeyError, TypeError, ValueError) as exc:
            print(f"{_program(args)} predict: {exc}", file=sys.stderr)
            return EXIT_ERROR
        _emit({**report.document(), "report_hash": report.report_hash}, args.output)
        return EXIT_OK if report.accepted else EXIT_REFUSED

    if args.request is None:
        print(f"{_program(args)} predict: --request is required", file=sys.stderr)
        return EXIT_ERROR

    problem = _predict_option_error(args)
    if problem is not None:
        print(f"{_program(args)}: {problem}", file=sys.stderr)
        return EXIT_ERROR
    if getattr(args, "require_qualified", False):
        from piginot.qualify import DeploymentGateError, enforce_deployment_gate
        from piginot.verification.status import ClaimLevel

        try:
            min_claim = ClaimLevel(
                str(getattr(args, "min_claim", ClaimLevel.DEVELOPMENT_VERIFIED.value))
            )
            enforce_deployment_gate(
                args.bundle,
                getattr(args, "qualification_manifest", None),
                min_claim_level=min_claim,
            )
        except (DeploymentGateError, ValueError) as exc:
            print(f"{_program(args)} predict: {exc}", file=sys.stderr)
            return EXIT_REFUSED
    try:
        bundle = load_bundle(args.bundle)
    except (BundleIntegrityError, OSError) as exc:
        _emit(_bundle_refusal(exc), args.output)
        return EXIT_ERROR
    try:
        request = json.loads(args.request.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        print(f"{_program(args)}: cannot read request: {exc}", file=sys.stderr)
        return EXIT_ERROR
    inputs, queries = parse_request(request)
    calibration = None
    if args.bounds or args.calibration is not None:
        from piginot.bounds import (
            CalibrationError,
            CalibrationRecord,
            ConfirmedCalibration,
            H1Confirmation,
            calibration_path,
            confirmation_path,
        )

        try:
            record = CalibrationRecord.load(
                args.calibration or calibration_path(args.bundle),
                bundle=Path(args.bundle).name,
                manifest_sha256=bundle.manifest.manifest_sha256,
            )
            h1_results = confirmation_path(args.bundle)
            calibration = (
                ConfirmedCalibration(record, H1Confirmation.load(h1_results, record))
                if args.calibration is None and h1_results.is_file()
                else record
            )
        except CalibrationError as exc:
            print(f"{_program(args)}: {exc}", file=sys.stderr)
            return EXIT_ERROR
    cad_calibration = None
    if getattr(args, "cad_calibration", None) is not None:
        from piginot.bounds import CadCalibrationRecord

        try:
            cad_calibration = CadCalibrationRecord.load(
                args.cad_calibration,
                expected_manifest_sha256=bundle.manifest.manifest_sha256,
            )
        except (OSError, ValueError, json.JSONDecodeError) as exc:
            print(f"{_program(args)}: {exc}", file=sys.stderr)
            return EXIT_ERROR
    if args.mode == "fast":
        use_serve = (
            calibration is not None
            or cad_calibration is not None
            or bool(getattr(args, "tier0", False))
            or bool(getattr(args, "receipt", False))
        )
        if use_serve:
            from piginot.serving import serve

            served = serve(
                bundle,
                inputs,
                cast(Any, queries),
                confidence=not args.no_confidence,
                calibration=calibration,
                cad_calibration=cad_calibration,
                tier0_check=bool(getattr(args, "tier0", False)),
                emit_receipt=bool(getattr(args, "receipt", False)),
            )
            doc = served.document()
            if getattr(args, "trust_report", False):
                doc = _attach_trust_report(doc, bundle, mode="fast")
            if getattr(args, "certify_hypercircle", False):
                doc = _attach_tier125_hypercircle(doc, served.prediction, bundle)
            _emit(doc, args.output)
            return EXIT_OK if served.prediction.in_domain else EXIT_REFUSED
        prediction = predict(
            bundle,
            inputs,
            queries,
            confidence=not args.no_confidence,
        )
        doc = prediction.document()
        if getattr(args, "trust_report", False):
            doc = _attach_trust_report(doc, bundle, mode="fast")
        if getattr(args, "certify_hypercircle", False):
            doc = _attach_tier125_hypercircle(doc, prediction, bundle)
        _emit(doc, args.output)
        return EXIT_OK if prediction.in_domain else EXIT_REFUSED
    return _serve_verified(args, bundle, inputs, queries, calibration, cad_calibration)


def _load_trust_sidecar(
    bundle_path: Path, explicit: Path | None
) -> dict[str, Any] | None:
    path = (
        explicit
        if explicit is not None
        else bundle_path.parent / "trust" / f"{bundle_path.name}.json"
    )
    if not path.is_file():
        if explicit is not None:
            raise OSError(f"trust sidecar not found: {path}")
        return None
    loaded = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(loaded, dict):
        raise ValueError("trust sidecar must be a JSON object")
    return loaded


def _serve_verified(
    args: argparse.Namespace,
    bundle: Any,
    inputs: Any,
    queries: Any,
    calibration: Any = None,
    cad_calibration: Any = None,
) -> int:
    """``--mode certified|exact`` (S22): certificate, correction, FEM solve, live DWR."""

    from piginot.bundle.problem import PortableProblem
    from piginot.serving import MissingExtraError, ServingPath, load_recipe, serve

    try:
        is_portable = isinstance(
            getattr(bundle.model, "problem", None), PortableProblem
        )
        recipe = (
            None
            if (is_portable and args.recipe is None)
            else load_recipe(bundle, args.bundle, args.recipe)
        )
        sidecar = (
            _load_trust_sidecar(args.bundle, getattr(args, "trust_sidecar", None))
            if getattr(args, "trust_report", False)
            else None
        )
        tta_steps = int(getattr(args, "tta_steps", 0) or 0)
        tta_cfg = None
        if tta_steps > 0:
            from piginot.serving.test_time_lora import TestTimeLoraConfig

            tta_cfg = TestTimeLoraConfig(steps=tta_steps)
        served = serve(
            bundle,
            inputs,
            queries,
            mode=args.mode,
            recipe=recipe,
            corrected=args.corrected,
            escalate=args.escalate,
            tolerance=args.tolerance,
            backend=getattr(args, "backend", None),
            calibration=calibration,
            cad_calibration=cad_calibration,
            trust_report=bool(getattr(args, "trust_report", False)),
            trust_sidecar=sidecar,
            tier0_check=bool(getattr(args, "tier0", False)),
            spectral_repair=bool(getattr(args, "spectral_repair", False)),
            snap_mode=str(getattr(args, "snap", "auto")),
            tta_config=tta_cfg,
            emit_receipt=bool(getattr(args, "receipt", False)),
        )
    except MissingExtraError as exc:
        print(f"{_program(args)}: {exc}", file=sys.stderr)
        return EXIT_ERROR
    except (LookupError, OSError, ValueError) as exc:
        print(f"{_program(args)}: cannot serve {args.mode}: {exc}", file=sys.stderr)
        return EXIT_ERROR
    doc = served.document()
    if getattr(args, "trust_report", False) and "trust_report" not in doc:
        doc = _attach_trust_report(doc, bundle, mode=args.mode)
    if getattr(args, "certify_hypercircle", False):
        doc = _attach_tier125_hypercircle(doc, served.prediction, bundle)
    _emit(doc, args.output)
    if served.path is ServingPath.REFUSED:
        return EXIT_REFUSED
    return EXIT_ERROR if served.path is ServingPath.SOLVE_FAILED else EXIT_OK


def _attach_tier125_hypercircle(
    doc: dict[str, Any], prediction: Any, bundle: Any
) -> dict[str, Any]:
    """Attach Tier 1.25 Prager-Synge ball-arithmetic elasticity bound when feasible."""
    import numpy as np

    from piginot.certify.hypercircle import (
        BoundRegime,
        PragerSyngeCertifier,
        isotropic_compliance_voigt,
    )

    out = dict(doc)
    mesh = getattr(prediction, "mesh", None)
    disp = getattr(prediction, "displacement", None)
    if mesh is None or disp is None:
        out["tier125_hypercircle"] = {
            "certified": False,
            "reason": "no mesh/displacement field available for Prager-Synge certification",
        }
        return out
    nodes = np.asarray(mesh.nodes, dtype=np.float64)
    cells = np.asarray(mesh.cells, dtype=np.int64)
    u_arr = np.asarray(disp, dtype=np.float64)
    if (
        nodes.ndim != 2
        or nodes.shape[1] != 2
        or cells.ndim != 2
        or cells.shape[1] != 3
        or u_arr.shape != nodes.shape
    ):
        out["tier125_hypercircle"] = {
            "certified": False,
            "reason": "Tier 1.25 CLI hypercircle hook currently requires 2D TRI3 nodal displacement",
        }
        return out

    # Extract isotropic tangent constants from bundle material spec if present
    e_mpa = 10.0
    nu = 0.35
    mat = getattr(getattr(bundle, "model", None), "material", None)
    if mat is not None and hasattr(mat, "properties"):
        e_prop = mat.properties.get("elastic_modulus")
        nu_prop = mat.properties.get("poisson_ratio")
        if e_prop is not None:
            e_mpa = float(e_prop.value)
        if nu_prop is not None:
            nu = float(nu_prop.value)

    # Constant-strain P1 triangle areas and strains
    x0 = nodes[cells[:, 0]]
    x1 = nodes[cells[:, 1]]
    x2 = nodes[cells[:, 2]]
    e1 = x1 - x0
    e2 = x2 - x0
    det_j = e1[:, 0] * e2[:, 1] - e1[:, 1] * e2[:, 0]
    areas = 0.5 * np.abs(det_j)
    valid = areas > 1.0e-14
    if not bool(np.all(valid)):
        out["tier125_hypercircle"] = {
            "certified": False,
            "reason": "degenerate triangle area encountered during Tier 1.25 certification",
        }
        return out

    inv_det = 1.0 / det_j
    # Physical shape gradients dN_a/dX_j for P1 triangles
    dn0_x = (x1[:, 1] - x2[:, 1]) * inv_det
    dn0_y = (x2[:, 0] - x1[:, 0]) * inv_det
    dn1_x = (x2[:, 1] - x0[:, 1]) * inv_det
    dn1_y = (x0[:, 0] - x2[:, 0]) * inv_det
    dn2_x = (x0[:, 1] - x1[:, 1]) * inv_det
    dn2_y = (x1[:, 0] - x0[:, 0]) * inv_det

    u0, u1, u2 = u_arr[cells[:, 0]], u_arr[cells[:, 1]], u_arr[cells[:, 2]]
    dux_dx = u0[:, 0] * dn0_x + u1[:, 0] * dn1_x + u2[:, 0] * dn2_x
    dux_dy = u0[:, 0] * dn0_y + u1[:, 0] * dn1_y + u2[:, 0] * dn2_y
    duy_dx = u0[:, 1] * dn0_x + u1[:, 1] * dn1_x + u2[:, 1] * dn2_x
    duy_dy = u0[:, 1] * dn0_y + u1[:, 1] * dn1_y + u2[:, 1] * dn2_y

    eps_v = np.stack((dux_dx, duy_dy, dux_dy + duy_dx), axis=-1)
    s_voigt = isotropic_compliance_voigt(e_mpa, nu, mode="plane_stress")
    c_voigt = np.linalg.inv(s_voigt)
    sig_primal = eps_v @ c_voigt.T
    # Divergence-free equilibrated projection (area-weighted uniform stress: div(sigma_eq) == 0)
    mean_sig = np.sum(sig_primal * areas[:, None], axis=0) / float(np.sum(areas))
    sig_eq = np.broadcast_to(mean_sig[None, :], sig_primal.shape).copy()
    qoi_val = float(
        np.sum(areas * np.einsum("qi,ij,qj->q", sig_primal, s_voigt, sig_primal))
    )
    bound = PragerSyngeCertifier.certify_elasticity(
        quad_weights=areas,
        primal_stress_voigt=sig_primal,
        equilibrated_stress_voigt=sig_eq,
        compliance_matrix_voigt=s_voigt,
        qoi_primal_value=qoi_val,
        qoi_name="tangent_compliance",
        qoi_unit="N*mm",
        bound_regime=BoundRegime.TANGENT_LINEARIZED_ESTIMATE,
    )
    out["tier125_hypercircle"] = bound.document()
    return out


def _calibrate(args: argparse.Namespace) -> int:
    """Build a bundle-bound per-CAD split-conformal calibration sidecar."""
    from piginot.bounds import build_cad_calibration
    from piginot.bundle import BundleIntegrityError, load_bundle
    from piginot.bundle.problem import PortableProblem

    try:
        bundle = load_bundle(args.bundle)
    except (BundleIntegrityError, OSError) as exc:
        _emit(_bundle_refusal(exc), None)
        return EXIT_ERROR
    try:
        raw = json.loads(args.scores.read_text(encoding="utf-8"))
        qoi_scores = {
            str(name): (str(entry["unit"]), [float(v) for v in entry["scores"]])
            for name, entry in dict(raw.get("qoi_scores", {})).items()
        }
        func_res = {
            str(name): (
                str(entry["unit"]),
                [[float(x) for x in row] for row in entry["residuals"]],
            )
            for name, entry in dict(raw.get("functional_residuals", {})).items()
        }
        pbounds = {
            bound.name: (
                float(bound.lower_bound.value),
                float(bound.upper_bound.value),
            )
            for bound in bundle.envelope.primitive_bounds
        }
        problem = getattr(bundle.model, "problem", None)
        record = build_cad_calibration(
            bundle_name=bundle.manifest.name,
            bundle_manifest_sha256=bundle.manifest.manifest_sha256,
            problem_hash=(
                problem.problem_hash if isinstance(problem, PortableProblem) else None
            ),
            qoi_scores=qoi_scores,
            alpha=float(args.alpha),
            exchangeability_scope=str(
                raw.get(
                    "exchangeability_scope",
                    "in-envelope-exchangeable-cad-calibration",
                )
            ),
            functional_residuals=func_res or None,
            parameter_bounds=pbounds,
        )
        record.save(args.output)
    except (OSError, json.JSONDecodeError, KeyError, TypeError, ValueError) as exc:
        print(f"{_program(args)} calibrate: {exc}", file=sys.stderr)
        return EXIT_REFUSED
    _emit(
        {
            **record.document(),
            "calibration_sha256": record.calibration_sha256,
            "output": str(args.output),
        },
        None,
    )
    return EXIT_OK


def _inspect(args: argparse.Namespace) -> int:
    from piginot.bundle import BundleIntegrityError, inspect, load_bundle

    try:
        bundle = load_bundle(args.bundle)
    except (BundleIntegrityError, OSError) as exc:
        _emit(_bundle_refusal(exc), args.output)
        return EXIT_ERROR
    _emit(inspect(bundle), args.output)
    return EXIT_OK


def _bundle_verify(args: argparse.Namespace) -> int:
    from piginot.bundle import BundleIntegrityError, load_bundle

    sig_report_doc: dict[str, Any] | None = None
    sig_path = getattr(args, "signature", None)
    if sig_path is not None:
        from piginot.security.sigstore_provenance import (
            SignatureVerificationError,
            verify_bundle_signature,
        )

        try:
            sig_rep = verify_bundle_signature(
                args.bundle,
                sig_path,
                identity=getattr(args, "identity", None),
                identity_provider=getattr(args, "identity_provider", None),
                public_key_path=getattr(args, "public_key", None),
                raise_on_failure=True,
            )
            sig_report_doc = sig_rep.document()
        except (SignatureVerificationError, OSError, ValueError) as exc:
            _emit(
                {
                    "verdict": "REFUSED",
                    "reason_codes": ["SIGNATURE_VERIFICATION_FAILED"],
                    "detail": str(exc),
                },
                None,
            )
            return EXIT_ERROR

    try:
        bundle = load_bundle(args.bundle)
    except (BundleIntegrityError, OSError) as exc:
        _emit(_bundle_refusal(exc), None)
        return EXIT_ERROR
    payload: dict[str, Any] = {
        "verdict": "VERIFIED",
        "manifest_sha256": bundle.manifest.manifest_sha256,
        "claim_level": bundle.claim_level.value,
        "limitations": bundle.limitations["paragraph"],
    }
    if sig_report_doc is not None:
        payload["signature"] = sig_report_doc
    _emit(payload, None)
    return EXIT_OK


def _bundle_sign(args: argparse.Namespace) -> int:
    from piginot.security.sigstore_provenance import sign_bundle_directory

    try:
        out_sig = sign_bundle_directory(
            args.bundle,
            args.output,
            key_path=args.key,
            use_sigstore_oidc=bool(args.oidc),
            signer_identity=args.identity,
            identity_provider=args.identity_provider,
        )
    except (OSError, RuntimeError, ValueError) as exc:
        print(f"{_program(args)} bundle sign: {exc}", file=sys.stderr)
        return EXIT_ERROR
    _emit(
        {
            "verdict": "SIGNED",
            "bundle": str(args.bundle),
            "signature_path": str(out_sig),
            "attestation_scope": "ORIGIN_AND_INTEGRITY_ONLY_NOT_PHYSICAL_ACCURACY",
        },
        None,
    )
    return EXIT_OK


def _detect_reference_solvers() -> tuple[dict[str, Any], ...]:
    from piginot.reference_solvers import detect_reference_solvers

    return detect_reference_solvers()


def _reference_solver_choices() -> tuple[str, ...]:
    """Identifiers accepted by ``--reference-solver`` (names only, no heavy imports)."""
    from piginot.reference_solvers import REFERENCE_SOLVER_IDS

    return REFERENCE_SOLVER_IDS


def _doctor(args: argparse.Namespace) -> int:
    from piginot.cad.subprocess_gmsh import diagnose_mesher_environment
    from piginot.security.sigstore_provenance import is_model_signing_available

    mesher_rep = diagnose_mesher_environment(getattr(args, "gmsh_bin", None))
    cuda_ok = False
    torch_ver: str | None = None
    accelerator: dict[str, Any] | None = None
    try:
        import torch

        from piginot.fem.torch_sparse_solver import describe_torch_accelerator

        torch_ver = str(torch.__version__)
        cuda_ok = bool(torch.cuda.is_available())
        accelerator = describe_torch_accelerator()
    except ImportError:
        pass
    try:
        from piginot.fem.torch_sparse_solver import is_torch_sla_available

        torch_sla_ok = is_torch_sla_available()
    except ImportError:
        torch_sla_ok = False

    doc: dict[str, Any] = {
        "version": __version__,
        "mesher": mesher_rep.document(),
        "torch_version": torch_ver,
        "cuda_available": cuda_ok,
        "accelerator": accelerator,
        "torch_sla_available": torch_sla_ok,
        "model_signing_available": is_model_signing_available(),
        "reference_solvers": [
            {
                k: d[k]
                for k in (
                    "id",
                    "label",
                    "status",
                    "version",
                    "executable_path",
                    "reason",
                )
            }
            for d in _detect_reference_solvers()
        ],
    }
    _emit(doc, None)
    return EXIT_OK


def _store_prune(args: argparse.Namespace) -> int:
    try:
        result = ObjectStore.open(args.root).prune(dry_run=args.dry_run)
    except (OSError, StoreError) as exc:
        print(f"{_program(args)}: {exc}", file=sys.stderr)
        return EXIT_ERROR
    report = {
        "dry_run": result.dry_run,
        "object_count": result.object_count,
        "pruned_bytes": result.pruned_bytes,
        "pruned_hashes": list(result.pruned_hashes),
    }
    print(canonical_json_bytes(report).decode("utf-8"))
    return EXIT_OK


def _compile(args: argparse.Namespace) -> int:
    try:
        from piginot.compiler.cli import compile_command
    except ImportError as error:
        print(
            f"{_program(args)} compile: compiler dependencies unavailable: {error}",
            file=sys.stderr,
        )
        return 2
    return compile_command(
        args.spec,
        args.config,
        args.output,
        plan_only=args.plan_only,
        resume=args.resume,
        prog=_program(args),
        qualify_policy=getattr(args, "qualify_policy", None),
        qualify_dev_samples=int(getattr(args, "qualify_dev_samples", 9)),
        qualify_holdout_samples=int(getattr(args, "qualify_holdout_samples", 0)),
        qualify_backend=str(getattr(args, "qualify_backend", "scikit-fem")),
        qualify_seed=int(getattr(args, "qualify_seed", 0)),
    )


def _cad(args: argparse.Namespace) -> int:
    from piginot.cad.cli import run

    return run(args)


def _active_select(args: argparse.Namespace) -> int:
    """Pure-stdlib deterministic TRAIN-only active-FEM batch selection (P3)."""
    from piginot.active import (
        AcquisitionCandidate,
        AcquisitionPlan,
        AcquisitionWeights,
        select_acquisition_batch,
    )

    try:
        plan_doc = json.loads(args.plan.read_text(encoding="utf-8"))
        pool_doc = json.loads(args.pool.read_text(encoding="utf-8"))
        w_doc = plan_doc.get("weights", {})
        plan = AcquisitionPlan(
            plan_id=str(plan_doc["plan_id"]),
            arm_kind=plan_doc["arm_kind"],
            budget_solves=int(plan_doc["budget_solves"]),
            batch_size=int(plan_doc["batch_size"]),
            seed=int(plan_doc.get("seed", 0)),
            weights=AcquisitionWeights(
                eta_weight=float(w_doc.get("eta_weight", 0.5)),
                ood_weight=float(w_doc.get("ood_weight", 0.2)),
                ensemble_weight=float(w_doc.get("ensemble_weight", 0.1)),
                diversity_weight=float(w_doc.get("diversity_weight", 0.2)),
            ),
            supervises_training=bool(plan_doc.get("supervises_training", True)),
            training_mode=plan_doc.get(
                "training_mode", "multi_fidelity_label_efficient"
            ),
        )
        candidates = [
            AcquisitionCandidate(
                case_id=str(row["case_id"]),
                partition=str(row["partition"]),
                feature_vector=tuple(float(v) for v in row["feature_vector"]),
                eta_energy=float(row["eta_energy"]),
                ood_distance=float(row.get("ood_distance", 0.0)),
                ensemble_disagreement=float(row.get("ensemble_disagreement", 0.0)),
                parameters=dict(row.get("parameters", {})),
            )
            for row in pool_doc
        ]
        acquired_ids: list[str] = []
        acquired_feats: list[tuple[float, ...]] = []
        if args.acquired is not None:
            acq_doc = json.loads(args.acquired.read_text(encoding="utf-8"))
            if isinstance(acq_doc, list):
                acquired_ids = [str(v) for v in acq_doc]
            elif isinstance(acq_doc, dict):
                acquired_ids = [str(v) for v in acq_doc.get("case_ids", [])]
                acquired_feats = [
                    tuple(float(x) for x in f) for f in acq_doc.get("features", [])
                ]
        evidence = select_acquisition_batch(
            candidates,
            already_acquired_ids=acquired_ids,
            plan=plan,
            round_index=int(args.round),
            already_acquired_features=acquired_feats,
        )
    except (OSError, json.JSONDecodeError, KeyError, TypeError, ValueError) as exc:
        print(f"{_program(args)} active select: {exc}", file=sys.stderr)
        return EXIT_REFUSED
    out_doc = {
        **evidence.document(),
        "selection_hash": evidence.selection_hash,
        "training_mode": plan.training_mode,
    }
    _emit(out_doc, args.output)
    return EXIT_OK


def _optimize(args: argparse.Namespace) -> int:
    """Run FEM-guarded differentiable design optimization on a verified bundle (P5 / M4)."""
    from piginot.bundle import BundleIntegrityError, load_bundle
    from piginot.cad.parametric_adapter import (
        is_parametric_bundle_dir,
        load_parametric_bundle,
    )
    from piginot.optimization import (
        BundleDesignBridge,
        DesignOptimizationStatus,
        ParametricBundleDesignBridge,
        parse_bundle_design_document,
        parse_parametric_design_document,
    )
    from piginot.serving import MissingExtraError, load_recipe

    if is_parametric_bundle_dir(args.bundle):
        try:
            p_bundle = load_parametric_bundle(args.bundle)
            prob_doc = json.loads(args.problem.read_text(encoding="utf-8"))
            p_spec = parse_parametric_design_document(prob_doc, bundle=p_bundle)
            p_bridge = ParametricBundleDesignBridge(p_bundle, p_spec)
            report = p_bridge.run()
        except (OSError, json.JSONDecodeError, KeyError, TypeError, ValueError) as exc:
            print(f"{_program(args)} optimize: {exc}", file=sys.stderr)
            return EXIT_ERROR
        out_doc = {**report.document(), "report_hash": report.report_hash}
        _emit(out_doc, args.output)
        if report.status is DesignOptimizationStatus.REFUSED_UNSUPPORTED_GEOMETRY:
            return EXIT_REFUSED
        if report.status is DesignOptimizationStatus.FAILED_NO_FEASIBLE_FEM_DESIGN:
            return EXIT_ERROR
        return EXIT_OK

    try:
        bundle = load_bundle(args.bundle)
    except (BundleIntegrityError, OSError) as exc:
        _emit(_bundle_refusal(exc), args.output)
        return EXIT_ERROR
    try:
        recipe = load_recipe(bundle, args.bundle, args.recipe)
        prob_doc = json.loads(args.problem.read_text(encoding="utf-8"))
        spec = parse_bundle_design_document(prob_doc, bundle=bundle)
        bridge = BundleDesignBridge(bundle, recipe, spec)
        report = bridge.run(geometry_supported=not bool(args.refuse_unsupported))
    except MissingExtraError as exc:
        print(f"{_program(args)} optimize: {exc}", file=sys.stderr)
        return EXIT_ERROR
    except (OSError, json.JSONDecodeError, KeyError, TypeError, ValueError) as exc:
        print(f"{_program(args)} optimize: {exc}", file=sys.stderr)
        return EXIT_ERROR
    out_doc = {**report.document(), "report_hash": report.report_hash}
    _emit(out_doc, args.output)
    if report.status is DesignOptimizationStatus.REFUSED_UNSUPPORTED_GEOMETRY:
        return EXIT_REFUSED
    if report.status is DesignOptimizationStatus.FAILED_NO_FEASIBLE_FEM_DESIGN:
        return EXIT_ERROR
    return EXIT_OK


def _stateful_rollout(args: argparse.Namespace) -> int:
    """Run guarded viscoelastic trajectory rollout from a saved P6 artifact."""
    from piginot.contracts.expressions import DerivedExpression
    from piginot.contracts.stateful import LoadSegment, TimeGrid
    from piginot.stateful import load_viscoelastic_artifact, run_viscoelastic_rollout

    try:
        artifact = load_viscoelastic_artifact(args.artifact)
        lp_doc = json.loads(args.load_path.read_text(encoding="utf-8"))
        grid_doc = lp_doc["time_grid"]
        grid = TimeGrid(
            t0=float(grid_doc["t0"]),
            t1=float(grid_doc["t1"]),
            dt_initial=float(grid_doc["dt_initial"]),
            dt_min=float(grid_doc["dt_min"]),
            dt_max=float(grid_doc["dt_max"]),
        )
        segments = tuple(
            LoadSegment(
                start=float(seg["start"]),
                end=float(seg["end"]),
                kind=seg["kind"],
                boundary_values={
                    str(k): DerivedExpression.parse(str(v))
                    for k, v in seg["boundary_values"].items()
                },
            )
            for seg in lp_doc["segments"]
        )
        params = {
            str(k): float(v) for k, v in dict(lp_doc.get("parameters", {})).items()
        }
        result = run_viscoelastic_rollout(
            artifact,
            time_grid=grid,
            segments=segments,
            parameters=params,
            load_key=str(lp_doc.get("load_key", "ux")),
            residual_tolerance=float(args.residual_tolerance),
            resume_checkpoint=args.resume,
            save_checkpoint_to=args.checkpoint_out,
        )
    except (OSError, json.JSONDecodeError, KeyError, TypeError, ValueError) as exc:
        print(f"{_program(args)} stateful rollout: {exc}", file=sys.stderr)
        return EXIT_REFUSED
    _emit(result, args.output)
    return EXIT_OK if result.get("accepted") else EXIT_REFUSED


def _stateful_verify_tangent(args: argparse.Namespace) -> int:
    """Verify J2 elastoplastic algorithmic consistent tangent against central FD."""
    import torch

    from piginot.stateful import (
        J2IsotropicPlasticity,
        J2PlasticityConfig,
        verify_algorithmic_tangent,
        verify_plane_stress_tangent,
    )

    try:
        raw = json.loads(args.material.read_text(encoding="utf-8"))
        cfg = J2PlasticityConfig.from_document(raw)
        model = J2IsotropicPlasticity(cfg)
        yield_strain = cfg.yield_stress_mpa / cfg.youngs_modulus_mpa
        mode = str(args.mode)
        checks: dict[str, dict[str, Any]] = {}
        eye3 = torch.eye(3, dtype=torch.float64)
        eye2 = torch.eye(2, dtype=torch.float64)

        regimes = (
            ("elastic", 0.5 * yield_strain, 0.25 * yield_strain),
            ("active_plastic", 2.5 * yield_strain, 1.0 * yield_strain),
            ("unloading", 1.5 * yield_strain, 0.4 * yield_strain),
        )
        state_3d = model.initial_state((), dtype=torch.float64)
        state_2d = model.initial_state((), dtype=torch.float64)
        f3_prev = eye3.clone()
        f2_prev = eye2.clone()
        all_passed = True

        for label, exx, exy in regimes:
            if mode == "plane-stress":
                f2 = eye2.clone()
                f2[0, 0] = 1.0 + exx
                f2[1, 1] = 1.0 - 0.3 * exx
                f2[0, 1] = exy
                f2[1, 0] = exy
                res = verify_plane_stress_tangent(
                    model, f2_prev, f2, state_2d, dt=1.0, rel_tol=float(args.rel_tol)
                )
                upd = model.plane_stress_update(f2_prev, f2, state_2d, dt=1.0)
                state_2d = dict(upd.update_3d.state_new)
                f2_prev = f2
            else:
                f3 = eye3.clone()
                f3[0, 0] = 1.0 + exx
                f3[1, 1] = 1.0 - (0.3 * exx if mode == "3d" else 0.2 * exx)
                f3[2, 2] = 1.0 if mode == "plane-strain" else 1.0 - 0.1 * exx
                f3[0, 1] = exy
                f3[1, 0] = exy
                res = verify_algorithmic_tangent(
                    model, f3_prev, f3, state_3d, dt=1.0, rel_tol=float(args.rel_tol)
                )
                upd3 = model.update(f3_prev, f3, state_3d, dt=1.0)
                state_3d = dict(upd3.state_new)
                f3_prev = f3
            all_passed = all_passed and res.passed
            checks[label] = {
                "passed": res.passed,
                "relative_error": res.relative_error,
                "max_abs_error": res.max_abs_error,
                "tolerance": res.tolerance,
            }
    except (OSError, json.JSONDecodeError, KeyError, TypeError, ValueError) as exc:
        print(f"{_program(args)} stateful verify-tangent: {exc}", file=sys.stderr)
        return EXIT_REFUSED

    doc = {
        "model_id": cfg.document()["model_id"],
        "config_hash": cfg.config_hash,
        "mode": mode,
        "passed": all_passed,
        "regimes": checks,
    }
    _emit(doc, args.output)
    return EXIT_OK if all_passed else EXIT_SCIENTIFIC_REFUSED


def _ui(args: argparse.Namespace) -> int:
    """Open the Workbench; ``--legacy`` runs the classic Streamlit interface instead."""
    if not getattr(args, "legacy", False):
        return _ui_workbench(args)
    return _ui_legacy(args)


def _ui_workbench(args: argparse.Namespace) -> int:
    """Serve the React Workbench with the defaults a person opening the app wants."""
    if args.bundle is not None:
        print(
            f"{_program(args)} ui: --bundle only applies to --legacy. Copy the bundle "
            "into the project folder or upload it in the Workbench.",
            file=sys.stderr,
        )
    print(
        "Opening the Workbench. The classic interface, which still holds the 2D study "
        f"flow, is available with `{_program(args)} ui --legacy`.",
        file=sys.stderr,
    )
    # Start from the `workbench` command's own defaults, so a new option there
    # can not be missing here.
    wb_args = build_parser(prog=_program(args)).parse_args(["workbench"])
    if args.workspace is not None:
        wb_args.workspace = args.workspace
    if args.port is not None:
        wb_args.port = int(args.port)
    wb_args.no_open = bool(args.headless)
    return _workbench(wb_args)


def _ui_legacy(args: argparse.Namespace) -> int:
    """Launch the classic Verification & Trust Inspector Streamlit app (`formamech[ui]`)."""
    import importlib.util
    import subprocess

    if importlib.util.find_spec("streamlit") is None:
        print(
            f"{_program(args)} ui --legacy: requires optional extra {_program(args)}[ui] "
            "(install with `pip install 'formamech[ui]'`)",
            file=sys.stderr,
        )
        return EXIT_ERROR
    app_path = Path(__file__).resolve().parent / "ui" / "app.py"
    cmd = [
        sys.executable,
        "-m",
        "streamlit",
        "run",
        str(app_path),
        "--server.port",
        str(8501 if args.port is None else int(args.port)),
    ]
    if args.headless:
        cmd.extend(["--server.headless", "true"])
    extra_args: list[str] = []
    if args.bundle is not None:
        extra_args.extend(["--bundle", str(args.bundle)])
    if getattr(args, "workspace", None) is not None:
        extra_args.extend(["--workspace", str(args.workspace)])
    if extra_args:
        cmd.append("--")
        cmd.extend(extra_args)
    completed = subprocess.run(cmd, check=False)
    return int(completed.returncode)


def _workbench(args: argparse.Namespace) -> int:
    """Serve the React Workbench and its HTTP API (needs the [workbench] extra)."""
    import importlib.util
    import webbrowser

    missing = [
        name
        for name in ("fastapi", "uvicorn", "numpy", "torch")
        if importlib.util.find_spec(name) is None
    ]
    if missing:
        print(
            f"{_program(args)} workbench: missing {', '.join(missing)}. The Workbench "
            "serves the full capability harness, so install the extras together "
            "(pip install 'formamech[verify,workbench]')",
            file=sys.stderr,
        )
        return EXIT_ERROR
    import uvicorn

    from piginot.harness import HarnessBudget
    from piginot.workbench_api.app import create_app
    from piginot.workbench_api.security import new_session_token

    host = str(args.host)
    loopback = host in ("127.0.0.1", "localhost", "::1")
    if args.no_auth and not loopback:
        print(
            f"{_program(args)} workbench: --no-auth is only allowed on loopback",
            file=sys.stderr,
        )
        return EXIT_ERROR
    token = None if args.no_auth else new_session_token()
    static_dir = args.static_dir
    if static_dir is None:
        import formamech

        static_dir = Path(formamech.__file__).resolve().parent / "_workbench_assets"
    allowed = ["127.0.0.1", "localhost", "[::1]", *args.allow_host]
    if not loopback:
        allowed.append(host)
    app = create_app(
        args.workspace,
        token=token,
        static_dir=static_dir,
        allowed_hosts=tuple(allowed),
        budget=HarnessBudget(
            max_fem_solves=int(args.max_fem_solves), max_dofs=int(args.max_dofs)
        ),
        max_job_seconds=float(args.max_call_seconds),
    )
    shown_host = "localhost" if loopback else host
    url = f"http://{shown_host}:{int(args.port)}/"
    if token is not None:
        url += f"#token={token}"
    has_ui = (Path(static_dir) / "index.html").is_file()
    print(
        json.dumps(
            {
                "status": "listening",
                "url": url,
                "workspace": str(Path(args.workspace).resolve()),
                "app_bundle": has_ui,
            },
            sort_keys=True,
        ),
        flush=True,
    )
    if not has_ui:
        print(
            "note: the Workbench app bundle is not built; the API is available at "
            "/api/v1 (build it with `npm run build` in frontend/workbench)",
            file=sys.stderr,
        )
    if not args.no_open and has_ui:
        webbrowser.open(url)
    try:
        uvicorn.run(app, host=host, port=int(args.port), log_level="warning")
    except KeyboardInterrupt:
        return EXIT_OK
    return EXIT_OK


def _mcp(args: argparse.Namespace) -> int:
    """Run or inspect the FormaMech Model Context Protocol (MCP) server."""
    from piginot.mcp_server import FormaMechMcpServer

    try:
        server = FormaMechMcpServer(
            args.workspace,
            max_dof_limit=int(args.max_dofs),
            max_fem_solves=int(getattr(args, "max_fem_solves", 16)),
            require_qualified=bool(getattr(args, "require_qualified", False)),
            profile=str(getattr(args, "profile", "full")),
        )
    except ValueError as exc:
        print(f"{_program(args)} mcp: {exc}", file=sys.stderr)
        return EXIT_ERROR
    if args.mcp_command == "list-tools":
        _emit({"tools": server.list_tools()}, args.output)
        return EXIT_OK
    transport = str(getattr(args, "transport", "stdio"))
    if transport == "http":
        return _mcp_http(args, server)
    server.serve_stdio()
    return EXIT_OK


MCP_TOKEN_ENV = "FORMAMECH_MCP_TOKEN"


def _mcp_http(args: argparse.Namespace, server: Any) -> int:
    """Serve MCP over Streamable HTTP behind a host/origin allowlist and a bearer token."""
    from piginot.mcp.http_transport import create_mcp_http_server
    from piginot.workbench_api.security import new_session_token

    host = str(getattr(args, "host", "127.0.0.1"))
    port = int(getattr(args, "port", 8765))
    no_auth = bool(getattr(args, "no_auth", False))
    env_token = os.environ.get(MCP_TOKEN_ENV, "").strip()
    if no_auth:
        token = None
    elif env_token:
        token = env_token
    else:
        token = new_session_token()
    try:
        httpd = create_mcp_http_server(
            server,
            token=token,
            host=host,
            port=port,
            allowed_hosts=tuple(getattr(args, "allow_host", ()) or ()),
            allowed_origins=tuple(getattr(args, "allow_origin", ()) or ()),
        )
    except ValueError as exc:
        print(f"{_program(args)} mcp: {exc}", file=sys.stderr)
        return EXIT_ERROR
    bound_port = int(httpd.server_address[1])
    shown_host = "localhost" if host in ("127.0.0.1", "localhost", "::1") else host
    url = f"http://{shown_host}:{bound_port}/mcp"
    status: dict[str, Any] = {
        "status": "listening",
        "transport": "streamable-http",
        "url": url,
        "workspace": str(Path(args.workspace).resolve()),
        "auth": "none" if token is None else "bearer",
    }
    if token is not None:
        status["token_source"] = "env" if env_token else "generated"
        if not env_token:
            status["token"] = token
    print(json.dumps(status, sort_keys=True), flush=True)
    if token is not None:
        shown = f"${MCP_TOKEN_ENV}" if env_token else token
        print(
            "connect a client with the header "
            f"'Authorization: Bearer {shown}', for example:\n"
            f"  claude mcp add --transport http formamech {url} "
            f'--header "Authorization: Bearer {shown}"\n'
            f"set {MCP_TOKEN_ENV} to keep the same token across restarts",
            file=sys.stderr,
            flush=True,
        )
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        return EXIT_OK
    finally:
        httpd.server_close()
    return EXIT_OK


def _qualify(args: argparse.Namespace) -> int:
    """Run, verify, or diff continuous numerical model qualification (Feature 5)."""
    from piginot.bundle import BundleIntegrityError, load_bundle
    from piginot.qualify import (
        QualificationIntegrityError,
        QualificationManifest,
        QualificationPolicy,
        check_deployment_gate,
        compare_qualifications,
        default_development_policy,
        default_holdout_policy,
        load_cases_file,
        qualify_bundle,
        sample_qualification_cases,
    )
    from piginot.verification.status import ClaimLevel

    cmd = args.qualify_command
    if cmd == "external":
        from piginot.contracts.canonical import strict_json_loads
        from piginot.qualify.external import qualify_external_from_document

        try:
            raw_doc = strict_json_loads(Path(args.input).read_text(encoding="utf-8"))
            if not isinstance(raw_doc, Mapping):
                raise ValueError("external qualification input must be a JSON object")
            dossier = qualify_external_from_document(raw_doc)
            emitted_paths: dict[str, str] = {}
            if args.output is not None:
                jp, mp = dossier.save(args.output)
                emitted_paths = {"json_path": str(jp), "markdown_path": str(mp)}
        except (
            OSError,
            json.JSONDecodeError,
            KeyError,
            TypeError,
            ValueError,
        ) as exc:
            print(f"{_program(args)} qualify external: {exc}", file=sys.stderr)
            return EXIT_REFUSED
        payload_doc = {
            **dossier.document(),
            "artifacts": emitted_paths,
        }
        _emit(payload_doc, None)
        return EXIT_OK if dossier.qualified else EXIT_SCIENTIFIC_REFUSED

    if cmd == "verify-external":
        from piginot.qualify.external import load_external_dossier

        try:
            verified_doc = load_external_dossier(args.dossier)
        except (
            OSError,
            json.JSONDecodeError,
            QualificationIntegrityError,
            ValueError,
        ) as exc:
            print(f"{_program(args)} qualify verify-external: {exc}", file=sys.stderr)
            return EXIT_REFUSED
        _emit(
            {
                "verified": True,
                "verdict": verified_doc["verdict"],
                "dossier_sha256": verified_doc["dossier_sha256"],
                "model_name": verified_doc["metadata"]["model_name"],
            },
            args.output,
        )
        return EXIT_OK

    if cmd == "verify":
        try:
            policy = (
                QualificationPolicy.load(args.policy)
                if args.policy is not None
                else None
            )
            min_claim = ClaimLevel(str(args.min_claim))
            result = check_deployment_gate(
                args.bundle,
                args.manifest,
                policy=policy,
                min_claim_level=min_claim,
            )
        except (OSError, json.JSONDecodeError, ValueError) as exc:
            print(f"{_program(args)} qualify verify: {exc}", file=sys.stderr)
            return EXIT_REFUSED
        _emit(result.document(), args.output)
        return EXIT_OK if result.allowed else EXIT_REFUSED

    if cmd == "diff":
        try:
            old_m = QualificationManifest.load(args.old_manifest)
            new_m = QualificationManifest.load(args.new_manifest)
            diff = compare_qualifications(
                old_m,
                new_m,
                relative_regression_tol=float(args.regression_tol),
            )
        except (
            OSError,
            json.JSONDecodeError,
            QualificationIntegrityError,
            ValueError,
        ) as exc:
            print(f"{_program(args)} qualify diff: {exc}", file=sys.stderr)
            return EXIT_REFUSED
        _emit(diff.document(), args.output)
        return EXIT_SCIENTIFIC_REFUSED if diff.regressed else EXIT_OK

    # cmd == "run"
    try:
        if args.policy is not None:
            policy = QualificationPolicy.load(args.policy)
        elif args.preset == "holdout":
            policy = default_holdout_policy()
        else:
            policy = default_development_policy()
        bundle = load_bundle(args.bundle)

        train_fps: set[str] = set()
        if args.train_cases is not None:
            for tc in load_cases_file(args.train_cases, default_partition="DEV"):
                train_fps.add(tc.fingerprint)

        if args.dev_cases is not None:
            dev_cases = load_cases_file(args.dev_cases, default_partition="DEV")
            holdout_cases = (
                load_cases_file(args.holdout_cases, default_partition="HOLDOUT")
                if args.holdout_cases is not None
                else ()
            )
        else:
            ho_count = int(args.sample_holdout)
            if (
                ho_count == 0
                and args.holdout_cases is None
                and policy.target_claim_level is ClaimLevel.HOLDOUT_VERIFIED
            ):
                ho_count = max(int(args.sample_dev), 5)
            dev_cases, sampled_ho = sample_qualification_cases(
                bundle,
                dev_count=int(args.sample_dev),
                holdout_count=0 if args.holdout_cases is not None else ho_count,
                seed=int(args.seed),
                exclude_fingerprints=frozenset(train_fps),
            )
            holdout_cases = (
                load_cases_file(args.holdout_cases, default_partition="HOLDOUT")
                if args.holdout_cases is not None
                else sampled_ho
            )

        run_res = qualify_bundle(
            args.bundle,
            policy,
            dev_cases=dev_cases,
            holdout_cases=holdout_cases,
            train_fingerprints=frozenset(train_fps),
            recipe_path=args.recipe,
            backend=args.backend,
            snap_mode=str(getattr(args, "snap", "auto")),
            output_dir=args.output,
            emit_qualified_bundle=args.emit_qualified_bundle,
        )
    except (
        BundleIntegrityError,
        OSError,
        json.JSONDecodeError,
        LookupError,
        KeyError,
        TypeError,
        ValueError,
    ) as exc:
        print(f"{_program(args)} qualify run: {exc}", file=sys.stderr)
        return EXIT_REFUSED

    summary_doc = {
        **run_res.manifest.full_document(),
        "output_dir": None if args.output is None else str(args.output),
        "promoted_bundle_path": (
            None
            if run_res.promoted_bundle_path is None
            else str(run_res.promoted_bundle_path)
        ),
    }
    _emit(summary_doc, None)
    return EXIT_OK if run_res.qualified else EXIT_SCIENTIFIC_REFUSED


def _export_parametric_3d_fmu(args: argparse.Namespace) -> int:
    """Export a parametric 3D bundle directory as an FMU that embeds the bundle.

    ``--require-qualified`` demands the held-out qualification written by
    ``formamech cad parametric-3d qualify`` (or ``surrogate.qualify_parametric_3d``)
    beside the bundle; the 2D deployment-gate manifest does not apply to 3D bundles.
    """
    from piginot.export import export_parametric_3d_to_fmu
    from piginot.training.parametric_3d_bundle_info import (
        read_qualification,
        verified_claim_level,
    )
    from piginot.training.parametric_3d_engine import load_parametric_3d_bundle

    if getattr(args, "include_onnx", False):
        print(
            f"{_program(args)} export: --include-onnx is not available for "
            "parametric 3D bundles",
            file=sys.stderr,
        )
        return EXIT_ERROR
    try:
        if getattr(args, "require_qualified", False):
            bundle_hash = load_parametric_3d_bundle(args.bundle).bundle_hash
            doc, why = read_qualification(args.bundle, bundle_hash=bundle_hash)
            if verified_claim_level(doc) == "NOT_VERIFIED":
                print(
                    f"{_program(args)} export: this 3D bundle has not passed "
                    f"qualification ({why or 'the report did not pass'}); run "
                    "'cad parametric-3d qualify' first or drop --require-qualified",
                    file=sys.stderr,
                )
                return EXIT_REFUSED
        res = export_parametric_3d_to_fmu(
            args.bundle, args.output, model_name=args.model_name
        )
        _emit(res.document(), None)
        return EXIT_OK
    except (OSError, ValueError) as exc:
        print(f"{_program(args)} export: {exc}", file=sys.stderr)
        return EXIT_ERROR


def _export(args: argparse.Namespace) -> int:
    """Export a verified FormaMech bundle to ONNX or FMI 3.0 Co-Simulation FMU."""
    from piginot.bundle import BundleIntegrityError
    from piginot.export import export_bundle_to_fmu, export_bundle_to_onnx
    from piginot.serving.hybrid import MissingExtraError

    if args.export_command == "fmu":
        from piginot.training.parametric_3d_bundle_info import is_parametric_3d_bundle

        if is_parametric_3d_bundle(args.bundle):
            return _export_parametric_3d_fmu(args)

    if getattr(args, "require_qualified", False):
        from piginot.qualify import DeploymentGateError, enforce_deployment_gate
        from piginot.verification.status import ClaimLevel

        try:
            min_claim = ClaimLevel(
                str(getattr(args, "min_claim", ClaimLevel.DEVELOPMENT_VERIFIED.value))
            )
            enforce_deployment_gate(
                args.bundle,
                getattr(args, "qualification_manifest", None),
                min_claim_level=min_claim,
            )
        except (DeploymentGateError, ValueError) as exc:
            print(f"{_program(args)} export: {exc}", file=sys.stderr)
            return EXIT_REFUSED

    try:
        if args.export_command == "onnx":
            onnx_res = export_bundle_to_onnx(
                args.bundle,
                args.output,
                opset_version=int(args.opset),
                verify_parity=not bool(args.no_verify),
            )
            _emit(onnx_res.document(), None)
            return EXIT_OK
        fmu_res = export_bundle_to_fmu(
            args.bundle,
            args.output,
            model_name=args.model_name,
            include_onnx=bool(args.include_onnx),
        )
        _emit(fmu_res.document(), None)
        return EXIT_OK
    except MissingExtraError as exc:
        print(f"{_program(args)} export: {exc}", file=sys.stderr)
        return EXIT_ERROR
    except (BundleIntegrityError, OSError, ValueError) as exc:
        print(f"{_program(args)} export: {exc}", file=sys.stderr)
        return EXIT_ERROR


def _bench(args: argparse.Namespace) -> int:
    """Run reproducible 3D scaling, industry multi-scale, and V&V dataset benchmarks (V4-2 / V5-3)."""
    from piginot.benchmarks import (
        IndustryBenchmarkConfig,
        prepare_dataset_cache,
        run_benchmark_suite_3d,
        run_builtin_formabench_suite,
        run_industry_benchmark_suite,
    )

    cmd = str(getattr(args, "bench_command", "run"))
    try:
        if cmd == "trust":
            board = run_builtin_formabench_suite(seed=int(getattr(args, "seed", 0)))
            _emit(board.document(), args.output)
            if getattr(args, "markdown", None) is not None:
                Path(args.markdown).write_text(board.to_markdown(), encoding="utf-8")
            return EXIT_OK
        if cmd == "fetch-dataset":
            prepared = prepare_dataset_cache(
                str(args.name),
                args.cache_dir,
                allow_noncommercial=bool(args.allow_noncommercial),
                allow_synthetic_fallback=not bool(args.no_synthetic_fallback),
            )
            _emit(prepared.document(), args.output)
            return EXIT_OK
        if cmd == "industry":
            scales = tuple(
                int(tok.strip()) for tok in str(args.scales).split(",") if tok.strip()
            )
            cfg = IndustryBenchmarkConfig(
                dataset_name=str(args.dataset),
                scales=scales,
                epochs_per_scale=int(args.epochs),
                hidden_dim=int(args.hidden_dim),
                allow_noncommercial=bool(args.allow_noncommercial),
                seed=int(args.seed),
            )
            ind_rep = run_industry_benchmark_suite(cfg, work_dir=args.output_dir)
            _emit(ind_rep.document(), args.output)
            return EXIT_OK

        rep = run_benchmark_suite_3d(
            args.workdir,
            profile=args.profile,
            foundation_dir=args.foundation_dir,
        )
        doc = {**rep.document(), "report_hash": rep.report_hash}
        _emit(doc, args.output)
        if args.markdown is not None:
            Path(args.markdown).write_text(rep.to_markdown(), encoding="utf-8")
        return EXIT_OK
    except PermissionError as exc:
        print(f"{_program(args)} bench {cmd}: {exc}", file=sys.stderr)
        return EXIT_REFUSED
    except Exception as exc:
        print(f"{_program(args)} bench {cmd}: {exc}", file=sys.stderr)
        return EXIT_ERROR


def _serve_api(args: argparse.Namespace) -> int:
    """Launch the production verified HTTP/JSON + Prometheus serving API (V4-1)."""
    from piginot.harness import HarnessBudget
    from piginot.serving.api_server import FormaMechApiApplication, FormaMechHttpServer

    try:
        app = FormaMechApiApplication(
            workspace_root=args.workspace,
            bundle_path=args.bundle,
            ledger_path=args.ledger,
            budget=HarnessBudget(
                max_fem_solves=int(args.max_fem_solves),
                max_dofs=int(args.max_dofs),
            ),
            default_snap_mode=str(getattr(args, "default_snap", "auto")),
        )
        srv = FormaMechHttpServer(app, host=str(args.host), port=int(args.port))
        print(
            json.dumps(
                {
                    "status": "listening",
                    "url": srv.base_url,
                    "workspace": str(app.workspace_root),
                    "ledger": str(app.ledger.path),
                },
                sort_keys=True,
            ),
            flush=True,
        )
        srv.serve_forever()
        return EXIT_OK
    except KeyboardInterrupt:
        return EXIT_OK
    except Exception as exc:
        print(f"{_program(args)} serve-api: {exc}", file=sys.stderr)
        return EXIT_ERROR


def _materials(args: argparse.Namespace) -> int:
    """Constitutive MaterialArtifact admission & hyperreduced FEMU discovery CLI."""
    cmd = str(args.materials_command)
    try:
        if cmd == "admit":
            import hashlib

            from piginot.contracts import canonical_json_bytes
            from piginot.materials import load_material_artifact
            from piginot.materials.admission import admit
            from piginot.materials.fem_admission import check_fem

            spec, ref = load_material_artifact(Path(args.artifact))
            rep = admit(
                spec,
                stretch_range=(float(args.stretch_min), float(args.stretch_max)),
                samples=int(args.samples),
                grid=int(args.grid),
                seed=0,
            )
            doc = rep.document()
            if bool(args.check8_mms):
                mms = check_fem(spec)
                doc["check8_mms"] = mms.document()
                doc["passed"] = bool(doc["passed"] and mms.passed)
            adm_sha = hashlib.sha256(canonical_json_bytes(doc)).hexdigest()
            out_doc = {
                "artifact": ref.to_manifest_document(),
                "model_name": spec.model,
                "passed": bool(doc["passed"]),
                "admission_sha256": adm_sha,
                "admission": doc,
            }
            _emit(out_doc, args.output)
            return EXIT_OK if out_doc["passed"] else EXIT_REFUSED

        if cmd == "discover-femu":
            from piginot.harness import FormaMechAgentHarness

            ws_root = Path(args.workspace).resolve()
            harness = FormaMechAgentHarness(ws_root)
            invoke_args: dict[str, Any] = {
                "synthetic_target_model": str(args.target),
                "adam_steps": int(args.adam_steps),
                "lbfgs_steps": int(args.lbfgs_steps),
                "run_admission_check": not bool(args.skip_admission),
            }
            if args.observations is not None:
                invoke_args["observations_path"] = str(args.observations)
            env = harness.invoke("validate.discover_neural_femu", invoke_args)
            doc = env.document()
            _emit(doc, args.output)
            return EXIT_OK if env.ok else EXIT_ERROR
        raise ValueError(f"unknown materials command: {cmd}")
    except Exception as exc:
        print(f"{_program(args)} materials {cmd}: {exc}", file=sys.stderr)
        return EXIT_ERROR


def _agent(args: argparse.Namespace) -> int:
    """AI-ready Universal Agent Harness CLI commands (V4-0)."""
    from piginot.harness import (
        FormaMechAgentHarness,
        HarnessBudget,
        build_default_registry,
        export_tool_schemas,
    )

    cmd = str(args.agent_command)
    try:
        if cmd == "capabilities":
            reg = build_default_registry()
            items = reg.list_capabilities(
                domain=args.domain,
                cost_class=args.cost_class,
                search=args.search,
            )
            _emit(
                {
                    "count": len(items),
                    "domains": reg.domains_summary(),
                    "capabilities": items,
                },
                args.output,
            )
            return EXIT_OK
        if cmd == "describe":
            reg = build_default_registry()
            _emit(reg.describe(str(args.capability)), args.output)
            return EXIT_OK
        if cmd == "export-tools":
            reg = build_default_registry()
            tools = export_tool_schemas(
                reg,
                provider=args.provider,
                mode=args.mode,
                domain=args.domain,
            )
            _emit(
                {
                    "provider": args.provider,
                    "mode": args.mode,
                    "count": len(tools),
                    "tools": tools,
                },
                args.output,
            )
            return EXIT_OK

        ws = Path(args.workspace)
        if cmd == "invoke":
            from piginot.mcp_server import redirect_native_stdout_to_stderr

            args_file = getattr(args, "args_file", None)
            if args_file is not None:
                raw_args = json.loads(Path(args_file).read_text(encoding="utf-8"))
            else:
                raw_args = json.loads(args.args_json) if args.args_json else {}
            if not isinstance(raw_args, Mapping):
                raise ValueError("capability arguments must be a JSON object")
            sfile = ws / ".formamech-agent" / "session.json"
            # Who runs the call, recorded on its ledger entry.
            client = {"kind": str(getattr(args, "client", "cli"))}
            if sfile.is_file():
                harness = FormaMechAgentHarness.resume(ws, client=client)
                if getattr(args, "extend_budget", False):
                    # Only on request: Workbench jobs pass --max-fem-solves on every
                    # call, and each must not grant the session more.
                    harness.grant_headroom(
                        HarnessBudget(
                            max_fem_solves=int(args.max_fem_solves),
                            max_dofs=int(args.max_dofs),
                        ),
                        reason="agent invoke --extend-budget --max-fem-solves "
                        f"{int(args.max_fem_solves)}",
                    )
            else:
                harness = FormaMechAgentHarness(
                    ws,
                    budget=HarnessBudget(
                        max_fem_solves=int(args.max_fem_solves),
                        max_dofs=int(args.max_dofs),
                    ),
                    client=client,
                )
            if args.max_call_seconds is not None:
                harness.limit_calls_to(args.max_call_seconds)
            with redirect_native_stdout_to_stderr():
                env = harness.invoke(
                    str(args.capability), raw_args, dry_run=bool(args.dry_run)
                )
            _emit(env.document(), args.output)
            if not env.ok:
                return EXIT_REFUSED
            # A solve that did not converge returned its last state, not a solution.
            return EXIT_OK if env.error_code is None else EXIT_SCIENTIFIC_REFUSED
        if cmd == "session-status":
            harness = FormaMechAgentHarness.resume(ws)
            ok, errs = harness.verify_ledger()
            _emit(
                {
                    "session_id": harness.session_id,
                    "snapshot": harness.snapshot().document(),
                    "budget": harness.budget_status(),
                    "ledger_verified": ok,
                    "ledger_errors": list(errs),
                    "ledger_chain_restarts": list(harness.ledger_restarts()),
                },
                args.output,
            )
            return EXIT_OK if ok else EXIT_REFUSED
        if cmd == "verify-ledger":
            sfile = ws / ".formamech-agent" / "session.json"
            if not sfile.is_file():
                raise FileNotFoundError(f"no saved harness session found at {sfile}")
            raw_session = json.loads(sfile.read_text(encoding="utf-8"))
            probe = FormaMechAgentHarness(
                ws,
                session_id=str(raw_session.get("session_id", "")),
                _persist_initial=False,
            )
            ok, errs = probe.verify_ledger()
            _emit(
                {
                    "session_id": probe.session_id,
                    "verified": ok,
                    "entry_count": len(probe.read_ledger()),
                    "errors": list(errs),
                    "chain_restarts": list(probe.ledger_restarts()),
                },
                args.output,
            )
            return EXIT_OK if ok else EXIT_REFUSED
        return EXIT_ERROR
    except Exception as exc:
        print(f"{_program(args)} agent {cmd}: {exc}", file=sys.stderr)
        return EXIT_ERROR


#: What ``check-revision --allow`` may name, and the decision each one lets pass.
_ALLOWABLE: dict[str, str] = {
    "review": "REVIEW",
    "solve": "SOLVE_AGAIN",
    "test": "TEST_NEEDED",
}


def _check_revision(args: argparse.Namespace) -> int:
    """Check a changed CAD version of a part; the exit code says whether it may pass."""
    from piginot.harness import FormaMechAgentHarness, HarnessBudget
    from piginot.mcp_server import redirect_native_stdout_to_stderr

    label = f"{_program(args)} check-revision"
    try:
        allowed = {w.strip() for w in str(args.allow).split(",") if w.strip()}
        unknown = sorted(allowed - set(_ALLOWABLE))
        if unknown:
            raise ValueError(
                f"--allow takes {', '.join(_ALLOWABLE)}, not {', '.join(unknown)}"
            )
        project = Path(args.project).resolve()
        step = Path(args.step).resolve()
        if not step.is_file():
            raise FileNotFoundError(f"3D CAD file not found: {args.step}")
        if not (project / args.part / "design_brief_3d.json").is_file():
            raise FileNotFoundError(
                f"no part with a design brief at {project / args.part}; --project "
                "names the project folder and --part the folder of the part in it"
            )
        if not step.is_relative_to(project):
            data = step.read_bytes()
            # One folder per content, so that no file of the project is overwritten.
            kept = project / "incoming" / hashlib.sha256(data).hexdigest()[:8]
            kept.mkdir(parents=True, exist_ok=True)
            (kept / step.name).write_bytes(data)
            step = kept / step.name
        budget = HarnessBudget(
            max_fem_solves=int(args.max_fem_solves), max_dofs=int(args.max_dofs)
        )
        harness = FormaMechAgentHarness.open_project(
            project, budget=budget, client={"kind": "cli"}
        )
        # The person running the command says what this run may spend.
        harness.grant_headroom(
            budget,
            reason=f"check-revision --max-fem-solves {int(args.max_fem_solves)}",
        )
        harness.limit_calls_to(float(args.max_call_seconds))
        arguments: dict[str, Any] = {
            "workspace_dir": str(args.part),
            "step_path": step.relative_to(project).as_posix(),
        }
        if args.corner_radius_mm is not None:
            arguments["corner_radius_mm"] = float(args.corner_radius_mm)
        if args.rebuild_quick_answers:
            arguments["rebuild_quick_answers"] = True
        if args.stl_unit is not None:
            arguments["stl_unit"] = str(args.stl_unit)
        with redirect_native_stdout_to_stderr():
            env = harness.invoke("certify.check_revision_3d", arguments)
        if not env.ok:
            print(f"{label}: {env.error_message}", file=sys.stderr)
            return EXIT_REFUSED
        result = dict(env.result or {})
        if args.json:
            _emit(result, None)
        else:
            print((project / result["markdown_path"]).read_text(encoding="utf-8"))
        print(f"report: {project / result['markdown_path']}", file=sys.stderr)
        open_rows = {r["decision"] for r in result["rows"]} - {"PASS", "NO_LIMIT"}
        refused = open_rows - {_ALLOWABLE[w] for w in allowed}
        if result["decision"] == "BLOCKED" or refused:
            return EXIT_SCIENTIFIC_REFUSED
        return EXIT_OK
    except Exception as exc:
        print(f"{label}: {exc}", file=sys.stderr)
        return EXIT_ERROR


def _ingest_cae(args: argparse.Namespace) -> int:
    """Ingest external VTU/XDMF/CalculiX/Abaqus/Nastran CAE files & run outlier screening."""
    from piginot.ingest import (
        read_abaqus_inp_and_fields,
        read_calculix_inp_frd,
        read_nastran_bdf_and_fields,
        read_vtu_or_xdmf,
        screen_cae_archive,
    )

    try:
        samples = []
        src = Path(args.source)
        fmt = str(args.format)
        if src.is_dir():
            files = sorted(src.glob("*.vtu")) + sorted(src.glob("*.xdmf"))
            for fp in files:
                samples.append(read_vtu_or_xdmf(fp))
        elif fmt == "calculix-frd":
            samples.append(read_calculix_inp_frd(src, args.fields))
        elif fmt == "abaqus-inp":
            samples.append(read_abaqus_inp_and_fields(src, args.fields))
        elif fmt == "nastran-bdf":
            samples.append(read_nastran_bdf_and_fields(src, args.fields))
        else:
            samples.append(read_vtu_or_xdmf(src))
        report = screen_cae_archive(
            samples,
            zscore_threshold=float(args.zscore_threshold),
            output_dir=args.output,
        )
        _emit({**report.document(), "report_hash": report.report_hash}, None)
        return EXIT_OK if report.accepted_count > 0 else EXIT_REFUSED
    except (OSError, ValueError, KeyError, TypeError) as exc:
        print(f"{_program(args)} ingest: {exc}", file=sys.stderr)
        return EXIT_ERROR


def _validate_experiment(args: argparse.Namespace) -> int:
    """Calibrate constitutive parameters & run ASME V&V 10 coupon holdout validation."""
    from piginot.validation import (
        CouponRole,
        ExperimentalCouponDataset,
        ExperimentalTestMode,
        InverseCalibrationConfig,
        calibrate_material_from_experiments,
    )

    try:
        raw = json.loads(Path(args.coupons).read_text(encoding="utf-8"))
        coupons = [
            ExperimentalCouponDataset(
                specimen_id=str(item["specimen_id"]),
                role=CouponRole(str(item["role"])),
                test_mode=ExperimentalTestMode(str(item["test_mode"])),
                stretches_or_strains=tuple(
                    float(v) for v in item["stretches_or_strains"]
                ),
                measured_stress_mpa=tuple(
                    float(v) for v in item["measured_stress_mpa"]
                ),
                measurement_std_mpa=float(item["measurement_std_mpa"]),
            )
            for item in raw["coupons"]
        ]
        cfg = InverseCalibrationConfig(
            model_family=args.model_family,
            u_num_mpa=float(args.u_num_mpa),
        )
        dossier = calibrate_material_from_experiments(coupons, config=cfg)
        doc = {**dossier.document(), "dossier_hash": dossier.dossier_hash}
        if args.output is not None:
            Path(args.output).parent.mkdir(parents=True, exist_ok=True)
            Path(args.output).write_bytes(canonical_json_bytes(doc) + b"\n")
        _emit(doc, None)
        return EXIT_OK if dossier.passed else EXIT_SCIENTIFIC_REFUSED
    except (OSError, json.JSONDecodeError, KeyError, ValueError, TypeError) as exc:
        print(f"{_program(args)} validate: {exc}", file=sys.stderr)
        return EXIT_ERROR


def _fleet(args: argparse.Namespace) -> int:
    """Dispatch or generate distributed 3D FEM fleet worker batches (V4-5)."""
    from piginot.training.fleet import (
        FleetTaskSpec,
        KubernetesJobFleet,
        LocalMultiprocessFleet,
        SlurmScriptFleet,
        WorkerBackend,
    )

    cmd = str(args.fleet_command)
    try:
        raw = (
            json.loads(args.tasks_json)
            if getattr(args, "tasks_json", None)
            else [{"lx_mm": 18.0}, {"lx_mm": 22.0}]
        )
        tasks = [
            FleetTaskSpec(task_id=f"task-{i:03d}", payload=dict(item))
            for i, item in enumerate(raw)
        ]
        backend: WorkerBackend
        if cmd == "generate-slurm":
            backend = SlurmScriptFleet(partition=str(args.partition))
        elif cmd == "generate-k8s":
            backend = KubernetesJobFleet(image=str(args.image))
        else:
            backend = LocalMultiprocessFleet(
                max_workers=int(args.max_workers),
                use_threads=bool(args.use_threads),
            )
        rep = backend.submit_batch(str(args.job_id), tasks, workdir=args.workdir)
        _emit(rep.document(), args.output)
        return EXIT_OK if rep.failed_count == 0 else EXIT_REFUSED
    except (OSError, json.JSONDecodeError, ValueError, TypeError) as exc:
        print(f"{_program(args)} fleet {cmd}: {exc}", file=sys.stderr)
        return EXIT_ERROR


def _continual(args: argparse.Namespace) -> int:
    """Inspect or execute Continual Qualification Loop & SignedAuditLedger (V4-5)."""
    from piginot.contracts.canonical import strict_json_loads
    from piginot.contracts.state_machine import InvalidTransitionError
    from piginot.serving.audit_ledger import SignedAuditLedger
    from piginot.store.dataset_3d import ShardedMeshDataset3D
    from piginot.training.continual_clpm import (
        ContinualQualificationConfig,
        run_continual_cycle_from_spec,
    )

    cmd = args.continual_command
    try:
        if cmd == "status":
            ledger = SignedAuditLedger(args.ledger)
            chain_valid, chain_errors = ledger.verify_chain()
            ds = ShardedMeshDataset3D(args.dataset)
            doc: dict[str, Any] = {
                "ledger_valid": chain_valid,
                "ledger_errors": list(chain_errors),
                "ledger_entry_count": len(ledger.read_entries()),
                "fallback_count": len(ledger.query_fallbacks()),
                "dataset": ds.summary(),
            }
            _emit(doc, args.output)
            return EXIT_OK if chain_valid else EXIT_REFUSED

        if cmd == "query-fallbacks":
            ledger = SignedAuditLedger(args.ledger)
            chain_valid, chain_errors = ledger.verify_chain()
            if not chain_valid:
                _emit(
                    {
                        "ledger_valid": False,
                        "ledger_errors": list(chain_errors),
                        "fallback_count": 0,
                        "fallbacks": [],
                    },
                    args.output,
                )
                return EXIT_REFUSED
            fallbacks = ledger.query_fallbacks()
            limit = int(args.limit)
            _emit(
                {
                    "ledger_valid": True,
                    "ledger_errors": [],
                    "fallback_count": len(fallbacks),
                    "fallbacks": [dict(e) for e in fallbacks[-limit:]],
                },
                args.output,
            )
            return EXIT_OK

        # cmd == "run-cycle"
        eval_raw = strict_json_loads(
            Path(args.shadow_evaluation).read_text(encoding="utf-8")
        )
        if not isinstance(eval_raw, Mapping):
            raise ValueError("shadow-evaluation JSON must be an object")
        cfg = ContinualQualificationConfig(
            min_fallbacks_to_trigger=int(args.min_fallbacks),
            max_holdout_regression_tol=float(args.max_holdout_regression_tol),
            max_allowed_holdout_error=float(args.max_allowed_holdout_error),
            require_fallback_improvement=not bool(args.allow_no_fallback_improvement),
            replay_max_records=int(args.replay_max_records),
            require_hitl_signoff=bool(args.require_hitl_signoff),
        )
        res = run_continual_cycle_from_spec(
            cycle_id=str(args.cycle_id),
            active_checkpoint_dir=args.active_checkpoint,
            ledger_path=args.ledger,
            dataset_dir=args.dataset,
            workdir=args.workdir,
            shadow_evaluation=eval_raw,
            fallback_dataset_dir=args.fallback_dataset,
            solved_fallbacks_path=args.solved_fallbacks,
            shadow_candidate_dir=args.shadow_candidate,
            hitl_signoff_path=args.hitl_signoff,
            config=cfg,
        )
        out_doc = res.document()
        out_doc["state_history"] = [s.state.value for s in res.state_history]
        _emit(out_doc, args.output)
        return EXIT_OK if res.promoted else EXIT_SCIENTIFIC_REFUSED
    except (InvalidTransitionError, KeyError, TypeError, ValueError) as exc:
        print(f"{_program(args)} continual {cmd}: {exc}", file=sys.stderr)
        return EXIT_REFUSED
    except OSError as exc:
        print(f"{_program(args)} continual {cmd}: {exc}", file=sys.stderr)
        return EXIT_ERROR


def _campaign(command: str, args: argparse.Namespace) -> int:
    try:
        table = resolve_campaign(args.campaign, args.campaign_path)
        handler = table.get(command)
        if handler is None:
            raise PluginError(f"campaign {args.campaign!r} has no {command!r} command")
    except PluginError as exc:
        print(f"{_program(args)}: {exc}", file=sys.stderr)
        return EXIT_ERROR
    rest = list(args.arguments)
    if rest[:1] == ["--"]:
        rest = rest[1:]
    return int(handler(rest))


def _campaign_parser(
    subparsers: argparse._SubParsersAction[argparse.ArgumentParser],
    name: str,
    command: str,
) -> argparse.ArgumentParser:
    parser = subparsers.add_parser(name, help=f"campaign command: {command}")
    parser.add_argument("--campaign", required=True)
    parser.add_argument("--campaign-path", type=Path, default=None)
    parser.add_argument("arguments", nargs=argparse.REMAINDER)
    parser.set_defaults(campaign_command=command)
    return parser


def build_parser(*, prog: str = "piginot") -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog=prog)
    parser.set_defaults(program=prog)
    parser.add_argument(
        "--version", action="version", version=f"%(prog)s {__version__}"
    )
    subparsers = parser.add_subparsers(dest="command")

    compile_parser = subparsers.add_parser(
        "compile", help="plan and execute a declared campaign"
    )
    compile_parser.add_argument("--spec", required=True, type=Path)
    compile_parser.add_argument("--config", required=True, type=Path)
    compile_parser.add_argument("--output", required=True, type=Path)
    action = compile_parser.add_mutually_exclusive_group()
    action.add_argument("--plan-only", action="store_true")
    action.add_argument("--resume", action="store_true")
    compile_parser.add_argument(
        "--qualify-policy",
        type=Path,
        default=None,
        help="optional QualificationPolicy JSON to run automatically after export",
    )
    compile_parser.add_argument("--qualify-dev-samples", type=int, default=9)
    compile_parser.add_argument("--qualify-holdout-samples", type=int, default=0)
    compile_parser.add_argument("--qualify-backend", type=str, default="scikit-fem")
    compile_parser.add_argument("--qualify-seed", type=int, default=0)
    compile_parser.set_defaults(handler=_compile)

    cad = subparsers.add_parser("cad", help="import and inspect a fixed CAD geometry")
    cad_commands = cad.add_subparsers(dest="cad_command", required=True)
    cad_import = cad_commands.add_parser("import", help="mesh a STEP or DXF profile")
    cad_import.add_argument("source", type=Path)
    cad_import.add_argument("--unit", choices=("mm", "cm", "m"), required=True)
    sizing = cad_import.add_mutually_exclusive_group(required=True)
    sizing.add_argument("--mesh-size-mm", type=float)
    sizing.add_argument(
        "--mesh-policy", type=Path, help="explicit local sizing and curve-accuracy JSON"
    )
    cad_import.add_argument("--output", type=Path, required=True)
    cad_import.add_argument(
        "--hierarchy",
        action="store_true",
        help="also emit a verified M0/M1/M2 MeshHierarchy sidecar (hierarchy.json)",
    )
    cad_import.set_defaults(handler=_cad)
    cad_inspect = cad_commands.add_parser(
        "inspect", help="inspect verified geometry data"
    )
    cad_inspect.add_argument("project", type=Path)
    cad_inspect.set_defaults(handler=_cad)
    cad_prepare = cad_commands.add_parser(
        "prepare", help="prepare a fixed-CAD training campaign"
    )
    cad_prepare.add_argument("--project", type=Path, required=True)
    cad_prepare.add_argument("--settings", type=Path, required=True)
    cad_prepare.add_argument("--output", type=Path, required=True)
    cad_prepare.add_argument("--execution-profile", action="store_true")
    cad_prepare.set_defaults(handler=_cad)
    cad_hier = cad_commands.add_parser(
        "hierarchy", help="build a verified M0/M1/M2 MeshHierarchy for a CAD project"
    )
    cad_hier.add_argument("project", type=Path)
    cad_hier.add_argument("--output", type=Path, default=None)
    cad_hier.add_argument("--geometry-tolerance-mm", type=float, default=None)
    cad_hier.set_defaults(handler=_cad)
    cad_conv = cad_commands.add_parser(
        "convergence",
        help="remesh a STEP or DXF source at multiple sizes and check geometry convergence",
    )
    cad_conv.add_argument("source", type=Path)
    cad_conv.add_argument("--unit", choices=("mm", "cm", "m"), required=True)
    cad_conv.add_argument("--mesh-sizes", nargs="+", type=float, required=True)
    cad_conv.add_argument("--max-area-change", type=float, default=0.01)
    cad_conv.add_argument("--max-perimeter-change", type=float, default=0.01)
    cad_conv.add_argument("--max-chord-error-mm", type=float, default=0.05)
    cad_conv.add_argument("--output", type=Path, default=None)
    cad_conv.set_defaults(handler=_cad)
    cad_adapt = cad_commands.add_parser(
        "adapt",
        help="adapt a pretrained BoundaryEnergyOperator to a CAD project via low-rank deltas",
    )
    cad_adapt.add_argument("--project", type=Path, required=True)
    cad_adapt.add_argument("--checkpoint", type=Path, required=True)
    cad_adapt.add_argument("--config", type=Path, required=True)
    cad_adapt.add_argument("--output", type=Path, required=True)
    cad_adapt.add_argument("--ood-detector", type=Path, default=None)
    cad_adapt.set_defaults(handler=_cad)

    cad_param = cad_commands.add_parser(
        "parametric",
        help="parametric CAD family init, DOE sampling, training, serving, and qualification (M4)",
    )
    param_commands = cad_param.add_subparsers(dest="parametric_command", required=True)
    p_init = param_commands.add_parser(
        "init", help="initialize a hash-bound parametric CAD project"
    )
    p_init.add_argument("--spec", type=Path, default=None)
    p_init.add_argument(
        "--template",
        choices=("notched-mounting-bracket", "holed-plate"),
        default="notched-mounting-bracket",
    )
    p_init.add_argument("--mesh-size-mm", type=float, default=2.5)
    p_init.add_argument("--no-verify-nominal", action="store_true")
    p_init.add_argument("--output", type=Path, required=True)
    p_init.set_defaults(handler=_cad)

    p_sample = param_commands.add_parser(
        "sample", help="sample topology-verified DOE variants across the parameter box"
    )
    p_sample.add_argument("project", type=Path)
    p_sample.add_argument("--count", type=int, default=16)
    p_sample.add_argument("--seed-offset", type=int, default=1)
    p_sample.add_argument("--write-steps", action="store_true")
    p_sample.add_argument("--output", type=Path, required=True)
    p_sample.set_defaults(handler=_cad)

    p_train = param_commands.add_parser(
        "train",
        help="train a geometry-aware BoundaryEnergyOperator + GeometryOODDetector bundle",
    )
    p_train.add_argument("project", type=Path)
    p_train.add_argument("--physics", type=Path, default=None)
    p_train.add_argument("--count", type=int, default=12)
    p_train.add_argument("--seed-offset", type=int, default=1)
    p_train.add_argument("--epochs", type=int, default=60)
    p_train.add_argument("--learning-rate", type=float, default=3.0e-3)
    p_train.add_argument("--points-per-cell", type=int, default=2)
    p_train.add_argument("--seed", type=int, default=0)
    p_train.add_argument("--supervise", action="store_true")
    p_train.add_argument("--output", type=Path, required=True)
    p_train.set_defaults(handler=_cad)

    p_pred = param_commands.add_parser(
        "predict", help="predict and OOD-gate one parametric CAD variant"
    )
    p_pred.add_argument("bundle", type=Path)
    p_pred.add_argument("--cad-params", type=Path, required=True)
    p_pred.add_argument(
        "--mode", choices=("fast", "certified", "exact"), default="certified"
    )
    p_pred.add_argument("--output", type=Path, default=None)
    p_pred.set_defaults(handler=_cad)

    p_qual = param_commands.add_parser(
        "qualify",
        help="qualify a parametric CAD bundle on held-out unseen geometries and OOD probes",
    )
    p_qual.add_argument("bundle", type=Path)
    p_qual.add_argument("--count", type=int, default=10)
    p_qual.add_argument("--seed-offset", type=int, default=101)
    p_qual.add_argument("--max-disp-error", type=float, default=0.25)
    p_qual.add_argument("--max-reaction-error", type=float, default=0.25)
    p_qual.add_argument("--output", type=Path, default=None)
    p_qual.set_defaults(handler=_cad)

    cad_imp3d = cad_commands.add_parser(
        "import-3d",
        help="import a 3D part from a STEP or STL file into a TET10/TET4 CanonicalMesh3D project (M5)",
    )
    cad_imp3d.add_argument("source", type=Path)
    cad_imp3d.add_argument(
        "--unit",
        choices=("mm", "cm", "m"),
        default="mm",
        help="unit of an STL file, which does not say it",
    )
    cad_imp3d.add_argument("--mesh-size-mm", type=float, default=3.0)
    cad_imp3d.add_argument("--element", choices=("tet10", "tet4"), default="tet10")
    cad_imp3d.add_argument("--poisson-ratio", type=float, default=None)
    cad_imp3d.add_argument("--output", type=Path, required=True)
    cad_imp3d.set_defaults(handler=_cad)

    cad_insp3d = cad_commands.add_parser(
        "inspect-3d",
        help="verify integrity and inspect a prepared 3D CAD geometry project (M5)",
    )
    cad_insp3d.add_argument("project", type=Path)
    cad_insp3d.set_defaults(handler=_cad)

    cad_samp3d = cad_commands.add_parser(
        "sample-3d",
        help="generate a built-in OpenCASCADE 3D STEP solid (box, l-bracket, mounting-lug)",
    )
    cad_samp3d.add_argument(
        "--template",
        choices=("box", "l-bracket", "mounting-lug"),
        default="mounting-lug",
    )
    cad_samp3d.add_argument("--output", type=Path, required=True)
    cad_samp3d.set_defaults(handler=_cad)

    cad_p3d = cad_commands.add_parser(
        "parametric-3d",
        help="3D parametric CAD DOE sampling, GALE training, serving, and qualification (V3-2)",
    )
    p3d_cmds = cad_p3d.add_subparsers(dest="parametric_3d_command", required=True)
    p3d_sample = p3d_cmds.add_parser(
        "sample", help="sample topology-verified 3D CAD DOE"
    )
    p3d_sample.add_argument(
        "--template",
        choices=("holed-block", "l-bracket", "mounting-lug"),
        default="holed-block",
    )
    p3d_sample.add_argument("--mesh-size-mm", type=float, default=6.0)
    p3d_sample.add_argument("--count", type=int, default=4)
    p3d_sample.add_argument("--seed-offset", type=int, default=1)
    p3d_sample.add_argument("--output", type=Path, required=True)
    p3d_sample.set_defaults(handler=_cad)

    p3d_train = p3d_cmds.add_parser(
        "train", help="train a multi-CAD 3D GALE surrogate bundle"
    )
    p3d_train.add_argument(
        "--template",
        choices=("holed-block", "l-bracket", "mounting-lug"),
        default="holed-block",
    )
    p3d_train.add_argument("--mesh-size-mm", type=float, default=6.0)
    p3d_train.add_argument("--count", type=int, default=4)
    p3d_train.add_argument("--epochs", type=int, default=30)
    p3d_train.add_argument("--supervise", action="store_true")
    p3d_train.add_argument(
        "--material-artifact",
        type=Path,
        default=None,
        help="optional neural PANN .safetensors or material-artifact.json to train on and embed",
    )
    p3d_train.add_argument("--output", type=Path, required=True)
    p3d_train.set_defaults(handler=_cad)

    p3d_pred = p3d_cmds.add_parser(
        "predict", help="predict & OOD-gate one 3D CAD variant"
    )
    p3d_pred.add_argument("bundle", type=Path)
    p3d_pred.add_argument("--cad-params", type=Path, required=True)
    p3d_pred.add_argument(
        "--mode", choices=("fast", "certified", "exact"), default="fast"
    )
    p3d_pred.add_argument(
        "--snap",
        choices=("auto", "on", "off"),
        default="auto",
        help="SNAP safeguarded neural preconditioning policy for exact/escalated 3D FEM",
    )
    p3d_pred.add_argument(
        "--reference-solver",
        choices=_reference_solver_choices(),
        default=None,
        help="solver for the exact verification solve (exact mode); default: the built-in FEM. "
        "`formamech doctor` shows which are installed",
    )
    p3d_pred.add_argument(
        "--error-tolerance",
        type=float,
        default=None,
        help="certified mode: the relative error a checked answer may carry before it "
        "falls back to exact FEM; default: the bundle's red-team tolerance, else 0.25",
    )
    p3d_pred.add_argument(
        "--no-escalate",
        action="store_true",
        help="certified mode: serve the surrogate answer even when its checks ask for FEM",
    )
    p3d_pred.add_argument("--output", type=Path, default=None)
    p3d_pred.set_defaults(handler=_cad)

    p3d_qual = p3d_cmds.add_parser(
        "qualify", help="qualify a 3D parametric bundle on holdouts + OOD"
    )
    p3d_qual.add_argument("bundle", type=Path)
    p3d_qual.add_argument("--count", type=int, default=3)
    p3d_qual.add_argument(
        "--max-disp-error",
        type=float,
        default=0.25,
        help="limit on the mean relative L2 error of the displacement field "
        "(default 0.25, the same as the harness and the Workbench)",
    )
    p3d_qual.add_argument(
        "--max-peak-stress-error",
        type=float,
        default=None,
        help="also gate the worst relative error of the Gauss-point peak von Mises "
        "stress over the held-out designs; default: measured and reported, not gated",
    )
    p3d_qual.add_argument(
        "--reference-solver",
        choices=_reference_solver_choices(),
        default=None,
        help="solver the surrogate is compared with, and the claim is stated against; "
        "default: the built-in FEM. `formamech doctor` shows which are installed",
    )
    p3d_qual.add_argument("--output", type=Path, default=None)
    p3d_qual.set_defaults(handler=_cad)

    p3d_disc = p3d_cmds.add_parser(
        "discretization",
        help=(
            "check a 3D parametric bundle across mesh sizes: surrogate vs exact FEM on "
            "independent remeshes (agreement across the tested sizes, not an error bound)"
        ),
    )
    p3d_disc.add_argument("bundle", type=Path)
    p3d_disc.add_argument(
        "--count", type=int, default=2, help="designs to remesh (1-8)"
    )
    p3d_disc.add_argument(
        "--mesh-scales",
        type=float,
        nargs="+",
        default=[0.7, 1.0, 1.5],
        help="mesh sizes as multiples of the bundle's own (2-5 values, at least one below 1)",
    )
    p3d_disc.add_argument("--max-surrogate-error", type=float, default=0.25)
    p3d_disc.add_argument("--max-surrogate-spread", type=float, default=0.05)
    p3d_disc.add_argument("--max-reference-drift", type=float, default=0.05)
    p3d_disc.add_argument(
        "--reference-solver",
        choices=_reference_solver_choices(),
        default=None,
        help="solver for the reference solves on every mesh; default: the built-in FEM. "
        "`formamech doctor` shows which are installed",
    )
    p3d_disc.add_argument("--output", type=Path, default=None)
    p3d_disc.set_defaults(handler=_cad)

    p3d_red = p3d_cmds.add_parser(
        "red-team",
        help=(
            "try to break a 3D parametric bundle: search its envelope for designs where "
            "it disagrees with exact FEM, fence each counterexample (finding none raises "
            "no claim)"
        ),
    )
    p3d_red.add_argument("bundle", type=Path)
    p3d_red.add_argument(
        "--fem-budget",
        type=int,
        default=12,
        help="most exact FEM solves to spend (1-64)",
    )
    p3d_red.add_argument(
        "--screen-count",
        type=int,
        default=64,
        help="designs screened with the surrogate alone, no FEM (8-1024)",
    )
    p3d_red.add_argument("--seed", type=int, default=0)
    p3d_red.add_argument("--max-field-error", type=float, default=0.25)
    p3d_red.add_argument("--max-peak-stress-error", type=float, default=0.25)
    p3d_red.add_argument("--max-displacement-error", type=float, default=0.25)
    p3d_red.add_argument(
        "--fence-half-width",
        type=float,
        default=0.1,
        help="half-width of the fence around a counterexample, as a fraction of each range",
    )
    p3d_red.add_argument(
        "--propose",
        type=Path,
        default=None,
        help="JSON file with a list of designs (parameter name to value) to check first",
    )
    p3d_red.add_argument(
        "--reference-solver",
        choices=_reference_solver_choices(),
        default=None,
        help="solver the surrogate is compared with; default: the built-in FEM. "
        "`formamech doctor` shows which are installed",
    )
    p3d_red.add_argument("--output", type=Path, default=None)
    p3d_red.set_defaults(handler=_cad)

    active = subparsers.add_parser(
        "active", help="certificate-driven TRAIN-only active FEM acquisition (P3)"
    )
    active_commands = active.add_subparsers(dest="active_command", required=True)
    active_sel = active_commands.add_parser(
        "select", help="deterministically rank and select the next TRAIN FEM batch"
    )
    active_sel.add_argument("--plan", type=Path, required=True)
    active_sel.add_argument("--pool", type=Path, required=True)
    active_sel.add_argument("--acquired", type=Path, default=None)
    active_sel.add_argument("--round", type=int, default=0)
    active_sel.add_argument("--output", type=Path, default=None)
    active_sel.set_defaults(handler=_active_select)

    optimize = subparsers.add_parser(
        "optimize",
        help="FEM-guarded differentiable design optimization on a verified bundle (P5)",
    )
    optimize.add_argument("bundle", type=Path)
    optimize.add_argument("--problem", type=Path, required=True)
    optimize.add_argument("--recipe", type=Path, default=None)
    optimize.add_argument("--output", type=Path, default=None)
    optimize.add_argument("--refuse-unsupported", action="store_true")
    optimize.set_defaults(handler=_optimize)

    stateful = subparsers.add_parser(
        "stateful", help="stateful nonlinear mechanics rollout and checkpointing (P6)"
    )
    stateful_commands = stateful.add_subparsers(dest="stateful_command", required=True)
    st_roll = stateful_commands.add_parser(
        "rollout", help="run a guarded finite-strain viscoelastic trajectory rollout"
    )
    st_roll.add_argument("--artifact", type=Path, required=True)
    st_roll.add_argument("--load-path", type=Path, required=True)
    st_roll.add_argument("--resume", type=Path, default=None)
    st_roll.add_argument("--checkpoint-out", type=Path, default=None)
    st_roll.add_argument("--residual-tolerance", type=float, default=5.0)
    st_roll.add_argument("--output", type=Path, default=None)
    st_roll.set_defaults(handler=_stateful_rollout)
    st_tan = stateful_commands.add_parser(
        "verify-tangent",
        help="verify J2 elastoplastic consistent tangent against central finite differences",
    )
    st_tan.add_argument("--material", type=Path, required=True)
    st_tan.add_argument(
        "--mode",
        choices=("3d", "plane-strain", "plane-stress"),
        default="plane-stress",
    )
    st_tan.add_argument("--rel-tol", type=float, default=1.0e-5)
    st_tan.add_argument("--output", type=Path, default=None)
    st_tan.set_defaults(handler=_stateful_verify_tangent)

    store = subparsers.add_parser("store")
    store_commands = store.add_subparsers(dest="store_command", required=True)
    prune = store_commands.add_parser("prune")
    prune.add_argument("--root", required=True, type=Path)
    prune.add_argument("--dry-run", action="store_true")
    prune.set_defaults(handler=_store_prune)

    predict = subparsers.add_parser("predict", help="serve one request from a bundle")
    predict.add_argument("bundle", type=Path)
    predict.add_argument("--request", default=None, type=Path)
    predict.add_argument(
        "--cad-params",
        default=None,
        type=Path,
        help="parametric CAD parameter JSON when serving a formamech.parametric-bundle-v1",
    )
    predict.add_argument("--output", type=Path, default=None)
    predict.add_argument(
        "--no-confidence",
        action="store_true",
        help="fast: leave out the S14 pointwise stress bound "
        "(certified and exact leave it out by default)",
    )
    predict.add_argument(
        "--mode",
        choices=("fast", "certified", "exact"),
        default="fast",
        help="fast: the bundle alone; certified: plus the physics certificate "
        "against the bundle's FEM problem; exact: the converged FEM solution "
        f"started from the prediction (certified and exact need {prog}[verify])",
    )
    predict.add_argument(
        "--corrected",
        action="store_true",
        help="certified or exact: add the one-step corrected displacement "
        "at the FEM nodes",
    )
    predict.add_argument(
        "--escalate",
        action="store_true",
        help="certified: solve exactly when the certificate is not OK "
        "or exceeds --tolerance",
    )
    predict.add_argument(
        "--tolerance",
        type=float,
        default=None,
        help="certified with --escalate: the largest accepted relative L2 change "
        "of the first Piola stress along the certificate's Newton step "
        "(0.01 = 1%%); a larger change is solved exactly",
    )
    predict.add_argument(
        "--recipe",
        type=Path,
        default=None,
        help="FEM recipe (default: beside the bundle)",
    )
    predict.add_argument(
        "--bounds",
        action="store_true",
        help="attach the calibrated 90%% upper bounds of the bundle's "
        "calibration sidecar (fast: S14 budget total; certified and exact: "
        "FEM reference terms)",
    )
    predict.add_argument(
        "--calibration",
        type=Path,
        default=None,
        help="calibration sidecar to use with --bounds (default: "
        "<bundles>/calibration/<bundle>.json; bounds not confirmed on H1, listed "
        "in <bundles>/h1-results/<bundle>.json, are then withheld)",
    )
    predict.add_argument(
        "--trust-report",
        action="store_true",
        help="attach a versioned CADTrustReport separating geometry, "
        "discretization, surrogate (with live DWR adjoints in certified/exact "
        "mode) and statistical status",
    )
    predict.add_argument(
        "--trust-sidecar",
        type=Path,
        default=None,
        help="optional geometry/discretization convergence sidecar JSON for --trust-report",
    )
    predict.add_argument(
        "--backend",
        type=str,
        default=None,
        help="FEM solver backend name registered under formamech.fem.backends "
        "(default: scikit-fem)",
    )
    predict.add_argument(
        "--tier0",
        action="store_true",
        help="evaluate Tier 0 zero-FEM physics admissibility checks on served fields",
    )
    predict.add_argument(
        "--spectral-repair",
        action="store_true",
        help="exact/escalated: run bounded discrete spectral repair before warm Newton "
        "when initial predictions are inadmissible or indefinite",
    )
    predict.add_argument(
        "--snap",
        choices=("auto", "on", "off"),
        default="auto",
        help="exact/escalated: SNAP safeguarded neural preconditioning policy",
    )
    predict.add_argument(
        "--cad-calibration",
        type=Path,
        default=None,
        help="path to a per-CAD split-conformal calibration sidecar JSON",
    )
    predict.add_argument(
        "--tta-steps",
        type=int,
        default=0,
        help="certified: optional zero-shot test-time physics LoRA steps (1..200) "
        "before escalating to Tier 2 FEM",
    )
    predict.add_argument(
        "--receipt",
        action="store_true",
        help="emit a canonical RFC 8785 Trust Receipt (formamech.trust-receipt-v1)",
    )
    predict.add_argument(
        "--require-qualified",
        action="store_true",
        help="fail closed unless the bundle passes the qualification deployment gate",
    )
    predict.add_argument(
        "--qualification-manifest",
        type=Path,
        default=None,
        help="path to qualification-manifest.json used with --require-qualified",
    )
    predict.add_argument(
        "--min-claim",
        choices=("DEVELOPMENT_VERIFIED", "HOLDOUT_VERIFIED"),
        default="DEVELOPMENT_VERIFIED",
        help="minimum ClaimLevel enforced by --require-qualified",
    )
    predict.add_argument(
        "--signature",
        type=Path,
        default=None,
        help="adjacent OpenSSF Sigstore/DSSE signature sidecar verified before loading weights",
    )
    predict.add_argument(
        "--identity",
        type=str,
        default=None,
        help="pinned signer OIDC identity checked alongside --signature",
    )
    predict.add_argument(
        "--identity-provider",
        type=str,
        default=None,
        help="pinned OIDC identity provider URL checked alongside --signature",
    )
    predict.add_argument(
        "--public-key",
        type=Path,
        default=None,
        help="offline verification key checked alongside --signature",
    )
    predict.add_argument(
        "--certify-hypercircle",
        action="store_true",
        help="evaluate Tier 1.25 deterministic Prager-Synge ball-arithmetic PDE error bounds",
    )
    predict.set_defaults(handler=_predict)

    qualify = subparsers.add_parser(
        "qualify",
        help="continuous numerical model qualification, verification gates, and diffs",
    )
    qualify_commands = qualify.add_subparsers(dest="qualify_command", required=True)
    qual_run = qualify_commands.add_parser(
        "run", help="qualify a bundle against a declarative QualificationPolicy"
    )
    qual_run.add_argument("bundle", type=Path)
    qual_run.add_argument("--policy", type=Path, default=None)
    qual_run.add_argument(
        "--preset",
        choices=("dev", "holdout"),
        default="dev",
        help="built-in policy preset when --policy is omitted",
    )
    qual_run.add_argument("--dev-cases", type=Path, default=None)
    qual_run.add_argument("--holdout-cases", type=Path, default=None)
    qual_run.add_argument("--train-cases", type=Path, default=None)
    qual_run.add_argument("--sample-dev", type=int, default=9)
    qual_run.add_argument("--sample-holdout", type=int, default=0)
    qual_run.add_argument("--seed", type=int, default=0)
    qual_run.add_argument("--recipe", type=Path, default=None)
    qual_run.add_argument("--backend", type=str, default="scikit-fem")
    qual_run.add_argument(
        "--snap",
        choices=("auto", "on", "off"),
        default="auto",
        help="SNAP safeguarded neural preconditioning policy during warm-start FEM solves",
    )
    qual_run.add_argument("--output", type=Path, required=True)
    qual_run.add_argument(
        "--emit-qualified-bundle",
        type=Path,
        default=None,
        help="optional destination for a newly promoted bundle copy when QUALIFIED",
    )
    qual_run.set_defaults(handler=_qualify)

    qual_verify = qualify_commands.add_parser(
        "verify", help="enforce the deployment gate for a bundle and manifest"
    )
    qual_verify.add_argument("bundle", type=Path)
    qual_verify.add_argument("--manifest", type=Path, default=None)
    qual_verify.add_argument("--policy", type=Path, default=None)
    qual_verify.add_argument(
        "--min-claim",
        choices=("DEVELOPMENT_VERIFIED", "HOLDOUT_VERIFIED"),
        default="DEVELOPMENT_VERIFIED",
    )
    qual_verify.add_argument("--output", type=Path, default=None)
    qual_verify.set_defaults(handler=_qualify)

    qual_diff = qualify_commands.add_parser(
        "diff", help="compare two qualification manifests for CI regression detection"
    )
    qual_diff.add_argument("old_manifest", type=Path)
    qual_diff.add_argument("new_manifest", type=Path)
    qual_diff.add_argument("--regression-tol", type=float, default=0.05)
    qual_diff.add_argument("--output", type=Path, default=None)
    qual_diff.set_defaults(handler=_qualify)

    qual_ext = qualify_commands.add_parser(
        "external",
        help="qualify any external surrogate via PI-CP and emit a 6-layer ASME V&V 10 / VVUQ-70 dossier",
    )
    qual_ext.add_argument("input", type=Path)
    qual_ext.add_argument("--output", type=Path, default=None)
    qual_ext.set_defaults(handler=_qualify)

    qual_vext = qualify_commands.add_parser(
        "verify-external",
        help="verify RFC 8785 SHA-256 integrity of a persisted external qualification dossier",
    )
    qual_vext.add_argument("dossier", type=Path)
    qual_vext.add_argument("--output", type=Path, default=None)
    qual_vext.set_defaults(handler=_qualify)

    calibrate = subparsers.add_parser(
        "calibrate",
        help="build a per-CAD split-conformal & functional-band calibration sidecar",
    )
    calibrate.add_argument("bundle", type=Path)
    calibrate.add_argument("--scores", type=Path, required=True)
    calibrate.add_argument("--alpha", type=float, default=0.05)
    calibrate.add_argument("--output", type=Path, required=True)
    calibrate.set_defaults(handler=_calibrate)

    ui = subparsers.add_parser(
        "ui",
        help=(
            "open the Workbench (needs [workbench] extra); --legacy runs the classic "
            "Streamlit interface (needs [ui] extra)"
        ),
    )
    ui.add_argument(
        "--legacy",
        action="store_true",
        help="run the classic Streamlit interface, which still holds the 2D study flow",
    )
    ui.add_argument(
        "--bundle", type=Path, default=None, help="bundle to open (--legacy only)"
    )
    ui.add_argument(
        "--workspace",
        type=Path,
        default=None,
        help="canonical workbench project directory (default: .formamech-runs/workbench/demo-project)",
    )
    ui.add_argument(
        "--port",
        type=int,
        default=None,
        help="port (default 8765, or 8501 with --legacy)",
    )
    ui.add_argument(
        "--headless", action="store_true", help="do not open a browser window"
    )
    ui.set_defaults(handler=_ui)

    wb = subparsers.add_parser(
        "workbench",
        help="serve the React Workbench and its HTTP API (needs [workbench] extra)",
    )
    wb.add_argument(
        "--workspace",
        type=Path,
        default=Path(".formamech-runs/workbench/demo-project"),
        help="project directory (default: .formamech-runs/workbench/demo-project)",
    )
    wb.add_argument("--host", default="127.0.0.1")
    wb.add_argument("--port", type=int, default=8765)
    wb.add_argument("--no-open", action="store_true", help="do not open a browser")
    wb.add_argument(
        "--no-auth",
        action="store_true",
        help="disable the session token (loopback only; for local development)",
    )
    wb.add_argument(
        "--allow-host",
        action="append",
        default=[],
        help="additional Host header value to accept (repeatable)",
    )
    wb.add_argument("--static-dir", type=Path, default=None)
    wb.add_argument("--max-fem-solves", type=int, default=32)
    wb.add_argument("--max-dofs", type=int, default=150_000)
    wb.add_argument(
        "--max-call-seconds",
        type=float,
        default=600.0,
        help="time one background job may take (default: %(default)s)",
    )
    wb.set_defaults(handler=_workbench)

    mcp = subparsers.add_parser(
        "mcp",
        help="run or inspect the sandboxed FormaMech MCP server",
    )
    mcp_commands = mcp.add_subparsers(dest="mcp_command", required=True)
    mcp_serve = mcp_commands.add_parser(
        "serve", help="serve JSON-RPC 2.0 MCP tools over stdio or Streamable HTTP"
    )
    mcp_serve.add_argument("--workspace", type=Path, default=Path("."))
    mcp_serve.add_argument("--max-dofs", type=int, default=100_000)
    mcp_serve.add_argument("--max-fem-solves", type=int, default=16)
    mcp_serve.add_argument(
        "--profile",
        choices=("full", "oracle", "combined"),
        default="full",
        help="tool profile: legacy 'full', 5-primitive 'oracle', or 'combined'",
    )
    mcp_serve.add_argument(
        "--transport",
        choices=("stdio", "http"),
        default="stdio",
        help="MCP transport protocol (stdio or stateless Streamable HTTP)",
    )
    mcp_serve.add_argument("--host", type=str, default="127.0.0.1")
    mcp_serve.add_argument("--port", type=int, default=8765)
    mcp_serve.add_argument(
        "--allow-host",
        action="append",
        default=[],
        metavar="HOST",
        help="extra Host header name to accept over HTTP (loopback names always are)",
    )
    mcp_serve.add_argument(
        "--allow-origin",
        action="append",
        default=[],
        metavar="ORIGIN",
        help=(
            "browser origin allowed to call the HTTP server, e.g. "
            "http://localhost:6274; requests with any other Origin get 403"
        ),
    )
    mcp_serve.add_argument(
        "--no-auth",
        action="store_true",
        help=(
            "serve HTTP without the bearer token (loopback only); by default a "
            f"token is generated, or read from {MCP_TOKEN_ENV}"
        ),
    )
    mcp_serve.add_argument(
        "--require-qualified",
        action="store_true",
        help="refuse predict_verified unless a valid QUALIFIED manifest is supplied",
    )
    mcp_serve.set_defaults(handler=_mcp)
    mcp_list = mcp_commands.add_parser(
        "list-tools", help="print declared MCP tool descriptors as JSON"
    )
    mcp_list.add_argument("--workspace", type=Path, default=Path("."))
    mcp_list.add_argument("--max-dofs", type=int, default=100_000)
    mcp_list.add_argument(
        "--profile",
        choices=("full", "oracle", "combined"),
        default="full",
    )
    mcp_list.add_argument("--output", type=Path, default=None)
    mcp_list.set_defaults(handler=_mcp)

    revision = subparsers.add_parser(
        "check-revision",
        help="check a changed CAD version of a part against its requirements",
        description=(
            "Check a new version of a part: what changed, which results still hold, "
            "and pass, review, fail, solve again or test needed per requirement. "
            "Exit code 0: nothing to look at (or only what --allow names). "
            "3: something needs a person. 2 or 1: the check could not run."
        ),
    )
    revision.add_argument("step", type=Path, help="CAD file of the new version")
    revision.add_argument(
        "--part", required=True, help="folder of the checked part in the project"
    )
    revision.add_argument("--project", type=Path, default=Path("."))
    revision.add_argument(
        "--allow",
        default="",
        help="comma-separated decisions that still exit 0: review, solve, test",
    )
    revision.add_argument("--corner-radius-mm", type=float, default=None)
    revision.add_argument(
        "--stl-unit",
        choices=("mm", "cm", "m"),
        default=None,
        help="unit of the lengths in an STL file (default mm)",
    )
    revision.add_argument(
        "--rebuild-quick-answers",
        action="store_true",
        help="also measure quick answers for other loads on the new shape",
    )
    revision.add_argument("--json", action="store_true", help="print the full result")
    revision.add_argument(
        "--max-fem-solves",
        type=int,
        default=64,
        help="FEM solves the project's session has left for this run, at least",
    )
    revision.add_argument(
        "--max-dofs",
        type=int,
        default=150_000,
        help="largest model, for a project without a session yet",
    )
    revision.add_argument("--max-call-seconds", type=float, default=1800.0)
    revision.set_defaults(handler=_check_revision)

    agent = subparsers.add_parser(
        "agent",
        help="AI-ready Universal Agent Harness (capabilities, schema export, sandboxed invocation, ledger audit)",
    )
    agent_commands = agent.add_subparsers(dest="agent_command", required=True)
    ag_caps = agent_commands.add_parser(
        "capabilities", help="list registered FormaMech agent capabilities"
    )
    ag_caps.add_argument("--domain", type=str, default=None)
    ag_caps.add_argument("--cost-class", type=str, default=None)
    ag_caps.add_argument("--search", type=str, default=None)
    ag_caps.add_argument("--output", type=Path, default=None)
    ag_caps.set_defaults(handler=_agent)

    ag_desc = agent_commands.add_parser(
        "describe", help="print full JSON Schema descriptor for one capability"
    )
    ag_desc.add_argument("capability", type=str)
    ag_desc.add_argument("--output", type=Path, default=None)
    ag_desc.set_defaults(handler=_agent)

    ag_inv = agent_commands.add_parser(
        "invoke",
        help="invoke (or dry-run) any registered capability in a workspace session",
    )
    ag_inv.add_argument("capability", type=str)
    ag_inv.add_argument("--workspace", type=Path, required=True)
    ag_inv.add_argument("--args-json", type=str, default="{}")
    ag_inv.add_argument(
        "--args-file",
        type=Path,
        default=None,
        help="optional path to a JSON file containing capability arguments",
    )
    ag_inv.add_argument("--dry-run", action="store_true")
    ag_inv.add_argument(
        "--max-fem-solves",
        type=int,
        default=32,
        help="FEM solve budget of a new session (a saved session keeps its own "
        "unless --extend-budget is given)",
    )
    ag_inv.add_argument(
        "--extend-budget",
        action="store_true",
        help="when resuming a saved session, grant --max-fem-solves more FEM solves "
        "on top of what it spent (recorded in the ledger)",
    )
    ag_inv.add_argument("--max-dofs", type=int, default=150_000)
    ag_inv.add_argument(
        "--max-call-seconds",
        type=float,
        default=None,
        help="time this call may take (default: the session's limit, 120 s). A long "
        "nonlinear solve that reaches it keeps the steps it solved",
    )
    ag_inv.add_argument("--output", type=Path, default=None)
    ag_inv.add_argument(
        "--client",
        choices=("cli", "workbench"),
        default="cli",
        help="who runs the call, recorded on its ledger entry (the Workbench's jobs pass workbench)",
    )
    ag_inv.set_defaults(handler=_agent)

    ag_stat = agent_commands.add_parser(
        "session-status", help="inspect persisted agent session state and budget"
    )
    ag_stat.add_argument("--workspace", type=Path, required=True)
    ag_stat.add_argument("--output", type=Path, default=None)
    ag_stat.set_defaults(handler=_agent)

    ag_led = agent_commands.add_parser(
        "verify-ledger", help="verify SHA-256 hash chain of session ledger.jsonl"
    )
    ag_led.add_argument("--workspace", type=Path, required=True)
    ag_led.add_argument("--output", type=Path, default=None)
    ag_led.set_defaults(handler=_agent)

    ag_exp = agent_commands.add_parser(
        "export-tools",
        help="export native LLM tool schemas (openai, anthropic, gemini, mcp)",
    )
    ag_exp.add_argument(
        "--provider",
        choices=("openai", "anthropic", "gemini", "mcp"),
        default="openai",
    )
    ag_exp.add_argument(
        "--mode",
        choices=("progressive", "full"),
        default="progressive",
    )
    ag_exp.add_argument("--domain", type=str, default=None)
    ag_exp.add_argument("--output", type=Path, default=None)
    ag_exp.set_defaults(handler=_agent)

    sapi = subparsers.add_parser(
        "serve-api",
        help="run the production verified HTTP/JSON & Prometheus serving API (V4-1)",
    )
    sapi.add_argument("--workspace", type=Path, default=Path(".formamech-runs/api"))
    sapi.add_argument("--bundle", type=Path, default=None)
    sapi.add_argument("--ledger", type=Path, default=None)
    sapi.add_argument("--host", type=str, default="127.0.0.1")
    sapi.add_argument("--port", type=int, default=8080)
    sapi.add_argument("--max-fem-solves", type=int, default=32)
    sapi.add_argument("--max-dofs", type=int, default=150_000)
    sapi.add_argument(
        "--default-snap",
        choices=("auto", "on", "off"),
        default="auto",
        help="default SNAP safeguarded neural preconditioning policy on /v1/predict",
    )
    sapi.set_defaults(handler=_serve_api)

    mats = subparsers.add_parser(
        "materials",
        help="admit and discover tamper-checked neural constitutive MaterialArtifacts (PANN / FEMU)",
    )
    mats_cmds = mats.add_subparsers(dest="materials_command", required=True)
    m_admit = mats_cmds.add_parser(
        "admit",
        help="verify a PANN .safetensors or material-artifact.json through the Material Admission Gate",
    )
    m_admit.add_argument("artifact", type=Path)
    m_admit.add_argument("--stretch-min", type=float, default=0.7)
    m_admit.add_argument("--stretch-max", type=float, default=1.45)
    m_admit.add_argument("--samples", type=int, default=200)
    m_admit.add_argument("--grid", type=int, default=8)
    m_admit.add_argument("--check8-mms", action="store_true")
    m_admit.add_argument("--output", type=Path, default=None)
    m_admit.set_defaults(handler=_materials)

    m_femu = mats_cmds.add_parser(
        "discover-femu",
        help="discover a finite-strain PANN via adaptive POD + ESCW hyperreduced FEMU",
    )
    m_femu.add_argument("--workspace", type=Path, required=True)
    m_femu.add_argument(
        "--target", choices=("mooney_rivlin", "yeoh"), default="mooney_rivlin"
    )
    m_femu.add_argument("--observations", type=Path, default=None)
    m_femu.add_argument("--adam-steps", type=int, default=25)
    m_femu.add_argument("--lbfgs-steps", type=int, default=12)
    m_femu.add_argument("--skip-admission", action="store_true")
    m_femu.add_argument("--output", type=Path, default=None)
    m_femu.set_defaults(handler=_materials)

    bench = subparsers.add_parser(
        "bench",
        help="run reproducible 3D solver, foundation transfer, OOD & parity benchmarks (V4-2)",
    )
    bench_cmds = bench.add_subparsers(dest="bench_command", required=True)
    b_run = bench_cmds.add_parser("run", help="execute B1-B4 3D benchmark suite")
    b_run.add_argument("--profile", choices=("quick", "full"), default="quick")
    b_run.add_argument("--workdir", type=Path, default=Path(".formamech-runs/bench"))
    b_run.add_argument("--foundation-dir", type=Path, default=None)
    b_run.add_argument("--output", type=Path, default=None)
    b_run.add_argument("--markdown", type=Path, default=None)
    b_run.set_defaults(handler=_bench)

    b_fetch = bench_cmds.add_parser(
        "fetch-dataset",
        help="verify or prepare a license-tiered external V&V dataset cache (V5-3)",
    )
    b_fetch.add_argument("--name", type=str, required=True)
    b_fetch.add_argument(
        "--cache-dir", type=Path, default=Path(".formamech-runs/datasets")
    )
    b_fetch.add_argument("--allow-noncommercial", action="store_true")
    b_fetch.add_argument("--no-synthetic-fallback", action="store_true")
    b_fetch.add_argument("--output", type=Path, default=None)
    b_fetch.set_defaults(handler=_bench)

    b_ind = bench_cmds.add_parser(
        "industry",
        help="run neutral multi-scale + BC-shift industry benchmark suite (V5-3)",
    )
    b_ind.add_argument("--dataset", type=str, default="deepjeb")
    b_ind.add_argument("--scales", type=str, default="3,5,7")
    b_ind.add_argument("--epochs", type=int, default=6)
    b_ind.add_argument("--hidden-dim", type=int, default=16)
    b_ind.add_argument("--allow-noncommercial", action="store_true")
    b_ind.add_argument("--seed", type=int, default=0)
    b_ind.add_argument(
        "--output-dir", type=Path, default=Path(".formamech-runs/bench/industry")
    )
    b_ind.add_argument("--output", type=Path, default=None)
    b_ind.set_defaults(handler=_bench)

    b_trust = bench_cmds.add_parser(
        "trust",
        help="run vendor-neutral 6-axis FormaBench Physics AI trust benchmark suite (P2-D)",
    )
    b_trust.add_argument("--seed", type=int, default=0)
    b_trust.add_argument("--output", type=Path, default=None)
    b_trust.add_argument("--markdown", type=Path, default=None)
    b_trust.set_defaults(handler=_bench)

    fleet = subparsers.add_parser(
        "fleet",
        help="distributed 3D FEM fleet workers (local multiprocess, Slurm, Kubernetes) (V4-5)",
    )
    fleet_cmds = fleet.add_subparsers(dest="fleet_command", required=True)
    fl_loc = fleet_cmds.add_parser(
        "submit-local", help="run parallel local 3D FEM batch"
    )
    fl_loc.add_argument("--job-id", type=str, default="local-batch")
    fl_loc.add_argument("--workdir", type=Path, required=True)
    fl_loc.add_argument("--tasks-json", type=str, default=None)
    fl_loc.add_argument("--max-workers", type=int, default=2)
    fl_loc.add_argument("--use-threads", action="store_true")
    fl_loc.add_argument("--output", type=Path, default=None)
    fl_loc.set_defaults(handler=_fleet)

    fl_sl = fleet_cmds.add_parser("generate-slurm", help="generate Slurm array script")
    fl_sl.add_argument("--job-id", type=str, default="slurm-batch")
    fl_sl.add_argument("--workdir", type=Path, required=True)
    fl_sl.add_argument("--tasks-json", type=str, default=None)
    fl_sl.add_argument("--partition", type=str, default="compute")
    fl_sl.add_argument("--output", type=Path, default=None)
    fl_sl.set_defaults(handler=_fleet)

    fl_k8s = fleet_cmds.add_parser(
        "generate-k8s", help="generate Kubernetes Indexed Job YAML"
    )
    fl_k8s.add_argument("--job-id", type=str, default="k8s-batch")
    fl_k8s.add_argument("--workdir", type=Path, required=True)
    fl_k8s.add_argument("--tasks-json", type=str, default=None)
    fl_k8s.add_argument("--image", type=str, default="formamech/worker:v0.4")
    fl_k8s.add_argument("--output", type=Path, default=None)
    fl_k8s.set_defaults(handler=_fleet)

    cont = subparsers.add_parser(
        "continual",
        help="inspect continual qualification loop, audit ledger & sharded 3D dataset (V4-5)",
    )
    cont_cmds = cont.add_subparsers(dest="continual_command", required=True)
    ct_st = cont_cmds.add_parser(
        "status", help="verify audit ledger & inspect continual backlog"
    )
    ct_st.add_argument("--ledger", type=Path, required=True)
    ct_st.add_argument("--dataset", type=Path, required=True)
    ct_st.add_argument("--output", type=Path, default=None)
    ct_st.set_defaults(handler=_continual)

    ct_qf = cont_cmds.add_parser(
        "query-fallbacks",
        help="verify audit ledger chain and list queued FEM_FALLBACK / OOD_REFUSED entries",
    )
    ct_qf.add_argument("--ledger", type=Path, required=True)
    ct_qf.add_argument("--limit", type=int, default=50)
    ct_qf.add_argument("--output", type=Path, default=None)
    ct_qf.set_defaults(handler=_continual)

    ct_rc = cont_cmds.add_parser(
        "run-cycle",
        help="execute one fail-closed CLPM continual qualification & shadow promotion cycle",
    )
    ct_rc.add_argument("--cycle-id", type=str, required=True)
    ct_rc.add_argument("--active-checkpoint", type=Path, required=True)
    ct_rc.add_argument("--ledger", type=Path, required=True)
    ct_rc.add_argument("--dataset", type=Path, required=True)
    ct_rc.add_argument("--workdir", type=Path, required=True)
    ct_rc.add_argument("--fallback-dataset", type=Path, default=None)
    ct_rc.add_argument("--solved-fallbacks", type=Path, default=None)
    ct_rc.add_argument("--shadow-candidate", type=Path, default=None)
    ct_rc.add_argument("--shadow-evaluation", type=Path, required=True)
    ct_rc.add_argument("--hitl-signoff", type=Path, default=None)
    ct_rc.add_argument("--min-fallbacks", type=int, default=1)
    ct_rc.add_argument("--max-holdout-regression-tol", type=float, default=1.0e-6)
    ct_rc.add_argument("--max-allowed-holdout-error", type=float, default=0.25)
    ct_rc.add_argument("--allow-no-fallback-improvement", action="store_true")
    ct_rc.add_argument("--replay-max-records", type=int, default=64)
    ct_rc.add_argument("--require-hitl-signoff", action="store_true")
    ct_rc.add_argument("--output", type=Path, default=None)
    ct_rc.set_defaults(handler=_continual)

    export = subparsers.add_parser(
        "export",
        help="export a verified bundle to ONNX or FMI 3.0 Co-Simulation FMU",
    )
    export_commands = export.add_subparsers(dest="export_command", required=True)
    exp_onnx = export_commands.add_parser(
        "onnx",
        help="export surrogate operator + lifting to ONNX (needs [export] extra)",
    )
    exp_onnx.add_argument("bundle", type=Path)
    exp_onnx.add_argument("--output", type=Path, required=True)
    exp_onnx.add_argument("--opset", type=int, default=17)
    exp_onnx.add_argument("--no-verify", action="store_true")
    exp_onnx.add_argument("--require-qualified", action="store_true")
    exp_onnx.add_argument("--qualification-manifest", type=Path, default=None)
    exp_onnx.add_argument(
        "--min-claim",
        choices=("DEVELOPMENT_VERIFIED", "HOLDOUT_VERIFIED"),
        default="DEVELOPMENT_VERIFIED",
    )
    exp_onnx.set_defaults(handler=_export)
    exp_fmu = export_commands.add_parser(
        "fmu", help="package an FMI 3.0 Co-Simulation .fmu archive"
    )
    exp_fmu.add_argument("bundle", type=Path)
    exp_fmu.add_argument("--output", type=Path, required=True)
    exp_fmu.add_argument("--model-name", type=str, default=None)
    exp_fmu.add_argument("--include-onnx", action="store_true")
    exp_fmu.add_argument("--require-qualified", action="store_true")
    exp_fmu.add_argument("--qualification-manifest", type=Path, default=None)
    exp_fmu.add_argument(
        "--min-claim",
        choices=("DEVELOPMENT_VERIFIED", "HOLDOUT_VERIFIED"),
        default="DEVELOPMENT_VERIFIED",
    )
    exp_fmu.set_defaults(handler=_export)

    ingest = subparsers.add_parser(
        "ingest",
        help="ingest external CAE archives (VTU/XDMF/CalculiX/Abaqus/Nastran) with outlier screening (V3-3)",
    )
    ingest.add_argument("source", type=Path)
    ingest.add_argument(
        "--format",
        choices=("auto", "vtu", "xdmf", "calculix-frd", "abaqus-inp", "nastran-bdf"),
        default="auto",
    )
    ingest.add_argument("--fields", type=Path, default=None)
    ingest.add_argument("--zscore-threshold", type=float, default=3.0)
    ingest.add_argument("--output", type=Path, default=None)
    ingest.set_defaults(handler=_ingest_cae)

    validate = subparsers.add_parser(
        "validate",
        help="differentiable inverse material calibration & ASME V&V 10 coupon validation (V3-3)",
    )
    validate.add_argument("coupons", type=Path)
    validate.add_argument(
        "--model-family",
        choices=(
            "incompressible_neo_hookean",
            "incompressible_mooney_rivlin",
            "incompressible_yeoh",
            "j2_voce_1d",
        ),
        default="incompressible_mooney_rivlin",
    )
    validate.add_argument("--u-num-mpa", type=float, default=0.01)
    validate.add_argument("--output", type=Path, default=None)
    validate.set_defaults(handler=_validate_experiment)

    inspect = subparsers.add_parser("inspect", help="describe a bundle")
    inspect.add_argument("bundle", type=Path)
    inspect.add_argument("--output", type=Path, default=None)
    inspect.set_defaults(handler=_inspect)

    bundle = subparsers.add_parser("bundle", help="verify, sign, or build a bundle")
    bundle_commands = bundle.add_subparsers(dest="bundle_command", required=True)
    verify = bundle_commands.add_parser("verify")
    verify.add_argument("bundle", type=Path)
    verify.add_argument("--signature", type=Path, default=None)
    verify.add_argument("--identity", type=str, default=None)
    verify.add_argument("--identity-provider", type=str, default=None)
    verify.add_argument("--public-key", type=Path, default=None)
    verify.set_defaults(handler=_bundle_verify)
    sign_cmd = bundle_commands.add_parser(
        "sign", help="sign a verified bundle into an adjacent DSSE/Sigstore sidecar"
    )
    sign_cmd.add_argument("bundle", type=Path)
    sign_cmd.add_argument("--output", type=Path, default=None)
    sign_cmd.add_argument("--key", type=Path, default=None)
    sign_cmd.add_argument("--oidc", action="store_true")
    sign_cmd.add_argument("--identity", type=str, default=None)
    sign_cmd.add_argument("--identity-provider", type=str, default=None)
    sign_cmd.set_defaults(handler=_bundle_sign)
    _campaign_parser(bundle_commands, "build", "bundle build")

    doctor = subparsers.add_parser(
        "doctor", help="inspect MIT-safe mesher, GPU, and signing environment"
    )
    doctor.add_argument("--check-mesher", action="store_true")
    doctor.add_argument("--gmsh-bin", type=str, default=None)
    doctor.set_defaults(handler=_doctor)

    from piginot.hub.cli import register_hub_subparser

    register_hub_subparser(subparsers)

    family = subparsers.add_parser("family", help="campaign family commands")
    family_commands = family.add_subparsers(dest="family_command", required=True)
    _campaign_parser(family_commands, "compile", "family compile")
    for command in (
        "pilot",
        "campaign",
        "simulate",
        "train",
        "verify",
        "holdout-reveal",
    ):
        _campaign_parser(subparsers, command, command)
    return parser


def main(argv: Sequence[str] | None = None, *, prog: str = "piginot") -> int:
    parser = build_parser(prog=prog)
    args = parser.parse_args(argv)
    if hasattr(args, "campaign_command"):
        return _campaign(args.campaign_command, args)
    handler = getattr(args, "handler", None)
    if handler is None:
        parser.print_help()
        return EXIT_OK
    return int(handler(args))


if __name__ == "__main__":
    raise SystemExit(main())
