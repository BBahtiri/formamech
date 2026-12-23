"""A certified 3D answer falls back to exact FEM when its own checks say it is wrong.

The checked answer carries linearised error estimates (DWR per quantity and the
one-step field change). When one exceeds the tolerance, when the design lies inside
a red-team fence, or when the caller names a reason, it is solved with FEM instead;
when the fallback is switched off or fails, its receipt no longer claims a DWR bound.
"""

from __future__ import annotations

import dataclasses
import shutil
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from piginot.cad.parametric_3d import TopologyStabilityGuard3D
from piginot.fem.backend_3d import TorchFemBackend3D
from piginot.harness import FormaMechAgentHarness, HarnessBudget
from piginot.training.parametric_3d_bundle_info import certified_check_policy
from piginot.training.parametric_3d_engine import (
    DEFAULT_CERTIFIED_ERROR_TOLERANCE,
    Parametric3DBundle,
    load_parametric_3d_bundle,
    predict_parametric_3d,
)
from piginot.training.parametric_3d_red_team import RedTeamConfig

_DESIGN = {"lx": 20.0, "ly": 12.0, "hole_radius": 2.5}


@pytest.fixture(scope="module")
def trained(
    tmp_path_factory: pytest.TempPathFactory,
) -> tuple[Path, Parametric3DBundle]:
    ws = tmp_path_factory.mktemp("p3d-certified-ws")
    h = FormaMechAgentHarness(ws, budget=HarnessBudget(max_fem_solves=64))
    env = h.invoke(
        "surrogate.train_parametric_3d",
        {"output_dir": "bundle", "train_count": 4, "epochs": 2, "mesh_size_mm": 10.0},
    )
    assert env.ok, env.error_code
    return ws / "bundle", load_parametric_3d_bundle(ws / "bundle")


@pytest.fixture(scope="module")
def instance(trained: tuple[Path, Parametric3DBundle]) -> Any:
    bundle = trained[1]
    return TopologyStabilityGuard3D(bundle.spec).build_and_verify(
        _DESIGN, instance_id="certified-test"
    )


def _tier(rep: Any) -> str:
    assert rep.trust_receipt is not None
    return str(rep.trust_receipt["verification_tier"])


def test_an_estimate_above_tolerance_falls_back_to_exact_fem(
    trained: tuple[Path, Parametric3DBundle], instance: Any
) -> None:
    bundle = trained[1]
    loose = predict_parametric_3d(
        bundle, _DESIGN, mode="certified", dwr_tolerance=1.0e9, instance=instance
    )
    assert loose.accepted and not loose.escalated
    assert loose.escalation_reason is None
    assert loose.serving_path == "operator+dwr_3d"
    assert _tier(loose) == "DWR_BOUNDED"
    assert loose.dwr_3d is not None
    worst = loose.dwr_3d.worst_relative_estimate
    assert worst is not None and worst > 0.0
    assert loose.document()["error_tolerance"] == 1.0e9

    tight = predict_parametric_3d(
        bundle, _DESIGN, mode="certified", dwr_tolerance=0.5 * worst, instance=instance
    )
    assert tight.escalated is True
    assert tight.fem_result is not None and tight.fem_result.converged
    assert tight.serving_path in ("warm_newton_3d", "snap_newton_3d")
    assert _tier(tight) == "DISCRETE_FEM_VERIFIED"
    assert tight.escalation_reason is not None
    assert "tolerance" in tight.escalation_reason
    assert tight.reason.startswith("escalated to exact 3D FEM: ")
    doc = tight.document()
    assert doc["escalation_reason"] == tight.escalation_reason
    assert doc["dwr_3d"]["should_escalate"] is True
    # The served numbers are FEM's, so the error shown is the surrogate's against FEM.
    fem_max = float(np.max(np.linalg.norm(tight.fem_result.nodal_displacement, axis=1)))
    assert tight.max_displacement_mm == pytest.approx(fem_max)


def test_the_default_tolerance_is_the_one_qualification_and_the_red_team_use(
    trained: tuple[Path, Parametric3DBundle], instance: Any
) -> None:
    bundle = trained[1]
    rep = predict_parametric_3d(bundle, _DESIGN, mode="certified", instance=instance)
    assert rep.error_tolerance == DEFAULT_CERTIFIED_ERROR_TOLERANCE
    assert rep.dwr_3d is not None
    assert rep.dwr_3d.escalation_tolerance == DEFAULT_CERTIFIED_ERROR_TOLERANCE
    assert RedTeamConfig().max_peak_stress_error == DEFAULT_CERTIFIED_ERROR_TOLERANCE
    # Fast and exact answers are not judged by an estimate.
    fast = predict_parametric_3d(bundle, _DESIGN, mode="fast", instance=instance)
    assert fast.error_tolerance is None
    assert "error_tolerance" not in fast.document()


def test_without_the_fallback_the_receipt_drops_the_dwr_bound(
    trained: tuple[Path, Parametric3DBundle], instance: Any
) -> None:
    rep = predict_parametric_3d(
        trained[1],
        _DESIGN,
        mode="certified",
        dwr_tolerance=1.0e-9,
        escalate=False,
        instance=instance,
    )
    assert rep.accepted and not rep.escalated
    assert rep.fem_result is None
    assert rep.escalation_reason is not None
    assert "without the FEM fallback" in rep.reason
    assert _tier(rep) != "DWR_BOUNDED"
    assert rep.trust_receipt is not None
    assert rep.trust_receipt["evidence"]["tier1_dwr"]["within_tolerance"] is False


def test_a_named_reason_forces_the_fallback(
    trained: tuple[Path, Parametric3DBundle], instance: Any
) -> None:
    rep = predict_parametric_3d(
        trained[1],
        _DESIGN,
        mode="certified",
        dwr_tolerance=1.0e9,
        escalate_because="inside red-team fence cx-01",
        instance=instance,
    )
    assert rep.escalated is True
    assert rep.escalation_reason == "inside red-team fence cx-01"
    assert _tier(rep) == "DISCRETE_FEM_VERIFIED"


class _NeverConverges:
    """A solver whose every solve fails, to see what a failed fallback serves."""

    def solve(self, request: Any, **kwargs: Any) -> Any:
        res = TorchFemBackend3D().solve(
            request, initial_displacement=kwargs.get("initial_displacement")
        )
        return dataclasses.replace(res, converged=False)


def test_a_fallback_that_does_not_converge_says_so_and_claims_no_bound(
    trained: tuple[Path, Parametric3DBundle], instance: Any
) -> None:
    rep = predict_parametric_3d(
        trained[1],
        _DESIGN,
        mode="certified",
        dwr_tolerance=1.0e-9,
        backend=_NeverConverges(),  # type: ignore[arg-type]
        snap_mode="off",
        instance=instance,
    )
    assert rep.escalated is True
    assert rep.serving_path == "solve_failed"
    assert "did not converge" in rep.reason
    assert "unchecked" in rep.reason
    assert _tier(rep) not in ("DWR_BOUNDED", "DISCRETE_FEM_VERIFIED")


class _LosesItsWay:
    """A solver that finds the solution only from the undeformed part."""

    def solve(self, request: Any, **kwargs: Any) -> Any:
        res = TorchFemBackend3D().solve(request)
        started = kwargs.get("initial_displacement") is not None
        return dataclasses.replace(res, converged=not started)


@pytest.mark.parametrize("snap_mode", ["off", "on"])
def test_a_prediction_that_is_no_start_does_not_cost_the_fallback(
    trained: tuple[Path, Parametric3DBundle], instance: Any, snap_mode: str
) -> None:
    rep = predict_parametric_3d(
        trained[1],
        _DESIGN,
        mode="certified",
        dwr_tolerance=1.0e-9,
        backend=_LosesItsWay(),  # type: ignore[arg-type]
        snap_mode=snap_mode,
        instance=instance,
    )
    assert rep.serving_path == "cold_newton_3d"
    assert _tier(rep) == "DISCRETE_FEM_VERIFIED"
    assert rep.fem_result is not None and rep.fem_result.start is not None
    assert rep.fem_result.start["repeated_from_undeformed_part"] is True
    assert rep.fem_result.start["not_used"] == ["surrogate_prediction"]


def test_the_tolerance_must_be_positive(
    trained: tuple[Path, Parametric3DBundle], instance: Any
) -> None:
    with pytest.raises(ValueError, match="dwr_tolerance"):
        predict_parametric_3d(
            trained[1], _DESIGN, mode="certified", dwr_tolerance=0.0, instance=instance
        )


def test_the_policy_prefers_the_caller_then_the_red_team_then_the_default() -> None:
    red_team = {
        "config": {
            "tolerances": {
                "displacement_field_rel_l2": 0.3,
                "peak_von_mises_rel": 0.1,
                "max_displacement_rel": 0.2,
            }
        }
    }
    fence = {"counterexample_id": "cx-07"}
    assert certified_check_policy(None, None) == (
        DEFAULT_CERTIFIED_ERROR_TOLERANCE,
        "default",
        None,
    )
    tol, source, why = certified_check_policy(red_team, fence)
    assert (tol, source) == (0.1, "red_team")
    assert why is not None and "cx-07" in why
    assert certified_check_policy(red_team, None, 0.05)[:2] == (0.05, "argument")


def _workspace(trained: tuple[Path, Parametric3DBundle], tmp_path: Path) -> Path:
    ws = tmp_path / "ws"
    shutil.copytree(trained[0], ws / "bundle")
    return ws


def test_harness_and_mcp_pass_the_tolerance_and_fall_back(
    trained: tuple[Path, Parametric3DBundle], tmp_path: Path
) -> None:
    ws = _workspace(trained, tmp_path)
    h = FormaMechAgentHarness(ws, budget=HarnessBudget(max_fem_solves=16))
    spec = h.invoke("discover.describe", {"name": "surrogate.predict_parametric_3d"})
    props = spec.result["input_schema"]["properties"]
    assert "error_tolerance" in props and "escalate" in props

    default = h.invoke(
        "surrogate.predict_parametric_3d",
        {"bundle_dir": "bundle", "parameters": _DESIGN, "mode": "certified"},
    )
    assert default.ok, default.error_code
    assert default.result["error_tolerance"] == DEFAULT_CERTIFIED_ERROR_TOLERANCE
    assert default.result["error_tolerance_source"] == "default"
    assert default.result["dwr_3d"]["escalation_tolerance"] == (
        DEFAULT_CERTIFIED_ERROR_TOLERANCE
    )

    tight = h.invoke(
        "surrogate.predict_parametric_3d",
        {
            "bundle_dir": "bundle",
            "parameters": _DESIGN,
            "mode": "certified",
            "error_tolerance": 1.0e-6,
        },
    )
    assert tight.ok, tight.error_code
    assert tight.result["escalated"] is True
    assert tight.result["error_tolerance_source"] == "argument"
    assert "tolerance" in tight.result["escalation_reason"]
    assert tight.result["trust_receipt"]["verification_tier"] == "DISCRETE_FEM_VERIFIED"

    wrong_mode = h.invoke(
        "surrogate.predict_parametric_3d",
        {"bundle_dir": "bundle", "parameters": _DESIGN, "error_tolerance": 0.1},
    )
    assert not wrong_mode.ok
    assert "certified" in (wrong_mode.error_message or "")


def test_a_checked_answer_inside_a_red_team_fence_is_solved_with_fem(
    trained: tuple[Path, Parametric3DBundle], tmp_path: Path
) -> None:
    ws = _workspace(trained, tmp_path)
    h = FormaMechAgentHarness(ws, budget=HarnessBudget(max_fem_solves=16))
    search = h.invoke(
        "surrogate.red_team_3d",
        {
            "bundle_dir": "bundle",
            "fem_budget": 3,
            "screen_count": 8,
            "max_peak_stress_error": 0.2,
        },
    )
    assert search.ok, search.error_code
    cx = search.result["counterexamples"][0]
    pred = h.invoke(
        "surrogate.predict_parametric_3d",
        {"bundle_dir": "bundle", "parameters": cx["parameters"], "mode": "certified"},
    )
    assert pred.ok, pred.error_code
    result = pred.result
    assert result["red_team_fence"]["counterexample_id"] == cx["id"]
    # The red team's tightest tolerance judges the estimates, and the fence alone
    # sends the answer to FEM.
    assert result["error_tolerance"] == 0.2
    assert result["error_tolerance_source"] == "red_team"
    assert result["escalated"] is True
    assert cx["id"] in result["escalation_reason"]
    assert result["trust_receipt"]["verification_tier"] == "DISCRETE_FEM_VERIFIED"


def test_unknown_fences_send_every_checked_answer_to_fem() -> None:
    tol, source, why = certified_check_policy(None, None, fences_unknown=True)
    assert source == "default"
    assert why is not None and "cannot be trusted" in why


def test_cli_takes_the_tolerance_and_refuses_it_outside_certified(
    trained: tuple[Path, Parametric3DBundle],
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    import json

    from piginot.cli import main as cli_main

    bundle_dir = tmp_path / "bundle"
    shutil.copytree(trained[0], bundle_dir)
    params = tmp_path / "p.json"
    params.write_text(json.dumps(_DESIGN), encoding="utf-8")
    out = tmp_path / "pred.json"
    base = [
        "cad",
        "parametric-3d",
        "predict",
        str(bundle_dir),
        "--cad-params",
        str(params),
    ]
    code = cli_main(
        [
            *base,
            "--mode",
            "certified",
            "--error-tolerance",
            "1e-6",
            "--output",
            str(out),
        ]
    )
    capsys.readouterr()
    assert code == 0
    doc = json.loads(out.read_text(encoding="utf-8"))
    assert doc["escalated"] is True
    assert doc["error_tolerance"] == 1.0e-6
    assert doc["error_tolerance_source"] == "argument"

    code = cli_main(
        [
            *base,
            "--mode",
            "certified",
            "--error-tolerance",
            "1e-6",
            "--no-escalate",
            "--output",
            str(out),
        ]
    )
    capsys.readouterr()
    doc = json.loads(out.read_text(encoding="utf-8"))
    assert doc["escalated"] is False
    assert doc["trust_receipt"]["verification_tier"] != "DWR_BOUNDED"

    code = cli_main([*base, "--mode", "fast", "--no-escalate"])
    err = capsys.readouterr()
    assert code != 0
    assert "certified" in (err.out + err.err)
