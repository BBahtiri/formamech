"""The reference solver through the harness: choosing it, using it, recording it."""

from __future__ import annotations

import json
import shutil
import stat
import sys
from pathlib import Path

import pytest

from piginot.fem.external_solvers import ExternalSolverConfig, OracleUnavailableError
from piginot.harness import FormaMechAgentHarness, HarnessBudget
from piginot.harness.session import _error_recovery
from piginot.reference_solvers import (
    CALCULIX_ENV_VAR,
    ReferenceSolverUnavailableError,
)
from piginot.training.parametric_3d_bundle_info import QUALIFICATION_NAME
from tests.fem.test_reference_solvers import _fake_ccx

POSIX_ONLY = pytest.mark.skipif(
    sys.platform == "win32", reason="script stand-in for ccx"
)
needs_ccx = pytest.mark.skipif(
    shutil.which("ccx") is None, reason="CalculiX is not installed"
)
pytest.importorskip("gmsh")


@pytest.fixture(scope="module")
def trained(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """One bundle trained well enough that its held-out designs are inside its range."""
    ws = tmp_path_factory.mktemp("ref-solver-ws")
    h = FormaMechAgentHarness(ws, budget=HarnessBudget(max_fem_solves=64))
    env = h.invoke(
        "surrogate.train_parametric_3d",
        {"output_dir": "bundle", "train_count": 12, "epochs": 60, "mesh_size_mm": 8.0},
    )
    assert env.ok, env.error_message
    return ws / "bundle"


@pytest.fixture
def harness(trained: Path, tmp_path: Path) -> FormaMechAgentHarness:
    ws = tmp_path / "ws"
    ws.mkdir()
    shutil.copytree(trained, ws / "bundle")
    return FormaMechAgentHarness(ws, budget=HarnessBudget(max_fem_solves=32))


def _ledger_args(h: FormaMechAgentHarness, capability: str) -> list[dict[str, object]]:
    return [
        dict(e.get("resolved_arguments", {}))
        for e in h.read_ledger()
        if e["capability"] == capability
    ]


# --- choosing ------------------------------------------------------------------------------


def test_nothing_chosen_lists_the_built_in_solver_as_selected(
    harness: FormaMechAgentHarness,
) -> None:
    env = harness.invoke("validate.list_reference_solvers", {})
    assert env.ok
    assert env.result["selected"] == env.result["default"] == "formamech-fem-3d"
    ids = [s["id"] for s in env.result["solvers"]]
    assert ids[0] == "formamech-fem-3d" and "calculix-ccx" in ids
    assert "never experimental validation" in env.result["scope"]


def test_an_unusable_solver_is_refused_with_the_reason_and_the_choice_stays(
    harness: FormaMechAgentHarness, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("PATH", "")
    env = harness.invoke("validate.select_reference_solver", {"solver": "calculix-ccx"})
    assert not env.ok and env.error_code == "BACKEND_UNAVAILABLE"
    assert (
        "calculix-ccx" in env.recovery_hint
        and "validate.list_reference_solvers" in env.recovery_hint
    )
    env = harness.invoke("validate.select_reference_solver", {"solver": "abaqus-cli"})
    assert not env.ok and env.error_code == "BACKEND_UNAVAILABLE"
    assert "licensed Abaqus" in env.error_message
    listed = harness.invoke("validate.list_reference_solvers", {})
    assert listed.result["selected"] == "formamech-fem-3d"


def test_an_identifier_that_is_not_a_solver_never_reaches_the_handler(
    harness: FormaMechAgentHarness,
) -> None:
    for bad in ("/usr/bin/ccx", "fluent", "calculix-ccx; rm -rf /"):
        env = harness.invoke("validate.select_reference_solver", {"solver": bad})
        assert not env.ok and env.error_code == "INVALID_ARGUMENTS"
    # A path can not be smuggled in through the qualification call either.
    env = harness.invoke(
        "surrogate.qualify_parametric_3d",
        {"bundle_dir": "bundle", "reference_solver": "/usr/bin/ccx"},
    )
    assert not env.ok and env.error_code == "INVALID_ARGUMENTS"
    assert harness.fem_solves_used == 0


@POSIX_ONLY
def test_the_choice_is_ledgered_persisted_and_survives_a_resume(
    harness: FormaMechAgentHarness, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / "bin").mkdir()
    fake = _fake_ccx(tmp_path / "bin" / "ccx")
    monkeypatch.setenv(CALCULIX_ENV_VAR, str(fake))
    env = harness.invoke("validate.select_reference_solver", {"solver": "calculix-ccx"})
    assert env.ok, env.error_message
    assert (
        env.result["selected"] == "calculix-ccx"
        and env.result["previous"] == "formamech-fem-3d"
    )
    assert "Qualify again" in env.result["earlier_claims"]
    assert env.state_snapshot.metadata["reference_solver"] == "calculix-ccx"
    assert _ledger_args(harness, "validate.select_reference_solver") == [
        {"reference_solver": "calculix-ccx"}
    ]
    resumed = FormaMechAgentHarness.resume(harness.workspace_root)
    listed = resumed.invoke("validate.list_reference_solvers", {})
    assert listed.result["selected"] == "calculix-ccx"
    assert resumed.verify_ledger() == (True, ())
    # Choosing the same solver again changes nothing and says so.
    again = resumed.invoke(
        "validate.select_reference_solver", {"solver": "calculix-ccx"}
    )
    assert again.result["earlier_claims"] == "No change."


# --- qualifying against the chosen solver ---------------------------------------------------


def test_qualification_records_the_built_in_solver_by_default(
    harness: FormaMechAgentHarness,
) -> None:
    env = harness.invoke(
        "surrogate.qualify_parametric_3d",
        {
            "bundle_dir": "bundle",
            "holdout_count": 1,
            "max_mean_displacement_rel_l2": 0.5,
        },
    )
    assert env.ok, env.error_message
    ref = env.result["reference_solver"]
    assert (
        ref["id"] == "formamech-fem-3d"
        and ref["independent_of_training_solver"] is False
    )
    sidecar = json.loads(
        (harness.workspace_root / "bundle" / QUALIFICATION_NAME).read_text()
    )
    assert sidecar["reference_solver"]["id"] == "formamech-fem-3d"
    assert _ledger_args(harness, "surrogate.qualify_parametric_3d") == [
        {"reference_solver": "formamech-fem-3d"}
    ]
    assert "built-in" not in env.result["scope"] or "FormaMech" in env.result["scope"]


@needs_ccx
def test_qualification_against_real_calculix_names_it_in_the_claim_and_the_ledger(
    harness: FormaMechAgentHarness,
) -> None:
    env = harness.invoke(
        "surrogate.qualify_parametric_3d",
        {
            "bundle_dir": "bundle",
            "holdout_count": 2,
            "max_mean_displacement_rel_l2": 0.5,
            "reference_solver": "calculix-ccx",
        },
    )
    assert env.ok, env.error_message
    result = env.result
    ref = result["reference_solver"]
    assert ref["id"] == "calculix-ccx" and ref["version"]
    assert ref["independent_of_training_solver"] is True and ref["warm_start"] is False
    assert "CalculiX" in result["scope"]
    assert harness.fem_solves_used == 2
    # CalculiX reports no Gauss-point stress, so the stress hotspot is not compared at
    # all (comparing the surrogate's number with itself would show a perfect, false, 0%).
    assert set(result["physical_unit_errors"]) == {"max_displacement_mm"}
    sidecar = json.loads(
        (harness.workspace_root / "bundle" / QUALIFICATION_NAME).read_text()
    )
    assert sidecar["reference_solver"]["id"] == "calculix-ccx"
    assert _ledger_args(harness, "surrogate.qualify_parametric_3d") == [
        {"reference_solver": "calculix-ccx"}
    ]
    assert harness.verify_ledger() == (True, ())


@POSIX_ONLY
def test_the_project_choice_applies_when_the_call_names_no_solver(
    harness: FormaMechAgentHarness, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / "bin").mkdir()
    monkeypatch.setenv(CALCULIX_ENV_VAR, str(_fake_ccx(tmp_path / "bin" / "ccx")))
    assert harness.invoke(
        "validate.select_reference_solver", {"solver": "calculix-ccx"}
    ).ok
    env = harness.invoke(
        "surrogate.qualify_parametric_3d", {"bundle_dir": "bundle", "holdout_count": 1}
    )
    # The stand-in writes a fixed uniaxial field, so the surrogate does not agree with
    # it and the claim is not earned; what is under test is which solver was asked.
    assert env.ok, env.error_message
    assert env.result["reference_solver"]["id"] == "calculix-ccx"
    assert env.result["passed"] is False and env.result["claim_level"] == "NOT_VERIFIED"
    assert _ledger_args(harness, "surrogate.qualify_parametric_3d") == [
        {"reference_solver": "calculix-ccx"}
    ]


def test_a_solver_that_is_gone_is_refused_before_a_solve_is_spent(
    harness: FormaMechAgentHarness, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("PATH", "")
    monkeypatch.delenv(CALCULIX_ENV_VAR, raising=False)
    env = harness.invoke(
        "surrogate.qualify_parametric_3d",
        {"bundle_dir": "bundle", "reference_solver": "calculix-ccx"},
    )
    assert not env.ok and env.error_code == "BACKEND_UNAVAILABLE"
    assert harness.fem_solves_used == 0
    assert not (harness.workspace_root / "bundle" / QUALIFICATION_NAME).exists()
    # The refusal is on the record, with the solver the call asked for.
    refused = [
        e
        for e in harness.read_ledger()
        if e["capability"] == "surrogate.qualify_parametric_3d"
    ]
    assert len(refused) == 1
    assert (
        refused[0]["ok"] is False and refused[0]["error_code"] == "BACKEND_UNAVAILABLE"
    )
    assert refused[0]["arguments"]["reference_solver"] == "calculix-ccx"


# --- predicting ----------------------------------------------------------------------------


@needs_ccx
def test_an_exact_prediction_by_real_calculix_is_stamped_in_the_report_and_the_receipt(
    harness: FormaMechAgentHarness,
) -> None:
    from piginot.training.parametric_3d_engine import load_parametric_3d_bundle

    bundle = load_parametric_3d_bundle(harness.workspace_root / "bundle")
    params = bundle.spec.nominal_parameters()
    env = harness.invoke(
        "surrogate.predict_parametric_3d",
        {
            "bundle_dir": "bundle",
            "parameters": params,
            "mode": "exact",
            "reference_solver": "calculix-ccx",
        },
    )
    assert env.ok, env.error_message
    result = env.result
    assert result["accepted"] is True
    assert result["reference_solver"]["id"] == "calculix-ccx"
    assert (
        result["compliance_n_mm"] > 0.0
    )  # work of the load, not CalculiX's absent energy
    assert (
        result["quadrature_peak_von_mises_mpa"] is None
    )  # not reported, so not invented
    receipt = result["trust_receipt"]
    assert receipt["artifact_digests"]["solver_backend_id"] == "calculix-ccx"
    assert receipt["evidence"]["tier2_fem"]["reference_solver"]["id"] == "calculix-ccx"
    assert _ledger_args(harness, "surrogate.predict_parametric_3d") == [
        {"reference_solver": "calculix-ccx"}
    ]


def test_a_fast_prediction_never_needs_the_reference_solver(
    harness: FormaMechAgentHarness, monkeypatch: pytest.MonkeyPatch
) -> None:
    from piginot.training.parametric_3d_engine import load_parametric_3d_bundle

    bundle = load_parametric_3d_bundle(harness.workspace_root / "bundle")
    harness._state_kv["reference_solver"] = "calculix-ccx"  # chosen earlier, gone now
    monkeypatch.setenv("PATH", "")
    monkeypatch.delenv(CALCULIX_ENV_VAR, raising=False)
    env = harness.invoke(
        "surrogate.predict_parametric_3d",
        {
            "bundle_dir": "bundle",
            "parameters": bundle.spec.nominal_parameters(),
            "mode": "fast",
        },
    )
    assert env.ok, env.error_message
    assert "reference_solver" not in env.result
    assert _ledger_args(harness, "surrogate.predict_parametric_3d") == [{}]
    exact = harness.invoke(
        "surrogate.predict_parametric_3d",
        {
            "bundle_dir": "bundle",
            "parameters": bundle.spec.nominal_parameters(),
            "mode": "exact",
        },
    )
    assert not exact.ok and exact.error_code == "BACKEND_UNAVAILABLE"


# --- error mapping -------------------------------------------------------------------------


def test_a_solver_that_is_not_installed_maps_to_backend_unavailable_with_its_hint() -> (
    None
):
    code, hint, nxt = _error_recovery(
        ReferenceSolverUnavailableError("calculix-ccx", "Install it.")
    )
    assert code == "BACKEND_UNAVAILABLE" and "Install it." in hint
    assert "validate.list_reference_solvers" in nxt
    code2, hint2, _ = _error_recovery(
        OracleUnavailableError("calculix-ccx", "ccx", "Put ccx on PATH.")
    )
    assert code2 == "BACKEND_UNAVAILABLE" and "Put ccx on PATH." in hint2
    assert (
        ExternalSolverConfig(executable="ccx").executable == "ccx"
    )  # unchanged public config
    assert stat.S_ISREG(Path(__file__).stat().st_mode)


# --- the command line ----------------------------------------------------------------------


def test_the_doctor_lists_every_reference_solver(
    capsys: pytest.CaptureFixture[str],
) -> None:
    from piginot.cli import EXIT_OK, main

    assert main(["doctor"]) == EXIT_OK
    solvers = json.loads(capsys.readouterr().out)["reference_solvers"]
    assert [s["id"] for s in solvers][0] == "formamech-fem-3d"
    assert {s["id"] for s in solvers} >= {
        "calculix-ccx",
        "abaqus-cli",
        "dolfinx-subprocess",
    }
    assert all(
        {"status", "reason", "version", "executable_path"} <= set(s) for s in solvers
    )


def test_the_command_line_only_accepts_known_solver_identifiers(
    trained: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    from piginot.cli import main

    with pytest.raises(SystemExit) as stop:
        main(
            [
                "cad",
                "parametric-3d",
                "qualify",
                str(trained),
                "--reference-solver",
                "/usr/bin/ccx",
            ]
        )
    assert stop.value.code == 2
    assert "invalid choice" in capsys.readouterr().err


def test_a_solver_that_can_not_be_used_refuses_before_any_solve_and_writes_no_claim(
    trained: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    from piginot.cli import main

    bundle = tmp_path / "bundle"
    shutil.copytree(trained, bundle)
    argv = [
        "cad",
        "parametric-3d",
        "qualify",
        str(bundle),
        "--count",
        "1",
        "--reference-solver",
        "abaqus-cli",
    ]
    assert main(argv) == 2
    err = capsys.readouterr().err
    assert "REFUSED" in err and "licensed Abaqus" in err
    assert not (bundle / QUALIFICATION_NAME).exists()


@needs_ccx
def test_the_command_line_qualifies_and_predicts_against_real_calculix(
    trained: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    from piginot.cli import main
    from piginot.training.parametric_3d_engine import load_parametric_3d_bundle

    bundle = tmp_path / "bundle"
    shutil.copytree(trained, bundle)
    qualify = [
        "cad", "parametric-3d", "qualify", str(bundle), "--count", "2",
        "--max-disp-error", "0.5", "--reference-solver", "calculix-ccx",
    ]  # fmt: skip
    assert main(qualify) == 0
    doc = json.loads(capsys.readouterr().out)
    assert doc["reference_solver"]["id"] == "calculix-ccx"
    sidecar = json.loads((bundle / QUALIFICATION_NAME).read_text(encoding="utf-8"))
    assert sidecar["reference_solver"]["id"] == "calculix-ccx"

    params = tmp_path / "params.json"
    params.write_text(
        json.dumps(load_parametric_3d_bundle(bundle).spec.nominal_parameters()),
        encoding="utf-8",
    )
    predict = [
        "cad", "parametric-3d", "predict", str(bundle), "--cad-params", str(params),
        "--mode", "exact", "--reference-solver", "calculix-ccx",
    ]  # fmt: skip
    assert main(predict) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["reference_solver"]["id"] == "calculix-ccx"
    assert (
        out["trust_receipt"]["artifact_digests"]["solver_backend_id"] == "calculix-ccx"
    )
