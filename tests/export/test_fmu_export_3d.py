"""Parametric 3D bundles: inspection, qualification sidecar, and the embedded-bundle FMU."""

from __future__ import annotations

import json
import shutil
import zipfile
from pathlib import Path
from typing import Any

import pytest

from piginot.export import (
    FMU_3D_MANIFEST_SCHEMA,
    Parametric3DFmuInstance,
    evaluate_parametric_3d_fmu_step,
    export_parametric_3d_to_fmu,
)
from piginot.harness import FormaMechAgentHarness, HarnessBudget
from piginot.training.parametric_3d_bundle_info import (
    QUALIFICATION_NAME,
    inspect_parametric_3d_bundle,
    is_parametric_3d_bundle,
    read_qualification,
    write_qualification,
)
from piginot.training.parametric_3d_engine import (
    PARAMETRIC_3D_QUALIFICATION_SCHEMA,
    Parametric3DQualificationReport,
    load_parametric_3d_bundle,
)


@pytest.fixture(scope="module")
def trained(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, str]:
    """One tiny trained 3D bundle, shared read-only by the tests (copied per test)."""
    ws = tmp_path_factory.mktemp("p3d-ws")
    h = FormaMechAgentHarness(ws, budget=HarnessBudget(max_fem_solves=64))
    env = h.invoke(
        "surrogate.train_parametric_3d",
        {"output_dir": "bundle", "train_count": 2, "epochs": 2, "mesh_size_mm": 10.0},
    )
    assert env.ok, env.error_code
    return ws / "bundle", load_parametric_3d_bundle(ws / "bundle").bundle_hash


@pytest.fixture
def bundle_dir(trained: tuple[Path, str], tmp_path: Path) -> Path:
    out = tmp_path / "bundle"
    shutil.copytree(trained[0], out)
    return out


def _passing_report(bundle_hash: str) -> Parametric3DQualificationReport:
    return Parametric3DQualificationReport(
        bundle_hash=bundle_hash,
        passed=True,
        granted_claim_level="HOLDOUT_VERIFIED",
        holdout_count=3,
        ood_probe_count=2,
        ood_refusal_rate=1.0,
        mean_displacement_rel_l2=0.08,
        max_displacement_rel_l2=0.11,
        reason="passed",
        mean_error_limit=0.25,
    )


def test_detects_and_inspects_a_3d_bundle(
    bundle_dir: Path, trained: tuple[Path, str]
) -> None:
    assert is_parametric_3d_bundle(bundle_dir)
    assert not is_parametric_3d_bundle(bundle_dir / "weights.safetensors")
    info = inspect_parametric_3d_bundle(bundle_dir)
    assert info["integrity"] == "verified"
    assert info["bundle_hash"] == trained[1]
    assert info["claim_level"] == "NOT_VERIFIED"  # earned only by qualification
    assert info["qualification"] is None
    names = [p["name"] for p in info["envelope"]["parameters"]]
    assert {"lx", "ly", "hole_radius"} <= set(names)
    assert {"bundle.json", "weights.safetensors"} <= set(info["files"])
    assert "not experimental validation" in info["scope"]


def test_tampered_weights_fail_inspection_and_export(
    bundle_dir: Path, tmp_path: Path
) -> None:
    weights = bundle_dir / "weights.safetensors"
    weights.write_bytes(weights.read_bytes()[:-1] + b"\x00")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        inspect_parametric_3d_bundle(bundle_dir)
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        export_parametric_3d_to_fmu(bundle_dir, tmp_path / "x.fmu")
    assert not (tmp_path / "x.fmu").exists()


def test_qualification_sidecar_is_bound_to_the_bundle_hash(
    bundle_dir: Path, trained: tuple[Path, str]
) -> None:
    bundle_hash = trained[1]
    write_qualification(bundle_dir, _passing_report(bundle_hash).document())
    doc, why = read_qualification(bundle_dir, bundle_hash=bundle_hash)
    assert (
        why is None
        and doc is not None
        and doc["schema"] == PARAMETRIC_3D_QUALIFICATION_SCHEMA
    )

    info = inspect_parametric_3d_bundle(bundle_dir)
    assert info["claim_level"] == "HOLDOUT_VERIFIED"
    assert info["qualification"]["mean_displacement_rel_l2"] == pytest.approx(0.08)
    assert info["qualification"]["mean_error_limit"] == pytest.approx(0.25)
    # The bundle's own hashes are untouched by qualifying it.
    assert info["bundle_hash"] == bundle_hash

    other, why = read_qualification(bundle_dir, bundle_hash="0" * 64)
    assert other is None and why == "qualification report belongs to a different bundle"


def test_failed_qualification_grants_nothing(
    bundle_dir: Path, trained: tuple[Path, str]
) -> None:
    failed = Parametric3DQualificationReport(
        bundle_hash=trained[1],
        passed=False,
        granted_claim_level="NOT_VERIFIED",
        holdout_count=3,
        ood_probe_count=2,
        ood_refusal_rate=1.0,
        mean_displacement_rel_l2=0.9,
        max_displacement_rel_l2=1.4,
        reason="mean_disp_err=0.9000 (limit 0.2500)",
    )
    write_qualification(bundle_dir, failed.document())
    info = inspect_parametric_3d_bundle(bundle_dir)
    assert info["claim_level"] == "NOT_VERIFIED"
    assert info["qualification"]["passed"] is False


def test_unevaluable_holdout_report_still_serialises() -> None:
    """A holdout the surrogate refused has no error figure; the report must still hash."""
    report = Parametric3DQualificationReport(
        bundle_hash="a" * 64,
        passed=False,
        granted_claim_level="NOT_VERIFIED",
        holdout_count=3,
        ood_probe_count=0,
        ood_refusal_rate=0.0,
        mean_displacement_rel_l2=float("inf"),
        max_displacement_rel_l2=float("inf"),
        reason="in-envelope holdout failed",
    )
    doc = report.document()
    assert (
        doc["mean_displacement_rel_l2"] is None
        and doc["max_displacement_rel_l2"] is None
    )
    assert len(report.manifest_hash) == 64


def _read_zip(path: Path) -> dict[str, bytes]:
    with zipfile.ZipFile(path) as zf:
        return {n: zf.read(n) for n in zf.namelist()}


def test_fmu_embeds_the_bundle_and_carries_the_claim(
    bundle_dir: Path, trained: tuple[Path, str], tmp_path: Path
) -> None:
    write_qualification(bundle_dir, _passing_report(trained[1]).document())
    out = tmp_path / "model.fmu"
    res = export_parametric_3d_to_fmu(bundle_dir, out)
    assert res.fmu_path == out and res.includes_onnx is False
    assert {"lx", "ly", "hole_radius"} <= set(res.input_variables)
    assert {
        "in_envelope",
        "admissible",
        "max_displacement_mm",
        "peak_von_mises_mpa",
    } <= set(res.output_variables)

    files = _read_zip(out)
    assert {
        "modelDescription.xml",
        "resources/fmu_manifest.json",
        "resources/runner.py",
        "resources/bundle/bundle.json",
        "resources/bundle/weights.safetensors",
        "resources/qualification.json",
    } <= set(files)
    manifest = json.loads(files["resources/fmu_manifest.json"])
    assert manifest["schema"] == FMU_3D_MANIFEST_SCHEMA
    assert manifest["bundle_hash"] == trained[1]
    assert (
        manifest["claim_level"] == "HOLDOUT_VERIFIED" and manifest["qualified"] is True
    )
    assert manifest["epistemic_scope"]["experimental_validation"] is False
    summary = manifest["qualification_summary"]
    assert summary["mean_displacement_rel_l2"] == pytest.approx(0.08)
    assert summary["mean_error_limit"] == pytest.approx(0.25)
    xml = files["modelDescription.xml"].decode()
    assert 'min="' in xml and 'max="' in xml  # the envelope is part of the interface
    assert "HOLDOUT_VERIFIED" in xml


def test_fmu_without_qualification_says_not_verified(
    bundle_dir: Path, tmp_path: Path
) -> None:
    out = tmp_path / "model.fmu"
    export_parametric_3d_to_fmu(bundle_dir, out)
    manifest = Parametric3DFmuInstance(out).manifest
    assert manifest["claim_level"] == "NOT_VERIFIED" and manifest["qualified"] is False
    assert "resources/qualification.json" not in _read_zip(out)


def test_explicit_qualification_for_another_bundle_is_refused(
    bundle_dir: Path, tmp_path: Path
) -> None:
    wrong = tmp_path / "q.json"
    wrong.write_text(json.dumps(_passing_report("f" * 64).document()))
    with pytest.raises(ValueError, match="different bundle"):
        export_parametric_3d_to_fmu(
            bundle_dir, tmp_path / "m.fmu", qualification_path=wrong
        )


def test_fmu_step_is_inside_or_refused_never_invented(
    bundle_dir: Path, tmp_path: Path
) -> None:
    out = tmp_path / "model.fmu"
    export_parametric_3d_to_fmu(bundle_dir, out)
    step = evaluate_parametric_3d_fmu_step(out, {})
    assert step.in_envelope == (step.serving_path != "refused")
    if step.in_envelope:
        assert step.max_displacement_mm > 0.0 and step.volume_mm3 > 0.0
        assert step.receipt_sha256
    else:
        assert step.max_displacement_mm == 0.0 and not step.admissible


def test_fmu_refuses_outside_the_envelope_without_predicting(
    bundle_dir: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    out = tmp_path / "model.fmu"
    export_parametric_3d_to_fmu(bundle_dir, out)
    import piginot.training.parametric_3d_engine as engine

    def boom(*_a: Any, **_k: Any) -> None:
        raise AssertionError("an out-of-envelope design must not reach the surrogate")

    monkeypatch.setattr(engine, "predict_parametric_3d", boom)
    info = inspect_parametric_3d_bundle(bundle_dir)
    lx = next(p for p in info["envelope"]["parameters"] if p["name"] == "lx")
    step = evaluate_parametric_3d_fmu_step(out, {"lx": lx["upper"] * 2.0})
    assert step.in_envelope is False and step.admissible is False
    assert step.serving_path == "refused" and "lx" in step.reason
    assert step.max_displacement_mm == 0.0 and step.min_det_f == 0.0


def test_fmu_lifecycle_and_input_validation(bundle_dir: Path, tmp_path: Path) -> None:
    out = tmp_path / "model.fmu"
    export_parametric_3d_to_fmu(bundle_dir, out)
    inst = Parametric3DFmuInstance(out)
    assert inst.state == "INSTANTIATED"
    with pytest.raises(ValueError, match="requires STEP_MODE"):
        inst.do_step(0.0, 0.1)
    with pytest.raises(ValueError, match="before initialization"):
        inst.get_outputs()
    inst.enter_initialization_mode()
    inst.exit_initialization_mode()
    assert inst.state == "STEP_MODE"
    with pytest.raises(KeyError, match="unknown FMU input"):
        inst.set_float64("nope", 1.0)
    with pytest.raises(ValueError, match="finite"):
        inst.set_float64("lx", float("nan"))
    with pytest.raises(ValueError, match="step_size"):
        inst.do_step(0.0, 0.0)
    inst.terminate()
    with pytest.raises(ValueError, match="already TERMINATED"):
        inst.terminate()


def test_tampered_fmu_is_rejected_on_open(bundle_dir: Path, tmp_path: Path) -> None:
    out = tmp_path / "model.fmu"
    export_parametric_3d_to_fmu(bundle_dir, out)
    files = _read_zip(out)
    files["resources/bundle/weights.safetensors"] += b"\x00"
    bad = tmp_path / "bad.fmu"
    with zipfile.ZipFile(bad, "w") as zf:
        for name, data in files.items():
            zf.writestr(name, data)
    with pytest.raises(ValueError, match="does not match its recorded SHA-256"):
        Parametric3DFmuInstance(bad)


# --- through the harness: what the Workbench and agents actually call --------------------


def test_harness_inspect_and_export_accept_3d_bundles(
    trained: tuple[Path, str], tmp_path: Path
) -> None:
    ws = tmp_path / "ws"
    shutil.copytree(trained[0], ws / "bundle")
    h = FormaMechAgentHarness(ws, budget=HarnessBudget(max_fem_solves=8))

    insp = h.invoke("surrogate.inspect_bundle", {"bundle_path": "bundle"})
    assert insp.ok and insp.result["format"] == "formamech.parametric-3d-bundle-v1"

    exp = h.invoke(
        "export.fmu", {"bundle_path": "bundle", "output_path": "out/model.fmu"}
    )
    assert exp.ok, exp.error_code
    assert (
        exp.result["format"] == "parametric-3d" and exp.result["embeds_bundle"] is True
    )
    assert exp.result["claim_level"] == "NOT_VERIFIED"
    assert (ws / "out" / "model.fmu").is_file()
    assert exp.receipt_sha256 == exp.result["fmu_sha256"]

    v = h.invoke("governance.verify_session_ledger", {})
    assert v.ok and v.result["verified"] is True


def test_harness_qualify_writes_a_bound_sidecar_and_spends_solves(
    trained: tuple[Path, str], tmp_path: Path
) -> None:
    ws = tmp_path / "ws"
    shutil.copytree(trained[0], ws / "bundle")
    h = FormaMechAgentHarness(ws, budget=HarnessBudget(max_fem_solves=8))

    dry = h.invoke(
        "surrogate.qualify_parametric_3d", {"bundle_dir": "bundle"}, dry_run=True
    )
    assert dry.ok

    env = h.invoke(
        "surrogate.qualify_parametric_3d", {"bundle_dir": "bundle", "holdout_count": 1}
    )
    assert env.ok, env.error_code
    assert h.fem_solves_used == 1
    result = env.result
    assert result["bundle_hash"] == trained[1]
    assert result["mean_error_limit"] == pytest.approx(0.25)
    assert result["claim_level"] == (
        "HOLDOUT_VERIFIED" if result["passed"] else "NOT_VERIFIED"
    )
    assert (ws / "bundle" / QUALIFICATION_NAME).is_file()
    assert any(p.endswith(QUALIFICATION_NAME) for p in env.artifact_paths)

    # Whatever it earned (a tiny bundle may well fail), inspect and the FMU report the same claim.
    insp = h.invoke("surrogate.inspect_bundle", {"bundle_path": "bundle"})
    assert insp.result["claim_level"] == result["claim_level"]
    exp = h.invoke("export.fmu", {"bundle_path": "bundle", "output_path": "m.fmu"})
    assert exp.result["claim_level"] == result["claim_level"]


def test_harness_refuses_qualification_beyond_the_solve_budget(
    trained: tuple[Path, str], tmp_path: Path
) -> None:
    ws = tmp_path / "ws"
    shutil.copytree(trained[0], ws / "bundle")
    h = FormaMechAgentHarness(ws, budget=HarnessBudget(max_fem_solves=1))
    env = h.invoke(
        "surrogate.qualify_parametric_3d", {"bundle_dir": "bundle", "holdout_count": 3}
    )
    assert not env.ok
    assert not (ws / "bundle" / QUALIFICATION_NAME).exists()


# --- the command line ----------------------------------------------------------------------


def test_cli_exports_a_3d_bundle_and_can_require_the_qualification(
    bundle_dir: Path,
    trained: tuple[Path, str],
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    from piginot.cli import EXIT_ERROR, EXIT_OK, EXIT_REFUSED, main

    out = tmp_path / "cli.fmu"
    base = ["export", "fmu", str(bundle_dir), "--output", str(out)]
    # Not qualified: --require-qualified refuses and writes nothing.
    assert main([*base, "--require-qualified"]) == EXIT_REFUSED
    assert "has not passed qualification" in capsys.readouterr().err
    assert not out.exists()
    assert main([*base, "--include-onnx"]) == EXIT_ERROR

    write_qualification(bundle_dir, _passing_report(trained[1]).document())
    assert main([*base, "--require-qualified"]) == EXIT_OK
    assert Parametric3DFmuInstance(out).manifest["claim_level"] == "HOLDOUT_VERIFIED"
    assert json.loads(capsys.readouterr().out)["fmu_path"] == str(out)


def test_cli_qualify_writes_the_sidecar_beside_the_bundle(bundle_dir: Path) -> None:
    from piginot.cli import main

    assert not (bundle_dir / QUALIFICATION_NAME).exists()
    main(
        ["cad", "parametric-3d", "qualify", str(bundle_dir), "--count", "1"]
    )  # exit 2 if it fails
    doc, why = read_qualification(
        bundle_dir, bundle_hash=inspect_parametric_3d_bundle(bundle_dir)["bundle_hash"]
    )
    assert why is None and doc is not None
    assert doc["mean_error_limit"] == pytest.approx(
        0.25
    )  # the CLI default, as in the harness
