"""export.c99_edge_runtime: a trained 3D surrogate distilled into C99 through the harness."""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any

import pytest

from piginot.harness import FormaMechAgentHarness, HarnessBudget
from piginot.training.parametric_3d_bundle_info import RED_TEAM_NAME
from piginot.workbench_api.pages import page_for

CAP = "export.c99_edge_runtime"
FIXTURE = (
    Path(__file__).resolve().parents[2]
    / "frontend"
    / "workbench"
    / "src"
    / "__tests__"
    / "edgeRuntime.fixture.json"
)
# Keyed by output name, reason or machine field rather than by schema.
_NAMED_KEYS = {"refusal_reasons", "machine", "qualification", "efmi", "latency"}
_SMALL = {"samples": 48, "calibration": 30, "name": "plate", "guard_limit": 0.03}


@pytest.fixture(scope="module")
def trained(tmp_path_factory: pytest.TempPathFactory) -> Path:
    ws = tmp_path_factory.mktemp("edge-ws")
    h = FormaMechAgentHarness(ws, budget=HarnessBudget(max_fem_solves=16))
    env = h.invoke(
        "surrogate.train_parametric_3d",
        {"output_dir": "bundle", "train_count": 4, "epochs": 2, "mesh_size_mm": 10.0},
    )
    assert env.ok, env.error_code
    return ws / "bundle"


@pytest.fixture(scope="module")
def exported(trained: Path) -> tuple[FormaMechAgentHarness, dict[str, Any]]:
    h = FormaMechAgentHarness(trained.parent)
    env = h.invoke(CAP, {"bundle_path": "bundle", **_SMALL})
    assert env.ok, env.document().get("error_message")
    assert env.result is not None
    doc = env.document()
    return h, {"result": dict(env.result), "envelope": doc}


def _workspace(trained: Path, tmp_path: Path) -> Path:
    shutil.copytree(trained, tmp_path / "bundle")
    return tmp_path


def _keys(doc: Any, prefix: str = "") -> set[str]:
    out: set[str] = set()
    if isinstance(doc, dict):
        for k, v in doc.items():
            out.add(prefix + k)
            if k not in _NAMED_KEYS:
                out |= _keys(v, prefix + k + ".")
    elif isinstance(doc, list) and doc and isinstance(doc[0], dict):
        out |= _keys(doc[0], prefix + "[].")
    return out


def test_registered_on_the_deliver_page_as_a_surrogate_cost(tmp_path: Path) -> None:
    h = FormaMechAgentHarness(tmp_path)
    spec, _handler = h.registry.get(CAP)
    assert spec.cost_class.value == "SURROGATE"
    assert spec.default_fem_solves == 0
    assert "not experimental validation" in spec.epistemic_scope
    assert page_for(CAP) == "deliver"


def test_export_carries_the_bundle_claim_and_records_every_file(
    exported: tuple[FormaMechAgentHarness, dict[str, Any]], trained: Path
) -> None:
    h, out = exported
    r, env = out["result"], out["envelope"]
    from piginot.training.parametric_3d_bundle_info import (  # noqa: PLC0415
        inspect_parametric_3d_bundle,
    )

    info = inspect_parametric_3d_bundle(trained)
    assert r["claim_level"] == info["claim_level"]
    assert r["bundle_manifest_sha256"] == info["manifest_sha256"]
    assert [i["name"] for i in r["inputs"]] == [
        p["name"] for p in info["envelope"]["parameters"]
    ]
    assert all(i["unit"] == "mm" for i in r["inputs"])
    assert [o["name"] for o in r["outputs"]] == [
        "peak_von_mises_mpa",
        "max_displacement_mm",
    ]
    assert env["receipt_sha256"] == r["manifest_sha256"]
    assert r["output_dir"] == "exports/c99/plate"
    recorded = set(env["artifact_paths"])
    assert r["manifest_path"] in recorded
    for f in r["files"]:
        assert f"{r['output_dir']}/{f['path']}" in recorded
    assert (h.workspace_root / r["manifest_path"]).is_file()
    # No FEM is spent: the surrogate's fast path serves every design.
    assert h.fem_solves_used == 0
    assert r["runtime"]["zero_heap_verified"] is True
    assert r["parity"]["passed"] is True


def test_refusals_of_the_surrogate_are_reported_not_hidden(
    exported: tuple[FormaMechAgentHarness, dict[str, Any]],
) -> None:
    r = exported[1]["result"]
    g, d = r["guard"], r["distillation"]
    assert g["surrogate_refused"] == d["training_refused"] + d["calibration_refused"]
    assert sum(g["refusal_reasons"].values()) == g["surrogate_refused"]
    assert 0 <= g["refused_admitted_by_guard"] <= g["surrogate_refused"]
    if g["refused_admitted_by_guard"]:
        assert any("where the surrogate would not" in w for w in r["warnings"])
    if r["claim_level"] == "NOT_VERIFIED":
        assert any("not qualified" in w for w in r["warnings"])


def test_a_folder_that_is_not_a_bundle_is_refused(tmp_path: Path) -> None:
    (tmp_path / "empty").mkdir()
    env = FormaMechAgentHarness(tmp_path).invoke(CAP, {"bundle_path": "empty"})
    assert not env.ok
    assert env.error_code == "RESOURCE_NOT_FOUND"


def test_paths_outside_the_workspace_are_refused(trained: Path, tmp_path: Path) -> None:
    ws = _workspace(trained, tmp_path)
    h = FormaMechAgentHarness(ws)
    env = h.invoke(CAP, {"bundle_path": "bundle", "output_dir": "../outside"})
    assert not env.ok
    assert env.error_code == "SANDBOX_VIOLATION"


def test_a_broken_red_team_report_blocks_the_export(
    trained: Path, tmp_path: Path
) -> None:
    ws = _workspace(trained, tmp_path)
    (ws / "bundle" / RED_TEAM_NAME).write_text(
        '{"schema": "tampered"}', encoding="utf-8"
    )
    env = FormaMechAgentHarness(ws).invoke(CAP, {"bundle_path": "bundle", **_SMALL})
    assert not env.ok
    assert env.error_code == "RED_TEAM_REPORT_INVALID"
    assert not (ws / "exports").exists()


def test_bad_arguments_are_refused_before_any_prediction(
    trained: Path, tmp_path: Path
) -> None:
    h = FormaMechAgentHarness(_workspace(trained, tmp_path))
    for args in (
        {"bundle_path": "bundle", "outputs": ["stress"]},
        {"bundle_path": "bundle", "name": "1bad"},
        {"bundle_path": "bundle", "control_rate_hz": 0},
        {"bundle_path": "bundle", "samples": 4},
    ):
        env = h.invoke(CAP, args)
        assert not env.ok
        assert env.error_code == "INVALID_ARGUMENTS", args


def test_the_frontend_fixture_has_the_fields_the_export_returns(
    exported: tuple[FormaMechAgentHarness, dict[str, Any]],
) -> None:
    """The Workbench view is tested on ``edgeRuntime.fixture.json``; keep it in step.

    If this fails after a change to the result, regenerate the fixture from the same call and
    update the types in ``frontend/workbench/src/lib/edgeRuntime.ts``.
    """
    fixture = json.loads(FIXTURE.read_text(encoding="utf-8"))
    current = exported[1]["result"]
    assert _keys(fixture) == _keys(current)
    assert fixture["schema"] == current["schema"]


def test_a_parity_failure_refuses_with_its_own_code(
    trained: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from piginot.export import c99_edge_distill as edge  # noqa: PLC0415
    from piginot.export.c99_codegen import C99ParityReport  # noqa: PLC0415

    def mismatch(*_args: object, **_kw: object) -> C99ParityReport:
        return C99ParityReport(False, 0.5, 0.1, 0.2, 1e-8, 32, "gcc", "0" * 64)

    monkeypatch.setattr(edge, "verify_c99_parity", mismatch)
    ws = _workspace(trained, tmp_path)
    env = FormaMechAgentHarness(ws).invoke(CAP, {"bundle_path": "bundle", **_SMALL})
    assert not env.ok
    assert env.error_code == "C99_PARITY_FAILED"
    assert "no C was exported" in env.recovery_hint
    assert not (ws / "exports" / "c99" / "plate" / "c99").exists()
