"""Red-team search for parametric 3D bundles: protocol, receipts, fences and every surface."""

from __future__ import annotations

import hashlib
import json
import shutil
import zipfile
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from piginot.contracts import canonical_json_bytes
from piginot.export import export_parametric_3d_to_fmu
from piginot.export.fmu_export_3d import (
    Parametric3DFmuInstance,
    evaluate_parametric_3d_fmu_step,
)
from piginot.harness import FormaMechAgentHarness, HarnessBudget
from piginot.mcp_server import FormaMechMcpServer
from piginot.training.parametric_3d_bundle_info import (
    NOT_VERIFIED,
    RED_TEAM_NAME,
    RedTeamReportInvalid,
    claim_at_design,
    inspect_parametric_3d_bundle,
    read_red_team,
    write_red_team,
)
from piginot.training.parametric_3d_engine import (
    Parametric3DBundle,
    load_parametric_3d_bundle,
)
from piginot.training.parametric_3d_red_team import (
    PARAMETRIC_3D_RED_TEAM_SCHEMA,
    RED_TEAM_COUNTEREXAMPLE_SCHEMA,
    ProbeStatus,
    RedTeamConfig,
    RedTeamVerdict,
    _LogErrorGP,
    fence_containing,
    red_team_parametric_3d,
)

# Small searches: the fixture surrogate is trained for seconds, so it is far from FEM
# and every search finds counterexamples quickly.
_SMALL: dict[str, Any] = {"fem_budget": 3, "screen_count": 8}


@pytest.fixture(scope="module")
def trained(
    tmp_path_factory: pytest.TempPathFactory,
) -> tuple[Path, Parametric3DBundle]:
    ws = tmp_path_factory.mktemp("p3d-red-team-ws")
    h = FormaMechAgentHarness(ws, budget=HarnessBudget(max_fem_solves=64))
    env = h.invoke(
        "surrogate.train_parametric_3d",
        {"output_dir": "bundle", "train_count": 4, "epochs": 2, "mesh_size_mm": 10.0},
    )
    assert env.ok, env.error_code
    return ws / "bundle", load_parametric_3d_bundle(ws / "bundle")


@pytest.fixture(scope="module")
def searched(trained: tuple[Path, Parametric3DBundle]) -> Any:
    return red_team_parametric_3d(trained[1], config=RedTeamConfig(**_SMALL))


def _workspace(trained: tuple[Path, Parametric3DBundle], tmp_path: Path) -> Path:
    ws = tmp_path / "ws"
    shutil.copytree(trained[0], ws / "bundle")
    return ws


# --- protocol ------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "kwargs",
    [
        {"fem_budget": 0},
        {"fem_budget": 65},
        {"screen_count": 4},
        {"seed": -1},
        {"max_field_error": 0.0},
        {"max_peak_stress_error": float("nan")},
        {"fence_half_width": 0.6},
        {"proposed_designs": ({"lx": float("inf")},)},
        {"proposed_designs": tuple({"lx": 20.0} for _ in range(17))},
    ],
)
def test_config_refuses_an_undeclared_or_impossible_protocol(
    kwargs: dict[str, Any],
) -> None:
    with pytest.raises(ValueError):
        RedTeamConfig(**kwargs)


def test_the_gaussian_process_bound_is_highest_where_the_error_was_high() -> None:
    x = np.array([[0.1, 0.1], [0.9, 0.9], [0.5, 0.1]])
    y = np.log(np.array([0.05, 2.0, 0.1]))
    gp = _LogErrorGP(x, y)
    q = np.array([[0.85, 0.85], [0.15, 0.15]])
    ucb = gp.ucb(q, 2.0)
    assert ucb[0] > ucb[1]


# --- fences and the claim at a design ------------------------------------------------------


def _doc_with_fence() -> dict[str, Any]:
    return {
        "schema": PARAMETRIC_3D_RED_TEAM_SCHEMA,
        "bundle_hash": "b" * 64,
        "fences": [
            {
                "counterexample_id": "cx-01",
                "lower": {"a": 1.0, "b": 10.0},
                "upper": {"a": 2.0, "b": 20.0},
            }
        ],
    }


def test_a_fence_holds_a_design_only_when_every_parameter_is_inside() -> None:
    doc = _doc_with_fence()
    assert fence_containing(doc, {"a": 1.5, "b": 15.0}) is not None
    assert fence_containing(doc, {"a": 1.0, "b": 20.0}) is not None  # closed box
    assert fence_containing(doc, {"a": 2.5, "b": 15.0}) is None
    assert fence_containing(doc, {"a": 1.5}) is None  # a missing parameter is outside
    assert fence_containing(None, {"a": 1.5, "b": 15.0}) is None


def test_a_fence_lowers_the_claim_and_nothing_ever_raises_it() -> None:
    passed = {"passed": True, "granted_claim_level": "HOLDOUT_VERIFIED"}
    doc = _doc_with_fence()
    claim, fence = claim_at_design(passed, doc, {"a": 1.5, "b": 15.0})
    assert claim == NOT_VERIFIED and fence is not None
    assert fence["counterexample_id"] == "cx-01"
    claim, fence = claim_at_design(passed, doc, {"a": 5.0, "b": 15.0})
    assert claim == "HOLDOUT_VERIFIED" and fence is None
    # A search with no fences never lifts an unqualified bundle.
    claim, _ = claim_at_design(None, {**doc, "fences": []}, {"a": 1.5, "b": 15.0})
    assert claim == NOT_VERIFIED


# --- the search ----------------------------------------------------------------------------


def test_search_finds_counterexamples_on_an_undertrained_surrogate(
    searched: Any, trained: tuple[Path, Parametric3DBundle]
) -> None:
    doc = searched.document()
    assert doc["schema"] == PARAMETRIC_3D_RED_TEAM_SCHEMA
    assert doc["bundle_hash"] == trained[1].bundle_hash
    assert searched.verdict is RedTeamVerdict.COUNTEREXAMPLES_FOUND
    assert 1 <= len(doc["probes"]) <= _SMALL["fem_budget"]
    assert doc["reference_solver"]["id"] == "formamech-fem-3d"
    tol = doc["config"]["tolerances"]
    for probe in doc["probes"]:
        if probe["status"] == ProbeStatus.COUNTEREXAMPLE.value:
            ratios = [v / tol[k] for k, v in probe["errors"].items() if v is not None]
            assert max(ratios) > 1.0
            assert probe["score"] == pytest.approx(max(ratios))
    assert len(doc["counterexamples"]) == len(doc["fences"])
    assert doc["summary"]["counterexamples"] == len(doc["counterexamples"])


def test_every_counterexample_carries_a_receipt_that_hashes_its_own_body(
    searched: Any, trained: tuple[Path, Parametric3DBundle]
) -> None:
    for cx in searched.document()["counterexamples"]:
        body = {k: v for k, v in cx.items() if k != "sha256"}
        assert cx["schema"] == RED_TEAM_COUNTEREXAMPLE_SCHEMA
        assert cx["bundle_hash"] == trained[1].bundle_hash
        assert hashlib.sha256(canonical_json_bytes(body)).hexdigest() == cx["sha256"]


def test_each_fence_holds_its_counterexample_and_stays_in_the_envelope(
    searched: Any, trained: tuple[Path, Parametric3DBundle]
) -> None:
    doc = searched.document()
    spec = {p.name: p for p in trained[1].spec.parameters}
    for cx, fence in zip(doc["counterexamples"], doc["fences"], strict=True):
        assert fence["counterexample_id"] == cx["id"]
        assert fence_containing(doc, cx["parameters"]) is not None
        for name, p in spec.items():
            assert p.lower <= fence["lower"][name] <= fence["upper"][name] <= p.upper


def test_once_a_region_is_fenced_the_budget_goes_elsewhere(
    trained: tuple[Path, Parametric3DBundle],
) -> None:
    rep = red_team_parametric_3d(
        trained[1], config=RedTeamConfig(fem_budget=4, screen_count=16)
    )
    doc = rep.document()
    half = doc["config"]["fence_half_width"]
    centres: list[np.ndarray] = []
    for probe in doc["probes"]:
        x = np.asarray(probe["normalized"])
        assert not any(np.all(np.abs(x - c) <= half) for c in centres)
        if probe["status"] == ProbeStatus.COUNTEREXAMPLE.value:
            centres.append(x)


def test_the_same_seed_gives_the_same_report(
    trained: tuple[Path, Parametric3DBundle], searched: Any
) -> None:
    again = red_team_parametric_3d(trained[1], config=RedTeamConfig(**_SMALL))
    assert again.report_hash == searched.report_hash


def test_proposed_designs_go_first_and_out_of_envelope_ones_are_recorded(
    trained: tuple[Path, Parametric3DBundle],
) -> None:
    spec = trained[1].spec
    inside = {p.name: 0.5 * (p.lower + p.upper) for p in spec.parameters}
    p0 = spec.parameters[0]
    outside = {**inside, p0.name: p0.upper * 2.0}
    rep = red_team_parametric_3d(
        trained[1],
        config=RedTeamConfig(
            fem_budget=1, screen_count=8, proposed_designs=(outside, inside)
        ),
    )
    doc = rep.document()
    assert doc["config"]["proposed_designs"][1] == pytest.approx(inside)
    rejected = doc["screen"]["proposed_outside_envelope"]
    assert len(rejected) == 1 and "outside the envelope" in rejected[0]["reason"]
    first = doc["probes"][0]
    assert first["origin"] == "proposed" and first["why"] == "proposed design"
    assert first["parameters"] == pytest.approx(inside)


def test_a_loose_tolerance_finds_nothing_and_raises_no_claim(
    trained: tuple[Path, Parametric3DBundle],
) -> None:
    rep = red_team_parametric_3d(
        trained[1],
        config=RedTeamConfig(
            fem_budget=1,
            screen_count=8,
            max_field_error=10.0,
            max_peak_stress_error=10.0,
            max_displacement_error=10.0,
        ),
    )
    doc = rep.document()
    assert rep.verdict is RedTeamVerdict.NONE_FOUND
    assert doc["fences"] == [] and doc["counterexamples"] == []
    assert "raises no claim" in doc["findings"][0]
    assert "never raises a claim" in doc["claim_effect"]


# --- sidecar binding -----------------------------------------------------------------------


def test_a_report_for_another_bundle_is_ignored(
    trained: tuple[Path, Parametric3DBundle], searched: Any, tmp_path: Path
) -> None:
    bundle = tmp_path / "bundle"
    shutil.copytree(trained[0], bundle)
    doc = searched.document()
    write_red_team(bundle, {**doc, "bundle_hash": "0" * 64})
    found, why = read_red_team(bundle, bundle_hash=trained[1].bundle_hash)
    assert found is None and why is not None and "different bundle" in why
    assert inspect_parametric_3d_bundle(bundle)["red_team"] is None


# --- harness, predictions, retraining ------------------------------------------------------


def test_harness_writes_the_sidecar_and_fences_reach_predictions(
    trained: tuple[Path, Parametric3DBundle], tmp_path: Path
) -> None:
    ws = _workspace(trained, tmp_path)
    h = FormaMechAgentHarness(ws, budget=HarnessBudget(max_fem_solves=16))
    plan = h.invoke("surrogate.red_team_3d", {"bundle_dir": "bundle"}, dry_run=True)
    assert plan.ok and h.fem_solves_used == 0
    # The dry run reports the solves the search reserves, not the spec's default 0.
    assert plan.result["estimated_fem_solves"] == RedTeamConfig().fem_budget
    assert plan.result["estimate_basis"] == "arguments"
    sized = h.invoke(
        "surrogate.red_team_3d", {"bundle_dir": "bundle", **_SMALL}, dry_run=True
    )
    assert sized.result["estimated_fem_solves"] == _SMALL["fem_budget"]

    env = h.invoke("surrogate.red_team_3d", {"bundle_dir": "bundle", **_SMALL})
    assert env.ok, env.error_code
    assert h.fem_solves_used == _SMALL["fem_budget"]  # the budget is reserved up front
    result = env.result
    assert result["verdict"] == RedTeamVerdict.COUNTEREXAMPLES_FOUND.value
    assert result["red_team_path"].endswith(RED_TEAM_NAME)
    assert (ws / "bundle" / RED_TEAM_NAME).is_file()
    assert env.receipt_sha256 == result["report_hash"]
    # Worst first; every counterexample fits (fewer than the trainer's 16).
    assert result["retrain_designs"] == [
        c["parameters"]
        for c in sorted(result["counterexamples"], key=lambda c: -c["score"])
    ]
    assert result["retrain_left_out"] == 0
    assert "surrogate.train_parametric_3d" in env.allowed_next_actions

    cx = result["counterexamples"][0]
    pred = h.invoke(
        "surrogate.predict_parametric_3d",
        {"bundle_dir": "bundle", "parameters": cx["parameters"]},
    )
    assert pred.ok, pred.error_code
    assert pred.result["earned_claim_level"] == NOT_VERIFIED
    assert pred.result["red_team_fence"]["counterexample_id"] == cx["id"]

    info = h.invoke("surrogate.inspect_bundle", {"bundle_path": "bundle"}).result
    assert info["red_team"]["verdict"] == result["verdict"]
    assert info["red_team"]["fences"] == len(result["fences"])

    retrain = h.invoke(
        "surrogate.train_parametric_3d",
        {
            "output_dir": "bundle_v2",
            "train_count": 4,
            "epochs": 2,
            "mesh_size_mm": 10.0,
            "extra_designs": result["retrain_designs"],
        },
    )
    assert retrain.ok, retrain.error_code
    assert retrain.result["extra_designs"] == len(result["retrain_designs"])
    assert retrain.result["train_count"] == 4 + len(result["retrain_designs"])
    # The manifest records the added designs, so a later retrain can keep them.
    manifest = json.loads((ws / "bundle_v2" / "bundle.json").read_text("utf-8"))
    assert manifest["extra_designs"] == [
        dict(sorted(d.items())) for d in result["retrain_designs"]
    ]
    assert "extra_designs" not in json.loads(
        (ws / "bundle" / "bundle.json").read_text("utf-8")
    )

    # Like for like: retrain_arguments names the base bundle, so the retrain repeats
    # its sampled designs, network, precision and training settings.
    assert result["retrain_arguments"] == {
        "base_bundle_dir": "bundle",
        "extra_designs": result["retrain_designs"],
    }
    base = json.loads((ws / "bundle" / "bundle.json").read_text("utf-8"))
    like = h.invoke(
        "surrogate.train_parametric_3d",
        {"output_dir": "bundle_v3", **result["retrain_arguments"]},
    )
    assert like.ok, like.error_code
    assert like.result["train_count"] == base["train_count"] + len(
        result["retrain_designs"]
    )
    assert like.result["epochs"] == len(base["loss_history"])
    assert like.result["training_mode"] == base["training_mode"]
    assert like.result["dtype"] == base["dtype"]
    assert like.result["fem_solves"] == 0
    v3 = json.loads((ws / "bundle_v3" / "bundle.json").read_text("utf-8"))
    assert v3["operator_config"] == base["operator_config"]
    assert v3["retrained_from"] == {
        "bundle_dir": "bundle",
        "bundle_hash": base["bundle_hash"],
    }
    assert v3["training"]["epochs"] == like.result["epochs"]


def test_a_refused_prediction_carries_no_claim_whatever_qualification_earned(
    trained: tuple[Path, Parametric3DBundle], tmp_path: Path
) -> None:
    from piginot.training.parametric_3d_bundle_info import write_qualification
    from piginot.training.parametric_3d_engine import (
        PARAMETRIC_3D_QUALIFICATION_SCHEMA,
    )

    ws = _workspace(trained, tmp_path)
    write_qualification(
        ws / "bundle",
        {
            "schema": PARAMETRIC_3D_QUALIFICATION_SCHEMA,
            "bundle_hash": trained[1].bundle_hash,
            "passed": True,
            "granted_claim_level": "HOLDOUT_VERIFIED",
        },
    )
    h = FormaMechAgentHarness(ws, budget=HarnessBudget(max_fem_solves=0))
    spec = trained[1].spec
    inside = {p.name: p.initial for p in spec.parameters}
    p0 = spec.parameters[0]
    far = {**inside, p0.name: p0.upper + 2.0 * (p0.upper - p0.lower)}
    ok = h.invoke(
        "surrogate.predict_parametric_3d",
        {"bundle_dir": "bundle", "parameters": inside},
    )
    assert ok.ok and ok.result["accepted"] is True
    assert ok.result["earned_claim_level"] == "HOLDOUT_VERIFIED"
    refused = h.invoke(
        "surrogate.predict_parametric_3d", {"bundle_dir": "bundle", "parameters": far}
    )
    assert refused.ok and refused.result["accepted"] is False
    assert refused.result["earned_claim_level"] == NOT_VERIFIED


def test_a_retrained_bundle_rechecks_its_base_first(
    trained: tuple[Path, Parametric3DBundle], tmp_path: Path
) -> None:
    from piginot.training.parametric_3d_bundle_info import read_lineage

    ws = _workspace(trained, tmp_path)
    assert read_lineage(ws / "bundle") is None  # a first training has no base
    h = FormaMechAgentHarness(ws, budget=HarnessBudget(max_fem_solves=16))
    first = h.invoke("surrogate.red_team_3d", {"bundle_dir": "bundle", **_SMALL})
    assert first.ok, first.error_code
    base_ids = [c["id"] for c in first.result["counterexamples"]]
    assert base_ids
    retrain = h.invoke(
        "surrogate.train_parametric_3d",
        {"output_dir": "bundle-r2", **first.result["retrain_arguments"]},
    )
    assert retrain.ok, retrain.error_code

    budget = len(base_ids) + 1
    again = h.invoke(
        "surrogate.red_team_3d",
        {"bundle_dir": "bundle-r2", "fem_budget": budget, "screen_count": 8},
    )
    assert again.ok, again.error_code
    lineage = again.result["summary"]["lineage"]
    assert lineage["base_bundle_hash"] == trained[1].bundle_hash
    assert lineage["base_available"] and lineage["base_report_available"]
    assert lineage["base_ood_threshold"] == pytest.approx(
        trained[1].ood_detector.threshold
    )
    assert lineage["ood_threshold"] > 0.0
    checked = lineage["base_counterexamples_rechecked"]
    answered = len(base_ids) - len(lineage["base_counterexamples_not_answered"])
    assert len(checked) == answered
    # The base's counterexamples come first, before the search's own designs.
    probes = again.result["probes"]
    assert [p["origin"] for p in probes[:answered]] == ["lineage"] * answered
    assert all("of the base bundle, re-checked" in p["why"] for p in probes[:answered])
    assert all(c["status"] != "NOT_PROBED" for c in checked)
    if answered:
        assert any(
            "counterexamples of the base bundle" in f for f in again.result["findings"]
        )

    # Without the base bundle the search still runs and says what it could not do.
    shutil.rmtree(ws / "bundle")
    gone = h.invoke(
        "surrogate.red_team_3d",
        {"bundle_dir": "bundle-r2", "fem_budget": 1, "screen_count": 8},
    )
    assert gone.ok, gone.error_code
    note = gone.result["summary"]["lineage"]["note"]
    assert "no longer there" in note
    assert any("no longer there" in f for f in gone.result["findings"])


def test_designs_the_base_refused_are_checked_when_retraining_widened_the_limit(
    trained: tuple[Path, Parametric3DBundle],
) -> None:
    import dataclasses

    from piginot.training.parametric_3d_red_team import RedTeamLineage

    bundle = trained[1]
    # A base whose out-of-distribution limit was far tighter: it refused every
    # design that this bundle answers.
    base = dataclasses.replace(
        bundle, ood_detector=dataclasses.replace(bundle.ood_detector, threshold=1e-6)
    )
    rep = red_team_parametric_3d(
        bundle,
        config=RedTeamConfig(fem_budget=3, screen_count=8),
        lineage=RedTeamLineage("b" * 64, base=base),
    )
    lineage = rep.document()["summary"]["lineage"]
    assert lineage["base_ood_threshold"] == pytest.approx(1e-6)
    assert lineage["newly_answered_screened"] > 0
    # A third of the budget, at least one solve, goes to them first; the rest is
    # chosen as usual (here every design is newly answered, so all count).
    whys = [p["why"] for p in rep.probes]
    newly_why = "refused by the base bundle, answered after retraining"
    assert whys[0] == newly_why and newly_why not in whys[1:]
    assert lineage["newly_answered_probed"] == len(rep.probes)
    assert rep.probes[0]["base_refused"] is True
    assert any("widened the out-of-distribution limit" in f for f in rep.findings)


def test_dry_runs_count_the_solves_a_supervised_retrain_spends(
    trained: tuple[Path, Parametric3DBundle], tmp_path: Path
) -> None:
    ws = _workspace(trained, tmp_path)
    h = FormaMechAgentHarness(ws, budget=HarnessBudget(max_fem_solves=10))
    extra = [{p.name: p.initial for p in trained[1].spec.parameters}]
    args = {"output_dir": "v2", "train_count": 6, "use_fem_supervision": True}
    plan = h.invoke(
        "surrogate.train_parametric_3d", {**args, "extra_designs": extra}, dry_run=True
    )
    assert plan.ok
    assert plan.result["estimated_fem_solves"] == 7  # 6 sampled + 1 added
    assert plan.result["budget_ok"] is True
    free = h.invoke("surrogate.train_parametric_3d", {"output_dir": "v2"}, dry_run=True)
    assert free.result["estimated_fem_solves"] == 0
    over = h.invoke(
        "surrogate.train_parametric_3d",
        {"base_bundle_dir": "bundle", "use_fem_supervision": True, "train_count": 12},
        dry_run=True,
    )
    assert over.result["estimated_fem_solves"] == 12
    assert over.result["budget_ok"] is False
    exact = h.invoke(
        "surrogate.predict_parametric_3d",
        {"bundle_dir": "bundle", "parameters": extra[0], "mode": "exact"},
        dry_run=True,
    )
    assert exact.result["estimated_fem_solves"] == 1
    assert h.fem_solves_used == 0


@pytest.mark.parametrize(
    ("args", "needle"),
    [
        ({"mesh_size_mm": 9.0}, "mesh_size_mm"),
        ({"youngs_modulus_mpa": 20.0}, "youngs_modulus_mpa"),
        ({"output_dir": "bundle"}, "base bundle's folder"),
    ],
)
def test_a_like_for_like_retrain_refuses_settings_that_would_differ(
    trained: tuple[Path, Parametric3DBundle],
    tmp_path: Path,
    args: dict[str, Any],
    needle: str,
) -> None:
    ws = _workspace(trained, tmp_path)
    h = FormaMechAgentHarness(ws, budget=HarnessBudget(max_fem_solves=4))
    env = h.invoke(
        "surrogate.train_parametric_3d",
        {"output_dir": "v2", "base_bundle_dir": "bundle", "epochs": 1, **args},
    )
    assert not env.ok
    assert needle in (env.error_message or "")
    assert h.fem_solves_used == 0


def test_harness_refuses_a_search_beyond_the_solve_budget(
    trained: tuple[Path, Parametric3DBundle], tmp_path: Path
) -> None:
    ws = _workspace(trained, tmp_path)
    few = FormaMechAgentHarness(ws, budget=HarnessBudget(max_fem_solves=2))
    env = few.invoke("surrogate.red_team_3d", {"bundle_dir": "bundle", **_SMALL})
    assert not env.ok
    assert env.error_code == "BUDGET_OR_RESOURCE_LIMIT"
    assert env.recovery_hint
    assert few.fem_solves_used == 0
    assert not (ws / "bundle" / RED_TEAM_NAME).exists()


def test_retraining_refuses_an_extra_design_outside_the_envelope(
    trained: tuple[Path, Parametric3DBundle], tmp_path: Path
) -> None:
    ws = _workspace(trained, tmp_path)
    h = FormaMechAgentHarness(ws, budget=HarnessBudget(max_fem_solves=16))
    spec = trained[1].spec
    bad = {p.name: p.upper * 3.0 for p in spec.parameters}
    env = h.invoke(
        "surrogate.train_parametric_3d",
        {"output_dir": "b3", "train_count": 2, "epochs": 1, "extra_designs": [bad]},
    )
    assert not env.ok
    assert env.error_code == "INVALID_ARGUMENTS"
    assert "envelope" in str(env.error_message)
    assert h.training_epochs_used == 0


def test_searching_again_keeps_every_fence_and_spends_its_budget_elsewhere(
    trained: tuple[Path, Parametric3DBundle], tmp_path: Path
) -> None:
    ws = _workspace(trained, tmp_path)
    h = FormaMechAgentHarness(ws, budget=HarnessBudget(max_fem_solves=16))
    first = h.invoke("surrogate.red_team_3d", {"bundle_dir": "bundle", **_SMALL})
    assert first.ok, first.error_code
    old = first.result["counterexamples"]
    assert old

    # A second search that could find nothing (tolerances at their maximum, another
    # seed) must not lift the earlier fences.
    loose = {
        "max_field_error": 10.0,
        "max_peak_stress_error": 10.0,
        "max_displacement_error": 10.0,
    }
    second = h.invoke(
        "surrogate.red_team_3d",
        {
            "bundle_dir": "bundle",
            "fem_budget": 2,
            "screen_count": 8,
            "seed": 7,
            **loose,
        },
    )
    assert second.ok, second.error_code
    doc = second.result
    assert doc["verdict"] == RedTeamVerdict.COUNTEREXAMPLES_FOUND.value
    assert doc["counterexamples"][: len(old)] == old
    assert doc["summary"]["carried_counterexamples"] == len(old)
    assert doc["summary"]["new_counterexamples"] == 0
    assert any("kept with their fences" in f for f in doc["findings"])
    stored, _ = read_red_team(ws / "bundle", bundle_hash=trained[1].bundle_hash)
    assert stored is not None and len(stored["fences"]) == len(old)
    # The earlier probes are kept (marked carried); every new one is outside the fences.
    assert sum(1 for p in doc["probes"] if p.get("carried")) == len(
        first.result["probes"]
    )
    for probe in doc["probes"]:
        if probe.get("carried"):
            continue
        assert (
            fence_containing({"fences": first.result["fences"]}, probe["parameters"])
            is None
        )
    pred = h.invoke(
        "surrogate.predict_parametric_3d",
        {"bundle_dir": "bundle", "parameters": old[0]["parameters"]},
    )
    assert pred.result["earned_claim_level"] == NOT_VERIFIED


@pytest.mark.parametrize("damage", ["drop_fence", "move_fence", "garbage"])
def test_a_broken_sidecar_fails_closed_everywhere(
    trained: tuple[Path, Parametric3DBundle],
    searched: Any,
    tmp_path: Path,
    damage: str,
) -> None:
    ws = _workspace(trained, tmp_path)
    path = ws / "bundle" / RED_TEAM_NAME
    write_red_team(ws / "bundle", searched.document())
    if damage == "garbage":
        path.write_text("{not json", encoding="utf-8")
    else:
        doc = json.loads(path.read_text(encoding="utf-8"))
        if damage == "drop_fence":
            doc["fences"] = doc["fences"][1:]
        else:  # move a fence away from its counterexample, keep the old hash
            fence = doc["fences"][0]
            fence["lower"] = {k: v - 1e3 for k, v in fence["lower"].items()}
            fence["upper"] = {k: v - 1e3 for k, v in fence["upper"].items()}
        path.write_bytes(canonical_json_bytes(doc))

    with pytest.raises(RedTeamReportInvalid):
        read_red_team(ws / "bundle", bundle_hash=trained[1].bundle_hash)
    info = inspect_parametric_3d_bundle(ws / "bundle")
    assert info["red_team_invalid"] is True
    assert info["claim_level"] == NOT_VERIFIED

    h = FormaMechAgentHarness(ws, budget=HarnessBudget(max_fem_solves=16))
    params = {p.name: float(p.initial) for p in trained[1].spec.parameters}
    pred = h.invoke(
        "surrogate.predict_parametric_3d",
        {"bundle_dir": "bundle", "parameters": params},
    )
    assert pred.ok, pred.error_code
    assert pred.result["earned_claim_level"] == NOT_VERIFIED
    assert RED_TEAM_NAME in pred.result["red_team_note"]

    again = h.invoke("surrogate.red_team_3d", {"bundle_dir": "bundle", **_SMALL})
    assert not again.ok
    assert again.error_code == "RED_TEAM_REPORT_INVALID"
    assert "red_team.json" in str(again.recovery_hint)
    assert h.fem_solves_used == 0

    with pytest.raises(RedTeamReportInvalid):
        export_parametric_3d_to_fmu(ws / "bundle", tmp_path / "broken.fmu")


def _fake_exact(errors: dict[str, Any]) -> Any:
    """Exact solves replaced by a stub; the FEM-free screen stays real."""
    import piginot.training.parametric_3d_red_team as rt

    real = rt.predict_parametric_3d

    def predict(*args: Any, **kwargs: Any) -> Any:
        if kwargs.get("mode") != "exact":
            return real(*args, **kwargs)
        if errors.get("raise"):
            raise RuntimeError("reference solver crashed")
        return SimpleNamespace(
            accepted=True,
            fem_result=SimpleNamespace(converged=True),
            displacement_rel_l2_error=errors["field"],
            max_displacement_mm=1.0,
            quadrature_peak_von_mises_mpa=10.0,
            reason=None,
        )

    return predict


@pytest.mark.parametrize(
    ("errors", "status"),
    [
        ({"raise": True}, ProbeStatus.REFERENCE_FAILED),
        ({"field": float("nan")}, ProbeStatus.NOT_COMPARED),
    ],
)
def test_probes_that_could_not_be_compared_never_count_as_passing(
    trained: tuple[Path, Parametric3DBundle],
    monkeypatch: pytest.MonkeyPatch,
    errors: dict[str, Any],
    status: ProbeStatus,
) -> None:
    import piginot.training.parametric_3d_red_team as rt

    monkeypatch.setattr(rt, "predict_parametric_3d", _fake_exact(errors))
    rep = red_team_parametric_3d(trained[1], config=RedTeamConfig(**_SMALL))
    doc = rep.document()
    assert {p["status"] for p in doc["probes"]} == {status.value}
    assert all(p["score"] is None for p in doc["probes"])
    assert rep.verdict is RedTeamVerdict.INCOMPLETE
    assert doc["counterexamples"] == []


def test_none_found_needs_the_whole_budget_compared(
    trained: tuple[Path, Parametric3DBundle], monkeypatch: pytest.MonkeyPatch
) -> None:
    import piginot.training.parametric_3d_red_team as rt

    calls = {"n": 0}
    good = _fake_exact({"field": 0.01})
    bad = _fake_exact({"raise": True})

    def one_failure(*args: Any, **kwargs: Any) -> Any:
        if kwargs.get("mode") == "exact":
            calls["n"] += 1
            if calls["n"] == 2:
                return bad(*args, **kwargs)
        return good(*args, **kwargs)

    monkeypatch.setattr(rt, "predict_parametric_3d", one_failure)
    loose = {
        "max_field_error": 10.0,
        "max_peak_stress_error": 10.0,
        "max_displacement_error": 10.0,
    }
    rep = red_team_parametric_3d(trained[1], config=RedTeamConfig(**_SMALL, **loose))
    doc = rep.document()
    assert doc["summary"]["probes_solved"] == _SMALL["fem_budget"] - 1
    assert doc["summary"]["reference_failures"] == 1
    assert rep.verdict is RedTeamVerdict.INCOMPLETE
    assert "incomplete" in doc["findings"][0]


# --- FMU, CLI, MCP -------------------------------------------------------------------------


def test_fmu_embeds_the_fences_and_serves_a_fenced_design_as_not_verified(
    trained: tuple[Path, Parametric3DBundle], searched: Any, tmp_path: Path
) -> None:
    bundle = tmp_path / "bundle"
    shutil.copytree(trained[0], bundle)
    write_red_team(bundle, searched.document())
    fmu = export_parametric_3d_to_fmu(bundle, tmp_path / "rt.fmu")
    with zipfile.ZipFile(fmu.fmu_path) as zf:
        manifest = json.loads(zf.read("resources/fmu_manifest.json"))
        assert "resources/red_team.json" in zf.namelist()
    assert manifest["red_team_summary"]["counterexamples"] == (
        searched.counterexample_count
    )
    cx = searched.document()["counterexamples"][0]
    step = evaluate_parametric_3d_fmu_step(fmu.fmu_path, cx["parameters"])
    # The search only probes designs the surrogate accepted, so the FMU serves it too.
    assert step.in_envelope
    assert step.claim_level == NOT_VERIFIED
    assert cx["id"] in step.reason

    # An edited red_team.json inside the FMU is refused.
    tampered = tmp_path / "tampered.fmu"
    with zipfile.ZipFile(fmu.fmu_path) as src, zipfile.ZipFile(tampered, "w") as dst:
        for item in src.namelist():
            data = src.read(item)
            if item == "resources/red_team.json":
                doc = json.loads(data)
                doc["fences"] = []
                data = canonical_json_bytes(doc)
            dst.writestr(item, data)
    with pytest.raises(ValueError, match="red_team.json"):
        Parametric3DFmuInstance(tampered)


def test_cli_writes_the_same_sidecar_and_exits_2_on_counterexamples(
    trained: tuple[Path, Parametric3DBundle],
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    from piginot.cli import main as cli_main

    bundle_dir = tmp_path / "bundle"
    shutil.copytree(trained[0], bundle_dir)
    out = tmp_path / "red_team_out.json"
    code = cli_main(
        [
            "cad",
            "parametric-3d",
            "red-team",
            str(bundle_dir),
            "--fem-budget",
            "2",
            "--screen-count",
            "8",
            "--output",
            str(out),
        ]
    )
    capsys.readouterr()
    doc = json.loads(out.read_text(encoding="utf-8"))
    assert doc["verdict"] == RedTeamVerdict.COUNTEREXAMPLES_FOUND.value
    assert code == 2
    sidecar, _ = read_red_team(bundle_dir, bundle_hash=trained[1].bundle_hash)
    assert sidecar is not None and sidecar["verdict"] == doc["verdict"]


def test_mcp_offers_a_red_team_prompt_that_names_the_loop(tmp_path: Path) -> None:
    server = FormaMechMcpServer(tmp_path)
    names = {p["name"] for p in server.list_prompts()}
    assert "red-team-surrogate" in names
    text = server.get_prompt("red-team-surrogate", {"fem_budget": 8})["messages"][0][
        "content"
    ]["text"]
    for needle in (
        "surrogate.red_team_3d",
        "proposed_designs",
        "fem_budget=8",
        "retrain_arguments",
        "base_bundle_dir",
        "never loosen a tolerance",
    ):
        assert needle in text


# --- time limit, charging per solve and continuing -----------------------------------------


class _FakeClock:
    """A monotonic clock that only moves when an exact solve 'runs'."""

    def __init__(self, solve_seconds: float) -> None:
        self.now = 1000.0
        self.solve_seconds = solve_seconds

    def monotonic(self) -> float:
        return self.now


def _slow_exact(clock: _FakeClock, field: float) -> Any:
    fast = _fake_exact({"field": field})

    def predict(*args: Any, **kwargs: Any) -> Any:
        if kwargs.get("mode") == "exact":
            clock.now += clock.solve_seconds
        return fast(*args, **kwargs)

    return predict


_LOOSE: dict[str, Any] = {
    "max_field_error": 10.0,
    "max_peak_stress_error": 10.0,
    "max_displacement_error": 10.0,
}


def test_a_search_stops_before_its_deadline_and_charges_only_the_solves_run(
    trained: tuple[Path, Parametric3DBundle], monkeypatch: pytest.MonkeyPatch
) -> None:
    import piginot.training.parametric_3d_red_team as rt

    clock = _FakeClock(solve_seconds=50.0)
    monkeypatch.setattr(rt, "time", SimpleNamespace(monotonic=clock.monotonic))
    monkeypatch.setattr(rt, "predict_parametric_3d", _slow_exact(clock, 0.01))
    charged: list[int] = []
    checked: list[int] = []
    rep = red_team_parametric_3d(
        trained[1],
        config=RedTeamConfig(fem_budget=6, screen_count=8, **_LOOSE),
        solve_guard=checked.append,
        charge=charged.append,
        # Room for two 50 s solves, not a third.
        deadline=clock.now + 110.0,
    )
    doc = rep.document()
    assert checked == [6]
    assert charged == [1, 1]
    assert len(doc["probes"]) == 2
    assert rep.verdict is RedTeamVerdict.INCOMPLETE
    assert doc["summary"]["stopped_at_time_limit"] is True
    assert doc["summary"]["seconds_per_solve"] == pytest.approx(50.0)
    assert "stopped before the call's time limit after 2 of 6" in doc["findings"][0]
    assert not any("ran out of unfenced designs" in f for f in doc["findings"])


def test_a_search_that_finishes_in_time_records_no_timing(
    trained: tuple[Path, Parametric3DBundle], monkeypatch: pytest.MonkeyPatch
) -> None:
    import piginot.training.parametric_3d_red_team as rt

    monkeypatch.setattr(rt, "predict_parametric_3d", _fake_exact({"field": 0.01}))
    cfg = RedTeamConfig(**_SMALL, **_LOOSE)
    timed = red_team_parametric_3d(trained[1], config=cfg, deadline=1e18)
    untimed = red_team_parametric_3d(trained[1], config=cfg)
    assert timed.verdict is RedTeamVerdict.NONE_FOUND
    assert timed.summary["stopped_at_time_limit"] is False
    assert "seconds_per_solve" not in timed.summary
    # The report of a search that ran its whole budget does not depend on the clock.
    assert timed.report_hash == untimed.report_hash


def test_searching_again_continues_without_solving_a_design_twice(
    trained: tuple[Path, Parametric3DBundle], monkeypatch: pytest.MonkeyPatch
) -> None:
    import piginot.training.parametric_3d_red_team as rt

    clock = _FakeClock(solve_seconds=50.0)
    monkeypatch.setattr(rt, "time", SimpleNamespace(monotonic=clock.monotonic))
    monkeypatch.setattr(rt, "predict_parametric_3d", _slow_exact(clock, 0.01))
    cfg = RedTeamConfig(fem_budget=4, screen_count=8, **_LOOSE)
    first = red_team_parametric_3d(
        trained[1], config=cfg, deadline=clock.now + 110.0
    ).document()
    first["report_sha256"] = "unused here"
    second = red_team_parametric_3d(
        trained[1], config=cfg, previous=first, deadline=clock.now + 110.0
    ).document()
    earlier = [p for p in second["probes"] if p.get("carried")]
    fresh = [p for p in second["probes"] if not p.get("carried")]
    assert len(earlier) == 2 and len(fresh) == 2
    assert [p["index"] for p in second["probes"]] == [0, 1, 2, 3]
    designs = [tuple(sorted(p["parameters"].items())) for p in second["probes"]]
    assert len(set(designs)) == len(designs)
    assert second["summary"]["carried_probes"] == 2
    assert second["summary"]["probes"] == 2
    assert any(
        "earlier search of this bundle are kept" in f for f in second["findings"]
    )


def test_harness_charges_only_the_solves_a_timed_out_search_ran(
    trained: tuple[Path, Parametric3DBundle],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import piginot.harness.domains.bundle_3d as b3d
    import piginot.training.parametric_3d_red_team as rt

    clock = _FakeClock(solve_seconds=50.0)
    fake_time = SimpleNamespace(monotonic=clock.monotonic)
    monkeypatch.setattr(rt, "time", fake_time)
    monkeypatch.setattr(b3d, "time", fake_time)
    monkeypatch.setattr(rt, "predict_parametric_3d", _slow_exact(clock, 0.01))
    ws = _workspace(trained, tmp_path)
    # 0.85 x 130 s leaves room for two 50 s solves.
    h = FormaMechAgentHarness(
        ws, budget=HarnessBudget(max_fem_solves=16, max_call_wall_time_s=130.0)
    )
    args = {"bundle_dir": "bundle", "fem_budget": 12, "screen_count": 8, **_LOOSE}
    first = h.invoke("surrogate.red_team_3d", args)
    assert first.ok, first.error_code
    assert first.result["verdict"] == RedTeamVerdict.INCOMPLETE.value
    assert first.result["summary"]["stopped_at_time_limit"] is True
    assert h.fem_solves_used == 2
    # Calling again continues from the stored report.
    again = h.invoke("surrogate.red_team_3d", {**args, "fem_budget": 2})
    assert again.ok, again.error_code
    assert again.result["summary"]["carried_probes"] == 2
    assert h.fem_solves_used == 4
    # The most it may spend must still fit up front: 4 used + 13 > 16.
    refused = h.invoke("surrogate.red_team_3d", {**args, "fem_budget": 13})
    assert refused.error_code == "BUDGET_OR_RESOURCE_LIMIT"
    assert h.fem_solves_used == 4


def test_mcp_inspects_a_3d_bundle_and_verifies_its_red_team_report(
    trained: tuple[Path, Parametric3DBundle], tmp_path: Path
) -> None:
    ws = _workspace(trained, tmp_path)
    h = FormaMechAgentHarness(ws, budget=HarnessBudget(max_fem_solves=16))
    env = h.invoke("surrogate.red_team_3d", {"bundle_dir": "bundle", **_SMALL})
    assert env.ok, env.error_code
    server = FormaMechMcpServer(ws)
    direct = server.call_tool("inspect_bundle", {"bundle_path": "bundle"})
    via_capability = h.invoke("surrogate.inspect_bundle", {"bundle_path": "bundle"})
    assert via_capability.ok
    assert direct == dict(via_capability.result)

    checked = server.call_tool(
        "verify_receipt", {"receipt_path": f"bundle/{RED_TEAM_NAME}"}
    )
    assert checked["verified"] is True, checked["errors"]
    assert checked["kind"] == "red_team_report"
    assert checked["receipt_sha256"] == env.result["report_hash"]
    assert checked["counterexamples"] == len(env.result["counterexamples"])

    doc = json.loads((ws / "bundle" / RED_TEAM_NAME).read_text(encoding="utf-8"))
    doc["counterexamples"][0]["score"] = 0.0
    tampered = server.call_tool("verify_receipt", {"receipt": doc})
    assert tampered["verified"] is False
    assert tampered["errors"]


def test_retrain_arguments_take_the_worst_counterexamples_the_trainer_accepts(
    tmp_path: Path,
) -> None:
    from piginot.harness.domains.bundle_3d import _retrain_designs

    earlier = [{"lx": 16.0, "ly": 10.0, "hole_radius": 1.0 + 0.1 * i} for i in range(2)]
    (tmp_path / "bundle.json").write_text(
        json.dumps({"extra_designs": earlier}), encoding="utf-8"
    )
    cxs = [
        {
            "parameters": {"lx": 20.0, "ly": 12.0, "hole_radius": 2.0 + 0.05 * i},
            "score": s,
        }
        for i, s in enumerate([1.1 + 0.1 * i for i in range(20)])
    ]
    # One counterexample repeats a design the bundle was already given.
    cxs.append({"parameters": dict(earlier[0]), "score": 9.0})
    designs, left_out = _retrain_designs(tmp_path, cxs)
    assert len(designs) == 16 - len(earlier)
    assert left_out == 20 - len(designs)
    assert designs[0] == cxs[19]["parameters"]
    assert all(d not in earlier for d in designs)
