"""A model built elsewhere, checked against the solver on load cases of the project's part."""

from __future__ import annotations

import hashlib
import json
import shutil
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from piginot.cli import EXIT_OK
from piginot.cli import main as cli_main
from piginot.contracts.canonical import canonical_json_bytes
from piginot.fem.backend_3d import TorchFemBackend3D
from piginot.fem.loaded_part_3d import LoadedPart3D
from piginot.harness import FormaMechAgentHarness, HarnessBudget, circuit_breaker
from piginot.harness.domains import outside_model
from piginot.harness.domains.part_learning import own_part
from piginot.harness.session import HarnessContext
from piginot.qualify import load_external_dossier
from piginot.qualify.external import qualify_external_from_document
from piginot.qualify.outside_model_3d import read_test
from piginot.ui.workbench_3d.state_3d import Workbench3DWorkspace
from tests.rubber_bar_helpers import bar_mesh

PREPARE = "validate.prepare_model_test_3d"
CHECK = "validate.check_outside_model_3d"

_SMALL = {"calibration_cases": 19, "validation_cases": 5, "holdout_cases": 12}
_CASES = 36


def _harness(root: Path, **budget: Any) -> FormaMechAgentHarness:
    return FormaMechAgentHarness(
        root, budget=HarnessBudget(**{"max_fem_solves": 300, **budget})
    )


def _brief(h: FormaMechAgentHarness, push_n: float = 4.0) -> None:
    env = h.invoke(
        "cad.set_design_brief_3d",
        {
            "workspace_dir": "bar",
            "material": {
                "name": "Silicone rubber",
                "youngs_modulus_mpa": 3.0,
                "poisson_ratio": 0.4,
                "density_g_per_cm3": 1.1,
                "allowable_von_mises_mpa": 0.5,
            },
            "faces": [
                {"face_tag": "x_min", "role": "clamped"},
                {"face_tag": "x_max", "role": "loaded", "force_n": [0, 0, -push_n]},
            ],
            "safety_factor_target": 1.5,
        },
    )
    assert env.ok, env.error_message


def _call(h: FormaMechAgentHarness, name: str, **args: Any) -> dict[str, Any]:
    env = h.invoke(name, {"workspace_dir": "bar", **args})
    assert env.ok and env.result is not None, env.error_message
    return dict(env.result)


def _solutions(root: Path) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """What a perfect model would answer: the solver's own displacement and stress."""
    ctx = HarnessContext(_harness(root))
    _, own, _ = own_part(ctx, {"workspace_dir": "bar"})
    test = read_test(root / "bar" / "model_test")
    solver, part = TorchFemBackend3D(), LoadedPart3D(own)
    moved, stress, names = [], [], []
    for name, _, request in test.cases(own):
        u = np.asarray(solver.solve(request).nodal_displacement)
        moved.append(u)
        stress.append(part.under(request).state(u).nodal_von_mises_mpa)
        names.append(name)
    return np.stack(moved), np.stack(stress), names


@pytest.fixture(scope="module")
def prepared(
    tmp_path_factory: pytest.TempPathFactory,
) -> tuple[Path, np.ndarray, np.ndarray, list[str]]:
    """A project with a written test, and what the solver finds for its cases."""
    root = tmp_path_factory.mktemp("prepared")
    h = _harness(root)
    Workbench3DWorkspace(root / "bar").import_canonical_mesh(bar_mesh(), source="test")
    _brief(h)
    before = h.fem_solves_used
    env = h.invoke(PREPARE, {"workspace_dir": "bar", "practice_cases": 2, **_SMALL})
    assert env.ok and env.result is not None, env.error_message
    # Only the practice loads are solved.
    assert h.fem_solves_used - before == 2
    assert set(env.artifact_paths) == {
        "bar/model_test/test.json",
        "bar/model_test/cases.npz",
        "bar/model_test/practice.npz",
    }
    assert env.receipt_sha256 == env.result["test_sha256"]
    assert CHECK in env.allowed_next_actions
    return (root, *_solutions(root))


@pytest.fixture
def project(
    prepared: tuple[Path, np.ndarray, np.ndarray, list[str]], tmp_path: Path
) -> tuple[Path, np.ndarray, np.ndarray, list[str]]:
    root, moved, stress, names = prepared
    shutil.copytree(root, tmp_path / "project")
    return tmp_path / "project", moved, stress, names


def _answers(root: Path, name: str, names: list[str], **arrays: Any) -> str:
    np.savez(root / name, case_id=np.asarray(names), **arrays)
    return name


def test_the_test_holds_the_inputs_of_every_case_and_no_answer(
    project: tuple[Path, np.ndarray, np.ndarray, list[str]],
) -> None:
    root, moved, _, names = project
    with np.load(root / "bar/model_test/cases.npz", allow_pickle=False) as cases:
        assert not {"displacement_mm", "von_mises_mpa"} & set(cases.files)
        assert list(cases["case_id"]) == names and len(names) == _CASES
        nodes = len(cases["nodes_mm"])
        assert cases["nodal_force_n"].shape == (_CASES, nodes, 3)
        # The force of a case is that of its traction, on the loaded face only.
        total = cases["nodal_force_n"].sum(axis=1)
        sizes = np.linalg.norm(total, axis=1)
        assert 4.0 * 0.2 <= sizes.min() and sizes.max() <= 4.0 * 1.5 + 1e-9
        loaded = cases["face_nodes__x_max"]
        outside = np.setdiff1d(np.arange(nodes), loaded)
        assert not cases["nodal_force_n"][:, outside].any()
        assert cases["held"][cases["face_nodes__x_min"]].all()
    with np.load(root / "bar/model_test/practice.npz", allow_pickle=False) as practice:
        assert practice["displacement_mm"].shape == (2, moved.shape[1], 3)
        assert practice["von_mises_mpa"].shape == (2, moved.shape[1])


def test_a_model_that_agrees_with_the_solver_qualifies_and_the_solves_are_kept(
    project: tuple[Path, np.ndarray, np.ndarray, list[str]],
) -> None:
    root, moved, stress, names = project
    h = _harness(root)
    order = list(
        reversed(range(len(names)))
    )  # the order of the answers does not matter
    path = _answers(
        root,
        "perfect.npz",
        [names[i] for i in order],
        displacement_mm=moved[order],
    )
    before = h.fem_solves_used
    env = h.invoke(
        CHECK,
        {
            "workspace_dir": "bar",
            "predictions_path": path,
            "model_name": "Perfect model",
            "inference_seconds": 0.001,
        },
    )
    assert env.ok and env.result is not None, env.error_message
    result = env.result
    assert h.fem_solves_used - before == _CASES
    assert result["verdict"] == "QUALIFIED"
    assert result["claim_level"] == "HOLDOUT_VERIFIED"
    for quantity in ("peak_von_mises", "max_displacement"):
        summary = result["quantities"][quantity]
        assert summary["within_tolerance"] == summary["held_out_cases"] == 12
        assert summary["answered_by_model"] == 12 and summary["wrongly_answered"] == 0
        assert summary["worst_gap"] < 1e-3 and summary["why_not"] == []
    assert result["physics_check"]["checked"] is True
    assert result["physics_check"]["impossible_cases"] == []
    assert result["physics_check"]["worst_support_error_mm"] < 1e-9
    assert result["times_checked_before"] == 0
    assert result["reference_solver"]["id"] == "formamech-fem-3d"
    assert (
        (root / result["markdown_path"])
        .read_text(encoding="utf-8")
        .startswith("# Check of Perfect model")
    )
    assert env.receipt_sha256 == result["report_sha256"]
    assert (root / result["worst_case"]["fields_npz"]).is_file()

    # Every dossier is tamper evident, and its study gives the same verdict again.
    folder = (root / result["report_path"]).parent
    for quantity in result["quantities"]:
        dossier = load_external_dossier(
            folder / quantity / "external-qualification-dossier.json"
        )
        assert (
            dossier["dossier_sha256"]
            == (result["quantities"][quantity]["dossier_sha256"])
        )
        study = folder / quantity / "study_input.json"
        out = root / "again" / quantity
        assert cli_main(["qualify", "external", str(study), "--output", str(out)]) == (
            EXIT_OK
        )

    # Another version of the model costs no solve, and the report says it is not the first.
    before = h.fem_solves_used
    second = _call(
        h,
        CHECK,
        predictions_path=_answers(
            root,
            "off.npz",
            names,
            displacement_mm=moved * 0.8,
            von_mises_mpa=stress * 0.8,
        ),
        model_name="Perfect model",
    )
    assert h.fem_solves_used == before
    assert second["times_checked_before"] == 1
    assert second["report_path"] != result["report_path"]
    assert second["verdict"] == "NOT_QUALIFIED"
    assert second["claim_level"] == "NOT_VERIFIED"
    peak = second["quantities"]["peak_von_mises"]
    assert peak["within_tolerance"] == 0 and peak["answered_by_model"] == 0
    assert peak["median_gap"] == pytest.approx(0.25, rel=1e-3)
    assert any("would have to be solved" in why for why in peak["why_not"])


def test_a_model_of_stress_alone_is_compared_without_a_force_balance(
    project: tuple[Path, np.ndarray, np.ndarray, list[str]],
) -> None:
    root, _, stress, names = project
    result = _call(
        _harness(root),
        CHECK,
        predictions_path=_answers(
            root, "stress.npz", names, von_mises_mpa=stress * 1.01
        ),
        model_name="stress only",
        framework="physicsnemo",
    )
    assert result["verdict"] == "QUALIFIED"
    assert set(result["quantities"]) == {"peak_von_mises"}
    assert set(result["fields"]) == {"von_mises_field"}
    assert result["physics_check"]["checked"] is False
    assert any("force balance was not checked" in t for t in result["findings"])


def test_an_answer_no_part_can_have_fails_the_model(
    project: tuple[Path, np.ndarray, np.ndarray, list[str]],
) -> None:
    root, moved, _, names = project
    broken = moved.copy()
    broken[-1] = broken[-1] * -40.0  # turns elements inside out
    result = _call(
        _harness(root),
        CHECK,
        predictions_path=_answers(root, "broken.npz", names, displacement_mm=broken),
        model_name="broken",
    )
    assert result["verdict"] == "NOT_QUALIFIED"
    assert result["physics_check"]["impossible_cases"] == [names[-1]]
    assert any("inside out" in text for text in result["findings"])
    assert result["quantities"]["peak_von_mises"]["sent_to_solver"] >= 1
    last = result["cases"][-1]
    assert last["case_id"] == names[-1] and last["answered_by_model"] == []


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (lambda n, u: (n[:-1], {"displacement_mm": u[:-1]}), "name every case"),
        (lambda n, u: (n, {"displacement_mm": u[:, :-1]}), "shape"),
        (
            lambda n, u: (n, {"displacement_mm": np.where(u == u.max(), np.nan, u)}),
            "not finite",
        ),
        (lambda n, u: (n, {}), "displacement_mm, von_mises_mpa or both"),
        (
            lambda n, u: (n, {"von_mises_mpa": -np.ones(u.shape[:2])}),
            "negative",
        ),
    ],
)
def test_predictions_that_do_not_fit_are_refused_before_any_solve(
    project: tuple[Path, np.ndarray, np.ndarray, list[str]],
    change: Callable[[list[str], np.ndarray], tuple[list[str], dict[str, Any]]],
    message: str,
) -> None:
    root, moved, _, names = project
    given, arrays = change(names, moved)
    h = _harness(root)
    before = h.fem_solves_used
    env = h.invoke(
        CHECK,
        {
            "workspace_dir": "bar",
            "predictions_path": _answers(root, "bad.npz", given, **arrays),
            "model_name": "bad",
        },
    )
    assert not env.ok and message in str(env.error_message)
    assert h.fem_solves_used == before


def test_a_changed_part_or_test_is_refused(
    project: tuple[Path, np.ndarray, np.ndarray, list[str]],
) -> None:
    root, moved, _, names = project
    h = _harness(root)
    args = {
        "workspace_dir": "bar",
        "predictions_path": _answers(root, "p.npz", names, displacement_mm=moved),
        "model_name": "m",
    }
    _brief(h, push_n=5.0)
    env = h.invoke(CHECK, args)
    assert not env.ok and "Write a new test" in str(env.error_message)
    _brief(h)
    test_file = root / "bar/model_test/test.json"
    document = json.loads(test_file.read_text(encoding="utf-8"))
    test_file.write_text(json.dumps({**document, "seed": 7}), encoding="utf-8")
    env = h.invoke(CHECK, args)
    assert not env.ok and "hash" in str(env.error_message)
    test_file.write_text(json.dumps(document), encoding="utf-8")
    (root / "bar/model_test/cases.npz").write_bytes(b"changed")
    env = h.invoke(CHECK, args)
    assert not env.ok and "missing or was changed" in str(env.error_message)


def test_a_check_that_runs_out_of_time_goes_on_where_it_stopped(
    project: tuple[Path, np.ndarray, np.ndarray, list[str]],
) -> None:
    root, moved, _, names = project
    args = {
        "workspace_dir": "bar",
        "predictions_path": _answers(root, "p.npz", names, displacement_mm=moved),
        "model_name": "m",
    }
    short = _harness(root, max_call_wall_time_s=1.0)
    env = short.invoke(CHECK, args)
    assert env.error_code == "TRAINING_STOPPED_AT_TIME_LIMIT"
    assert "load cases are solved and kept" in str(env.recovery_hint)
    spent = short.fem_solves_used
    assert 0 < spent < _CASES
    dry = _harness(root).invoke(CHECK, args, dry_run=True)
    assert dry.ok and dry.result is not None
    assert dry.result["estimated_fem_solves"] == _CASES - spent
    done = _call(
        _harness(root), CHECK, **{k: v for k, v in args.items() if k != "workspace_dir"}
    )
    assert done["verdict"] == "QUALIFIED"


def test_a_coverage_that_the_cases_can_not_give_is_said_before_any_solve(
    project: tuple[Path, np.ndarray, np.ndarray, list[str]],
) -> None:
    root, moved, _, names = project
    h = _harness(root)
    before = h.fem_solves_used
    env = h.invoke(
        CHECK,
        {
            "workspace_dir": "bar",
            "predictions_path": _answers(root, "p.npz", names, displacement_mm=moved),
            "model_name": "m",
            "coverage": 0.97,
        },
    )
    assert not env.ok and "too few" in str(env.error_message)
    assert h.fem_solves_used == before


def test_the_shipped_example_inputs_give_the_verdicts_their_readme_states() -> None:
    expected = (
        Path(__file__).resolve().parents[2] / "examples/check_your_model/expected"
    )
    stated = {
        "peak_von_mises": ("NOT_QUALIFIED", 21, 30),
        "max_displacement": ("QUALIFIED", 25, 0),
    }
    for quantity, (verdict, covered, sent) in stated.items():
        study = json.loads(
            (expected / f"{quantity}.study_input.json").read_text(encoding="utf-8")
        )
        assert [c["split"] for c in study["cases"]].count("holdout") == 30
        dossier = qualify_external_from_document(study).document()
        assert dossier["verdict"] == verdict
        assert dossier["picp_holdout"]["covered_count"] == covered
        assert dossier["picp_holdout"]["fallback_count"] == sent


def _check(root: Path, names: list[str], **arrays: Any) -> dict[str, Any]:
    return _call(
        _harness(root),
        CHECK,
        predictions_path=_answers(root, "answers.npz", names, **arrays),
        model_name="m",
    )


def _repeats(root: Path, result: dict[str, Any], quantity: str) -> str:
    """The verdict that anyone gets from the study file alone."""
    study = (root / result["report_path"]).parent / quantity / "study_input.json"
    document = json.loads(study.read_text(encoding="utf-8"))
    return str(qualify_external_from_document(document).document()["verdict"])


def test_a_load_the_solver_can_not_solve_counts_against_the_model(
    project: tuple[Path, np.ndarray, np.ndarray, list[str]],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    root, moved, _, names = project
    solve_all = outside_model._solve_all

    def without_the_last_two(*args: Any) -> Any:
        references, seconds = solve_all(*args)
        return [*references[:-2], None, None], seconds

    monkeypatch.setattr(outside_model, "_solve_all", without_the_last_two)
    result = _check(root, names, displacement_mm=moved)
    assert result["verdict"] == "NOT_QUALIFIED"
    assert result["cases_without_reference"] == names[-2:]
    summary = result["quantities"]["max_displacement"]
    assert summary["held_out_cases"] == 12 and summary["not_comparable"] == 2
    assert summary["sent_to_solver"] == 2 and summary["within_tolerance"] == 10
    assert any("found no solution for 2 loads" in t for t in result["findings"])
    assert _repeats(root, result, "max_displacement") == "NOT_QUALIFIED"


def test_a_model_that_moves_the_supports_is_not_judged_as_if_it_did_not(
    project: tuple[Path, np.ndarray, np.ndarray, list[str]],
) -> None:
    root, moved, _, names = project
    with np.load(root / "bar/model_test/cases.npz", allow_pickle=False) as cases:
        held = cases["held"].any(axis=1)
    loose = moved.copy()
    loose[:, held] += float(np.abs(moved).max())
    result = _check(root, names, displacement_mm=loose)
    assert result["verdict"] == "NOT_QUALIFIED"
    assert result["quantities"]["max_displacement"]["answered_by_model"] == 0
    assert result["quantities"]["max_displacement"]["median_gap"] is None
    assert result["quantities"]["max_displacement"]["band"] is None
    assert result["physics_check"]["off_supports_cases"] == names
    assert any("moved a held node" in t for t in result["findings"])


def test_wrong_answers_among_the_answered_loads_fail_the_model(
    project: tuple[Path, np.ndarray, np.ndarray, list[str]],
) -> None:
    # Exact while calibrating, 30 % high on two of the twelve loads held out.
    root, _, stress, names = project
    said = stress.copy()
    said[-2:] *= 1.3
    result = _check(root, names, von_mises_mpa=said)
    peak = result["quantities"]["peak_von_mises"]
    assert peak["answered_by_model"] == 12 and peak["wrongly_answered"] == 2
    assert result["verdict"] == "NOT_QUALIFIED"
    assert any("it would answer were off" in why for why in peak["why_not"])
    assert result["model"]["gave"] == ["von_mises_mpa"]
    assert _repeats(root, result, "peak_von_mises") == "NOT_QUALIFIED"


def test_an_answer_far_more_out_of_balance_than_calibration_goes_to_the_solver(
    project: tuple[Path, np.ndarray, np.ndarray, list[str]],
) -> None:
    root, moved, _, names = project
    said = moved.copy()
    said[-1] *= 1.1
    result = _check(root, names, displacement_mm=said)
    assert result["cases"][-1]["answered_by_model"] == []
    assert any("out of force balance" in t for t in result["findings"])


def test_a_model_that_answers_nothing_can_not_be_let_through(
    project: tuple[Path, np.ndarray, np.ndarray, list[str]],
) -> None:
    root, moved, _, names = project
    env = _harness(root).invoke(
        CHECK,
        {
            "workspace_dir": "bar",
            "predictions_path": _answers(
                root, "zero.npz", names, displacement_mm=moved * 0.0
            ),
            "model_name": "zero",
            "max_solver_share": 1.0,
        },
    )
    assert not env.ok and "max_solver_share" in str(env.error_message)


def test_rewriting_or_editing_the_test_does_not_make_a_model_blind_again(
    project: tuple[Path, np.ndarray, np.ndarray, list[str]],
) -> None:
    root, moved, _, names = project
    h = _harness(root)
    first = _check(root, names, displacement_mm=moved)
    assert first["times_checked_before"] == 0
    _call(h, PREPARE, **_SMALL)
    again = _check(root, names, displacement_mm=moved)
    assert again["times_checked_before"] == 1
    assert again["report_path"] != first["report_path"]
    assert (root / first["report_path"]).is_file()

    # Loads moved from one split to another, with the hash made to fit.
    test_file = root / "bar/model_test/test.json"
    document = json.loads(test_file.read_text(encoding="utf-8"))
    document["cases"] = {"calibration": 24, "validation": 0, "holdout": 12}
    del document["test_sha256"]
    document["test_sha256"] = hashlib.sha256(canonical_json_bytes(document)).hexdigest()
    test_file.write_text(json.dumps(document), encoding="utf-8")
    env = h.invoke(
        CHECK,
        {"workspace_dir": "bar", "predictions_path": "answers.npz", "model_name": "m"},
    )
    assert not env.ok and "edited since" in str(env.error_message)


@pytest.mark.parametrize("seconds", [0.0, 1.0e6])
def test_an_inference_time_without_a_break_even_does_not_stop_the_check(
    project: tuple[Path, np.ndarray, np.ndarray, list[str]], seconds: float
) -> None:
    root, moved, _, names = project
    result = _call(
        _harness(root),
        CHECK,
        predictions_path=_answers(root, "p.npz", names, displacement_mm=moved),
        model_name="m",
        inference_seconds=seconds,
    )
    assert result["verdict"] == "QUALIFIED"
    assert any("No break-even count" in t for t in result["findings"])


def test_a_check_refused_for_memory_saves_no_report(
    project: tuple[Path, np.ndarray, np.ndarray, list[str]],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    root, moved, _, names = project
    solve_all = outside_model._solve_all

    def then_out_of_memory(*args: Any) -> Any:
        solved = solve_all(*args)
        monkeypatch.setattr(circuit_breaker, "get_process_rss_mb", lambda: 1.0e9)
        return solved

    monkeypatch.setattr(outside_model, "_solve_all", then_out_of_memory)
    env = _harness(root).invoke(
        CHECK,
        {
            "workspace_dir": "bar",
            "predictions_path": _answers(root, "p.npz", names, displacement_mm=moved),
            "model_name": "m",
        },
    )
    assert not env.ok and "its result was not saved" in str(env.error_message)
    assert not (root / "bar/model_test/checks").exists()
    assert not (root / "bar/model_test/latest_check.json").exists()
