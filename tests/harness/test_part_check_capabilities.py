"""Brief and certified part check through the agent harness: the same path the CLI, MCP and Workbench use."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from piginot.harness import FormaMechAgentHarness, HarnessBudget
from piginot.harness.contracts import CostClass

CANTILEVER = {
    "workspace_dir": "box",
    "faces": [
        {"face_tag": "face-0001", "role": "clamped"},
        {"face_tag": "face-0002", "role": "loaded", "force_n": [0, 0, -500]},
    ],
    "material": {"preset": "steel-s355"},
    "safety_factor_target": 1.5,
}


def _harness(tmp_path: Path, solves: int = 40) -> FormaMechAgentHarness:
    h = FormaMechAgentHarness(
        tmp_path / "agent",
        budget=HarnessBudget(
            max_fem_solves=solves, max_dofs=200_000, max_training_epochs=10
        ),
    )
    env = h.invoke(
        "cad.generate_sample_3d",
        {"workspace_dir": "box", "template": "box", "mesh_size_mm": 8.0},
    )
    assert env.ok, env.error_message
    return h


@pytest.fixture(scope="module")
def checked(tmp_path_factory: pytest.TempPathFactory):  # type: ignore[no-untyped-def]
    h = _harness(tmp_path_factory.mktemp("pc"))
    assert h.invoke("cad.set_design_brief_3d", CANTILEVER).ok
    env = h.invoke("certify.check_part_3d", {"workspace_dir": "box"})
    assert env.ok, env.error_message
    return h, env


def test_capabilities_are_registered_with_honest_costs() -> None:
    from piginot.harness.catalog import build_default_registry

    reg = build_default_registry()
    check = reg.get("certify.check_part_3d")
    assert check[0].cost_class is CostClass.SOLVER_ORACLE
    assert check[0].default_fem_solves == 6
    assert "not an experimental validation" in check[0].epistemic_scope.lower()
    assert reg.get("cad.set_design_brief_3d")[0].cost_class is CostClass.ZERO_SOLVE
    assert reg.get("cad.list_faces_3d")[0].cost_class is CostClass.ZERO_SOLVE


def test_set_brief_schema_carries_the_material_presets() -> None:
    from piginot.certify.material_presets import MATERIAL_PRESETS
    from piginot.harness.catalog import build_default_registry

    spec = build_default_registry().get("cad.set_design_brief_3d")[0]
    preset = spec.input_schema["properties"]["material"]["properties"]["preset"]
    assert set(preset["enum"]) == set(MATERIAL_PRESETS)
    assert preset["x-presets"]["steel-s355"]["allowable_von_mises_mpa"] == 355.0


def test_list_faces_then_set_brief(tmp_path: Path) -> None:
    h = _harness(tmp_path)
    listing = h.invoke("cad.list_faces_3d", {"workspace_dir": "box"})
    assert listing.ok and listing.result is not None
    assert listing.result["face_count"] == 6
    assert listing.result["brief"] == {"status": "missing"}
    assert {p["id"] for p in listing.result["material_presets"]} >= {"steel-s355"}
    assert "cad.set_design_brief_3d" in listing.allowed_next_actions

    env = h.invoke("cad.set_design_brief_3d", CANTILEVER)
    assert env.ok and env.result is not None
    assert env.result["clamped_faces"] == ["face-0001"]
    assert env.result["loaded_faces"] == ["face-0002"]
    assert env.receipt_sha256 == env.result["brief"]["brief_sha256"]
    assert "certify.check_part_3d" in env.allowed_next_actions
    assert h.fem_solves_used == 0

    after = h.invoke("cad.list_faces_3d", {"workspace_dir": "box"})
    assert after.result is not None
    roles = {f["face_tag"]: f["role"] for f in after.result["faces"]}
    assert roles["face-0001"] == "clamped" and roles["face-0002"] == "loaded"
    assert after.result["brief"]["status"] == "present"
    assert after.result["design_brief"]["safety_factor_target"] == 1.5


@pytest.mark.parametrize(
    ("patch", "message"),
    [
        ({"faces": [{"face_tag": "face-0001", "role": "clamped"}]}, "loaded"),
        (
            {
                "faces": [
                    {"face_tag": "face-0001", "role": "clamped"},
                    {"face_tag": "face-0042", "role": "loaded", "force_n": [0, 0, -1]},
                ]
            },
            "unknown face",
        ),
        ({"material": {"preset": "unobtainium"}}, "unknown material preset"),
        (
            {"material": {"youngs_modulus_mpa": 70000, "poisson_ratio": 0.3}},
            "allowable",
        ),
    ],
)
def test_a_bad_brief_is_refused_with_its_reason(
    tmp_path: Path, patch: dict[str, object], message: str
) -> None:
    h = _harness(tmp_path)
    env = h.invoke("cad.set_design_brief_3d", {**CANTILEVER, **patch})
    assert not env.ok
    assert env.error_code == "INVALID_ARGUMENTS"
    assert message in (env.error_message or "")
    assert not (tmp_path / "agent" / "box" / "design_brief_3d.json").exists()


def test_the_check_needs_a_brief(tmp_path: Path) -> None:
    h = _harness(tmp_path)
    env = h.invoke("certify.check_part_3d", {"workspace_dir": "box"})
    assert not env.ok
    assert env.error_code == "RESOURCE_NOT_FOUND"
    assert "cad.set_design_brief_3d" in (env.error_message or "")
    assert h.fem_solves_used == 0


def test_check_passes_and_spends_what_it_said(checked) -> None:  # type: ignore[no-untyped-def]
    h, env = checked
    doc = env.result
    assert doc["verdict"] == "PASS"
    # The stress behind the energy interval is built in exact balance with the
    # load, so the interval is a bound and the claim is hypercircle certified.
    assert doc["claim"]["verification_tier"] == "HYPERCIRCLE_CERTIFIED"
    assert doc["tier1_25"]["static_admissibility"]["admissible"] is True
    assert doc["tier1_25"]["dual_stress"]["method"] == "equilibrated"
    assert doc["claim"]["experimental_validation_tier"] == "UNVALIDATED"
    # The peak stress was followed onto finer meshes of the CAD file, until it held.
    study = doc["peak_stress"]
    assert (study["status"], study["meshed_from"]) == ("HOLDS", "cad_file")
    assert (
        h.fem_solves_used == doc["fem_solves_executed"] == 2 + len(study["on_meshes"])
    )
    assert env.receipt_sha256 == doc["receipt_sha256"]
    # The values the check took from the brief are in the ledger, so an audit can see them.
    entry = [e for e in h.read_ledger() if e["capability"] == "certify.check_part_3d"][
        -1
    ]
    resolved = dict(entry["resolved_arguments"])
    assert resolved["allowable_von_mises_mpa"] == 355.0
    assert resolved["safety_factor_target"] == 1.5
    assert resolved["brief_sha256"]


def test_check_writes_its_files_and_they_verify(checked) -> None:  # type: ignore[no-untyped-def]
    h, env = checked
    doc = env.result
    # The saved report is the hashed document; the receipt recomputes from it.
    from piginot.certify.part_check import part_check_receipt

    saved = json.loads(_file(h, doc["report_path"]).read_text())
    assert part_check_receipt(saved) == saved["receipt_sha256"] == doc["receipt_sha256"]
    assert _file(h, doc["fields_npz"]).is_file()
    assert (_file(h, doc["fields_npz"]).parent / "latest_fem_3d.npz").is_file()
    verify = h.invoke(
        "governance.verify_credibility_passport", {"target_path": doc["passport_path"]}
    )
    assert verify.ok and verify.result is not None
    assert verify.result["verified"] is True
    assert (
        verify.result["epistemic_posture"]["experimental_validation_tier"]
        == "UNVALIDATED"
    )


def test_quick_answers_say_that_finer_meshes_read_higher(checked) -> None:  # type: ignore[no-untyped-def]
    h, env = checked
    stress = [m["stress_mpa"] for m in env.result["peak_stress"]["on_meshes"]]
    assert stress[-1] > 1.02 * stress[0]
    asked = {"workspace_dir": "box", "mode": "exact"}
    said = h.invoke("surrogate.predict_part_3d", asked).result["warnings"]
    more = 100.0 * (stress[-1] / stress[0] - 1.0)
    (note,) = (w for w in said if "finer meshes" in w)
    assert f"{more:.2g}" in note

    # A corner that needs more than the part has, as the check would have found it.
    path = _file(h, env.result["report_path"])
    before = path.read_text()
    report = json.loads(before)
    report["sharp_corners"] = [{"faces": ["face-0003", "face-0004"], "radius_mm": 0.9}]
    path.write_text(json.dumps(report))
    try:
        said = h.invoke("surrogate.predict_part_3d", asked).result["warnings"]
    finally:
        path.write_text(before)
    assert any("face-0003 and face-0004 is drawn without a radius" in w for w in said)


def _file(h: FormaMechAgentHarness, rel: str) -> Path:
    return Path(h.workspace_root) / rel


def test_a_certified_part_can_be_exported_without_another_solve(checked) -> None:  # type: ignore[no-untyped-def]
    h, _ = checked
    before = h.fem_solves_used
    env = h.invoke(
        "export.vtu_or_glb_3d",
        {"workspace_dir": "box", "output_path": "out/part.vtu", "format": "vtu"},
    )
    assert env.ok, env.error_message
    assert h.fem_solves_used == before
    text = _file(h, "out/part.vtu").read_text()
    assert "von_mises_mpa" in text


def test_the_analysis_solves_the_briefed_problem_with_the_briefed_material(
    tmp_path: Path,
) -> None:
    h = _harness(tmp_path)
    assert h.invoke("cad.set_design_brief_3d", CANTILEVER).ok
    env = h.invoke("fem.solve_3d_solid", {"workspace_dir": "box", "load_steps": 2})
    assert env.ok and env.result is not None
    assert env.result["design_brief_sha256"]
    assert (
        env.result["material_model"] == "yeoh"
    )  # steel, 210 GPa, outside the S4 envelope
    resolved = dict(
        [e for e in h.read_ledger() if e["capability"] == "fem.solve_3d_solid"][-1][
            "resolved_arguments"
        ]
    )
    assert resolved["youngs_modulus_mpa"] == 210_000.0
    # A load of 500 N on a 8 x 8 mm bar of 20 mm length: the same order as the check.
    check = h.invoke(
        "certify.check_part_3d",
        {"workspace_dir": "box", "held_out": False, "peak_check": "never"},
    )
    assert check.result is not None
    nominal = check.result["scenarios"][0]
    assert env.result["peak_von_mises_mpa"] == pytest.approx(
        nominal["peak_von_mises_mpa"], rel=1e-3
    )


def test_an_explicit_material_in_the_call_wins_over_the_brief(tmp_path: Path) -> None:
    h = _harness(tmp_path)
    assert h.invoke("cad.set_design_brief_3d", CANTILEVER).ok
    env = h.invoke(
        "fem.solve_3d_solid",
        {"workspace_dir": "box", "youngs_modulus_mpa": 100.0, "load_steps": 2},
    )
    assert env.ok and env.result is not None
    assert env.result["design_brief_sha256"] is None
    assert env.result["material_model"] == "compressible_neo_hookean"


def test_the_check_refuses_a_brief_the_faces_no_longer_match(tmp_path: Path) -> None:
    h = _harness(tmp_path)
    assert h.invoke("cad.set_design_brief_3d", CANTILEVER).ok
    state_path = _file(h, "box/state_3d.json")
    state = json.loads(state_path.read_text())
    state["draft_revision"] = "f" * 16
    state_path.write_text(json.dumps(state))
    env = h.invoke("certify.check_part_3d", {"workspace_dir": "box"})
    assert not env.ok
    assert env.error_code == "INVALID_ARGUMENTS"
    assert "changed after the brief was saved" in (env.error_message or "")
    assert h.fem_solves_used == 0


def test_a_dry_run_spends_nothing_and_an_empty_budget_stops_the_check(
    tmp_path: Path,
) -> None:
    h = _harness(tmp_path, solves=2)
    assert h.invoke("cad.set_design_brief_3d", CANTILEVER).ok
    dry = h.invoke("certify.check_part_3d", {"workspace_dir": "box"}, dry_run=True)
    assert dry.ok and dry.dry_run
    assert dry.result is not None
    assert dry.result["estimated_fem_solves"] == 6
    assert h.fem_solves_used == 0
    env = h.invoke("certify.check_part_3d", {"workspace_dir": "box"})
    assert not env.ok
    assert env.error_code == "BUDGET_OR_RESOURCE_LIMIT"
    # Without the held-out loads it still fits. The finer meshes end with the budget, and
    # the report says that the peak was still changing.
    env = h.invoke("certify.check_part_3d", {"workspace_dir": "box", "held_out": False})
    assert env.ok and env.result is not None
    assert env.result["peak_stress"]["status"] == "STILL_CHANGES"
    assert "budget" in env.result["peak_stress"]["stopped"]
    assert env.result["verdict"] == "UNPROVEN"


def test_sensitivities_are_skipped_not_faked_when_the_budget_runs_out(
    tmp_path: Path,
) -> None:
    h = _harness(tmp_path, solves=4)
    brief = {
        **CANTILEVER,
        "faces": [
            CANTILEVER["faces"][0],
            {**CANTILEVER["faces"][1], "force_n": [0, 0, -2000]},
        ],
    }
    assert h.invoke("cad.set_design_brief_3d", brief).ok
    env = h.invoke(
        "certify.check_part_3d", {"workspace_dir": "box", "peak_check": "never"}
    )
    assert env.ok and env.result is not None
    assert env.result["verdict"] == "FAIL"
    assert "solve budget" in env.result["sensitivities"]["skipped"]
    assert h.fem_solves_used == 3


def test_a_failing_part_gets_ranked_face_edits(tmp_path: Path) -> None:
    h = _harness(tmp_path)
    brief = {
        **CANTILEVER,
        "faces": [
            CANTILEVER["faces"][0],
            {**CANTILEVER["faces"][1], "force_n": [0, 0, -2000]},
        ],
    }
    assert h.invoke("cad.set_design_brief_3d", brief).ok
    env = h.invoke(
        "certify.check_part_3d", {"workspace_dir": "box", "max_sensitivity_faces": 2}
    )
    assert env.ok and env.result is not None
    assert env.result["verdict"] == "FAIL"
    sens = env.result["sensitivities"]
    assert len(sens["face_sensitivities"]) == 2
    assert {f["face_tag"] for f in sens["face_sensitivities"]}.isdisjoint(
        {"face-0001", "face-0002"}
    )
    assert h.fem_solves_used == env.result["fem_solves_executed"]


def test_a_step_part_with_curved_holes_is_certified(tmp_path: Path) -> None:
    """STEP imports mesh TET10 with straight edges, so the balanced stress applies.

    The lug's bolt and pin holes are cylindrical CAD faces; the energy interval is
    still a bound, and it contains the solve's own strain energy.
    """
    h = FormaMechAgentHarness(
        tmp_path / "agent",
        budget=HarnessBudget(max_fem_solves=10, max_dofs=200_000),
    )
    env = h.invoke(
        "cad.generate_sample_3d",
        {"workspace_dir": "lug", "template": "mounting-lug", "mesh_size_mm": 8.0},
    )
    assert env.ok, env.error_message
    faces = h.invoke("cad.list_faces_3d", {"workspace_dir": "lug"}).result
    assert faces is not None
    holes = sorted(
        (f["area_mm2"], f["face_tag"])
        for f in faces["faces"]
        if f["kind"] == "cylindrical"
    )
    # Two bolt holes (smallest cylinders) are clamped; the pin bore is loaded.
    bolts = [tag for _, tag in holes[:2]]
    pin = holes[2][1]
    brief = {
        "workspace_dir": "lug",
        "faces": [
            *({"face_tag": t, "role": "clamped"} for t in bolts),
            {"face_tag": pin, "role": "loaded", "force_n": [0, 0, 800]},
        ],
        "material": {"preset": "steel-s355"},
        "safety_factor_target": 1.5,
    }
    assert h.invoke("cad.set_design_brief_3d", brief).ok
    env = h.invoke("certify.check_part_3d", {"workspace_dir": "lug"})
    assert env.ok, env.error_message
    doc = env.result
    assert doc["part"]["cell_type"] == "tet10"
    tier = doc["tier1_25"]
    assert tier["dual_stress"]["method"] == "equilibrated"
    assert tier["passed_tolerance"] is True
    assert doc["claim"]["verification_tier"] == "HYPERCIRCLE_CERTIFIED"
    lo, hi = tier["bound"]["qoi_lower_ball"], tier["bound"]["qoi_upper_ball"]
    energy = tier["solved_energy_mj"]
    assert lo < hi
    assert lo == pytest.approx(energy, rel=1e-2)
