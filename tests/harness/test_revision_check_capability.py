"""A changed CAD file against the part it replaces, through the harness and the command line."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from piginot import cli
from piginot.harness import FormaMechAgentHarness, HarnessBudget

pytest.importorskip("gmsh")

FACES = [
    {"face_tag": "face-0001", "role": "clamped"},
    {"face_tag": "face-0002", "role": "loaded", "force_n": [0, 0, -500]},
]
CHECK = "certify.check_revision_3d"


def _step(path: Path, lx: float = 20.0, lz: float = 8.0) -> Path:
    from piginot.cad.importing_3d import generate_3d_box_step

    return generate_3d_box_step(path, lx=lx, ly=8.0, lz=lz)


def _part(root: Path) -> FormaMechAgentHarness:
    """A project with one box that has supports, a load, a material and requirements."""
    h = FormaMechAgentHarness(
        root,
        budget=HarnessBudget(
            max_fem_solves=60, max_dofs=200_000, max_training_epochs=10
        ),
    )
    _step(root / "box.step")
    for name, arguments in (
        (
            "cad.import_3d",
            {
                "step_path": "box.step",
                "workspace_dir": "box",
                "mesh_size_mm": 7.0,
                "element_type": "tet4",
            },
        ),
        ("cad.set_design_brief_3d", {"workspace_dir": "box", **_brief()}),
        (
            "cad.set_requirement_contract_3d",
            {
                "workspace_dir": "box",
                "requirements": [
                    {"qoi": "max_displacement_mm", "max": 0.05},
                    {"qoi": "mass_g", "max": 200},
                ],
            },
        ),
    ):
        _ok(h, name, arguments)
    return h


def _brief(force_n: float = -500.0) -> dict[str, Any]:
    return {
        "faces": [
            FACES[0],
            {"face_tag": "face-0002", "role": "loaded", "force_n": [0, 0, force_n]},
        ],
        "material": {"preset": "steel-s355"},
        "safety_factor_target": 2.0,
    }


def _ok(
    h: FormaMechAgentHarness, name: str, arguments: dict[str, Any]
) -> dict[str, Any]:
    env = h.invoke(name, arguments)
    assert env.ok, f"{name}: {env.error_message}"
    return dict(env.result or {})


@pytest.fixture(scope="module")
def flow(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Any]:
    """One project and the versions of its box: the same, thinner, again, longer, stated."""
    root = tmp_path_factory.mktemp("revision")
    h = _part(root)
    original = root / "box.step"
    (root / "same.step").write_bytes(original.read_bytes())
    _step(root / "thinner.step", lz=6.4)
    _step(root / "longer.step", lx=25.0)
    out: dict[str, Any] = {"h": h, "root": root}
    of_box = {"workspace_dir": "box"}
    out["dry"] = h.invoke(CHECK, {**of_box, "step_path": "thinner.step"}, dry_run=True)
    for key, arguments in (
        ("same", {**of_box, "step_path": "same.step"}),
        ("thinner", {**of_box, "step_path": "thinner.step"}),
        ("again", {**of_box, "step_path": "thinner.step"}),
        ("longer", {**of_box, "step_path": "longer.step"}),
        ("stated", {**of_box, "step_path": "longer.step", "faces": FACES}),
    ):
        out[key] = _ok(h, CHECK, arguments)
    return out


def _rows(result: dict[str, Any]) -> dict[str, str]:
    return {r["label"]: r["decision"] for r in result["rows"]}


def test_the_same_shape_solves_nothing_new(flow: dict[str, Any]) -> None:
    same = flow["same"]
    assert same["decision"] == "PASS"
    assert same["revision_dir"] == "box"
    assert same["shape"]["identical"]
    # Only the old design, which was never checked.
    assert same["solves"] > 0
    assert all(e["holds"] for e in same["earlier_results"])


def test_a_thinner_version_is_checked_in_a_folder_of_its_own(
    flow: dict[str, Any],
) -> None:
    root, thinner = flow["root"], flow["thinner"]
    assert thinner["revision_dir"] == "box_rev2"
    assert thinner["decision"] == "REVIEW"
    rows = _rows(thinner)
    assert rows["Mass"] == "PASS" and rows["Safety factor"] == "REVIEW"
    assert thinner["load_case"]["carried"]
    assert [e["holds"] for e in thinner["earlier_results"]] == [False]
    for name in (
        "design_brief_3d.json",
        "requirement_contract_3d.json",
        "certification_3d/part_check.json",
        "certification_3d/revision_check.json",
    ):
        assert (root / "box_rev2" / name).is_file(), name
    saved = json.loads(
        (root / "box_rev2/certification_3d/revision_check.json").read_text()
    )
    # The latest run of this version wrote it.
    assert saved["receipt_sha256"] == flow["again"]["receipt_sha256"]
    page = (root / thinner["markdown_path"]).read_text(encoding="utf-8")
    assert "**Decision: Review.**" in page


def test_a_second_run_uses_what_the_first_one_solved(flow: dict[str, Any]) -> None:
    assert flow["again"]["revision_dir"] == "box_rev2"
    assert flow["again"]["solves"] == 0
    assert _rows(flow["again"]) == _rows(flow["thinner"])


def test_a_moved_load_face_blocks_until_it_is_stated(flow: dict[str, Any]) -> None:
    longer, stated = flow["longer"], flow["stated"]
    assert longer["decision"] == "BLOCKED"
    assert "face-0002" in longer["blocked_reason"]
    assert _rows(longer)["Mass"] == "PASS"
    assert _rows(longer)["Safety factor"] == "SOLVE_AGAIN"
    assert "cad.set_design_brief_3d" in longer["next_steps"][0]
    assert stated["revision_dir"] == longer["revision_dir"]
    assert stated["decision"] in ("PASS", "REVIEW")
    assert _rows(stated)["Safety factor"] != "SOLVE_AGAIN"


def test_the_dry_run_names_the_folder_and_bounds_the_solves(
    flow: dict[str, Any],
) -> None:
    plan = flow["dry"].result
    assert plan["details"]["revision_dir"] == "box_rev2"
    assert plan["details"]["baseline_check"] is True
    assert plan["estimated_fem_solves"] >= flow["thinner"]["solves"]
    made = {p["path"] for p in plan["inputs"]["produces"]}
    assert "box_rev2/design_brief_3d.json" in made


def test_the_command_line_exits_by_what_is_allowed(
    flow: dict[str, Any], tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    # A file from outside the project is copied in, beside nothing of the same name.
    outside = tmp_path / "thinner.step"
    outside.write_bytes((flow["root"] / "thinner.step").read_bytes())
    args = [
        "check-revision",
        str(outside),
        "--project",
        str(flow["root"]),
        "--part",
        "box",
    ]
    assert cli.main(args) == cli.EXIT_SCIENTIFIC_REFUSED
    assert "**Decision: Review.**" in capsys.readouterr().out
    assert cli.main([*args, "--allow", "review"]) == cli.EXIT_OK
    assert list((flow["root"] / "incoming").glob("*/thinner.step"))
    assert cli.main([*args, "--allow", "everything"]) == cli.EXIT_ERROR
    assert cli.main([*args[:-1], "nothing"]) == cli.EXIT_ERROR
    # A blocked version passes whatever is allowed. Its faces were stated for no folder yet.
    longer = [
        "check-revision",
        str(_step(flow["root"] / "longest.step", lx=26.0)),
        *args[2:],
        "--allow",
        "review,solve,test",
    ]
    assert cli.main(longer) == cli.EXIT_SCIENTIFIC_REFUSED
    assert "**Decision: Blocked.**" in capsys.readouterr().out


THINNER = {"workspace_dir": "box", "step_path": "thinner.step"}


@pytest.fixture
def part(tmp_path: Path) -> tuple[FormaMechAgentHarness, Path]:
    """A part of its own that was checked against a thinner version once."""
    h = _part(tmp_path)
    _step(tmp_path / "thinner.step", lz=6.4)
    _ok(h, CHECK, THINNER)
    return h, tmp_path


def test_a_heavier_load_on_the_part_reaches_the_new_version(
    part: tuple[FormaMechAgentHarness, Path],
) -> None:
    h, root = part
    _ok(h, "cad.set_design_brief_3d", {"workspace_dir": "box", **_brief(-5000.0)})
    again = _ok(h, CHECK, THINNER)
    assert again["decision"] == "FAIL"
    brief = json.loads((root / "box_rev2/design_brief_3d.json").read_text())
    assert [f["force_n"] for f in brief["faces"] if f["role"] == "loaded"] == [
        [0.0, 0.0, -5000.0]
    ]


def test_faces_stated_with_other_loads_block(
    part: tuple[FormaMechAgentHarness, Path],
) -> None:
    h, root = part
    _step(root / "longer.step", lx=25.0)
    lighter = _brief(-5.0)["faces"]
    result = _ok(
        h,
        CHECK,
        {"workspace_dir": "box", "step_path": "longer.step", "faces": lighter},
    )
    assert result["decision"] == "BLOCKED"
    assert "other loads" in result["blocked_reason"]


def test_a_contract_of_the_new_folder_does_not_replace_the_parts(
    part: tuple[FormaMechAgentHarness, Path],
) -> None:
    h, root = part
    loose = [{"qoi": "mass_g", "max": 100_000}]
    _ok(
        h,
        "cad.set_requirement_contract_3d",
        {
            "workspace_dir": "box_rev2",
            "requirements": loose,
            "replace": True,
            "change_reason": "only the weight matters for this one",
        },
    )
    kept = (root / "box_rev2/requirement_contract_3d.json").read_bytes()
    result = _ok(h, CHECK, THINNER)
    rows = {r["id"]: r for r in result["rows"]}
    assert rows["contract"]["decision"] == "REVIEW"
    # The part's limit of 0.05 mm is still what is judged.
    assert any("0.05" in str(r["limit"]) for r in result["rows"])
    assert (root / "box_rev2/requirement_contract_3d.json").read_bytes() == kept


def test_an_edited_contract_stops_the_check(
    part: tuple[FormaMechAgentHarness, Path], capsys: pytest.CaptureFixture[str]
) -> None:
    h, root = part
    path = root / "box/requirement_contract_3d.json"
    path.write_text(path.read_text().replace("0.05", "5.0"))
    assert not h.invoke(CHECK, THINNER).ok
    args = ["check-revision", str(root / "thinner.step"), "--project", str(root)]
    assert cli.main([*args, "--part", "box"]) == cli.EXIT_REFUSED
    assert "edited" in capsys.readouterr().err


def test_a_saved_check_with_a_looser_limit_is_not_the_baseline(
    part: tuple[FormaMechAgentHarness, Path],
) -> None:
    h, root = part
    _ok(
        h,
        "certify.check_part_3d",
        {
            "workspace_dir": "box",
            "allowable_von_mises_mpa": 3000.0,
            "overload_factor": 1.3,
        },
    )
    result = _ok(h, CHECK, THINNER)
    for folder in ("box", "box_rev2"):
        check = json.loads(
            (root / folder / "certification_3d/part_check.json").read_text()
        )
        assert check["requirement"]["allowable_von_mises_mpa"] < 3000.0
        # How the part was checked is repeated, so that both compare.
        assert check["requirement"]["overload_factor"] == 1.3
    assert any("overload_factor 1.3" in n for n in result["notes"])


def test_the_part_has_to_be_named(part: tuple[FormaMechAgentHarness, Path]) -> None:
    h, _ = part
    env = h.invoke(CHECK, {"step_path": "thinner.step"})
    assert not env.ok
    assert "workspace_dir" in str(env.error_message)


def _held_and_loaded(tag: str, **load: Any) -> list[dict[str, Any]]:
    load = load or {"force_n": [0, 0, -500]}
    return [FACES[0], {"face_tag": tag, "role": "loaded", **load}]


def _loaded_faces(folder: Path) -> list[str]:
    brief = json.loads((folder / "design_brief_3d.json").read_text())
    return [f["face_tag"] for f in brief["faces"] if f["role"] == "loaded"]


def _state_brief(
    h: FormaMechAgentHarness, folder: str, faces: list[dict[str, Any]]
) -> None:
    _ok(
        h,
        "cad.set_design_brief_3d",
        {**_brief(), "workspace_dir": folder, "faces": faces},
    )


LONGER = {"workspace_dir": "box", "step_path": "longer.step"}


@pytest.fixture
def long_part(tmp_path: Path) -> tuple[FormaMechAgentHarness, Path]:
    """A part with its load on the top face, and a version that is 1 mm longer."""
    h = _part(tmp_path)
    _state_brief(h, "box", _held_and_loaded("face-0006"))
    _step(tmp_path / "longer.step", lx=21.0)
    return h, tmp_path


def test_a_carried_brief_is_not_taken_for_a_statement(
    long_part: tuple[FormaMechAgentHarness, Path],
) -> None:
    h, root = long_part
    assert _ok(h, CHECK, LONGER)["load_case"]["carried"]
    # The part's load moves to the end face, which the longer version does not keep.
    _state_brief(h, "box", _held_and_loaded("face-0002"))
    result = _ok(h, CHECK, LONGER)
    assert result["decision"] == "BLOCKED"
    assert "face-0002" in result["blocked_reason"]


def test_stated_faces_hold_until_the_parts_loads_change(
    long_part: tuple[FormaMechAgentHarness, Path],
) -> None:
    h, root = long_part
    end = _held_and_loaded("face-0002")
    first = _ok(h, CHECK, {**LONGER, "faces": end})
    assert not first["load_case"]["carried"]
    # Without them, as the command line runs it.
    again = _ok(h, CHECK, LONGER)
    assert _loaded_faces(root / "box_rev2") == ["face-0002"]
    assert again["decision"] == first["decision"]
    # A heavier part load: what was stated is out of date, and the faces are carried.
    heavier = _held_and_loaded("face-0006", force_n=[0, 0, -600])
    _state_brief(h, "box", heavier)
    after = _ok(h, CHECK, LONGER)
    assert _loaded_faces(root / "box_rev2") == ["face-0006"]
    assert any("dates from before" in n for n in after["notes"])


def test_a_pressure_face_left_out_is_to_confirm(tmp_path: Path) -> None:
    h = _part(tmp_path)
    both = [
        FACES[0],
        {"face_tag": "face-0005", "role": "loaded", "pressure_mpa": 2.0},
        {"face_tag": "face-0006", "role": "loaded", "pressure_mpa": 2.0},
    ]
    _state_brief(h, "box", both)
    _step(tmp_path / "longer.step", lx=21.0)
    result = _ok(h, CHECK, {**LONGER, "faces": [both[0], both[2]]})
    rows = {r["id"]: r for r in result["rows"]}
    assert rows["places"]["decision"] == "REVIEW"
    assert result["decision"] != "PASS"


def test_quick_answers_measured_for_other_loads_do_not_pass(tmp_path: Path) -> None:
    h = _part(tmp_path)
    _ok(
        h,
        "surrogate.choose_method_3d",
        {"workspace_dir": "box", "expected_loads": 10_000, "tolerance": 0.2},
    )
    (tmp_path / "same.step").write_bytes((tmp_path / "box.step").read_bytes())
    same = {"workspace_dir": "box", "step_path": "same.step"}

    def quick() -> dict[str, Any]:
        rows = _ok(h, CHECK, same)["rows"]
        return next(r for r in rows if r["id"] == "quick-answers")

    assert quick()["decision"] == "PASS"
    _state_brief(h, "box", _held_and_loaded("face-0006"))
    assert quick()["decision"] == "SOLVE_AGAIN"


def test_a_pressure_on_a_face_that_shrank_is_not_passed_and_not_blocked(
    tmp_path: Path,
) -> None:
    h = _part(tmp_path)
    _state_brief(h, "box", _held_and_loaded("face-0002", pressure_mpa=2.0))
    _step(tmp_path / "thinner.step", lz=6.4)
    result = _ok(h, CHECK, THINNER)
    assert result["blocked_reason"] is None
    rows = {r["id"]: r for r in result["rows"]}
    assert rows["pressure-load"]["decision"] == "REVIEW"
    assert rows["pressure-load"]["before"] == "128 N"
    assert rows["pressure-load"]["after"] == "102 N"
