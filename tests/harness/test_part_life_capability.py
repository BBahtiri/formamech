"""``robotics.part_life`` in a project: what it takes from it, and what it hands on."""

from __future__ import annotations

from typing import Any

import pytest

from piginot.geometry.mesh3d import make_brick_tet4_mesh
from piginot.harness import FormaMechAgentHarness, HarnessBudget
from piginot.harness.robot_status import _part_life
from piginot.ui.workbench_3d.state_3d import Workbench3DWorkspace
from piginot.workbench_api.pages import page_for

LIFE = "robotics.part_life"
FACES: list[dict[str, Any]] = [
    {"face_tag": "x_min", "role": "clamped"},
    {"face_tag": "x_max", "role": "loaded", "force_n": [0, 0, -1]},
]


def _ok(env: Any) -> dict[str, Any]:
    assert env.ok, (env.error_code, env.error_message)
    doc: dict[str, Any] = env.result
    return doc


@pytest.fixture(scope="module")
def biped(tmp_path_factory: pytest.TempPathFactory) -> FormaMechAgentHarness:
    """The demo biped with a bracket on its pelvis."""
    root = tmp_path_factory.mktemp("life")
    Workbench3DWorkspace(root / "arm").import_canonical_mesh(
        make_brick_tet4_mesh(60.0, 12.0, 8.0, nx=10, ny=2, nz=2), source="bracket"
    )
    budget = HarnessBudget(max_fem_solves=20, max_call_wall_time_s=600.0)
    h = FormaMechAgentHarness(root, budget=budget)
    _ok(h.invoke("robotics.import_robot", {"builtin": "demo_biped_12dof"}))
    bare = h.invoke(LIFE, {})
    assert not bare.ok and "robotics.mount_part_on_robot" in (bare.error_message or "")
    mount = {"workspace_dir": "arm", "parent_link": "pelvis", "density_kg_m3": 2700.0}
    _ok(h.invoke("robotics.mount_part_on_robot", mount))
    no_brief = h.invoke(LIFE, {})
    assert not no_brief.ok and "cad.set_design_brief_3d" in (
        no_brief.error_message or ""
    )
    _ok(
        h.invoke(
            "cad.set_design_brief_3d",
            {
                "workspace_dir": "arm",
                "faces": FACES,
                "material": {"preset": "aluminium-6061-t6"},
                "safety_factor_target": 1.5,
            },
        )
    )
    assert h.fem_solves_used == 0
    return h


@pytest.fixture(scope="module")
def life(biped: FormaMechAgentHarness) -> dict[str, Any]:
    dry = biped.invoke(LIFE, {}, dry_run=True)
    assert dry.ok and dry.document()["result"]["estimated_fem_solves"] == 1
    asked = {"walks": 8, "steps": 2, "payload_kg": [0.0, 1.0], "push": {"force_n": 60}}
    doc = _ok(biped.invoke(LIFE, asked))
    assert biped.fem_solves_used == 1
    return doc


def test_the_part_and_its_limits_come_from_the_project(life: dict[str, Any]) -> None:
    assert life["schema"] == "formamech.part-life-v1"
    assert life["verdict"] == "PASS", life["reasons"]
    assert life["peak"]["stress_limit_mpa"] == pytest.approx(184.0)
    assert life["fatigue_material"]["ultimate_tensile_mpa"] == 310.0
    assert life["provenance"]["workspace_dir"] == "arm"
    # The payload sits on the loaded face, in its middle.
    assert life["payload_link"] == "formamech_part"
    assert life["payload_offset_mm"] == pytest.approx([60.0, 6.0, 4.0])
    assert life["ranges"]["push_n"] == [0.0, 60.0]
    assert len(life["walks"]) == life["walks_counted"] == 8
    # 6061-T6 has no measured curve of its own here.
    assert any("estimated from the tensile strength" in w for w in life["warnings"])


def test_the_walk_that_did_the_most_can_be_looked_at(
    biped: FormaMechAgentHarness, life: dict[str, Any]
) -> None:
    worst, look = life["walks"][life["worst_walk"] - 1], life["look_at_worst"]
    assert look["capability"] == "control.humanoid_walk"
    doc = _ok(biped.invoke(look["capability"], look["arguments"]))
    assert doc["push"]["force_n"] == worst["push_force_n"]
    assert doc["push"]["start_s"] == worst["push_start_s"]
    assert doc["payload"]["mass_kg"] == worst["payload_kg"]
    health = doc["part_health"]
    # The same walk, with the stress of a solve of its own payload.
    assert health["peak"]["von_mises_mpa"] == pytest.approx(
        worst["peak_von_mises_mpa"], rel=1e-6
    )


def test_a_push_changes_the_walk_and_an_unknown_link_is_refused(
    biped: FormaMechAgentHarness,
) -> None:
    push: dict[str, Any] = {"force_n": [0, 60, 0], "start_s": 1.8, "duration_s": 0.1}
    calm = _ok(biped.invoke("control.humanoid_walk", {"steps": 2}))
    pushed = _ok(biped.invoke("control.humanoid_walk", {"steps": 2, "push": push}))
    assert calm["push"] is None and pushed["push"]["impulse_n_s"] == 6.0
    side = [
        max(abs(p[1]) for p in doc["walk"]["series"]["com_m"]) for doc in (calm, pushed)
    ]
    assert side[1] > side[0] + 0.002
    nobody = biped.invoke(
        "control.humanoid_walk", {"steps": 2, "push": {**push, "link": "tail"}}
    )
    assert not nobody.ok and "tail" in (nobody.error_message or "")


def test_the_robot_card_shows_the_life(
    biped: FormaMechAgentHarness, life: dict[str, Any]
) -> None:
    assert page_for(LIFE) == "robotics"
    steps = biped.robot_status(None)["steps"]
    row = next(s for s in steps if s["capability"] == LIFE)
    assert (row["state"], row["optional"]) == ("done", True)
    assert row["detail"] == "no crack in 1 trillion steps"


def test_the_card_says_what_was_found() -> None:
    life = {
        "steps_to_crack": 3.41e6,
        "likely_from": 9.8e5,
        "likely_to": 1.2e9,
        "most_counted": 1e12,
    }
    doc: dict[str, Any] = {
        "life": life,
        "peak": {"utilisation": 0.4},
        "verdict": "REFUSED",
        "walks_counted": 24,
    }
    assert _part_life(doc) == (
        False,
        "cracks after about 3.4 million steps, likely 980,000 to 1.2 billion, "
        "not proven yet",
    )
    over = {**doc, "peak": {"utilisation": 1.2}, "verdict": "FAIL"}
    assert _part_life(over) == (
        False,
        "over its stress limit in the hardest of 24 walks",
    )
    first = {**doc, "life": {**life, "steps_to_crack": None}, "verdict": "FAIL"}
    assert _part_life(first)[1] == "cracks in its first load cycle"


@pytest.mark.parametrize(
    ("args", "says"),
    [
        ({"payload_kg": [2, 1]}, "payload_kg goes from the lowest"),
        ({"push": {"link": "tail"}}, "tail"),
        ({"payload": {"link": "hand"}}, "hand"),
    ],
)
def test_ranges_and_links_that_do_not_exist_are_refused(
    biped: FormaMechAgentHarness, args: dict[str, Any], says: str
) -> None:
    env = biped.invoke(LIFE, args)
    assert not env.ok and says in (env.error_message or "")


def test_a_payload_on_the_robot_needs_one_solve(biped: FormaMechAgentHarness) -> None:
    on_base = {"payload": {"link": "pelvis"}}
    dry = biped.invoke(LIFE, on_base, dry_run=True)
    assert dry.document()["result"]["estimated_fem_solves"] == 1


def test_a_walk_says_whether_its_part_has_a_measured_curve(
    biped: FormaMechAgentHarness,
) -> None:
    def warned(**settings: Any) -> bool:
        walk = {"steps": 2, "part_health": True, "part_health_settings": settings}
        health = _ok(biped.invoke("control.humanoid_walk", walk))["part_health"]
        return any("from the tensile strength" in w for w in health["warnings"])

    assert warned()
    assert not warned(
        ultimate_tensile_mpa=310.0,
        fatigue_strength_coeff_mpa=500.0,
        fatigue_strength_exp=-0.1,
    )


def test_a_pin_in_the_brief_is_said_beside_the_wear(tmp_path: Any) -> None:
    Workbench3DWorkspace(tmp_path / "arm").import_canonical_mesh(
        make_brick_tet4_mesh(60.0, 12.0, 8.0, nx=10, ny=2, nz=2), source="bracket"
    )
    budget = HarnessBudget(max_fem_solves=5, max_call_wall_time_s=600.0)
    h = FormaMechAgentHarness(tmp_path, budget=budget)
    _ok(h.invoke("robotics.import_robot", {"builtin": "demo_biped_12dof"}))
    mount = {"workspace_dir": "arm", "parent_link": "pelvis", "density_kg_m3": 2700.0}
    _ok(h.invoke("robotics.mount_part_on_robot", mount))
    pinned = {**FACES[1], "force_n": [-1, 0, 0], "pin": True}
    brief = {
        "workspace_dir": "arm",
        "faces": [FACES[0], pinned],
        "material": {"preset": "aluminium-6061-t6"},
    }
    _ok(h.invoke("cad.set_design_brief_3d", brief))
    doc = _ok(h.invoke(LIFE, {"walks": 8, "steps": 2}))
    assert any("puts a pin in x_max" in w for w in doc["warnings"]), doc["warnings"]
