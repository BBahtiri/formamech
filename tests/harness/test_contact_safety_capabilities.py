"""Effective mass, contact pressure check and pad redesign through the harness."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from piginot.geometry.mesh3d import make_brick_tet10_mesh
from piginot.harness import FormaMechAgentHarness, HarnessBudget
from piginot.harness.domains import robotics_safety as safety
from piginot.robotics import contact_pressure as cp
from piginot.ui.workbench_3d.state_3d import Workbench3DWorkspace
from piginot.workbench_api.pages import page_for

CAPABILITIES = (
    "robotics.robot_effective_mass",
    "robotics.contact_pressure_check",
    "robotics.contact_pad_redesign",
)
BRIEF = {
    "workspace_dir": "study_3d",
    "faces": [
        {"face_tag": "z_min", "role": "clamped"},
        {"face_tag": "z_max", "role": "loaded", "force_n": [0, 0, -5]},
    ],
    "material": {
        "name": "TPU",
        "youngs_modulus_mpa": 2.0,
        "poisson_ratio": 0.45,
        "density_g_per_cm3": 1.2,
        "allowable_von_mises_mpa": 8.0,
    },
}
HAND = {
    "name": "hand",
    "max_force_n": 140.0,
    "max_pressure_n_per_cm2": 200.0,
    "transient_factor": 2.0,
    "effective_mass_kg": 0.6,
    "spring_constant_n_per_mm": 75.0,
    "layer_youngs_modulus_mpa": 2.0,
    "layer_thickness_mm": 2.0,
    "source": "test values, not from a standard",
}
CHECK = {
    "body_regions": [HAND],
    "speed_mm_s": 100.0,
    "robot_effective_mass_kg": 2.0,
    "clamp_force_n": 2.0,
    "edge_radius_mm": 0.6,
}


FIXTURE = (
    Path(__file__).resolve().parents[2]
    / "frontend"
    / "workbench"
    / "src"
    / "__tests__"
    / "contactSafety.fixture.json"
)
# Keyed by region or zone name, or holding what the mass came from or whether the STEP file
# could be written, rather than by schema.
_NAMED_KEYS = {"summary", "zones", "robot_mass_from", "step"}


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


def _like_the_fixture(name: str, doc: dict[str, Any]) -> None:
    """The Workbench views are tested on ``contactSafety.fixture.json``; keep it in step.

    If this fails after a change to a result, regenerate the fixture with the calls of the
    redesign test below (with ``speed_mm_s`` 50 for the redesign, so that the pad passes) and
    update the types in ``frontend/workbench/src/lib/contactSafety.ts``.
    """
    fixture = json.loads(FIXTURE.read_text(encoding="utf-8"))[name]
    assert fixture["schema"] == doc["schema"]
    assert _keys(fixture) == _keys(doc), name


def _ok(env: Any) -> dict[str, Any]:
    assert env.ok, env.document().get("error_message")
    assert env.result is not None
    return dict(env.result)


def _err(env: Any) -> dict[str, Any]:
    assert not env.ok
    return env.document()


def _project(tmp_path: Path, *, solves: int = 12) -> FormaMechAgentHarness:
    ws = Workbench3DWorkspace(tmp_path / "study_3d")
    ws.import_canonical_mesh(
        make_brick_tet10_mesh(4.0, 3.0, 6.0, 2, 2, 2), source="pad"
    )
    h = FormaMechAgentHarness(tmp_path, budget=HarnessBudget(max_fem_solves=solves))
    _ok(h.invoke("cad.set_design_brief_3d", BRIEF))
    return h


@pytest.mark.parametrize("name", CAPABILITIES)
def test_the_capabilities_live_on_the_robotics_page(tmp_path: Path, name: str) -> None:
    assert page_for(name) == "robotics"
    h = FormaMechAgentHarness(tmp_path)
    assert h.invoke("discover.describe", {"name": name}).ok


def test_the_check_reads_the_part_and_brief_and_saves_its_report(
    tmp_path: Path,
) -> None:
    h = _project(tmp_path)
    doc = _ok(h.invoke("robotics.contact_pressure_check", CHECK))
    assert doc["schema"] == cp.CONTACT_CHECK_SCHEMA
    assert doc["face"] == {
        "tag": "z_max",
        "normal": "+z",
        "in_plane_axes": ["x", "y"],
        "size_mm": [4.0, 3.0],
    }
    assert doc["tool"]["edge_radius_mm"] == 0.6 and doc["tool"]["pad"] is None
    assert doc["collision"]["robot_mass_from"] == {
        "from": "given",
        "effective_mass_kg": 2.0,
    }
    assert doc["verdict"] in ("pass", "fail", "unresolved")
    assert set(doc["summary"]) == {"hand"}
    assert {r["position"] for r in doc["rows"]} == set(doc["zones"].values())
    assert doc["claim_level"] == "numerical"
    assert "not a measurement" in doc["scope"]
    assert "validated" not in doc["scope"].replace("not experimental validation", "")
    assert doc["remaining_measurements"] == list(cp.REMAINING_MEASUREMENTS)
    assert doc["body_regions"][0]["source"] == HAND["source"]
    saved = json.loads(
        (tmp_path / "robots" / "contact_pressure_check.json").read_text("utf-8")
    )
    assert saved["receipt_sha256"] == doc["receipt_sha256"]
    assert "robots/contact_pressure_check.json" in doc["files"]
    assert h.fem_solves_used == doc["fem_solves"] >= 1


def test_the_robot_s_effective_mass_comes_from_the_imported_robot(
    tmp_path: Path,
) -> None:
    h = _project(tmp_path)
    _ok(h.invoke("robotics.import_robot", {"builtin": "demo_arm_6dof"}))
    pose = [0, 45, -100, 0, -35, 0]
    mass = _ok(h.invoke("robotics.robot_effective_mass", {"joint_positions": pose}))
    assert mass["schema"] == "formamech.robot-effective-mass-v1"
    assert mass["direction"] == [0.0, 0.0, -1.0]
    _like_the_fixture("mass", mass)
    args = {k: v for k, v in CHECK.items() if k != "robot_effective_mass_kg"}
    doc = _ok(
        h.invoke("robotics.contact_pressure_check", {**args, "joint_positions": pose})
    )
    origin = doc["collision"]["robot_mass_from"]
    assert origin["from"] == "robot" and origin["robot_file"].startswith("robots/")
    assert doc["collision"]["robot_effective_mass_kg"] == pytest.approx(
        mass["effective_mass_kg"], rel=1e-12
    )


def test_refusals_say_what_to_do(tmp_path: Path) -> None:
    h = _project(tmp_path)
    no_regions = _err(
        h.invoke("robotics.contact_pressure_check", {**CHECK, "body_regions": []})
    )
    assert no_regions["error_code"] == "INVALID_ARGUMENTS"
    assert "body_regions" in no_regions["error_message"]
    unsourced = {k: v for k, v in HAND.items() if k != "source"}
    lacks = _err(
        h.invoke(
            "robotics.contact_pressure_check", {**CHECK, "body_regions": [unsourced]}
        )
    )
    assert (
        lacks["error_code"] == "INVALID_ARGUMENTS"
        and "source" in lacks["error_message"]
    )
    no_robot = {k: v for k, v in CHECK.items() if k != "robot_effective_mass_kg"}
    missing = _err(h.invoke("robotics.contact_pressure_check", no_robot))
    assert missing["error_code"] == "RESOURCE_NOT_FOUND"
    assert "robot_effective_mass_kg" in missing["error_message"]
    sharp = _err(
        h.invoke("robotics.contact_pressure_check", {**CHECK, "edge_radius_mm": 1.9})
    )
    assert "edge_radius_mm" in sharp["error_message"]
    side = _err(
        h.invoke("robotics.contact_pressure_check", {**CHECK, "contact_face": "lid"})
    )
    assert side["error_code"] == "RESOURCE_NOT_FOUND"
    first = _err(h.invoke("robotics.contact_pad_redesign", {}))
    assert first["error_code"] == "RESOURCE_NOT_FOUND"
    assert "contact_pressure_check" in first["error_message"]
    assert h.fem_solves_used == 0


def test_a_dry_run_says_how_many_solves_the_check_may_spend(tmp_path: Path) -> None:
    h = _project(tmp_path)
    two = {**CHECK, "body_regions": [HAND, {**HAND, "name": "forearm"}]}
    env = h.invoke("robotics.contact_pressure_check", two, dry_run=True)
    assert env.ok and env.result is not None
    assert env.result["estimated_fem_solves"] == 6


def test_a_check_out_of_time_says_so_and_spends_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    h = _project(tmp_path)
    monkeypatch.setattr(safety, "_TIME_SHARE", 0.0)  # the call's time is spent at once
    doc = _ok(h.invoke("robotics.contact_pressure_check", CHECK))
    assert doc["verdict"] == "unresolved" and doc["out_of_time"]
    (unsolved,) = doc["unsolved"]
    assert unsolved["region"] == "hand" and unsolved["out_of_time"]
    assert h.fem_solves_used == 0


def test_the_redesign_rounds_the_edges_or_adds_a_pad_and_writes_it_as_step(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    h = _project(tmp_path, solves=30)
    strict = {**HAND, "max_pressure_n_per_cm2": 60.0, "transient_factor": 1.0}
    check = _ok(
        h.invoke("robotics.contact_pressure_check", {**CHECK, "body_regions": [strict]})
    )
    assert check["verdict"] == "fail"
    assert "corners" in check["summary"]["hand"]["failing_positions"]
    _like_the_fixture("check", check)
    # Slow enough for the pad to pass (the bare face fails at about 24 mm/s).
    search = {
        "edge_radii_mm": [],
        "moduli_mpa": [1.0],
        "thicknesses_mm": [1.0],
        "speed_mm_s": 50.0,
    }
    # A call with no time left tries nothing and says what is left ...
    with monkeypatch.context() as m:
        m.setattr(safety, "_TIME_SHARE", 0.0)
        stopped = _ok(h.invoke("robotics.contact_pad_redesign", search))
    assert stopped["out_of_time"] and stopped["candidates_tried"] == []
    assert [c["pad"]["thickness_mm"] for c in stopped["not_tried"]] == [1.0]
    assert not stopped["continued_from_earlier_run"]
    # ... and the next call goes on from there.
    doc = _ok(h.invoke("robotics.contact_pad_redesign", search))
    assert doc["continued_from_earlier_run"] and not doc["out_of_time"]
    assert doc["schema"] == cp.PAD_DESIGN_SCHEMA
    (tried,) = doc["candidates_tried"]
    assert tried["pad"] == {
        "youngs_modulus_mpa": 1.0,
        "thickness_mm": 1.0,
        "poisson_ratio": 0.45,
    }
    assert tried["regions_checked"] == ["hand"]
    assert doc["found"] and doc["change"] == "pad" and doc["design"] == tried
    if doc["step"]["written"]:
        assert doc["step"]["path"] in doc["files"]
        assert (tmp_path / "robots" / "contact_pad.step").is_file()
    else:
        assert "cad-occ" in doc["step"]["reason"]
    _like_the_fixture("pad", doc)
    assert "a layer of its thickness" in doc["scope"]
    assert (tmp_path / "robots" / "contact_pad_design.json").is_file()


def test_no_change_is_claimed_when_none_passes(tmp_path: Path) -> None:
    h = _project(tmp_path, solves=30)
    strict = {**HAND, "max_pressure_n_per_cm2": 0.5, "transient_factor": 1.0}
    _ok(
        h.invoke("robotics.contact_pressure_check", {**CHECK, "body_regions": [strict]})
    )
    doc = _ok(
        h.invoke(
            "robotics.contact_pad_redesign",
            {"edge_radii_mm": [1.0], "max_candidates": 1},
        )
    )
    tried = doc["candidates_tried"]
    assert tried[0]["edge_radius_mm"] == 1.0 and tried[0]["pad"] is None
    assert not doc["found"] and doc["design"] is None and doc["change"] is None
    assert "step" not in doc
    assert not (tmp_path / "robots" / "contact_pad.step").exists()


def test_the_redesign_refuses_a_check_of_another_mesh(tmp_path: Path) -> None:
    h = _project(tmp_path)
    _ok(h.invoke("robotics.contact_pressure_check", CHECK))
    Workbench3DWorkspace(tmp_path / "study_3d").import_canonical_mesh(
        make_brick_tet10_mesh(4.0, 3.0, 6.0, 2, 2, 3), source="finger"
    )
    env = _err(h.invoke("robotics.contact_pad_redesign", {}))
    assert env["error_code"] == "INVALID_ARGUMENTS"
    assert "another mesh" in env["error_message"]
