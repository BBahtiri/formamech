"""``robotics.part_life_used`` in a project: logs in, a record beside the part, and what it says."""

from __future__ import annotations

import json
from typing import Any

import numpy as np
import pytest

from piginot.geometry.mesh3d import make_brick_tet4_mesh
from piginot.harness import FormaMechAgentHarness, HarnessBudget
from piginot.harness.robot_status import _life_used
from piginot.identify.joint_drives import joint_log_csv, read_joint_log
from piginot.ui.workbench_3d.state_3d import Workbench3DWorkspace
from piginot.workbench_api.pages import page_for

USED = "robotics.part_life_used"
RECORD = "arm/part_life_used.json"
LOAD = {"mass_kg": 3.0, "offset_mm": [60.0, 6.0, 4.0]}
FACES: list[dict[str, Any]] = [
    {"face_tag": "x_min", "role": "clamped"},
    {"face_tag": "x_max", "role": "loaded", "force_n": [0, 0, -1]},
]


def _ok(env: Any) -> dict[str, Any]:
    assert env.ok, (env.error_code, env.error_message)
    doc: dict[str, Any] = env.result
    return doc


def _mesh(h: FormaMechAgentHarness, length: float) -> None:
    Workbench3DWorkspace(h.workspace_root / "arm").import_canonical_mesh(
        make_brick_tet4_mesh(length, 12.0, 8.0, nx=10, ny=2, nz=2), source="bracket"
    )


def _brief(h: FormaMechAgentHarness) -> None:
    brief = {
        "workspace_dir": "arm",
        "faces": FACES,
        "material": {"preset": "aluminium-6061-t6"},
        "safety_factor_target": 1.5,
    }
    _ok(h.invoke("cad.set_design_brief_3d", brief))


@pytest.fixture(scope="module")
def biped(tmp_path_factory: pytest.TempPathFactory) -> FormaMechAgentHarness:
    """The demo biped with a bracket on its pelvis, and its walk with 3 kg on the bracket."""
    root = tmp_path_factory.mktemp("used")
    budget = HarnessBudget(max_fem_solves=40, max_call_wall_time_s=600.0)
    h = FormaMechAgentHarness(root, budget=budget)
    _mesh(h, 60.0)
    none = h.invoke(USED, {})
    assert not none.ok and "control.humanoid_walk" in (none.error_message or "")
    _ok(h.invoke("robotics.import_robot", {"builtin": "demo_biped_12dof"}))
    mount = {"workspace_dir": "arm", "parent_link": "pelvis", "density_kg_m3": 2700.0}
    _ok(h.invoke("robotics.mount_part_on_robot", mount))
    _brief(h)
    early = h.invoke(USED, {"action": "show"})
    assert not early.ok and "add a joint log first" in (early.error_message or "")
    return h


@pytest.fixture(scope="module")
def walk(biped: FormaMechAgentHarness) -> dict[str, Any]:
    asked = {
        "steps": 2,
        "part_health": True,
        "payload": {"link": "formamech_part", **LOAD},
    }
    return _ok(biped.invoke("control.humanoid_walk", asked))


def _measured(
    h: FormaMechAgentHarness, name: str, every: int = 1, imu: bool = True
) -> str:
    """The walk as the real robot would log it: no note, encoder steps and noise."""
    text = next((h.workspace_root / "robots").glob("*.run.csv")).read_text("utf-8")
    log = read_joint_log(text)
    assert log.gyro_rad_s is not None and log.accel_m_s2 is not None
    rng = np.random.default_rng(0)
    step = 2.0 * np.pi / 2**16
    q = (np.round(log.q / step) * step)[::every]
    gyro = (log.gyro_rad_s + rng.normal(scale=1e-3, size=log.gyro_rad_s.shape))[::every]
    accel = (log.accel_m_s2 + rng.normal(scale=0.03, size=log.accel_m_s2.shape))[
        ::every
    ]
    out = joint_log_csv(
        log.joints, log.time_s[::every], q, 0.0 * q, imu=(gyro, accel) if imu else None
    )
    (h.workspace_root / name).write_text(out, encoding="utf-8")
    return name


@pytest.fixture(scope="module")
def first(biped: FormaMechAgentHarness, walk: dict[str, Any]) -> dict[str, Any]:
    dry = biped.invoke(USED, {}, dry_run=True)
    assert dry.ok and dry.document()["result"]["estimated_fem_solves"] == 1
    before = biped.fem_solves_used
    doc = _ok(biped.invoke(USED, {"times": 1000}))
    assert biped.fem_solves_used == before + 1
    return doc


def test_a_simulated_walk_counts_like_its_own_part_check(
    walk: dict[str, Any], first: dict[str, Any]
) -> None:
    check = walk["part_health"]
    (entry,) = first["entries"]
    assert entry["peak_mpa"] == pytest.approx(check["peak"]["von_mises_mpa"], rel=1e-3)
    assert entry["damage"] == pytest.approx(
        check["fatigue"]["damage_per_step"] * walk["walk"]["steps_completed"], rel=0.02
    )
    assert entry["log"]["source"] == "simulated" and entry["payload"] == LOAD
    assert entry["reading"]["imu"] == "part"  # the pelvis carries both
    life = first["life"]
    assert life["state"] == "fine" and life["used"] == pytest.approx(
        1000.0 * entry["damage"]
    )
    assert life["hours"] == pytest.approx(
        1000.0 * entry["duration_s"] / 3600.0, abs=1e-5
    )
    assert "does not find a crack" in first["scope"]
    assert {n["what"] for n in first["narrower"]} >= {
        "strength_scatter",
        "unknown_surface",
    }


def test_the_same_log_again_changes_only_how_often(
    biped: FormaMechAgentHarness, first: dict[str, Any]
) -> None:
    again = _ok(biped.invoke(USED, {}))
    assert again["entries"] == first["entries"]
    twice = _ok(biped.invoke(USED, {"times": 2000}))
    assert len(twice["entries"]) == 1
    assert twice["life"]["used"] == pytest.approx(2.0 * first["life"]["used"])
    _ok(biped.invoke(USED, {"times": 1000}))


def test_a_log_of_the_real_robot_adds_to_the_record(
    biped: FormaMechAgentHarness, first: dict[str, Any]
) -> None:
    name = _measured(biped, "real.csv")
    doc = _ok(biped.invoke(USED, {"log_path": name, "times": 500, "payload": LOAD}))
    assert doc["counted_entry"] == 2 and len(doc["entries"]) == 2
    one, two = doc["entries"]
    assert two["log"] == {
        "file": "real.csv",
        "sha256": two["log"]["sha256"],
        "source": "measured",
        "run": None,
    }
    assert two["peak_mpa"] == pytest.approx(one["peak_mpa"], rel=0.05)
    assert two["damage_range"][0] <= one["damage"] <= two["damage_range"][1]
    assert doc["life"]["used"] == pytest.approx(
        1000.0 * one["damage"] + 500.0 * two["damage"]
    )
    # Without its payload the part would be counted as empty, and it says so.
    empty = _ok(biped.invoke(USED, {"log_path": name}))
    assert any("counted as empty" in w for w in empty["warnings"])
    assert empty["entries"][1]["damage"] < two["damage"]
    assert empty["entries"][1]["times"] == 500.0

    slow = _measured(biped, "slow.csv", every=5)
    doc = _ok(biped.invoke(USED, {"log_path": slow, "payload": LOAD}))
    cause = doc["entries"][2]["range_from"][0]
    assert cause["what"] == "slow_log" and cause["times"] > 10.0
    # The record names what makes the range wide where it matters, in the log that counts most.
    left = _ok(biped.invoke(USED, {"action": "forget", "entry": 3}))
    assert [e["log"]["file"] for e in left["entries"]][1:] == ["real.csv"]
    wrong = biped.invoke(USED, {"action": "forget", "entry": 9})
    assert not wrong.ok and "from 1 to 2" in (wrong.error_message or "")
    _ok(biped.invoke(USED, {"action": "forget", "entry": 2}))


def test_another_surface_counts_every_log_again(
    biped: FormaMechAgentHarness, first: dict[str, Any]
) -> None:
    name = _measured(biped, "real.csv")
    before = _ok(biped.invoke(USED, {"log_path": name, "times": 500, "payload": LOAD}))
    asked = {"part_health_settings": {"surface_roughness_rz_um": 10.0}}
    rough = _ok(biped.invoke(USED, asked))
    assert any("counted again" in w for w in rough["warnings"])
    for old, new in zip(before["entries"], rough["entries"], strict=True):
        assert new["damage"] > 1.5 * old["damage"] and new["times"] == old["times"]
    assert "unknown_surface" not in {n["what"] for n in rough["narrower"]}
    # The record keeps it for the next log.
    kept = _ok(biped.invoke(USED, {}))
    assert kept["judged_by"]["fatigue_material"]["surface_roughness_rz_um"] == 10.0
    (biped.workspace_root / "real.csv").write_text("time_s,q_x_rad\n", encoding="utf-8")
    lost = biped.invoke(USED, {"part_health_settings": {}})
    assert not lost.ok and "real.csv is not in the project any more" in (
        lost.error_message or ""
    )
    _ok(biped.invoke(USED, {"action": "forget", "entry": 2}))
    assert len(_ok(biped.invoke(USED, {"part_health_settings": {}}))["entries"]) == 1


def test_a_log_that_cannot_tell_is_refused(
    biped: FormaMechAgentHarness, first: dict[str, Any]
) -> None:
    blind = _measured(biped, "blind.csv", imu=False)
    env = biped.invoke(USED, {"log_path": blind, "payload": LOAD})
    assert not env.ok and "the log has no IMU" in (env.error_message or "")
    hung = _ok(biped.invoke(USED, {"log_path": blind, "base_is_fixed": True}))
    assert hung["entries"][1]["reading"]["imu"] == "none"
    _ok(biped.invoke(USED, {"action": "forget", "entry": 2}))
    gone = biped.invoke(USED, {"log_path": "nowhere.csv"})
    assert not gone.ok and "nowhere.csv" in (gone.error_message or "")


def test_the_robot_card_and_the_ledger_show_it(
    biped: FormaMechAgentHarness, first: dict[str, Any]
) -> None:
    _ok(biped.invoke(USED, {}))
    assert page_for(USED) == "robotics"
    row = next(s for s in biped.robot_status(None)["steps"] if s["capability"] == USED)
    assert (row["state"], row["optional"]) == ("done", True)
    assert row["detail"].startswith("under 0.1% of its life used, more than")
    used = {r["path"] for r in biped.read_ledger()[-1]["used_files"]}
    assert {RECORD, "arm/design_brief_3d.json"} <= used


def test_the_credibility_table_of_the_part_takes_the_record_in(
    biped: FormaMechAgentHarness, first: dict[str, Any]
) -> None:
    record = _ok(biped.invoke(USED, {}))
    measured = any(e["log"]["source"] == "measured" for e in record["entries"])
    _ok(biped.invoke("certify.check_part_3d", {"workspace_dir": "arm"}))
    # The passport changed, not the part: what was counted still holds.
    row = next(s for s in biped.robot_status(None)["steps"] if s["capability"] == USED)
    assert row["state"] == "done"
    doc = _ok(biped.invoke("governance.credibility_table_3d", {"workspace_dir": "arm"}))
    table = doc["credibility_table"]
    life = next(c for c in table["claims"] if c["id"] == "life_on_robot")
    assert life["result"] == "FINE" and "0.01 %" in life["text"]
    inputs = next(f for f in table["factors"] if f["id"] == "model_inputs")
    assert inputs["status"]["life_on_robot"] == "PARTLY"
    assert any("log" in e["text"] for e in inputs["evidence"])
    assert measured or inputs["next"] is not None
    assert RECORD in {r["path"] for r in biped.read_ledger()[-1]["used_files"]}


def test_old_logs_are_not_read_with_the_part_somewhere_else(
    biped: FormaMechAgentHarness, first: dict[str, Any]
) -> None:
    def mount(link: str) -> None:
        asked = {"workspace_dir": "arm", "parent_link": link, "density_kg_m3": 2700.0}
        _ok(biped.invoke("robotics.mount_part_on_robot", asked))

    mount("left_shin_link")
    try:
        name = _measured(biped, "shin.csv")
        moved = _ok(biped.invoke(USED, {"log_path": name}))
        # What the part did on the pelvis still counts.
        assert [e["how"]["place"]["link"] for e in moved["entries"]] == [
            "pelvis",
            "left_shin_link",
        ]
        rough = {"part_health_settings": {"surface_roughness_rz_um": 50.0}}
        env = biped.invoke(USED, {"log_path": name, **rough})
        assert not env.ok and "sat elsewhere, on pelvis" in (env.error_message or "")
        _ok(biped.invoke(USED, {"action": "forget", "entry": 2}))
    finally:
        mount("pelvis")


def test_a_new_part_starts_at_zero(
    biped: FormaMechAgentHarness, first: dict[str, Any]
) -> None:
    record = biped.workspace_root / RECORD
    text = record.read_text("utf-8")
    broken = json.loads(text)
    broken["entries"][0]["times"] = 1.0
    record.write_text(json.dumps(broken), encoding="utf-8")
    env = biped.invoke(USED, {"action": "show"})
    assert not env.ok and "changed by hand" in (env.error_message or "")
    record.write_text(text, encoding="utf-8")

    _mesh(biped, 70.0)
    _brief(biped)
    mount = {"workspace_dir": "arm", "parent_link": "pelvis", "density_kg_m3": 2700.0}
    _ok(biped.invoke("robotics.mount_part_on_robot", mount))
    other = biped.invoke(USED, {})
    assert not other.ok and "new_part" in (other.error_message or "")
    fresh = _ok(biped.invoke(USED, {"action": "new_part"}))
    assert fresh["entries"] == [] and fresh["life"]["used"] == 0.0
    (old,) = fresh["earlier_parts"]
    assert old["runs"] == 1 and old["used"] > 0.0


def test_the_card_says_what_to_do() -> None:
    life = {
        "state": "fine",
        "used_range": [1e-4, 0.123],
        "hours_left_range": [420.4, 1e7],
        "most_hours": 1e7,
    }
    doc: dict[str, Any] = {"life": life, "entries": [{}]}
    assert _life_used(doc) == (
        True,
        "at most 12.3% of its life used, at least 420 h left at this work",
    )
    long = {**life, "used_range": [0, 1e-9], "hours_left_range": [1e7, 1e7]}
    assert _life_used({**doc, "life": long})[1] == (
        "under 0.1% of its life used, more than 1,100 years left at this work"
    )
    soon = {**life, "state": "plan", "hours_left_range": [31.2, 200.0]}
    assert _life_used({**doc, "life": soon}) == (
        False,
        "replace it at the next service, at least 31 h left at this work",
    )
    for state, says in (
        ("unsure", "do not tell"),
        ("replace", "before the robot works on"),
        ("inspect", "inspect it"),
    ):
        good, text = _life_used({**doc, "life": {**life, "state": state}})
        assert good is False and says in text
    assert _life_used({**doc, "entries": []})[0] is None
