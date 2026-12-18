"""Hysteresis to part through the agent harness: design, adopt, export."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from piginot.harness import FormaMechAgentHarness, HarnessBudget

FAST = {"n_screen": 3, "n_refine": 1, "n_verify": 2}


def test_design_adopt_and_export(tmp_path: Path) -> None:
    h = FormaMechAgentHarness(tmp_path, budget=HarnessBudget(max_fem_solves=32))
    env = h.invoke(
        "design.bushing_for_hysteresis",
        {
            "target_source": "bundled_twin",
            "target_bushing": "bush1",
            "target_frequencies_hz": [10.0, 40.0],
            "outer_radius_range_mm": [21.0, 23.0],
            "length_range_mm": [45.0, 60.0],
            "compounds": ["bush1", "bush3"],
            **FAST,
        },
    )
    assert env.ok, env.error_message
    res = env.result
    assert res["schema"] == "formamech.bushing-hysteresis-design-v1"
    assert "compound_records" not in res
    assert (tmp_path / res["design_path"]).is_file()
    assert (tmp_path / res["csv_path"]).read_text().startswith("candidate_id,")
    assert (tmp_path / "study_3d/materials/compounds/bush1.json").is_file()
    assert "design.adopt_bushing_design" in env.allowed_next_actions
    assert env.receipt_sha256

    ad = h.invoke("design.adopt_bushing_design", {"with_step": False})
    assert ad.ok, ad.error_message
    r = ad.result
    assert r["geometry"]["designed"] is True
    assert r["geometry"]["step"]["written"] is False
    assert r["twin"] is None
    assert len(r["geometry"]["card_check"]["rows"]) == 2
    assert (tmp_path / r["geometry"]["fields_npz"]).is_file()
    assert r["geometry"]["parameters"] == res["best"]["geometry"]
    assert "export.bushing_material" in ad.allowed_next_actions

    ex = h.invoke("export.bushing_material", {"verify": False, "name": "designed"})
    assert ex.ok, ex.error_message
    card = json.loads((tmp_path / ex.result["files"]["twin"]).read_text())
    assert card["kind"].startswith("designed bushing")
    assert card["material_card"]["compound"] == r["design"]["candidate"]["compound"]

    # A second design reuses the compounds the first one inferred.
    again = h.invoke(
        "design.bushing_for_hysteresis",
        {
            "targets": [{"frequency_hz": 20.0, "dynamic_stiffness_n_per_mm": 15000.0}],
            "compounds": ["bush1"],
            **FAST,
        },
    )
    assert again.ok, again.error_message
    assert again.result["requirements"]["source"] == {"source": "typed in"}


def test_adopt_refuses_a_tampered_design_and_unverified_candidates(
    tmp_path: Path,
) -> None:
    h = FormaMechAgentHarness(tmp_path, budget=HarnessBudget(max_fem_solves=32))
    env = h.invoke(
        "design.bushing_for_hysteresis",
        {
            "targets": [{"frequency_hz": 20.0, "dynamic_stiffness_n_per_mm": 20000.0}],
            "compounds": ["bush1"],
            "n_screen": 2,
            "n_refine": 0,
            "n_verify": 1,
        },
    )
    assert env.ok, env.error_message
    unverified = next(
        c["candidate_id"]
        for c in env.result["candidates"]
        if c["candidate_id"] != env.result["best"]["candidate_id"]
    )
    bad = h.invoke("design.adopt_bushing_design", {"candidate_id": unverified})
    assert not bad.ok and "only verified candidates" in (bad.error_message or "")

    # Each search keeps its own copy, so a result shown later adopts the search it shows,
    # and naming the search's receipt refuses a file that holds another one.
    receipt = env.result["receipt_sha256"]
    assert env.result["design_path"] == (
        f"study_3d/bushing_design/runs/{receipt[:16]}.json"
    )
    assert (tmp_path / "study_3d/bushing_design/design.json").is_file()
    other = h.invoke(
        "design.adopt_bushing_design",
        {"design_receipt_sha256": "0" * 64, "with_step": False},
    )
    assert not other.ok and "another search" in (other.error_message or "")

    path = tmp_path / env.result["design_path"]
    doc = json.loads(path.read_text())
    doc["best"]["scale"] = 9.0
    path.write_text(json.dumps(doc))
    tampered = h.invoke("design.adopt_bushing_design", {})
    assert not tampered.ok and "receipt" in (tampered.error_message or "")


def test_design_needs_targets_and_a_calibration_for_project_inputs(
    tmp_path: Path,
) -> None:
    h = FormaMechAgentHarness(tmp_path)
    none = h.invoke("design.bushing_for_hysteresis", {"compounds": ["bush1"]})
    assert not none.ok and "no targets" in (none.error_message or "")
    proj = h.invoke(
        "design.bushing_for_hysteresis",
        {"target_source": "project_twin", "compounds": ["bush1"]},
    )
    assert not proj.ok and "calibrate_bushing_twin" in (proj.error_message or "")
    dup = h.invoke(
        "design.bushing_for_hysteresis",
        {
            "targets": [{"frequency_hz": 20.0, "dynamic_stiffness_n_per_mm": 2.0e4}],
            "compounds": ["bush1", "bush1"],
        },
    )
    assert not dup.ok
    missing = h.invoke("design.adopt_bushing_design", {})
    assert not missing.ok and "bushing_for_hysteresis" in (missing.error_message or "")


@pytest.mark.parametrize("with_project_compound", [True])
def test_project_twin_targets_and_compound(
    tmp_path: Path, with_project_compound: bool
) -> None:
    h = FormaMechAgentHarness(tmp_path, budget=HarnessBudget(max_fem_solves=32))
    geo = h.invoke(
        "cad.generate_bushing_3d",
        {"n_radial": 2, "n_circumferential": 16, "n_axial": 3},
    )
    assert geo.ok, geo.error_message
    cal = h.invoke("validate.calibrate_bushing_twin", {"bushing": "bush2"})
    assert cal.ok, cal.error_message
    env = h.invoke(
        "design.bushing_for_hysteresis",
        {
            "target_source": "project_twin",
            "target_frequencies_hz": [20.0],
            "compounds": ["project"] if with_project_compound else ["bush1"],
            "outer_radius_range_mm": [22.0, 24.0],
            "n_screen": 2,
            "n_refine": 0,
            "n_verify": 1,
        },
    )
    assert env.ok, env.error_message
    assert env.result["requirements"]["source"]["source"] == "project_twin"
    comp = env.result["compounds"][0]
    assert comp["name"] == "project" and comp["source"]["bushing"] == "bush2"


def test_adopt_never_replaces_a_part_that_is_not_a_bushing(tmp_path: Path) -> None:
    h = FormaMechAgentHarness(tmp_path, budget=HarnessBudget(max_fem_solves=32))
    env = h.invoke(
        "design.bushing_for_hysteresis",
        {
            "targets": [{"frequency_hz": 20.0, "dynamic_stiffness_n_per_mm": 20000.0}],
            "compounds": ["bush1"],
            "n_screen": 1,
            "n_refine": 0,
            "n_verify": 1,
        },
    )
    assert env.ok, env.error_message
    box = h.invoke("cad.generate_sample_3d", {"template": "box", "mesh_size_mm": 6.0})
    assert box.ok, box.error_message
    refused = h.invoke("design.adopt_bushing_design", {})
    assert not refused.ok and "not a bushing" in (refused.error_message or "")
